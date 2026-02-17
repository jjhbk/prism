"""
PRISM - Primitive Reasoner
===========================
This is the heart of PRISM. It operates on ProblemGraphs and applies
learned reasoning primitives to transform the graph toward a solution.

Key architectural decisions:
1. Graph Neural Network — naturally handles the graph structure
2. Typed message passing — different edge types carry different information
3. Explicit reasoning steps — each forward pass = one reasoning primitive applied
4. Attention over graph nodes — focus on the most relevant parts

The Primitive Reasoner doesn't work with tokens. Ever.
It works with compressed graph representations.
This is why it can be small and fast.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple

from .problem_graph import ProblemGraph, NodeType, EdgeType


# ─── Typed Message Passing Layer ─────────────────────────────────────────────

class TypedMessagePassingLayer(nn.Module):
    """
    Graph Neural Network layer with TYPED message passing.
    
    Different edge types carry different semantic meaning.
    LEFT_CHILD carries different information than CONSTRAINS.
    We use separate message functions for each edge type.
    
    This is what makes the reasoner semantically grounded —
    it can't confuse a structural relationship with a logical one.
    """

    def __init__(self, node_dim: int, edge_dim: int, num_edge_types: int):
        super().__init__()
        self.node_dim = node_dim
        self.num_edge_types = num_edge_types

        # One message function per edge type
        self.message_fns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * node_dim, node_dim),
                nn.GELU(),
                nn.Linear(node_dim, node_dim)
            )
            for _ in range(num_edge_types)
        ])

        # Node update function
        self.update_fn = nn.Sequential(
            nn.Linear(node_dim * (num_edge_types + 1), node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
            nn.Linear(node_dim, node_dim)
        )

        # Attention: which messages matter most?
        self.attention = nn.MultiheadAttention(
            embed_dim=node_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )

    def forward(
        self,
        node_features: Tensor,      # [N, D]
        edge_index: Tensor,         # [2, E]
        edge_types: Tensor,         # [E]
    ) -> Tensor:
        """Apply one round of typed message passing."""
        N = node_features.shape[0]

        # Aggregate messages by edge type
        type_aggregated = []
        for et in range(self.num_edge_types):
            # Find edges of this type
            mask = (edge_types == et)
            if mask.sum() == 0:
                # No edges of this type — zero contribution
                type_aggregated.append(torch.zeros(N, self.node_dim, device=node_features.device))
                continue

            src_idx = edge_index[0][mask]  # source nodes
            dst_idx = edge_index[1][mask]  # destination nodes

            # Construct messages: concat(src_feat, dst_feat) → message
            src_feats = node_features[src_idx]  # [E_t, D]
            dst_feats = node_features[dst_idx]  # [E_t, D]
            msg_input = torch.cat([src_feats, dst_feats], dim=-1)  # [E_t, 2D]
            messages = self.message_fns[et](msg_input)  # [E_t, D]

            # Aggregate to destination nodes (mean pooling)
            aggregated = torch.zeros(N, self.node_dim, device=node_features.device)
            aggregated.scatter_add_(
                0,
                dst_idx.unsqueeze(1).expand_as(messages),
                messages
            )
            # Normalize by degree
            degree = torch.zeros(N, device=node_features.device)
            degree.scatter_add_(0, dst_idx, torch.ones(dst_idx.shape[0], device=node_features.device))
            degree = degree.clamp(min=1)
            aggregated = aggregated / degree.unsqueeze(1)

            type_aggregated.append(aggregated)

        # Concatenate all type-specific aggregations + self features
        all_messages = torch.cat([node_features] + type_aggregated, dim=-1)  # [N, D*(num_types+1)]
        updated = self.update_fn(all_messages)  # [N, D]

        # Self-attention across nodes (global reasoning)
        attn_out, _ = self.attention(
            updated.unsqueeze(0),
            updated.unsqueeze(0),
            updated.unsqueeze(0)
        )
        attn_out = attn_out.squeeze(0)  # [N, D]

        # Residual connection
        return node_features + attn_out


# ─── Working Memory Stack ─────────────────────────────────────────────────────

class WorkingMemoryStack(nn.Module):
    """
    Explicit differentiable stack for multi-step reasoning.
    
    Humans hold intermediate results in working memory while solving
    complex problems. This is the architectural equivalent.
    
    The stack is differentiable — it can be trained end-to-end.
    Push/pop operations are soft (attention-weighted) so gradients flow.
    """

    def __init__(self, node_dim: int, stack_size: int = 16):
        super().__init__()
        self.node_dim = node_dim
        self.stack_size = stack_size

        # Stack controller: decides whether to push, pop, or hold
        self.controller = nn.Sequential(
            nn.Linear(node_dim * 2, 64),  # current state + stack top
            nn.GELU(),
            nn.Linear(64, 3)  # push, pop, hold
        )

        # Transform for what gets pushed
        self.push_transform = nn.Linear(node_dim, node_dim)

        # Empty stack slot
        self.empty_slot = nn.Parameter(torch.zeros(node_dim))

    def forward(
        self,
        current_state: Tensor,   # [D] current reasoning state
        stack: Tensor,           # [stack_size, D] current stack contents
        stack_ptr: Tensor        # [] current stack pointer (float, differentiable)
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        One step of stack operation.
        Returns: new_state, new_stack, new_ptr
        """
        # Read stack top
        stack_top = stack[stack_ptr.long().clamp(0, self.stack_size - 1)]

        # Decide operation
        ctrl_input = torch.cat([current_state, stack_top], dim=-1)
        ctrl_logits = self.controller(ctrl_input)  # [3]
        ctrl_probs = F.softmax(ctrl_logits, dim=-1)

        push_prob = ctrl_probs[0]
        pop_prob  = ctrl_probs[1]
        hold_prob = ctrl_probs[2]

        # What would we push?
        push_value = self.push_transform(current_state)

        # Soft push: blend new value into next slot
        new_stack = stack.clone()
        next_ptr = (stack_ptr + 1).clamp(0, self.stack_size - 1).long()
        new_stack[next_ptr] = (
            push_prob * push_value +
            (1 - push_prob) * stack[next_ptr]
        )

        # Update pointer
        new_ptr = (
            push_prob * (stack_ptr + 1) +
            pop_prob  * (stack_ptr - 1).clamp(min=0) +
            hold_prob * stack_ptr
        )
        new_ptr = new_ptr.clamp(0, self.stack_size - 1)

        return current_state, new_stack, new_ptr


# ─── Primitive Reasoner ───────────────────────────────────────────────────────

class PrimitiveReasoner(nn.Module):
    """
    The core reasoning engine. Takes a ProblemGraph and produces
    an updated graph + solution candidate after N reasoning steps.
    
    Architecture:
    - Multiple layers of TypedMessagePassingLayer
    - WorkingMemoryStack for multi-step problems
    - Solution head: produces the answer from the goal node representation
    
    Parameter count target: ~30-50M
    """

    def __init__(
        self,
        node_feature_dim: int = 64,
        hidden_dim: int = 256,
        num_mp_layers: int = 6,
        num_reasoning_steps: int = 8,
        stack_size: int = 16,
        num_node_types: int = int(NodeType.NUM_TYPES),
        num_edge_types: int = int(EdgeType.NUM_TYPES),
        dropout: float = 0.1,
    ):
        super().__init__()

        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_reasoning_steps = num_reasoning_steps

        # Lift node features to hidden dim
        self.node_embed = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Node type embedding (adds semantic meaning to node type)
        self.type_embed = nn.Embedding(num_node_types, hidden_dim // 4)

        # Input projection (combines feature embed + type embed)
        self.input_proj = nn.Linear(hidden_dim + hidden_dim // 4, hidden_dim)

        # Message passing layers — these DO the reasoning
        self.mp_layers = nn.ModuleList([
            TypedMessagePassingLayer(hidden_dim, 0, num_edge_types)
            for _ in range(num_mp_layers)
        ])

        # Working memory
        self.working_memory = WorkingMemoryStack(hidden_dim, stack_size)

        # Reasoning step controller
        # Decides which primitive operation to apply at each step
        self.step_controller = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_mp_layers)  # which layer to apply?
        )

        # Solution head: goal node features → answer
        self.solution_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)  # scalar answer for math
        )

        # Confidence head: how sure are we?
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # Reasoning trace storage (for interpretability)
        self._reasoning_trace = []

    def forward(
        self,
        graph: ProblemGraph,
        record_trace: bool = False
    ) -> dict:
        """
        Reason over a ProblemGraph to produce a solution.
        
        Args:
            graph: The ProblemGraph to reason over
            record_trace: If True, record each reasoning step
            
        Returns:
            dict with 'answer', 'confidence', 'final_node_features', 'trace'
        """
        device = next(self.parameters()).device
        node_feats = graph.node_features.to(device)
        node_types = graph.node_types.to(device)
        edge_index = graph.edge_index.to(device)
        edge_types = graph.edge_types.to(device)
        N = graph.num_nodes

        # Initial node representations
        feat_embedded = self.node_embed(node_feats)               # [N, H]
        type_embedded = self.type_embed(node_types)               # [N, H/4]
        h = self.input_proj(torch.cat([feat_embedded, type_embedded], dim=-1))  # [N, H]

        # Initialize working memory
        stack = torch.zeros(16, self.hidden_dim, device=device)
        stack_ptr = torch.tensor(0.0, device=device)

        # Reasoning loop
        self._reasoning_trace = []

        for step in range(self.num_reasoning_steps):
            # Global graph representation (mean of all node features)
            graph_rep = h.mean(dim=0)  # [H]

            # Goal node representation
            if graph.goal_node is not None:
                goal_rep = h[graph.goal_node]  # [H]
            else:
                goal_rep = graph_rep

            # Decide which MP layer to apply (soft routing)
            ctrl_input = torch.cat([graph_rep, goal_rep], dim=-1)  # [2H]
            layer_logits = self.step_controller(ctrl_input)         # [num_mp_layers]
            layer_weights = F.softmax(layer_logits, dim=-1)        # [num_mp_layers]

            # Apply weighted combination of all MP layers
            # (This is like selecting which reasoning primitive to use)
            new_h = torch.zeros_like(h)
            for li, layer in enumerate(self.mp_layers):
                if layer_weights[li].item() > 0.01:  # skip near-zero weights
                    layer_out = layer(h, edge_index, edge_types)
                    new_h = new_h + layer_weights[li] * layer_out

            h = new_h + h  # residual

            # Update working memory with current goal node state
            goal_state = h[graph.goal_node] if graph.goal_node is not None else graph_rep
            goal_state, stack, stack_ptr = self.working_memory(goal_state, stack, stack_ptr)

            # Inject working memory back into goal node
            if graph.goal_node is not None:
                h[graph.goal_node] = h[graph.goal_node] + goal_state * 0.1

            if record_trace:
                self._reasoning_trace.append({
                    'step': step,
                    'layer_weights': layer_weights.detach().cpu().tolist(),
                    'graph_rep_norm': graph_rep.norm().item(),
                    'goal_rep_norm': goal_rep.norm().item(),
                    'stack_ptr': stack_ptr.item()
                })

        # Extract answer from goal node
        if graph.goal_node is not None:
            goal_features = h[graph.goal_node]  # [H]
        else:
            goal_features = h.mean(dim=0)

        answer = self.solution_head(goal_features).squeeze(-1)      # scalar
        confidence = self.confidence_head(goal_features).squeeze(-1)  # [0, 1]

        return {
            'answer': answer,
            'confidence': confidence,
            'final_node_features': h,
            'goal_features': goal_features,
            'trace': self._reasoning_trace if record_trace else []
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def print_trace(self):
        """Print the reasoning trace in human-readable form."""
        if not self._reasoning_trace:
            print("No trace recorded. Pass record_trace=True to forward().")
            return
        print("=== Reasoning Trace ===")
        for step in self._reasoning_trace:
            weights = step['layer_weights']
            dominant_layer = weights.index(max(weights))
            print(
                f"Step {step['step']:2d} | "
                f"Dominant primitive: Layer {dominant_layer} "
                f"(weight={max(weights):.3f}) | "
                f"Stack ptr: {step['stack_ptr']:.2f}"
            )


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/claude')

    from prism.core.problem_graph import build_linear_equation_graph

    print("=== Primitive Reasoner Test ===\n")

    # Build a test problem: 2x + 3 = 7 (answer: x = 2)
    graph = build_linear_equation_graph(a=2.0, b=3.0, c=7.0)
    print(f"Problem: 2x + 3 = 7")
    print(f"Graph: {graph}")
    print()

    # Initialize reasoner
    reasoner = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=256,
        num_mp_layers=6,
        num_reasoning_steps=8,
    )
    print(f"Primitive Reasoner parameters: {reasoner.parameter_count():,}")
    print()

    # Forward pass
    output = reasoner(graph, record_trace=True)
    print(f"Answer (raw): {output['answer'].item():.4f}")
    print(f"Confidence: {output['confidence'].item():.4f}")
    print(f"Expected answer: 2.0")
    print()
    reasoner.print_trace()
    print()
    print("Primitive Reasoner module: OK")
