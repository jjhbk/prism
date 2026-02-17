"""
PRISM - Surface Encoder
========================
Takes raw text input and produces a ProblemGraph.

Two modes:
1. Symbolic parser — for well-formed mathematical expressions (fast, exact)
2. Neural encoder — learned mapping from text to graph (flexible, handles natural language)

We start with the symbolic parser because it gives us clean ground truth
for training the rest of the system. The neural encoder comes later.

The key insight: the Surface Encoder should LOSE information deliberately.
We don't want to preserve the exact surface form — we want the compressed
structural representation. "2x + 3 = 7" and "find x: 3 + 2x = 7" should
produce nearly identical graphs.
"""

import torch
import torch.nn as nn
import sympy
from sympy import sympify, symbols, Eq, solve, expand
from sympy.core.add import Add
from sympy.core.mul import Mul
from sympy.core.power import Pow
from sympy.core.numbers import Number, Integer, Float, Rational
from sympy.core.symbol import Symbol
from sympy.core.relational import Equality, LessThan, GreaterThan
from typing import Optional
import re

from .problem_graph import (
    ProblemGraph, ProblemGraphBuilder,
    NodeType, EdgeType
)


# ─── Symbolic Parser ──────────────────────────────────────────────────────────

class SymbolicParser:
    """
    Converts mathematical expressions (via SymPy) directly into ProblemGraphs.
    
    This is exact and interpretable. Perfect for generating training data
    where we know the ground truth structure.
    """

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim

    def parse(self, expression_str: str, goal_symbol: str = "x") -> ProblemGraph:
        """
        Parse a mathematical expression string into a ProblemGraph.
        
        Examples:
            "2*x + 3 = 7"     → linear equation graph
            "x**2 - 5*x + 6"  → polynomial expression graph
            "x > 0"           → inequality graph
        """
        builder = ProblemGraphBuilder(self.feature_dim)
        
        # Normalize the expression
        expr_str = self._normalize(expression_str, goal_symbol)
        
        try:
            # Parse with sympy
            if '=' in expr_str and '==' not in expr_str:
                # It's an equation
                parts = expr_str.split('=', 1)
                lhs = sympify(parts[0].strip())
                rhs = sympify(parts[1].strip())
                expr = Eq(lhs, rhs)
            else:
                expr = sympify(expr_str)
            
            # Determine goal symbol
            goal_sym = symbols(goal_symbol)
            
            # Recursively build the graph
            goal_node_idx = self._build_subtree(expr, builder, goal_sym)
            
            # Mark the goal
            # Find the UNKNOWN node for our goal symbol
            for i, label in enumerate(builder._labels):
                if label == goal_symbol:
                    builder._goal_node = i
                    break
            
            return builder.build()
            
        except Exception as e:
            # Fallback: return a minimal graph indicating parse failure
            print(f"Parse warning for '{expression_str}': {e}")
            return self._fallback_graph(expression_str, builder)

    def _normalize(self, expr_str: str, goal_symbol: str) -> str:
        """Clean up the expression string."""
        expr_str = expr_str.strip()
        # Convert implicit multiplication: 2x → 2*x
        expr_str = re.sub(r'(\d)(' + goal_symbol + r')', r'\1*\2', expr_str)
        return expr_str

    def _build_subtree(
        self,
        expr,
        builder: ProblemGraphBuilder,
        goal_sym
    ) -> int:
        """Recursively build graph nodes from a SymPy expression tree."""
        
        if isinstance(expr, Equality):
            node_idx = builder.add_node(NodeType.EQ, label="=")
            left_idx = self._build_subtree(expr.lhs, builder, goal_sym)
            right_idx = self._build_subtree(expr.rhs, builder, goal_sym)
            builder.add_edge(node_idx, left_idx, EdgeType.LEFT_CHILD)
            builder.add_edge(node_idx, right_idx, EdgeType.RIGHT_CHILD)
            return node_idx

        elif isinstance(expr, Add):
            node_idx = builder.add_node(NodeType.ADD, label="+")
            for i, arg in enumerate(expr.args):
                child_idx = self._build_subtree(arg, builder, goal_sym)
                edge_type = EdgeType.LEFT_CHILD if i == 0 else EdgeType.RIGHT_CHILD
                builder.add_edge(node_idx, child_idx, edge_type)
            return node_idx

        elif isinstance(expr, Mul):
            node_idx = builder.add_node(NodeType.MUL, label="*")
            for i, arg in enumerate(expr.args):
                child_idx = self._build_subtree(arg, builder, goal_sym)
                edge_type = EdgeType.LEFT_CHILD if i == 0 else EdgeType.RIGHT_CHILD
                builder.add_edge(node_idx, child_idx, edge_type)
            return node_idx

        elif isinstance(expr, Pow):
            node_idx = builder.add_node(NodeType.POW, label="^")
            base_idx = self._build_subtree(expr.args[0], builder, goal_sym)
            exp_idx = self._build_subtree(expr.args[1], builder, goal_sym)
            builder.add_edge(node_idx, base_idx, EdgeType.LEFT_CHILD)
            builder.add_edge(node_idx, exp_idx, EdgeType.RIGHT_CHILD)
            return node_idx

        elif isinstance(expr, Symbol):
            if expr == goal_sym:
                node_idx = builder.add_node(NodeType.UNKNOWN, label=str(expr))
            else:
                node_idx = builder.add_node(NodeType.VARIABLE, label=str(expr))
            return node_idx

        elif isinstance(expr, (Number, Integer, Float, Rational)):
            val = float(expr)
            node_idx = builder.add_node(
                NodeType.CONSTANT,
                label=str(val),
                value=val
            )
            return node_idx

        else:
            # Generic node for anything we don't handle specifically
            node_idx = builder.add_node(NodeType.VARIABLE, label=str(expr))
            return node_idx

    def _fallback_graph(self, expr_str: str, builder: ProblemGraphBuilder) -> ProblemGraph:
        """Minimal graph when parsing fails."""
        builder.add_node(NodeType.GOAL, label=f"unparsed:{expr_str[:20]}")
        return builder.build()


# ─── Neural Surface Encoder ───────────────────────────────────────────────────

class NeuralSurfaceEncoder(nn.Module):
    """
    Learned encoder: raw text tokens → ProblemGraph node features.
    
    Architecture:
    1. Lightweight transformer over token sequence (tiny — 8M params)
    2. Graph structure prediction head — predicts node types and edges
    3. Node feature extraction — per-node feature vectors
    
    This is trained jointly with the rest of PRISM using:
    - Supervised signal from symbolic parser outputs (structure supervision)
    - End-to-end gradient from final answer correctness
    
    The symbolic parser bootstraps this — we use it to generate ground truth
    graph structures, then train the neural encoder to reproduce those structures
    from raw text.
    """

    def __init__(
        self,
        vocab_size: int = 256,       # character-level vocab
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        max_seq_len: int = 256,
        node_feature_dim: int = 64,
        max_nodes: int = 64,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.node_feature_dim = node_feature_dim
        self.max_nodes = max_nodes

        # Token embedding (character level — no tokenizer needed)
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)

        # Lightweight transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output heads
        # 1. How many nodes?
        self.node_count_head = nn.Linear(embed_dim, max_nodes)
        
        # 2. What type is each node?
        self.node_type_head = nn.Linear(embed_dim, int(NodeType.NUM_TYPES))
        
        # 3. Node features
        self.node_feature_head = nn.Linear(embed_dim, node_feature_dim)
        
        # 4. Edge prediction: for each pair of nodes, does an edge exist?
        self.edge_head = nn.Bilinear(node_feature_dim, node_feature_dim, int(EdgeType.NUM_TYPES) + 1)
        # +1 for "no edge" class

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_text(self, text: str) -> torch.Tensor:
        """Convert text to tensor of character codes."""
        chars = torch.tensor(
            [min(ord(c), 255) for c in text[:256]],
            dtype=torch.long
        ).unsqueeze(0)  # [1, seq_len]
        return chars

    def forward(self, token_ids: torch.Tensor) -> dict:
        """
        Args:
            token_ids: [batch, seq_len] character indices
            
        Returns:
            dict with node_types, node_features, edge_logits
        """
        B, L = token_ids.shape
        positions = torch.arange(L, device=token_ids.device).unsqueeze(0)
        
        x = self.token_embed(token_ids) + self.pos_embed(positions)
        x = self.transformer(x)  # [B, L, D]
        
        # Pool to get global representation
        global_rep = x.mean(dim=1)  # [B, D]
        
        # Predict node count
        node_count_logits = self.node_count_head(global_rep)  # [B, max_nodes]
        
        # Per-position representations for node features
        # Use first max_nodes positions as "node slots"
        node_slots = x[:, :self.max_nodes, :]  # [B, max_nodes, D]
        
        node_type_logits = self.node_type_head(node_slots)    # [B, max_nodes, num_types]
        node_features = self.node_feature_head(node_slots)    # [B, max_nodes, feat_dim]
        
        return {
            'node_count_logits': node_count_logits,
            'node_type_logits': node_type_logits,
            'node_features': node_features,
            'global_rep': global_rep
        }

    def predict_graph(self, text: str) -> ProblemGraph:
        """Full inference: text → ProblemGraph."""
        self.eval()
        with torch.no_grad():
            token_ids = self.encode_text(text)
            outputs = self(token_ids)
            
            # Determine number of nodes
            num_nodes = outputs['node_count_logits'].argmax(dim=-1).item() + 1
            num_nodes = max(1, min(num_nodes, self.max_nodes))
            
            # Get node types and features
            node_types = outputs['node_type_logits'][0, :num_nodes].argmax(dim=-1)
            node_features = outputs['node_features'][0, :num_nodes]
            
            # Predict edges between all pairs of nodes
            edge_src, edge_dst, edge_types = [], [], []
            for i in range(num_nodes):
                for j in range(num_nodes):
                    if i == j:
                        continue
                    edge_logits = self.edge_head(
                        node_features[i].unsqueeze(0),
                        node_features[j].unsqueeze(0)
                    )
                    edge_class = edge_logits.argmax(dim=-1).item()
                    if edge_class < int(EdgeType.NUM_TYPES):  # not "no edge"
                        edge_src.append(i)
                        edge_dst.append(j)
                        edge_types.append(edge_class)
            
            # Build the ProblemGraph
            if edge_src:
                edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
                edge_type_tensor = torch.tensor(edge_types, dtype=torch.long)
            else:
                edge_index = torch.zeros(2, 0, dtype=torch.long)
                edge_type_tensor = torch.zeros(0, dtype=torch.long)
            
            # Find goal node (first UNKNOWN node)
            goal_node = None
            for i, nt in enumerate(node_types.tolist()):
                if nt == int(NodeType.UNKNOWN):
                    goal_node = i
                    break
            
            return ProblemGraph(
                node_features=node_features,
                node_types=node_types,
                edge_index=edge_index,
                edge_types=edge_type_tensor,
                goal_node=goal_node,
                labels=[NodeType(t.item()).name for t in node_types]
            )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Surface Encoder Test ===\n")

    # Test symbolic parser
    parser = SymbolicParser(feature_dim=64)

    test_cases = [
        ("2*x + 3 = 7",    "x"),
        ("x**2 - 5*x + 6 = 0", "x"),
        ("3*n + 1 = 10",   "n"),
    ]

    for expr, goal in test_cases:
        g = parser.parse(expr, goal)
        print(f"Expression: {expr}")
        print(f"  Graph: {g}")
        print(f"  Nodes: {g.labels}")
        print(f"  Goal: node {g.goal_node} = '{g.labels[g.goal_node] if g.goal_node is not None else None}'")
        print()

    # Test neural encoder
    print("Neural Surface Encoder:")
    encoder = NeuralSurfaceEncoder(node_feature_dim=64)
    print(f"  Parameters: {encoder.parameter_count():,}")
    
    # Forward pass test
    dummy_tokens = torch.randint(0, 256, (2, 64))
    outputs = encoder(dummy_tokens)
    print(f"  node_type_logits shape: {outputs['node_type_logits'].shape}")
    print(f"  node_features shape: {outputs['node_features'].shape}")
    print()
    print("Surface Encoder module: OK")
