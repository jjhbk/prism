"""
Deep Architecture Diagnosis
===========================
The model isn't learning. Let's find out WHY at the architectural level.

Hypothesis: The information needed to solve the problem isn't reaching the solution head.
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.problem_graph import build_linear_equation_graph
from core.primitive_reasoner import PrimitiveReasoner

# Use same config as training
HIDDEN_DIM = 48
NUM_MP_LAYERS = 2


def analyze_information_flow():
    """
    Trace how information flows through the network.
    The answer should be derivable from the graph structure and node values.
    """
    print("="*60)
    print("ARCHITECTURE DEEP DIVE")
    print("="*60)
    
    # Problem: 2x + 3 = 7
    # Answer: x = 2
    graph = build_linear_equation_graph(2.0, 3.0, 7.0)
    
    print("\nProblem: 2x + 3 = 7")
    print(f"Answer: x = 2.0")
    print(f"\nGraph structure:")
    print(f"  Nodes: {graph.num_nodes}")
    print(f"  Edges: {graph.num_edges}")
    print(f"  Labels: {graph.labels}")
    print(f"  Goal node: {graph.goal_node} ('{graph.labels[graph.goal_node]}')")
    print(f"  Node values: {graph.values}")
    
    # The critical info: a=2, b=3, c=7
    # These are stored in graph.values
    print(f"\n📊 Critical information in graph:")
    for node_idx, value in graph.values.items():
        print(f"    Node {node_idx} ('{graph.labels[node_idx]}'): value = {value}")
    
    # Check: does the graph representation actually contain enough info?
    # To solve 2x + 3 = 7:
    # 1. We need to know a=2, b=3, c=7
    # 2. We need to know the structure (ax + b = c)
    # 3. We need to solve: x = (c - b) / a = (7 - 3) / 2 = 2
    
    has_a = any(v == 2.0 for v in graph.values.values())
    has_b = any(v == 3.0 for v in graph.values.values())
    has_c = any(v == 7.0 for v in graph.values.values())
    
    print(f"\n✓ Has a=2.0: {has_a}")
    print(f"✓ Has b=3.0: {has_b}")
    print(f"✓ Has c=7.0: {has_c}")
    
    if not (has_a and has_b and has_c):
        print("\n❌ PROBLEM: Graph doesn't contain the necessary values!")
        return False
    
    # Now check if the model can ACCESS this information
    print("\n" + "="*60)
    print("INFORMATION FLOW THROUGH MODEL")
    print("="*60)
    
    model = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=HIDDEN_DIM,
        num_mp_layers=NUM_MP_LAYERS,
        num_reasoning_steps=1,
    )
    
    model.eval()
    
    # Check node features - do they encode the values?
    node_feats = graph.node_features
    print(f"\nNode features shape: {node_feats.shape}")
    print(f"Node types: {graph.node_types}")
    
    # Check if values are encoded in the features
    print(f"\nChecking if values are encoded in node features:")
    for node_idx, value in graph.values.items():
        feat = node_feats[node_idx]
        print(f"  Node {node_idx} (value={value}): feature[24]={feat[24].item():.4f}, feature[25]={feat[25].item():.4f}")
        # The ProblemGraphBuilder encodes values in dimensions 24 and 25
    
    # Now trace through the model
    print(f"\n" + "="*60)
    print("FORWARD PASS TRACE")
    print("="*60)
    
    with torch.no_grad():
        # Initial embedding
        feat_embedded = model.node_embed(node_feats)
        print(f"\n1. After node_embed: shape {feat_embedded.shape}")
        print(f"   Goal node norm: {feat_embedded[graph.goal_node].norm().item():.4f}")
        
        # Type embedding
        type_embedded = model.type_embed(graph.node_types)
        print(f"\n2. After type_embed: shape {type_embedded.shape}")
        
        # Input projection
        h = model.input_proj(torch.cat([feat_embedded, type_embedded], dim=-1))
        print(f"\n3. After input_proj: shape {h.shape}")
        print(f"   Goal node features: mean={h[graph.goal_node].mean().item():.4f}, std={h[graph.goal_node].std().item():.4f}")
        
        # Message passing layers
        for i, mp_layer in enumerate(model.mp_layers):
            h_before = h.clone()
            h = mp_layer(h, graph.edge_index, graph.edge_types)
            delta = (h - h_before).norm().item()
            print(f"\n4.{i} After MP layer {i}: delta={delta:.6f}")
            if delta < 1e-6:
                print(f"     ⚠️  WARNING: Layer {i} barely changed the features!")
        
        # Goal node after all MP
        goal_features = h[graph.goal_node]
        print(f"\n5. Goal node after all MP:")
        print(f"   Mean: {goal_features.mean().item():.4f}")
        print(f"   Std:  {goal_features.std().item():.4f}")
        print(f"   Norm: {goal_features.norm().item():.4f}")
        
        # Solution head (needs constant values concatenated)
        const_values = model._extract_constant_values(graph)
        value_features = model.value_proj(const_values)
        combined = torch.cat([goal_features, value_features], dim=-1)
        answer = model.solution_head(combined)
        print(f"\n6. Final answer: {answer.item():.4f}")
        print(f"   Expected: 2.0")
        print(f"   Error: {abs(answer.item() - 2.0):.4f}")
    
    # Check if the problem is in the solution head
    print(f"\n" + "="*60)
    print("SOLUTION HEAD ANALYSIS")
    print("="*60)
    
    # Try a perfect goal feature encoding
    # If we manually set goal_features to encode x=2, can the head predict it?
    print(f"\nTest: Can solution_head decode a perfect encoding?")
    
    # Solution head expects hidden_dim + hidden_dim//4 (goal + value_proj)
    perfect_encoding = torch.zeros(HIDDEN_DIM + HIDDEN_DIM // 4)
    perfect_encoding[0] = 2.0  # encode answer directly
    
    with torch.no_grad():
        test_answer = model.solution_head(perfect_encoding)
        print(f"  Input: encoding[0] = 2.0")
        print(f"  Output: {test_answer.item():.4f}")
    
    # The problem might be that the solution head has no way to extract
    # the numerical value from the features
    
    return True


def test_minimal_architecture():
    """
    Test if a MUCH simpler architecture can learn.
    
    If this works, the problem is that the full architecture is too complex.
    """
    print("\n" + "="*60)
    print("MINIMAL ARCHITECTURE TEST")
    print("="*60)
    
    print("\nTesting: Can a simple MLP learn to predict x from graph values?")
    
    graph = build_linear_equation_graph(2.0, 3.0, 7.0)
    
    # Extract just the values: a=2, b=3, c=7
    # Create a minimal input: [a, b, c]
    # Output should be: x = (c - b) / a
    
    class MinimalSolver(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
        
        def forward(self, abc):
            return self.net(abc).squeeze()
    
    model = MinimalSolver()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Training data: [a, b, c] -> x
    # For ax + b = c, answer is x = (c - b) / a
    train_data = [
        (torch.tensor([2.0, 3.0, 7.0]), 2.0),   # 2x + 3 = 7
        (torch.tensor([1.0, 0.0, 5.0]), 5.0),   # x = 5
        (torch.tensor([3.0, 6.0, 15.0]), 3.0),  # 3x + 6 = 15
        (torch.tensor([-2.0, 4.0, 0.0]), 2.0),  # -2x + 4 = 0
    ]
    
    print("\nTraining minimal MLP on [a, b, c] -> x...")
    for step in range(200):
        total_loss = 0
        for abc, x_true in train_data:
            optimizer.zero_grad()
            pred = model(abc)
            loss = (pred - x_true) ** 2
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if step % 40 == 0:
            print(f"  Step {step:3d}: loss = {total_loss:.6f}")
    
    # Test on original problem
    model.eval()
    with torch.no_grad():
        test_input = torch.tensor([2.0, 3.0, 7.0])
        test_pred = model(test_input).item()
        print(f"\nTest: [2, 3, 7] -> {test_pred:.4f} (expected 2.0)")
        
        if abs(test_pred - 2.0) < 0.1:
            print("✓ Minimal architecture CAN learn the task!")
            print("❌ This means the graph architecture is the problem")
        else:
            print("✗ Even minimal architecture struggles")
            print("⚠️  The task itself might be harder than expected")


if __name__ == "__main__":
    analyze_information_flow()
    test_minimal_architecture()