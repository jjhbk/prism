"""
PRISM - Problem Graph Representation
=====================================
The fundamental insight: we don't reason over tokens.
We reason over STRUCTURE. This module defines what that structure looks like.

A ProblemGraph is a typed, directed graph where:
- Nodes are mathematical/computational entities
- Edges are relationships between them
- The graph is the compressed representation of a problem

This is what the Surface Encoder produces.
This is what the Primitive Reasoner operates on.
"""

import torch
import torch.nn as nn
from torch import Tensor
from dataclasses import dataclass, field
from typing import Optional
from enum import IntEnum


# ─── Node Types ──────────────────────────────────────────────────────────────

class NodeType(IntEnum):
    """Every node in a problem graph has a type.
    This is the vocabulary of mathematical/computational entities."""

    # Structural
    UNKNOWN    = 0   # x, y, z — things we're solving for
    CONSTANT   = 1   # 2, 3.14, -7 — known values
    VARIABLE   = 2   # n, k — bound variables (not unknowns)

    # Operations
    ADD        = 3
    SUB        = 4
    MUL        = 5
    DIV        = 6
    POW        = 7
    MOD        = 8

    # Relations
    EQ         = 9   # equals
    LT         = 10  # less than
    GT         = 11  # greater than
    LEQ        = 12  # less than or equal
    GEQ        = 13  # greater than or equal

    # Logical
    AND        = 14
    OR         = 15
    NOT        = 16
    IMPLIES    = 17

    # Problem structure
    GOAL       = 18  # what we're asked to find/prove
    GIVEN      = 19  # what we're told is true
    CONSTRAINT = 20  # conditions that must hold

    # Computational
    FUNCTION   = 21  # f(x) — named function
    SEQUENCE   = 22  # list/array
    SET        = 23

    NUM_TYPES  = 24  # always last


class EdgeType(IntEnum):
    """Typed edges encode the semantic relationship between nodes."""

    LEFT_CHILD  = 0   # left operand
    RIGHT_CHILD = 1   # right operand
    CHILD       = 2   # generic child (unordered)
    ARGUMENT    = 3   # function argument
    RESULT      = 4   # produces this result
    CONSTRAINS  = 5   # this node constrains that node
    DEPENDS_ON  = 6   # logical dependency

    NUM_TYPES   = 7


# ─── Core Data Structure ─────────────────────────────────────────────────────

@dataclass
class ProblemGraph:
    """
    A structured representation of a math/code problem.

    Instead of a flat sequence of tokens, we have:
    - nodes: typed entities with feature vectors
    - edges: typed directed relationships
    - values: concrete values for constants/variables
    - goal_node: which node represents what we're solving for

    This is SMALL. A typical problem has 10-50 nodes.
    Compare to 100-500 tokens for the same problem.
    The compressor is already winning.
    """

    # Node features: [num_nodes, node_feature_dim]
    node_features: Tensor

    # Node types: [num_nodes] — integer type IDs
    node_types: Tensor

    # Edge connectivity: [2, num_edges] — COO format (source, target)
    edge_index: Tensor

    # Edge types: [num_edges]
    edge_types: Tensor

    # Concrete values for CONSTANT nodes: dict {node_idx: float}
    values: dict = field(default_factory=dict)

    # Which node is the GOAL
    goal_node: Optional[int] = None

    # String labels for debugging/interpretability
    labels: list = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    def __repr__(self):
        return (
            f"ProblemGraph("
            f"nodes={self.num_nodes}, "
            f"edges={self.num_edges}, "
            f"goal={self.goal_node})"
        )


# ─── Graph Builder ────────────────────────────────────────────────────────────

class ProblemGraphBuilder:
    """
    Programmatically build ProblemGraphs.
    Used by the synthetic data generator and the Surface Encoder output layer.
    """

    def __init__(self, node_feature_dim: int = 64):
        self.node_feature_dim = node_feature_dim
        self.reset()

    def reset(self):
        self._node_types = []
        self._node_features = []
        self._edge_src = []
        self._edge_dst = []
        self._edge_types = []
        self._values = {}
        self._labels = []
        self._goal_node = None
        return self

    def add_node(
        self,
        node_type: NodeType,
        label: str = "",
        value: Optional[float] = None,
        features: Optional[Tensor] = None,
        is_goal: bool = False
    ) -> int:
        """Add a node, return its index."""
        idx = len(self._node_types)
        self._node_types.append(int(node_type))
        self._labels.append(label or node_type.name)

        if features is not None:
            self._node_features.append(features)
        else:
            # Initialize with type-based one-hot + random features
            feat = torch.zeros(self.node_feature_dim)
            feat[int(node_type)] = 1.0  # one-hot type encoding
            if value is not None:
                # Encode value in a few dimensions
                feat[NodeType.NUM_TYPES] = float(value)
                feat[NodeType.NUM_TYPES + 1] = float(value ** 2) if abs(value) < 100 else 0.0
            self._node_features.append(feat)

        if value is not None:
            self._values[idx] = value

        if is_goal:
            self._goal_node = idx

        return idx

    def add_edge(
        self,
        src: int,
        dst: int,
        edge_type: EdgeType
    ) -> 'ProblemGraphBuilder':
        """Add a directed edge from src to dst."""
        self._edge_src.append(src)
        self._edge_dst.append(dst)
        self._edge_types.append(int(edge_type))
        return self

    def build(self) -> ProblemGraph:
        """Assemble the ProblemGraph with bidirectional edges."""
        node_features = torch.stack(self._node_features)  # [N, D]
        node_types = torch.tensor(self._node_types, dtype=torch.long)

        if self._edge_src:
            # Add bidirectional edges: for each edge (src, dst), also add (dst, src)
            # This allows information to flow both up and down the tree
            all_src = self._edge_src + self._edge_dst  # forward + reverse
            all_dst = self._edge_dst + self._edge_src  # forward + reverse
            all_types = self._edge_types + self._edge_types  # same types for both directions

            edge_index = torch.tensor(
                [all_src, all_dst],
                dtype=torch.long
            )
            edge_types = torch.tensor(all_types, dtype=torch.long)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_types = torch.zeros(0, dtype=torch.long)

        return ProblemGraph(
            node_features=node_features,
            node_types=node_types,
            edge_index=edge_index,
            edge_types=edge_types,
            values=dict(self._values),
            goal_node=self._goal_node,
            labels=list(self._labels)
        )


# ─── Canonical Graph Builders for Common Problem Types ───────────────────────

def build_linear_equation_graph(
    a: float, b: float, c: float,
    feature_dim: int = 64
) -> ProblemGraph:
    """
    Build a graph for: ax + b = c  (solve for x)

    Graph structure:
        EQ
       /  \\
      ADD   c
     /   \\
    MUL    b
   /   \\
  a     x(UNKNOWN/GOAL)
    """
    builder = ProblemGraphBuilder(feature_dim)

    # Nodes
    eq   = builder.add_node(NodeType.EQ,       label="=")
    add  = builder.add_node(NodeType.ADD,      label="+")
    mul  = builder.add_node(NodeType.MUL,      label="*")
    na   = builder.add_node(NodeType.CONSTANT, label=str(a), value=a)
    nb   = builder.add_node(NodeType.CONSTANT, label=str(b), value=b)
    nc   = builder.add_node(NodeType.CONSTANT, label=str(c), value=c)
    x    = builder.add_node(NodeType.UNKNOWN,  label="x", is_goal=True)

    # Edges — encoding tree structure
    builder.add_edge(eq,  add, EdgeType.LEFT_CHILD)
    builder.add_edge(eq,  nc,  EdgeType.RIGHT_CHILD)
    builder.add_edge(add, mul, EdgeType.LEFT_CHILD)
    builder.add_edge(add, nb,  EdgeType.RIGHT_CHILD)
    builder.add_edge(mul, na,  EdgeType.LEFT_CHILD)
    builder.add_edge(mul, x,   EdgeType.RIGHT_CHILD)

    return builder.build()


def build_quadratic_graph(
    a: float, b: float, c: float,
    feature_dim: int = 64
) -> ProblemGraph:
    """Build a graph for: ax^2 + bx + c = 0 (solve for x)"""
    builder = ProblemGraphBuilder(feature_dim)

    eq   = builder.add_node(NodeType.EQ,       label="=")
    add1 = builder.add_node(NodeType.ADD,      label="+")
    add2 = builder.add_node(NodeType.ADD,      label="+")
    mul1 = builder.add_node(NodeType.MUL,      label="*")
    mul2 = builder.add_node(NodeType.MUL,      label="*")
    pow_ = builder.add_node(NodeType.POW,      label="^")
    na   = builder.add_node(NodeType.CONSTANT, label=str(a), value=a)
    nb   = builder.add_node(NodeType.CONSTANT, label=str(b), value=b)
    nc   = builder.add_node(NodeType.CONSTANT, label=str(c), value=c)
    two  = builder.add_node(NodeType.CONSTANT, label="2",    value=2.0)
    zero = builder.add_node(NodeType.CONSTANT, label="0",    value=0.0)
    x    = builder.add_node(NodeType.UNKNOWN,  label="x", is_goal=True)

    builder.add_edge(eq,   add1, EdgeType.LEFT_CHILD)
    builder.add_edge(eq,   zero, EdgeType.RIGHT_CHILD)
    builder.add_edge(add1, mul1, EdgeType.LEFT_CHILD)
    builder.add_edge(add1, add2, EdgeType.RIGHT_CHILD)
    builder.add_edge(add2, mul2, EdgeType.LEFT_CHILD)
    builder.add_edge(add2, nc,   EdgeType.RIGHT_CHILD)
    builder.add_edge(mul1, na,   EdgeType.LEFT_CHILD)
    builder.add_edge(mul1, pow_, EdgeType.RIGHT_CHILD)
    builder.add_edge(mul2, nb,   EdgeType.LEFT_CHILD)
    builder.add_edge(mul2, x,    EdgeType.RIGHT_CHILD)
    builder.add_edge(pow_, x,    EdgeType.LEFT_CHILD)
    builder.add_edge(pow_, two,  EdgeType.RIGHT_CHILD)

    return builder.build()


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== PRISM Problem Graph Test ===\n")

    # Build: 2x + 3 = 7
    g = build_linear_equation_graph(a=2, b=3, c=7)
    print(f"Linear equation (2x + 3 = 7):")
    print(f"  {g}")
    print(f"  Nodes: {g.labels}")
    print(f"  Values: {g.values}")
    print(f"  Goal node: {g.goal_node} ({g.labels[g.goal_node]})")
    print()

    # Build: x^2 - 5x + 6 = 0
    g2 = build_quadratic_graph(a=1, b=-5, c=6)
    print(f"Quadratic (x^2 - 5x + 6 = 0):")
    print(f"  {g2}")
    print(f"  Nodes: {g2.labels}")
    print()

    print("Problem Graph module: OK")
