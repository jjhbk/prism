"""
PRISM - Synthetic Data Generator
==================================
One of our biggest advantages over standard LLM training:
we don't need a fixed corpus. We generate infinite training data
programmatically, with known ground truth.

This generator creates math problems at controlled complexity levels,
making curriculum learning natural and automatic.

The problems are designed to require reasoning, not memorization.
Each generated problem has:
- The problem graph (structural representation)
- The ground truth answer
- The verification label
- The complexity level (for curriculum ordering)
"""

import torch
import random
import math
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple
from torch.utils.data import Dataset, DataLoader
import sympy
from sympy import symbols, solve, Eq, N, sqrt, Rational

from core.problem_graph import (
    ProblemGraph, ProblemGraphBuilder,
    NodeType, EdgeType,
    build_linear_equation_graph,
    build_quadratic_graph
)
from core.surface_encoder import SymbolicParser


# ─── Training Sample ─────────────────────────────────────────────────────────

@dataclass
class MathSample:
    """A single training example."""
    graph: ProblemGraph
    answer: float               # ground truth answer (primary solution)
    all_answers: List[float]    # all valid answers (e.g., both roots of quadratic)
    expression: str             # original expression string
    problem_type: str           # for logging
    complexity: int             # 1=easy, 2=medium, 3=hard
    metadata: dict              # additional info


# ─── Problem Generators ───────────────────────────────────────────────────────

class LinearEquationGenerator:
    """
    Generates ax + b = c problems with controlled difficulty.
    
    Complexity 1: a,b,c integers, small range, integer solution
    Complexity 2: a,b,c larger integers, rational solution
    Complexity 3: multiple transformations needed, nested structure
    """

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim
        self.parser = SymbolicParser(feature_dim)

    def generate(self, complexity: int = 1) -> MathSample:
        """Generate a linear equation problem."""

        if complexity == 1:
            # ax + b = c where x is an integer
            x_true = random.randint(-10, 10)
            a = random.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
            b = random.randint(-20, 20)
            c = a * x_true + b

        elif complexity == 2:
            # Larger coefficients, rational solution
            a = random.choice(list(range(-10, 0)) + list(range(1, 11)))
            b = random.randint(-50, 50)
            c = random.randint(-50, 50)
            x_true = (c - b) / a

        else:  # complexity 3
            # ax + b = cx + d → (a-c)x = d-b
            a = random.choice(list(range(-10, 0)) + list(range(1, 11)))
            c_coeff = random.choice(list(range(-10, 0)) + list(range(1, 11)))
            while c_coeff == a:
                c_coeff = random.choice(list(range(-10, 0)) + list(range(1, 11)))
            b = random.randint(-20, 20)
            d = random.randint(-20, 20)
            x_true = (d - b) / (a - c_coeff)
            # Rewrite as (a-c_coeff)x + b = d
            a = a - c_coeff
            c = d
            b = b

        expression = f"{a}*x + {b} = {c}"
        graph = build_linear_equation_graph(float(a), float(b), float(c), self.feature_dim)

        return MathSample(
            graph=graph,
            answer=float(x_true),
            all_answers=[float(x_true)],
            expression=expression,
            problem_type="linear_equation",
            complexity=complexity,
            metadata={'a': a, 'b': b, 'c': c}
        )


class QuadraticGenerator:
    """
    Generates ax^2 + bx + c = 0 problems.
    
    Complexity 2: integer roots, simple coefficients
    Complexity 3: irrational roots, completing the square needed
    """

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim

    def generate(self, complexity: int = 2) -> Optional[MathSample]:
        """Generate a quadratic problem."""

        if complexity == 2:
            # (x - r1)(x - r2) = 0 — guaranteed integer roots
            r1 = random.randint(-8, 8)
            r2 = random.randint(-8, 8)
            a = 1
            b = -(r1 + r2)
            c = r1 * r2
            roots = sorted([float(r1), float(r2)])

        else:  # complexity 3
            # General quadratic, may have irrational roots
            a = random.choice([-3, -2, -1, 1, 2, 3])
            b = random.randint(-10, 10)
            c = random.randint(-10, 10)
            discriminant = b**2 - 4*a*c
            if discriminant < 0:
                return None  # No real roots — skip
            r1 = (-b + math.sqrt(discriminant)) / (2 * a)
            r2 = (-b - math.sqrt(discriminant)) / (2 * a)
            roots = sorted([r1, r2])

        expression = f"{a}*x**2 + {b}*x + {c} = 0"
        graph = build_quadratic_graph(float(a), float(b), float(c), self.feature_dim)

        return MathSample(
            graph=graph,
            answer=roots[0],  # return smaller root as primary
            all_answers=roots,
            expression=expression,
            problem_type="quadratic",
            complexity=complexity,
            metadata={'a': a, 'b': b, 'c': c, 'roots': roots}
        )


class ArithmeticSequenceGenerator:
    """
    Generates arithmetic sequence problems.
    "Find the nth term of the sequence a, a+d, a+2d, ..."
    "Find which term equals k in the sequence starting at a with difference d"
    
    Complexity 1: find nth term
    Complexity 2: find which term equals a value
    Complexity 3: find sum of first n terms
    """

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim
        self.builder = ProblemGraphBuilder(feature_dim)

    def generate(self, complexity: int = 1) -> MathSample:
        """Generate an arithmetic sequence problem."""
        a = random.randint(1, 20)     # first term
        d = random.randint(1, 10)     # common difference
        
        if complexity == 1:
            n = random.randint(5, 20)
            answer = a + (n - 1) * d
            expression = f"sequence: first={a}, diff={d}, find term {n}"
            problem_type = "arith_seq_nth_term"

        elif complexity == 2:
            # Which term equals k?
            n = random.randint(5, 20)
            k = a + (n - 1) * d
            answer = float(n)
            expression = f"sequence: first={a}, diff={d}, which term equals {k}"
            problem_type = "arith_seq_find_n"

        else:  # complexity 3
            n = random.randint(5, 15)
            answer = n * (2*a + (n-1)*d) / 2  # sum formula
            expression = f"sequence: first={a}, diff={d}, sum of first {n} terms"
            problem_type = "arith_seq_sum"

        # Build a simple graph for sequence problems
        graph = self._build_sequence_graph(a, d, complexity, answer)

        return MathSample(
            graph=graph,
            answer=float(answer),
            all_answers=[float(answer)],
            expression=expression,
            problem_type=problem_type,
            complexity=complexity,
            metadata={'a': a, 'd': d}
        )

    def _build_sequence_graph(self, a: int, d: int, complexity: int, answer: float) -> ProblemGraph:
        """Build a graph representing an arithmetic sequence problem."""
        self.builder.reset()

        # Core nodes
        goal   = self.builder.add_node(NodeType.UNKNOWN,  label="answer", is_goal=True)
        first  = self.builder.add_node(NodeType.CONSTANT, label=f"first={a}", value=float(a))
        diff   = self.builder.add_node(NodeType.CONSTANT, label=f"diff={d}", value=float(d))
        add_op = self.builder.add_node(NodeType.ADD,      label="+")
        mul_op = self.builder.add_node(NodeType.MUL,      label="*")

        self.builder.add_edge(add_op, first,  EdgeType.LEFT_CHILD)
        self.builder.add_edge(add_op, mul_op, EdgeType.RIGHT_CHILD)
        self.builder.add_edge(mul_op, diff,   EdgeType.LEFT_CHILD)
        self.builder.add_edge(mul_op, goal,   EdgeType.RIGHT_CHILD)

        return self.builder.build()


# ─── Curriculum Dataset ───────────────────────────────────────────────────────

class CurriculumMathDataset(Dataset):
    """
    A dataset that generates problems on-the-fly with curriculum ordering.
    
    The curriculum progresses from simple to complex:
    - Phase 1: Linear equations, complexity 1
    - Phase 2: Linear equations complexity 2 + arithmetic sequences 1
    - Phase 3: Quadratics + all previous types at higher complexity
    
    The dataset is INFINITE — we never run out of training data.
    This is a fundamental advantage over corpus-based training.
    """

    def __init__(
        self,
        feature_dim: int = 64,
        phase: int = 1,         # curriculum phase (1, 2, or 3)
        size: int = 10000,      # samples per epoch (just sets epoch length)
        seed: Optional[int] = None
    ):
        self.feature_dim = feature_dim
        self.phase = phase
        self.size = size
        
        if seed is not None:
            random.seed(seed)

        # Initialize generators
        self.linear_gen = LinearEquationGenerator(feature_dim)
        self.quadratic_gen = QuadraticGenerator(feature_dim)
        self.sequence_gen = ArithmeticSequenceGenerator(feature_dim)

        # Define curriculum phases
        self.phase_configs = {
            1: [
                (self.linear_gen, 1, 1.0),      # (generator, complexity, weight)
            ],
            2: [
                (self.linear_gen, 1, 0.3),
                (self.linear_gen, 2, 0.5),
                (self.sequence_gen, 1, 0.2),
            ],
            3: [
                (self.linear_gen, 2, 0.2),
                (self.linear_gen, 3, 0.2),
                (self.sequence_gen, 2, 0.2),
                (self.sequence_gen, 3, 0.1),
                # quadratic added at phase 3
            ],
        }
        
        self._build_phase_sampler()

    def _build_phase_sampler(self):
        """Build weighted sampler for current phase."""
        config = self.phase_configs.get(self.phase, self.phase_configs[1])
        self._generators = [(gen, complexity) for gen, complexity, _ in config]
        weights = [w for _, _, w in config]
        total = sum(weights)
        self._weights = [w / total for w in weights]

    def advance_phase(self):
        """Move to next curriculum phase."""
        self.phase = min(self.phase + 1, 3)
        self._build_phase_sampler()
        print(f"Curriculum advanced to Phase {self.phase}")

    def __len__(self):
        return self.size

    def __getitem__(self, idx: int) -> MathSample:
        """Generate a problem deterministically based on index."""
        # Seed RNG based on index for reproducibility
        # This ensures same index always generates same problem
        rng_state = random.getstate()
        random.seed(idx + 42)  # +42 to avoid seed=0

        try:
            # Sample which generator to use
            r = random.random()
            cumulative = 0
            chosen_gen, chosen_complexity = self._generators[0], 1

            for (gen, complexity), weight in zip(self._generators, self._weights):
                cumulative += weight
                if r <= cumulative:
                    chosen_gen = gen
                    chosen_complexity = complexity
                    break

            # Generate (retry if None returned e.g. no-real-roots quadratic)
            sample = None
            attempts = 0
            while sample is None and attempts < 10:
                sample = chosen_gen.generate(chosen_complexity)
                attempts += 1

            if sample is None:
                # Fallback to simple linear
                sample = self.linear_gen.generate(1)

            return sample
        finally:
            # Restore RNG state
            random.setstate(rng_state)

    @staticmethod
    def collate_fn(batch: List[MathSample]) -> dict:
        """
        Custom collation: handle variable-size graphs.
        Returns a dict of tensors suitable for batch training.
        """
        # For now, process graphs individually (no batching across graphs)
        # TODO: implement proper graph batching with padding
        return {
            'graphs': [s.graph for s in batch],
            'answers': torch.tensor([s.answer for s in batch], dtype=torch.float),
            'all_answers': [s.all_answers for s in batch],
            'expressions': [s.expression for s in batch],
            'problem_types': [s.problem_type for s in batch],
            'complexities': torch.tensor([s.complexity for s in batch], dtype=torch.long),
        }


# ─── Statistics and Validation ────────────────────────────────────────────────

def generate_validation_set(
    n_problems: int = 500,
    feature_dim: int = 64,
    seed: int = 42,
    phase: int = 1
) -> List[MathSample]:
    """
    Generate a fixed validation set for consistent evaluation.
    Same seed = same problems every time.
    
    Args:
        phase: Curriculum phase (1=linear only, 2=+sequences, 3=+quadratics)
    """
    random.seed(seed)
    
    linear_gen = LinearEquationGenerator(feature_dim)
    quadratic_gen = QuadraticGenerator(feature_dim)
    sequence_gen = ArithmeticSequenceGenerator(feature_dim)
    
    val_set = []
    
    if phase == 1:
        # Phase 1: Only linear equations (complexity 1 and 2)
        for _ in range(n_problems // 2):
            val_set.append(linear_gen.generate(complexity=1))
            val_set.append(linear_gen.generate(complexity=2))
    elif phase == 2:
        # Phase 2: Linear + arithmetic sequences
        for _ in range(n_problems // 4):
            val_set.append(linear_gen.generate(complexity=1))
            val_set.append(linear_gen.generate(complexity=2))
            val_set.append(sequence_gen.generate(complexity=1))
            val_set.append(sequence_gen.generate(complexity=2))
    else:
        # Phase 3: All problem types
        for _ in range(n_problems // 3):
            val_set.append(linear_gen.generate(complexity=1))
            val_set.append(linear_gen.generate(complexity=2))
            
            q = quadratic_gen.generate(complexity=2)
            if q:
                val_set.append(q)
            
            val_set.append(sequence_gen.generate(complexity=1))
            val_set.append(sequence_gen.generate(complexity=2))

    random.shuffle(val_set)
    return val_set[:n_problems]


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Synthetic Data Generator Test ===\n")

    # Test individual generators
    linear_gen = LinearEquationGenerator()
    
    print("Linear Equations (complexity 1):")
    for _ in range(3):
        sample = linear_gen.generate(1)
        print(f"  {sample.expression} → x = {sample.answer:.4f}")
    
    print("\nLinear Equations (complexity 2):")
    for _ in range(3):
        sample = linear_gen.generate(2)
        print(f"  {sample.expression} → x = {sample.answer:.4f}")

    quad_gen = QuadraticGenerator()
    print("\nQuadratics (complexity 2):")
    for _ in range(3):
        sample = quad_gen.generate(2)
        if sample:
            print(f"  {sample.expression} → roots = {sample.all_answers}")

    seq_gen = ArithmeticSequenceGenerator()
    print("\nArithmetic Sequences:")
    for c in [1, 2, 3]:
        sample = seq_gen.generate(c)
        print(f"  Complexity {c}: {sample.expression} → {sample.answer:.4f}")

    # Test curriculum dataset
    print("\nCurriculum Dataset Phase 1:")
    dataset = CurriculumMathDataset(phase=1, size=100, seed=42)
    print(f"  Dataset size: {len(dataset)}")
    
    sample = dataset[0]
    print(f"  Sample: {sample.expression}")
    print(f"  Type: {sample.problem_type}, Complexity: {sample.complexity}")
    print(f"  Answer: {sample.answer:.4f}")

    # Test validation set
    print("\nValidation set:")
    val_set = generate_validation_set(n_problems=100, seed=42)
    types = {}
    for s in val_set:
        types[s.problem_type] = types.get(s.problem_type, 0) + 1
    print(f"  Total: {len(val_set)} problems")
    print(f"  Distribution: {types}")

    print("\nData Generator: OK")
