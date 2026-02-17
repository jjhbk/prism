"""
PRISM - Verification Module
=============================
Trained separately from the generator. Its job is purely to CHECK
whether a proposed solution is correct.

This separation is crucial. In humans:
- Generation and verification are different cognitive processes
- A student can often check an answer even when they couldn't derive it
- Verification provides a training signal for the generator

The VM enables SELF-CORRECTION:
1. Reasoner generates candidate answer
2. VM checks it
3. If VM says wrong → backtrack and try again
4. Repeat until VM confident or max attempts reached

This closed loop is what current LLMs fundamentally lack.
They generate once and pray. PRISM generates and verifies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import sympy
from sympy import symbols, solve, sympify, simplify, Eq, N
from typing import Optional, Tuple, List
from dataclasses import dataclass

from .problem_graph import ProblemGraph, NodeType, EdgeType


# ─── Verification Result ─────────────────────────────────────────────────────

@dataclass
class VerificationResult:
    """The output of the Verification Module."""
    is_correct: bool
    confidence: float           # how sure the VM is
    error_magnitude: float      # |predicted - actual| for numeric problems
    error_location: Optional[int]  # which node in the graph is wrong
    symbolic_check: Optional[bool]  # None if symbolic check not possible
    feedback: str               # human-readable feedback for debugging


# ─── Symbolic Verifier ────────────────────────────────────────────────────────

class SymbolicVerifier:
    """
    Ground-truth verifier using SymPy.
    
    This is the teacher. During training, we use this to generate
    perfect verification labels for training the neural verifier.
    At inference time, we use this when the problem structure allows it.
    """

    def verify_linear_equation(
        self,
        a: float, b: float, c: float,  # ax + b = c
        predicted_x: float,
        tolerance: float = 1e-6
    ) -> VerificationResult:
        """Verify solution to ax + b = c."""
        true_x = (c - b) / a
        error = abs(predicted_x - true_x)
        is_correct = error < tolerance

        return VerificationResult(
            is_correct=is_correct,
            confidence=1.0 if is_correct else max(0.0, 1.0 - error),
            error_magnitude=error,
            error_location=None,
            symbolic_check=is_correct,
            feedback=f"Expected x={true_x:.6f}, got x={predicted_x:.6f}, error={error:.2e}"
        )

    def verify_from_expression(
        self,
        expression: str,
        goal_symbol: str,
        predicted_value: float,
        tolerance: float = 1e-4
    ) -> VerificationResult:
        """Verify by substituting the predicted value back into the expression."""
        try:
            x = symbols(goal_symbol)
            # Parse as equation
            if '=' in expression:
                parts = expression.split('=', 1)
                lhs = sympify(parts[0])
                rhs = sympify(parts[1])
                expr = Eq(lhs, rhs)
                
                # Solve symbolically
                solutions = solve(expr, x)
                if solutions:
                    # Check if predicted value matches any solution
                    for sol in solutions:
                        true_val = float(N(sol))
                        error = abs(predicted_value - true_val)
                        if error < tolerance:
                            return VerificationResult(
                                is_correct=True,
                                confidence=1.0,
                                error_magnitude=error,
                                error_location=None,
                                symbolic_check=True,
                                feedback=f"Correct! x={true_val:.6f}"
                            )
                    
                    # Didn't match any solution
                    closest_error = min(abs(predicted_value - float(N(s))) for s in solutions)
                    return VerificationResult(
                        is_correct=False,
                        confidence=0.0,
                        error_magnitude=closest_error,
                        error_location=None,
                        symbolic_check=False,
                        feedback=f"Wrong. Solutions are {[float(N(s)) for s in solutions]}"
                    )
            
            # Fallback: substitute and check if close to zero
            substituted = sympify(expression.replace('=', '-(') + ')')
            residual = float(N(substituted.subs(x, predicted_value)))
            is_correct = abs(residual) < tolerance

            return VerificationResult(
                is_correct=is_correct,
                confidence=max(0.0, 1.0 - abs(residual)),
                error_magnitude=abs(residual),
                error_location=None,
                symbolic_check=is_correct,
                feedback=f"Residual: {residual:.6f}"
            )

        except Exception as e:
            return VerificationResult(
                is_correct=False,
                confidence=0.5,
                error_magnitude=float('inf'),
                error_location=None,
                symbolic_check=None,
                feedback=f"Could not verify symbolically: {e}"
            )


# ─── Neural Verifier ─────────────────────────────────────────────────────────

class NeuralVerificationModule(nn.Module):
    """
    Learned verifier: (ProblemGraph, proposed_answer) → is_correct
    
    Takes the final node features from the Primitive Reasoner
    plus the proposed answer, and predicts whether the answer is correct.
    
    Training signal: symbolic verifier labels
    Architecture: ~10-15M parameters
    
    The key insight: verification requires different information than generation.
    The verifier needs to "substitute back" — check that the proposed answer
    satisfies the constraints in the graph. Different task → different architecture.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_edge_types: int = int(EdgeType.NUM_TYPES),
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Encode the proposed answer
        self.answer_encoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, hidden_dim // 4)
        )

        # Encode the problem graph (constraint nodes especially)
        self.constraint_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Cross-attention: check answer against each constraint
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
            dropout=dropout
        )

        # Substitution simulation: does this answer satisfy the equation?
        self.substitution_head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 4, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # Error localization: which node is most likely wrong?
        self.error_localization = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)  # score per node
        )

        # Confidence in the verification itself
        self.meta_confidence = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        node_features: Tensor,       # [N, H] final features from reasoner
        node_types: Tensor,          # [N] node type IDs
        proposed_answer: Tensor,     # [] or [1] scalar answer
        goal_node: Optional[int] = None
    ) -> dict:
        """
        Verify a proposed answer against the problem graph.
        
        Returns:
            dict with 'correctness_prob', 'confidence', 'error_node_scores'
        """
        N = node_features.shape[0]
        device = node_features.device

        # Encode the answer
        answer_val = proposed_answer.view(1, 1).float()
        answer_encoded = self.answer_encoder(answer_val)  # [1, H/4]

        # Encode node features
        node_encoded = self.constraint_encoder(node_features)  # [N, H]

        # Cross-attention: answer "queries" the graph nodes
        # This simulates substituting the answer back into the problem
        answer_query = answer_encoded.unsqueeze(0)  # [1, 1, H/4]
        # Pad to full hidden dim for attention
        answer_padded = F.pad(answer_query, (0, self.hidden_dim - answer_encoded.shape[-1]))  # [1, 1, H]
        
        attended, attention_weights = self.cross_attention(
            answer_padded,
            node_encoded.unsqueeze(0),
            node_encoded.unsqueeze(0)
        )  # attended: [1, 1, H]

        attended = attended.squeeze(0).squeeze(0)  # [H]

        # Combine attended features with answer encoding
        verify_input = torch.cat([attended, answer_encoded.squeeze(0)], dim=-1)  # [H + H/4]
        
        # Predict correctness
        correctness_prob = self.substitution_head(verify_input).squeeze()  # scalar

        # Localize potential errors
        error_scores = self.error_localization(node_features).squeeze(-1)  # [N]
        error_scores = F.softmax(error_scores, dim=0)

        # Meta-confidence: how sure is the verifier about its verdict?
        meta_conf = self.meta_confidence(attended).squeeze()

        return {
            'correctness_prob': correctness_prob,    # P(answer is correct)
            'confidence': meta_conf,                  # P(verification is reliable)
            'error_node_scores': error_scores,        # which node is most suspect
            'attention_weights': attention_weights.squeeze(0).squeeze(0)  # [N]
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Self-Correction Loop ─────────────────────────────────────────────────────

class SelfCorrectionLoop:
    """
    Orchestrates the generate → verify → correct loop.
    
    This is what gives PRISM its edge over single-pass models.
    It can try multiple approaches and verify each one.
    """

    def __init__(
        self,
        reasoner,
        verifier: NeuralVerificationModule,
        symbolic_verifier: SymbolicVerifier,
        max_attempts: int = 5,
        confidence_threshold: float = 0.85
    ):
        self.reasoner = reasoner
        self.verifier = verifier
        self.symbolic_verifier = symbolic_verifier
        self.max_attempts = max_attempts
        self.confidence_threshold = confidence_threshold

    def solve(
        self,
        graph: ProblemGraph,
        expression: Optional[str] = None,
        goal_symbol: str = "x"
    ) -> dict:
        """
        Attempt to solve a problem with self-correction.
        
        Returns:
            dict with 'answer', 'confidence', 'attempts', 'verified'
        """
        attempts = []

        for attempt_num in range(self.max_attempts):
            # Generate a solution
            reasoner_output = self.reasoner(graph, record_trace=(attempt_num == 0))
            proposed_answer = reasoner_output['answer']

            # Neural verification
            verifier_output = self.verifier(
                reasoner_output['final_node_features'],
                graph.node_types,
                proposed_answer,
                goal_node=graph.goal_node
            )
            neural_confidence = verifier_output['correctness_prob'].item()

            # Symbolic verification (if expression available)
            symbolic_result = None
            if expression is not None:
                symbolic_result = self.symbolic_verifier.verify_from_expression(
                    expression, goal_symbol, proposed_answer.item()
                )

            attempt = {
                'attempt': attempt_num + 1,
                'answer': proposed_answer.item(),
                'neural_confidence': neural_confidence,
                'symbolic_verified': symbolic_result.is_correct if symbolic_result else None,
                'feedback': symbolic_result.feedback if symbolic_result else None
            }
            attempts.append(attempt)

            # Check if we're done
            if symbolic_result and symbolic_result.is_correct:
                return {
                    'answer': proposed_answer.item(),
                    'confidence': 1.0,
                    'attempts': attempts,
                    'verified': True,
                    'method': 'symbolic'
                }

            if neural_confidence > self.confidence_threshold and symbolic_result is None:
                return {
                    'answer': proposed_answer.item(),
                    'confidence': neural_confidence,
                    'attempts': attempts,
                    'verified': True,
                    'method': 'neural'
                }

        # Return best attempt
        best = max(attempts, key=lambda a: a['neural_confidence'])
        return {
            'answer': best['answer'],
            'confidence': best['neural_confidence'],
            'attempts': attempts,
            'verified': False,
            'method': 'best_of_n'
        }


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Verification Module Test ===\n")

    # Test symbolic verifier
    sym_verifier = SymbolicVerifier()

    # 2x + 3 = 7, answer should be 2
    result = sym_verifier.verify_linear_equation(
        a=2, b=3, c=7,
        predicted_x=2.0
    )
    print(f"Verify x=2.0 for 2x+3=7: {result.is_correct} | {result.feedback}")

    result = sym_verifier.verify_linear_equation(
        a=2, b=3, c=7,
        predicted_x=3.0  # wrong answer
    )
    print(f"Verify x=3.0 for 2x+3=7: {result.is_correct} | {result.feedback}")

    # Test from expression
    result = sym_verifier.verify_from_expression("2*x + 3 = 7", "x", 2.0)
    print(f"Expression verify x=2.0: {result.is_correct} | {result.feedback}")
    print()

    # Test neural verifier
    verifier = NeuralVerificationModule(hidden_dim=256)
    print(f"Neural Verifier parameters: {verifier.parameter_count():,}")

    # Dummy forward pass
    dummy_nodes = torch.randn(12, 256)
    dummy_types = torch.randint(0, 20, (12,))
    dummy_answer = torch.tensor(2.0)
    
    output = verifier(dummy_nodes, dummy_types, dummy_answer, goal_node=6)
    print(f"Correctness probability: {output['correctness_prob'].item():.4f}")
    print(f"VM confidence: {output['confidence'].item():.4f}")
    print(f"Error node scores shape: {output['error_node_scores'].shape}")
    print()
    print("Verification Module: OK")
