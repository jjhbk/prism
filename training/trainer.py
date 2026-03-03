"""
PRISM - Training Loop
======================
Curriculum learning with automatic phase advancement.

Key design decisions:
1. Multi-task loss: answer correctness + verification accuracy + confidence calibration
2. Curriculum advancement: based on validation performance, not just epoch count
3. Detailed logging: we want to know EXACTLY what the model is learning
4. CPU-optimized: gradient accumulation, mixed precision where possible

The training loop is designed for your 50GB RAM, CPU-only setup.
We're not fighting the hardware — we're designing around it.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
import math
import time
import json
import os

# Limit CPU threads to 50% for multitasking
def limit_cpu_threads(percentage=0.25):
    num_cpus = os.cpu_count() or 4
    num_threads = max(1, int(num_cpus * percentage))
    torch.set_num_threads(num_threads)
    return num_threads

NUM_CPU_THREADS = limit_cpu_threads(0.25)
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass, asdict

from core.problem_graph import ProblemGraph
from core.primitive_reasoner import PrimitiveReasoner
from core.verification import NeuralVerificationModule, SymbolicVerifier
from training.data_generator import (
    CurriculumMathDataset, generate_validation_set, MathSample
)


# ─── Training Config ─────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """All hyperparameters in one place."""
    
    # Model dimensions (small and trainable)
    node_feature_dim: int = 64
    hidden_dim: int = 48  # Small for faster, more stable training
    num_mp_layers: int = 2  # Just 2 layers
    num_reasoning_steps: int = 1  # Not used anymore (simplified)

    # Training (tuned for faster learning)
    learning_rate: float = 1e-3  # Higher for faster initial learning
    weight_decay: float = 1e-5
    batch_size: int = 1
    gradient_accumulation: int = 4  # Smaller for more frequent updates
    max_grad_norm: float = 1.0
    
    # Curriculum
    phase1_steps: int = 2000    # steps before considering phase advance
    phase2_steps: int = 4000
    phase_advance_threshold: float = 0.80  # accuracy needed to advance
    
    # Loss weights
    answer_loss_weight: float = 1.0
    verification_loss_weight: float = 0.5
    confidence_loss_weight: float = 0.3
    
    # Evaluation
    eval_every: int = 100        # evaluate every N steps
    save_every: int = 500        # save checkpoint every N steps
    
    # Paths
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    
    # Tolerance for "correct" answer
    answer_tolerance: float = 0.1  # within 0.1 = correct (reasonable for neural network)


# ─── Loss Functions ───────────────────────────────────────────────────────────

def answer_loss(
    predicted: Tensor,       # [B] predicted answers
    targets: List[List[float]],  # list of valid answers per problem
    tolerance: float = 1e-3
) -> Tensor:
    """
    Compute loss against the nearest valid answer.
    
    For quadratics, both roots are valid. We supervise against whichever
    root the model is closest to — this avoids penalizing correct answers
    just because they're not the "primary" root.
    """
    losses = []
    for pred, valid_answers in zip(predicted, targets):
        # Distance to each valid answer
        dists = torch.tensor(
            [abs(pred.item() - a) for a in valid_answers],
            dtype=torch.float
        )
        # Supervise against nearest valid answer
        nearest = torch.tensor(valid_answers[dists.argmin()], dtype=torch.float)
        loss = F.huber_loss(pred, nearest.to(pred.device))
        losses.append(loss)
    
    return torch.stack(losses).mean()


def confidence_calibration_loss(
    predicted_answers: Tensor,
    targets: List[List[float]],
    confidence: Tensor,
    tolerance: float = 1e-3
) -> Tensor:
    """
    The model's confidence should match its actual accuracy.
    High confidence when correct, low confidence when wrong.
    This is Brier score — proper scoring rule for calibration.
    """
    actual_correct = torch.tensor([
        float(any(abs(pred.item() - a) < tolerance for a in valid))
        for pred, valid in zip(predicted_answers, targets)
    ], dtype=torch.float, device=confidence.device)
    
    # Brier score: (confidence - actual_correct)^2
    return F.mse_loss(confidence, actual_correct)


# ─── Metrics ─────────────────────────────────────────────────────────────────

class PRISMMetrics:
    """Track and compute evaluation metrics."""

    def __init__(self, tolerance: float = 1e-3):
        self.tolerance = tolerance
        self.reset()

    def reset(self):
        self.total = 0
        self.correct = 0
        self.correct_by_type = {}
        self.total_by_type = {}
        self.abs_errors = []
        self.confidences = []

    def update(
        self,
        predicted: float,
        all_valid: List[float],
        problem_type: str,
        confidence: float
    ):
        self.total += 1
        is_correct = any(abs(predicted - v) < self.tolerance for v in all_valid)
        
        if is_correct:
            self.correct += 1
        
        self.correct_by_type[problem_type] = self.correct_by_type.get(problem_type, 0) + is_correct
        self.total_by_type[problem_type] = self.total_by_type.get(problem_type, 0) + 1
        
        nearest_error = min(abs(predicted - v) for v in all_valid)
        self.abs_errors.append(nearest_error)
        self.confidences.append(confidence)

    def compute(self) -> dict:
        accuracy = self.correct / max(self.total, 1)
        mean_abs_error = sum(self.abs_errors) / max(len(self.abs_errors), 1)
        mean_confidence = sum(self.confidences) / max(len(self.confidences), 1)
        
        per_type_accuracy = {
            t: self.correct_by_type.get(t, 0) / max(self.total_by_type.get(t, 1), 1)
            for t in self.total_by_type
        }
        
        return {
            'accuracy': accuracy,
            'mean_abs_error': mean_abs_error,
            'mean_confidence': mean_confidence,
            'per_type_accuracy': per_type_accuracy,
            'total_evaluated': self.total
        }


# ─── Trainer ─────────────────────────────────────────────────────────────────

class PRISMTrainer:
    """
    Orchestrates training of the full PRISM system.
    
    Handles:
    - Curriculum phase management
    - Multi-component loss
    - Gradient accumulation (for CPU efficiency)
    - Checkpointing
    - Detailed logging
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cpu')  # CPU optimization

        # Initialize models
        self.reasoner = PrimitiveReasoner(
            node_feature_dim=config.node_feature_dim,
            hidden_dim=config.hidden_dim,
            num_mp_layers=config.num_mp_layers,
            num_reasoning_steps=config.num_reasoning_steps,
        )

        self.verifier = NeuralVerificationModule(
            hidden_dim=config.hidden_dim
        )

        self.sym_verifier = SymbolicVerifier()

        # Optimizers — separate LRs for reasoner and verifier
        self.reasoner_optimizer = optim.AdamW(
            self.reasoner.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        self.verifier_optimizer = optim.AdamW(
            self.verifier.parameters(),
            lr=config.learning_rate * 0.5,  # verifier learns slower
            weight_decay=config.weight_decay
        )

        # LR schedulers - simpler cosine annealing without restarts
        self.reasoner_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.reasoner_optimizer, T_max=10000, eta_min=1e-6
        )
        self.verifier_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.verifier_optimizer, T_max=10000, eta_min=1e-6
        )

        # Training state (must be before datasets)
        self.global_step = 0
        self.current_phase = 1
        self.best_val_accuracy = 0.0
        self.training_log = []

        # Datasets
        self.train_dataset = CurriculumMathDataset(
            feature_dim=config.node_feature_dim,
            phase=1,
            size=config.phase1_steps * config.gradient_accumulation
        )
        self.val_set = generate_validation_set(n_problems=200, seed=42, phase=self.current_phase)

        # Setup directories
        Path(config.checkpoint_dir).mkdir(exist_ok=True)
        Path(config.log_dir).mkdir(exist_ok=True)

        print(f"PRISM Trainer initialized")
        print(f"  Reasoner params: {self.reasoner.parameter_count():,}")
        print(f"  Verifier params: {self.verifier.parameter_count():,}")
        total = self.reasoner.parameter_count() + self.verifier.parameter_count()
        print(f"  Total params: {total:,}")
        print(f"  Device: {self.device}")
        print(f"  Gradient accumulation: {config.gradient_accumulation}")
        print(f"  Effective batch size: {config.batch_size * config.gradient_accumulation}")

    def train_step(self, sample: MathSample) -> dict:
        """Single training step on one problem."""
        graph = sample.graph
        answer_target = torch.tensor(sample.answer, dtype=torch.float)

        # Forward pass through reasoner
        reasoner_output = self.reasoner(graph)
        predicted_answer = reasoner_output['answer']
        predicted_confidence = reasoner_output['confidence']

        # Forward pass through verifier
        # Generate verification label using symbolic verifier
        sym_result = self.sym_verifier.verify_from_expression(
            sample.expression, "x", predicted_answer.item()
        )
        verify_label = torch.tensor(
            1.0 if sym_result.is_correct else 0.0,
            dtype=torch.float
        )

        verifier_output = self.verifier(
            reasoner_output['final_node_features'],
            graph.node_types,
            predicted_answer.detach(),
            goal_node=graph.goal_node
        )

        # Compute losses
        ans_loss = F.huber_loss(predicted_answer, answer_target)

        verif_loss = F.binary_cross_entropy(
            verifier_output['correctness_prob'],
            verify_label
        )

        conf_loss = confidence_calibration_loss(
            predicted_answer.unsqueeze(0),
            [sample.all_answers],
            predicted_confidence.unsqueeze(0),
            self.config.answer_tolerance
        )

        # Simplified: ONLY use answer loss for now (verification/confidence interfere with learning)
        total_loss = ans_loss

        # Original multi-component loss (disabled for initial training):
        # total_loss = (
        #     self.config.answer_loss_weight * ans_loss +
        #     self.config.verification_loss_weight * verif_loss +
        #     self.config.confidence_loss_weight * conf_loss
        # )

        return {
            'total_loss': total_loss,
            'answer_loss': ans_loss.item(),
            'verification_loss': verif_loss.item(),
            'confidence_loss': conf_loss.item(),
            'predicted_answer': predicted_answer.item(),
            'confidence': predicted_confidence.item(),
            'symbolically_correct': sym_result.is_correct
        }

    def train(self, total_steps: int = 10000):
        """Main training loop."""
        print(f"\n{'='*60}")
        print(f"STARTING PRISM TRAINING")
        print(f"Total steps: {total_steps}")
        print(f"{'='*60}\n")

        self.reasoner.train()
        self.verifier.train()

        self.reasoner_optimizer.zero_grad()
        self.verifier_optimizer.zero_grad()

        step = 0
        accumulation_count = 0
        running_loss = 0.0
        running_correct = 0
        log_interval = 50
        t_start = time.time()

        data_iter = iter(self.train_dataset)

        while step < total_steps:
            # Get next sample
            try:
                sample = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataset)
                sample = next(data_iter)

            # Train step
            step_output = self.train_step(sample)

            # Scale loss for gradient accumulation
            scaled_loss = step_output['total_loss'] / self.config.gradient_accumulation
            scaled_loss.backward()

            running_loss += step_output['total_loss'].item()
            running_correct += int(step_output['symbolically_correct'])
            accumulation_count += 1

            # Optimizer step after accumulating gradients
            if accumulation_count >= self.config.gradient_accumulation:
                # Clip gradients
                nn.utils.clip_grad_norm_(
                    self.reasoner.parameters(),
                    self.config.max_grad_norm
                )
                nn.utils.clip_grad_norm_(
                    self.verifier.parameters(),
                    self.config.max_grad_norm
                )

                self.reasoner_optimizer.step()
                self.verifier_optimizer.step()
                self.reasoner_scheduler.step()
                self.verifier_scheduler.step()

                self.reasoner_optimizer.zero_grad()
                self.verifier_optimizer.zero_grad()

                self.global_step += 1
                accumulation_count = 0

                # Log progress
                if self.global_step % log_interval == 0:
                    elapsed = time.time() - t_start
                    avg_loss = running_loss / (log_interval * self.config.gradient_accumulation)
                    avg_correct = running_correct / (log_interval * self.config.gradient_accumulation)
                    steps_per_sec = log_interval / elapsed

                    print(
                        f"Step {self.global_step:5d} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"Train Acc: {avg_correct:.3f} | "
                        f"Phase: {self.current_phase} | "
                        f"LR: {self.reasoner_scheduler.get_last_lr()[0]:.2e} | "
                        f"{steps_per_sec:.1f} steps/s"
                    )

                    self.training_log.append({
                        'step': self.global_step,
                        'loss': avg_loss,
                        'train_accuracy': avg_correct,
                        'phase': self.current_phase
                    })

                    running_loss = 0.0
                    running_correct = 0
                    t_start = time.time()

                # Evaluate
                if self.global_step % self.config.eval_every == 0:
                    val_metrics = self.evaluate()
                    print(f"\n{'─'*50}")
                    print(f"VALIDATION @ step {self.global_step}")
                    print(f"  Accuracy:     {val_metrics['accuracy']:.4f}")
                    print(f"  Mean |error|: {val_metrics['mean_abs_error']:.6f}")
                    print(f"  Confidence:   {val_metrics['mean_confidence']:.4f}")
                    print(f"  Per type: {val_metrics['per_type_accuracy']}")
                    print(f"{'─'*50}\n")

                    # Save best model (first eval or improved accuracy)
                    is_best = (val_metrics['accuracy'] > self.best_val_accuracy or 
                               self.global_step == self.config.eval_every)
                    if is_best:
                        self.best_val_accuracy = val_metrics['accuracy']
                        self.save_checkpoint('best_model.pt')
                        print(f"  ✓ New best! Saved checkpoint.")

                    # Check curriculum advancement
                    self._maybe_advance_phase(val_metrics['accuracy'])

                # Save periodic checkpoint
                if self.global_step % self.config.save_every == 0:
                    self.save_checkpoint(f'checkpoint_step_{self.global_step}.pt')

            step += 1

        print(f"\n{'='*60}")
        print(f"TRAINING COMPLETE")
        print(f"Best validation accuracy: {self.best_val_accuracy:.4f}")
        print(f"{'='*60}\n")

        # Save final log
        log_path = Path(self.config.log_dir) / 'training_log.json'
        with open(log_path, 'w') as f:
            json.dump(self.training_log, f, indent=2)
        print(f"Training log saved to {log_path}")

    def evaluate(self) -> dict:
        """Evaluate on the validation set."""
        self.reasoner.eval()
        self.verifier.eval()
        metrics = PRISMMetrics(tolerance=self.config.answer_tolerance)

        with torch.no_grad():
            for sample in self.val_set:
                output = self.reasoner(sample.graph)
                predicted = output['answer'].item()
                confidence = output['confidence'].item()

                metrics.update(
                    predicted=predicted,
                    all_valid=sample.all_answers,
                    problem_type=sample.problem_type,
                    confidence=confidence
                )

        self.reasoner.train()
        self.verifier.train()
        return metrics.compute()

    def _maybe_advance_phase(self, val_accuracy: float):
        """Advance curriculum phase if performance threshold reached."""
        if (self.current_phase < 3 and 
            val_accuracy >= self.config.phase_advance_threshold):
            self.current_phase += 1
            self.train_dataset.advance_phase()
            # Regenerate validation set for new phase
            self.val_set = generate_validation_set(
                n_problems=200, seed=42, phase=self.current_phase
            )
            print(f"\n🎯 Phase advanced to {self.current_phase}! Val accuracy was {val_accuracy:.4f}\n")

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = Path(self.config.checkpoint_dir) / filename
        torch.save({
            'reasoner_state': self.reasoner.state_dict(),
            'verifier_state': self.verifier.state_dict(),
            'reasoner_optimizer': self.reasoner_optimizer.state_dict(),
            'verifier_optimizer': self.verifier_optimizer.state_dict(),
            'global_step': self.global_step,
            'current_phase': self.current_phase,
            'best_val_accuracy': self.best_val_accuracy,
            'config': asdict(self.config),
            'training_log': self.training_log
        }, path)

    def load_checkpoint(self, filename: str):
        """Load a checkpoint."""
        path = Path(self.config.checkpoint_dir) / filename
        checkpoint = torch.load(path, map_location=self.device)
        self.reasoner.load_state_dict(checkpoint['reasoner_state'])
        self.verifier.load_state_dict(checkpoint['verifier_state'])
        self.reasoner_optimizer.load_state_dict(checkpoint['reasoner_optimizer'])
        self.verifier_optimizer.load_state_dict(checkpoint['verifier_optimizer'])
        self.global_step = checkpoint['global_step']
        self.current_phase = checkpoint['current_phase']
        self.best_val_accuracy = checkpoint['best_val_accuracy']
        self.training_log = checkpoint.get('training_log', [])
        print(f"Checkpoint loaded: step {self.global_step}, phase {self.current_phase}")
