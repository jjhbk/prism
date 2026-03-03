"""
PRISM - Main Entry Point
=========================
Run this to start training or inference.

Usage:
    python main.py train              # Start training from scratch
    python main.py train --resume     # Resume from checkpoint
    python main.py solve "2*x + 3 = 7"  # Solve a single problem
    python main.py eval               # Evaluate on validation set
    python main.py demo               # Interactive demo
"""

import sys
import torch
import argparse
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.problem_graph import build_linear_equation_graph
from core.surface_encoder import SymbolicParser
from core.primitive_reasoner import PrimitiveReasoner
from core.verification import (
    NeuralVerificationModule, SymbolicVerifier, SelfCorrectionLoop
)
from training.trainer import PRISMTrainer, TrainingConfig
from training.data_generator import generate_validation_set


def cmd_train(args):
    """Start or resume training."""
    config = TrainingConfig(
        hidden_dim=args.hidden_dim,
        eval_every=100,
        save_every=500,
    )

    trainer = PRISMTrainer(config)

    if args.resume and Path('checkpoints/best_model.pt').exists():
        trainer.load_checkpoint('best_model.pt')
        print("Resumed from checkpoint.")

    trainer.train(total_steps=args.steps)


def cmd_solve(args):
    """Solve a single problem."""
    expression = args.expression
    print(f"\nPRISM Solver")
    print(f"{'='*40}")
    print(f"Problem: {expression}")
    print()

    # Parse the problem
    parser = SymbolicParser(feature_dim=64)
    graph = parser.parse(expression, goal_symbol="x")
    print(f"Graph: {graph}")
    print(f"Nodes: {graph.labels}")
    print()

    # Load model or use untrained
    reasoner = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=args.hidden_dim,
        num_mp_layers=2,
        num_reasoning_steps=1,
    )
    verifier = NeuralVerificationModule(hidden_dim=args.hidden_dim)
    sym_verifier = SymbolicVerifier()

    checkpoint_path = Path('checkpoints/best_model.pt')
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        reasoner.load_state_dict(checkpoint['reasoner_state'])
        verifier.load_state_dict(checkpoint['verifier_state'])
        print("Loaded trained model.")
    else:
        print("No checkpoint found — using untrained model (for architecture testing).")
    
    # Solve with self-correction
    loop = SelfCorrectionLoop(reasoner, verifier, sym_verifier, max_attempts=3)
    result = loop.solve(graph, expression=expression, goal_symbol="x")
    
    print(f"Answer: x = {result['answer']:.6f}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Verified: {result['verified']} (method: {result['method']})")
    print(f"Attempts: {len(result['attempts'])}")
    
    # Show symbolic answer for comparison
    print()
    sym_check = sym_verifier.verify_from_expression(expression, "x", result['answer'])
    print(f"Ground truth check: {sym_check.feedback}")


def cmd_eval(args):
    """Evaluate on validation set."""
    reasoner = PrimitiveReasoner(
        node_feature_dim=64, 
        hidden_dim=args.hidden_dim,
        num_mp_layers=2,
        num_reasoning_steps=1,
    )
    
    checkpoint_path = Path('checkpoints/best_model.pt')
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        reasoner.load_state_dict(checkpoint['reasoner_state'])
        print("Loaded trained model.")
    else:
        print("No checkpoint — evaluating untrained model (expect ~0% accuracy).")
    
    val_set = generate_validation_set(n_problems=500, seed=42)
    sym_verifier = SymbolicVerifier()
    
    reasoner.eval()
    correct = 0
    total = 0
    
    print(f"Evaluating on {len(val_set)} problems...")
    with torch.no_grad():
        for sample in val_set:
            output = reasoner(sample.graph)
            predicted = output['answer'].item()
            
            check = sym_verifier.verify_from_expression(
                sample.expression, "x", predicted
            )
            if check.is_correct:
                correct += 1
            total += 1
    
    print(f"\nResults: {correct}/{total} correct ({correct/total:.2%})")


def cmd_demo(args):
    """Interactive demo."""
    print("\n" + "="*50)
    print("PRISM Interactive Demo")
    print("="*50)
    print("Enter math problems to solve.")
    print("Examples: '2*x + 3 = 7', 'x**2 - 5*x + 6 = 0'")
    print("Type 'quit' to exit.\n")
    
    parser = SymbolicParser(feature_dim=64)
    reasoner = PrimitiveReasoner(
        node_feature_dim=64, 
        hidden_dim=args.hidden_dim,
        num_mp_layers=2,
        num_reasoning_steps=1,
    )
    verifier = NeuralVerificationModule(hidden_dim=args.hidden_dim)
    sym_verifier = SymbolicVerifier()
    
    checkpoint_path = Path('checkpoints/best_model.pt')
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        reasoner.load_state_dict(checkpoint['reasoner_state'])
        print("✓ Trained model loaded.\n")
    else:
        print("⚠ No checkpoint found. Model is untrained.\n")
    
    loop = SelfCorrectionLoop(reasoner, verifier, sym_verifier)
    
    while True:
        try:
            expression = input("Problem> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if expression.lower() in ('quit', 'exit', 'q'):
            break
        
        if not expression:
            continue
        
        try:
            graph = parser.parse(expression, goal_symbol="x")
            result = loop.solve(graph, expression=expression, goal_symbol="x")
            print(f"  → x = {result['answer']:.6f}")
            print(f"     confidence={result['confidence']:.3f}, verified={result['verified']}")
        except Exception as e:
            print(f"  Error: {e}")
        print()


def cmd_architecture(args):
    """Print architecture summary."""
    reasoner = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=args.hidden_dim,
        num_mp_layers=2,
        num_reasoning_steps=1,
    )
    verifier = NeuralVerificationModule(hidden_dim=args.hidden_dim)

    print("\n" + "="*50)
    print("PRISM Architecture Summary")
    print("="*50)
    print(f"\nPrimitive Reasoner:")
    print(f"  Parameters: {reasoner.parameter_count():,}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  MP layers:  2 (simplified message passing)")
    print(f"  Steps:      1 (single forward pass)")
    print(f"  Stack size: 16 (working memory - unused)")

    print(f"\nVerification Module:")
    print(f"  Parameters: {verifier.parameter_count():,}")

    total = reasoner.parameter_count() + verifier.parameter_count()
    print(f"\nTotal parameters: {total:,}")
    print(f"Model size (fp32): {total * 4 / 1e6:.1f} MB")
    print(f"Model size (int8): {total * 1 / 1e6:.1f} MB")

    # Test forward pass
    print(f"\nForward pass test (2x + 3 = 7):")
    graph = build_linear_equation_graph(2.0, 3.0, 7.0)
    reasoner.eval()
    with torch.no_grad():
        output = reasoner(graph)
    print(f"  Raw answer: {output['answer'].item():.4f} (untrained, expect random)")
    print(f"  Confidence: {output['confidence'].item():.4f}")
    print(f"  Expected:   2.0")
    print(f"  Error:      {abs(output['answer'].item() - 2.0):.4f}")


def main():
    parser = argparse.ArgumentParser(description='PRISM - Primitive Reasoning and Inference State Machine')
    subparsers = parser.add_subparsers(dest='command')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train PRISM')
    train_parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    train_parser.add_argument('--steps', type=int, default=10000, help='Total training steps')
    train_parser.add_argument('--hidden-dim', type=int, default=48, help='Hidden dimension (must match checkpoint if resuming)')

    # Solve command
    solve_parser = subparsers.add_parser('solve', help='Solve a math problem')
    solve_parser.add_argument('expression', type=str, help='Math expression to solve')
    solve_parser.add_argument('--hidden-dim', type=int, default=48, help='Hidden dimension (must match checkpoint if resuming)')

    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate on validation set')
    eval_parser.add_argument('--hidden-dim', type=int, default=48, help='Hidden dimension (must match checkpoint if resuming)')

    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Interactive demo')
    demo_parser.add_argument('--hidden-dim', type=int, default=48, help='Hidden dimension (must match checkpoint if resuming)')

    # Architecture command
    arch_parser = subparsers.add_parser('architecture', help='Show architecture summary')
    arch_parser.add_argument('--hidden-dim', type=int, default=48, help='Hidden dimension for architecture')

    args = parser.parse_args()

    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'solve':
        cmd_solve(args)
    elif args.command == 'eval':
        cmd_eval(args)
    elif args.command == 'demo':
        cmd_demo(args)
    elif args.command == 'architecture':
        cmd_architecture(args)
    else:
        # Default: show architecture with default hidden_dim
        class DefaultArgs:
            command = 'architecture'
            hidden_dim = 48
        args = DefaultArgs()
        cmd_architecture(args)


if __name__ == "__main__":
    main()
