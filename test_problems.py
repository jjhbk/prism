#!/usr/bin/env python
"""
PRISM Test Suite - Linear Equations
====================================
Test if the model correctly solves various linear equations.

Usage:
    python test_problems.py           # Test with best_model.pt
    python test_problems.py --train   # Train first, then test
"""

import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from core.primitive_reasoner import PrimitiveReasoner
from core.problem_graph import build_linear_equation_graph
from core.verification import SymbolicVerifier
from training.data_generator import CurriculumMathDataset


# Test problems: (a, b, c, expected_x, description)
# Equation: ax + b = c, solution: x = (c - b) / a
TEST_CASES = [
    # Category 1: Simple integer solutions
    (1, 0, 5, 5, "x = 5 (simple)"),
    (2, 0, 10, 5, "2x = 10"),
    (3, 0, 15, 5, "3x = 15"),
    
    # Category 2: Add constant
    (1, 3, 8, 5, "x + 3 = 8"),
    (2, 3, 7, 2, "2x + 3 = 7"),
    (3, 6, 15, 3, "3x + 6 = 15"),
    (4, 8, 24, 4, "4x + 8 = 24"),
    
    # Category 3: Negative coefficients
    (-2, 4, 0, 2, "-2x + 4 = 0"),
    (-1, 5, 2, 3, "-x + 5 = 2"),
    
    # Category 4: Negative solutions
    (2, 5, 1, -2, "2x + 5 = 1"),
    (3, 12, 3, -3, "3x + 12 = 3"),
    
    # Category 5: Larger numbers
    (5, 10, 35, 5, "5x + 10 = 35"),
    (7, 14, 49, 5, "7x + 14 = 49"),
    
    # Category 6: Negative constants (subtraction)
    (1, -3, 7, 10, "x - 3 = 7"),
    (2, -4, 8, 6, "2x - 4 = 8"),
    (3, -9, 6, 5, "3x - 9 = 6"),
]


def load_model(checkpoint_path='checkpoints/best_model.pt'):
    """Load the trained model."""
    reasoner = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=48,
        num_mp_layers=2,
        num_reasoning_steps=1,
    )
    
    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        reasoner.load_state_dict(checkpoint['reasoner_state'])
        print(f"✓ Loaded checkpoint: {checkpoint_path}")
        trained = True
    else:
        print(f"✗ No checkpoint found at {checkpoint_path}")
        print("  Using untrained model (expect poor results)")
        trained = False
    
    reasoner.eval()
    return reasoner, trained


def test_model(reasoner, tolerance=0.5):
    """Test the model on the problem set."""
    verifier = SymbolicVerifier()
    
    print("\n" + "="*75)
    print("LINEAR EQUATION TEST SUITE")
    print("="*75)
    print(f"{'Problem':<35} {'Predicted':>10} {'Expected':>10} {'Error':>8} {'Status':>6}")
    print("-"*75)
    
    results = {
        'total': len(TEST_CASES),
        'correct': 0,
        'total_error': 0,
        'by_category': {}
    }
    
    with torch.no_grad():
        for a, b, c, expected, desc in TEST_CASES:
            graph = build_linear_equation_graph(float(a), float(b), float(c))
            pred = reasoner(graph)['answer'].item()
            error = abs(pred - expected)
            
            # Determine category
            if "simple" in desc:
                cat = "Simple"
            elif "-" in desc and "=" in desc:
                cat = "Subtraction"
            elif "-" in str(a):
                cat = "Neg Coeff"
            elif expected < 0:
                cat = "Neg Solution"
            else:
                cat = "Standard"
            
            is_correct = error < tolerance
            if is_correct:
                results['correct'] += 1
                status = "✓"
            else:
                status = "✗"
            
            results['total_error'] += error
            
            if cat not in results['by_category']:
                results['by_category'][cat] = {'correct': 0, 'total': 0}
            results['by_category'][cat]['total'] += 1
            if is_correct:
                results['by_category'][cat]['correct'] += 1
            
            print(f"{desc:<35} {pred:>10.3f} {expected:>10.1f} {error:>8.3f} {status:>6}")
    
    print("="*75)
    accuracy = 100 * results['correct'] / results['total']
    avg_error = results['total_error'] / results['total']
    print(f"Overall: {results['correct']}/{results['total']} correct ({accuracy:.1f}%)")
    print(f"Average error: {avg_error:.3f}")
    
    print("\nBy Category:")
    for cat, stats in sorted(results['by_category'].items()):
        cat_acc = 100 * stats['correct'] / stats['total']
        print(f"  {cat:15s}: {stats['correct']}/{stats['total']} ({cat_acc:.0f}%)")
    
    print("="*75)
    
    return results


def quick_train():
    """Quick training to get a working model."""
    print("\n" + "="*75)
    print("QUICK TRAINING (5000 steps on 100 problems)")
    print("="*75)
    
    model = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=48,
        num_mp_layers=2,
        num_reasoning_steps=1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    dataset = CurriculumMathDataset(feature_dim=64, phase=1, size=100)
    
    print(f"Model parameters: {model.parameter_count():,}")
    print()
    
    best_acc = 0
    for step in range(5001):
        sample = dataset[step % 100]
        model.train()
        optimizer.zero_grad()
        output = model(sample.graph)
        loss = F.huber_loss(output['answer'], torch.tensor(sample.answer, dtype=torch.float))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 1000 == 0:
            model.eval()
            correct = 0
            with torch.no_grad():
                for i in range(100):
                    pred = model(dataset[i].graph)['answer'].item()
                    true = dataset[i].answer
                    if abs(pred - true) < 0.5:
                        correct += 1
            print(f"  Step {step:5d}: {correct}/100 correct")
            if correct > best_acc:
                best_acc = correct
    
    # Save
    Path('checkpoints').mkdir(exist_ok=True)
    torch.save({
        'reasoner_state': model.state_dict(),
        'step': 5000,
    }, 'checkpoints/best_model.pt')
    print(f"\n✓ Saved to checkpoints/best_model.pt (best: {best_acc}/100)")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Test PRISM on linear equations')
    parser.add_argument('--train', action='store_true', help='Train before testing')
    parser.add_argument('--tolerance', type=float, default=0.5, help='Correct answer tolerance')
    args = parser.parse_args()
    
    if args.train:
        quick_train()
    
    reasoner, trained = load_model()
    results = test_model(reasoner, tolerance=args.tolerance)
    
    print("\n" + "="*75)
    if results['correct'] == results['total']:
        print("🎉 ALL TESTS PASSED!")
    elif results['correct'] >= results['total'] * 0.7:
        print(f"⚠️  PARTIAL SUCCESS ({results['correct']}/{results['total']})")
        print("   Model is learning but needs more training.")
    else:
        print(f"❌ LOW ACCURACY ({results['correct']}/{results['total']})")
        if trained:
            print("   Try training longer: python main.py train --steps 20000")
        else:
            print("   Train first: python test_problems.py --train")
    print("="*75)


if __name__ == "__main__":
    main()
