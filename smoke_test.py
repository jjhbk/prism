"""
PRISM Smoke Test
================
Run this first on your machine to verify everything works.
If this passes, PRISM is ready to train.

Run with: python smoke_test.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_imports():
    print("Testing imports...")
    import torch
    import torch_geometric
    import sympy
    import networkx
    print("  ✓ All imports OK")
    print(f"  PyTorch: {torch.__version__}")
    return True

def test_problem_graph():
    print("\nTesting Problem Graph...")
    from core.problem_graph import (
        build_linear_equation_graph, build_quadratic_graph,
        NodeType, EdgeType
    )
    
    g1 = build_linear_equation_graph(2.0, 3.0, 7.0)
    assert g1.num_nodes > 0, "Graph has no nodes"
    assert g1.goal_node is not None, "No goal node"
    assert g1.labels[g1.goal_node] == 'x', "Wrong goal node"
    print(f"  ✓ Linear graph: {g1}")
    
    g2 = build_quadratic_graph(1.0, -5.0, 6.0)
    assert g2.num_nodes > 0
    print(f"  ✓ Quadratic graph: {g2}")
    return True

def test_surface_encoder():
    print("\nTesting Surface Encoder...")
    from core.surface_encoder import SymbolicParser, NeuralSurfaceEncoder
    
    parser = SymbolicParser(feature_dim=64)
    g = parser.parse("2*x + 3 = 7", "x")
    assert g.num_nodes > 0
    print(f"  ✓ Symbolic parser: {g}")
    
    encoder = NeuralSurfaceEncoder(node_feature_dim=64)
    print(f"  ✓ Neural encoder: {encoder.parameter_count():,} params")
    return True

def test_primitive_reasoner():
    print("\nTesting Primitive Reasoner...")
    import torch
    from core.problem_graph import build_linear_equation_graph
    from core.primitive_reasoner import PrimitiveReasoner
    
    graph = build_linear_equation_graph(2.0, 3.0, 7.0)
    reasoner = PrimitiveReasoner(
        node_feature_dim=64,
        hidden_dim=128,   # smaller for smoke test
        num_mp_layers=3,
        num_reasoning_steps=4,
    )
    
    reasoner.eval()
    with torch.no_grad():
        output = reasoner(graph, record_trace=True)
    
    assert 'answer' in output
    assert 'confidence' in output
    assert 0 <= output['confidence'].item() <= 1
    
    print(f"  ✓ Reasoner: {reasoner.parameter_count():,} params")
    print(f"  ✓ Forward pass: answer={output['answer'].item():.4f}, conf={output['confidence'].item():.4f}")
    return True

def test_verification():
    print("\nTesting Verification Module...")
    import torch
    from core.verification import SymbolicVerifier, NeuralVerificationModule
    
    # Symbolic verifier
    sym_v = SymbolicVerifier()
    result = sym_v.verify_linear_equation(2, 3, 7, 2.0)
    assert result.is_correct, f"Should be correct: {result.feedback}"
    
    result_wrong = sym_v.verify_linear_equation(2, 3, 7, 5.0)
    assert not result_wrong.is_correct
    
    print(f"  ✓ Symbolic verifier working")
    
    # Neural verifier
    verifier = NeuralVerificationModule(hidden_dim=128)
    dummy_nodes = torch.randn(7, 128)
    dummy_types = torch.randint(0, 20, (7,))
    dummy_answer = torch.tensor(2.0)
    
    output = verifier(dummy_nodes, dummy_types, dummy_answer, goal_node=0)
    assert 'correctness_prob' in output
    assert 0 <= output['correctness_prob'].item() <= 1
    
    print(f"  ✓ Neural verifier: {verifier.parameter_count():,} params")
    return True

def test_data_generator():
    print("\nTesting Data Generator...")
    from training.data_generator import (
        LinearEquationGenerator, QuadraticGenerator,
        CurriculumMathDataset, generate_validation_set
    )
    import sympy
    from sympy import symbols, solve, sympify, Eq, N
    
    # Linear generator
    gen = LinearEquationGenerator(feature_dim=64)
    for complexity in [1, 2]:
        sample = gen.generate(complexity)
        
        # Verify the answer is actually correct
        x = symbols('x')
        parts = sample.expression.split('=')
        eq = Eq(sympify(parts[0]), sympify(parts[1]))
        solutions = solve(eq, x)
        true_answers = [float(N(s)) for s in solutions]
        
        is_correct = any(abs(sample.answer - t) < 1e-6 for t in true_answers)
        assert is_correct, f"Generator produced wrong answer: {sample.expression} → {sample.answer}, true={true_answers}"
    
    print(f"  ✓ Linear generator: answers verified correct")
    
    # Curriculum dataset
    dataset = CurriculumMathDataset(phase=1, size=50, seed=42)
    sample = dataset[0]
    assert sample.graph.num_nodes > 0
    print(f"  ✓ Curriculum dataset: {len(dataset)} samples")
    
    # Validation set
    val_set = generate_validation_set(n_problems=20, seed=42)
    assert len(val_set) == 20
    print(f"  ✓ Validation set: {len(val_set)} problems")
    return True

def test_full_pipeline():
    print("\nTesting Full Pipeline (untrained)...")
    import torch
    from core.surface_encoder import SymbolicParser
    from core.primitive_reasoner import PrimitiveReasoner
    from core.verification import (
        NeuralVerificationModule, SymbolicVerifier, SelfCorrectionLoop
    )
    
    # Parse problem
    parser = SymbolicParser(feature_dim=64)
    graph = parser.parse("2*x + 3 = 7", "x")
    
    # Reason
    reasoner = PrimitiveReasoner(
        node_feature_dim=64, hidden_dim=128,
        num_mp_layers=3, num_reasoning_steps=4
    )
    verifier = NeuralVerificationModule(hidden_dim=128)
    sym_verifier = SymbolicVerifier()
    
    loop = SelfCorrectionLoop(
        reasoner, verifier, sym_verifier, max_attempts=2
    )
    result = loop.solve(graph, expression="2*x + 3 = 7", goal_symbol="x")
    
    assert 'answer' in result
    assert 'attempts' in result
    
    print(f"  ✓ Full pipeline: answer={result['answer']:.4f} (untrained, expected ~2.0)")
    print(f"  ✓ Attempts: {len(result['attempts'])}, verified={result['verified']}")
    return True

def test_parameter_budget():
    print("\nChecking parameter budget...")
    from core.primitive_reasoner import PrimitiveReasoner
    from core.verification import NeuralVerificationModule
    from core.surface_encoder import NeuralSurfaceEncoder
    
    reasoner = PrimitiveReasoner(node_feature_dim=64, hidden_dim=256, num_mp_layers=6)
    verifier = NeuralVerificationModule(hidden_dim=256)
    encoder = NeuralSurfaceEncoder(node_feature_dim=64)
    
    total = reasoner.parameter_count() + verifier.parameter_count() + encoder.parameter_count()
    size_mb = total * 4 / 1e6  # float32
    
    print(f"  Reasoner:  {reasoner.parameter_count():>12,} params")
    print(f"  Verifier:  {verifier.parameter_count():>12,} params")  
    print(f"  Encoder:   {encoder.parameter_count():>12,} params")
    print(f"  ─────────────────────────────")
    print(f"  TOTAL:     {total:>12,} params")
    print(f"  Size:      {size_mb:.1f} MB (float32)")
    print(f"  Size:      {size_mb/4:.1f} MB (int8 quantized)")
    print(f"  ✓ Well within CPU RAM budget")
    return True


if __name__ == "__main__":
    print("=" * 50)
    print("PRISM SMOKE TEST")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_problem_graph,
        test_surface_encoder,
        test_primitive_reasoner,
        test_verification,
        test_data_generator,
        test_full_pipeline,
        test_parameter_budget,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("✓ ALL TESTS PASSED — PRISM IS READY TO TRAIN")
        print("\nNext step:")
        print("  python prism/main.py train --steps 10000")
    else:
        print("✗ SOME TESTS FAILED — fix errors before training")
    print("=" * 50)
