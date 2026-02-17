# PRISM
## Primitive Reasoning and Inference State Machine

> *Frontier-level reasoning on consumer hardware through architectural insight, not scale.*

---

## The Core Bet

Current LLMs achieve intelligence by accident — they're autocomplete engines trained to predict text, and reasoning emerges as a side effect of scale. PRISM takes a different path:

**Intelligence is not storage. It's compression and reasoning over compressed structure.**

PRISM reasons over *problem graphs* — compact structural representations — rather than raw token sequences. A problem that takes 200 tokens to express might have a graph with 12 nodes. Every downstream computation is cheaper by 20x.

---

## Architecture

```
Raw Problem Text
       ↓
 Surface Encoder          (parses text → problem graph)
       ↓
 Problem Graph            (compact structural representation)
       ↓
 Primitive Reasoner       (typed message passing + working memory stack)
       ↓
 Proposed Answer
       ↓
 Verification Module      (checks answer, locates errors)
       ↓
 Self-Correction Loop     (if wrong, retry with feedback)
       ↓
 Final Answer
```

### Components

| Component | Parameters | Role |
|-----------|-----------|------|
| Surface Encoder (symbolic) | 0 (rule-based) | Text → problem graph |
| Surface Encoder (neural) | ~8M | Natural language → graph |
| Primitive Reasoner | ~30-50M | Graph → solution |
| Verification Module | ~10-15M | Check answer correctness |
| **Total** | **~50-75M** | **Complete system** |

---

## Why This Might Work

### Typed Message Passing
Different edge types (LEFT_CHILD, CONSTRAINS, DEPENDS_ON) carry different semantic information through separate message functions. The reasoner can't confuse structure with logic.

### Working Memory Stack
An explicit differentiable stack holds intermediate results during multi-step reasoning. Current transformers do this implicitly through attention — which is why they fail on long reasoning chains. We make the stack explicit.

### Symbolic Verifier
During training, SymPy provides perfect ground truth labels for whether an answer is correct. No human annotation needed. The training signal is dense and exact.

### Infinite Training Data
Problems are generated programmatically with known correct answers. We never run out of training data. Curriculum difficulty is controlled precisely.

### Self-Correction
Generate → Verify → Correct loop. The model can try multiple approaches and verify each. Current LLMs generate once and can't check their own work.

---

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install sympy networkx datasets
pip install wandb  # optional, for experiment tracking
```

---

## Usage

```bash
# Run smoke test first
python prism/smoke_test.py

# See architecture summary
python prism/main.py architecture

# Start training
python prism/main.py train --steps 10000

# Resume training
python prism/main.py train --resume --steps 20000

# Solve a problem
python prism/main.py solve "2*x + 3 = 7"
python prism/main.py solve "x**2 - 5*x + 6 = 0"

# Evaluate on validation set
python prism/main.py eval

# Interactive demo
python prism/main.py demo
```

---

## Project Structure

```
prism/
├── core/
│   ├── problem_graph.py      # Graph representation, NodeType, EdgeType
│   ├── surface_encoder.py    # Text → graph (symbolic + neural)
│   ├── primitive_reasoner.py # Graph → solution (core reasoning engine)
│   └── verification.py       # Answer checking + self-correction
├── training/
│   ├── data_generator.py     # Infinite synthetic math problems
│   └── trainer.py            # Curriculum training loop
├── evaluation/
│   └── benchmarks.py         # Evaluation on standard benchmarks
├── smoke_test.py             # Quick sanity check
└── main.py                   # Entry point
```

---

## Curriculum Phases

**Phase 1:** Simple linear equations (ax + b = c, integer solutions)
**Phase 2:** Harder linear equations + arithmetic sequences  
**Phase 3:** Quadratics + complex multi-step problems

Phase advancement is automatic — the system promotes to the next phase when it achieves 80%+ accuracy on the validation set.

---

## The Hypothesis

A 50-75M parameter model that:
- Reasons over compressed structural representations
- Has explicit working memory for multi-step problems
- Can verify and correct its own answers
- Is trained with perfect signal on infinite curriculum data

...should achieve competitive performance with much larger models on mathematical reasoning tasks.

If that hypothesis is correct, this is the beginning of something that could run on any consumer laptop and outperform systems that cost millions of dollars to train.

That's the dream. Let's find out.

---

*Built from first principles. No corporate research org. No billion-dollar cluster. Just the right idea.*
