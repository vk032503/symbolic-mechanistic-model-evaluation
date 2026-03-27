# Symbolic-Mechanistic Model Evaluation

> **Beyond Accuracy:** Mechanism-aware evaluation framework combining symbolic rules with mechanistic interpretability to detect shortcuts, memorization, and brittle heuristics.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## The Problem

Your model achieves 95% accuracy. Great! But is it actually learning the underlying pattern, or just:
- **Memorizing** training examples?
- **Exploiting shortcuts** in your data?
- **Using brittle heuristics** that fail in production?

Traditional accuracy metrics can't answer these questions, especially in small-data regimes where overfitting is common.

## The Solution

This framework combines two powerful approaches:

1. **Symbolic Rules**: Define task-relevant algorithmic requirements your model *must* satisfy
2. **Mechanistic Interpretability**: Probe internal representations to verify the model learned the right computation

Together, they provide **algorithmic pass/fail verdicts** that tell you whether your model genuinely generalizes.

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py
```

This runs a complete evaluation pipeline on three example tasks:
- Parity detection (even/odd classification)
- Sentiment analysis with negation
- Simple arithmetic

## Core Concepts

### 1. Symbolic Rule Extraction

Define what your model *should* learn as testable rules:

```python
from symbolic_mechanistic_eval import SymbolicRule, RuleType

# Example: Parity should be invariant to digit permutation
parity_rule = SymbolicRule(
    name="permutation_invariance",
    rule_type=RuleType.INVARIANCE,
    description="Parity should not change when digits are permuted"
)
```

### 2. Mechanistic Probing

Inspect internal representations to verify the model uses the right features:

```python
from symbolic_mechanistic_eval import MechanisticProbe

probe = MechanisticProbe(model, layer_name="hidden_layer")
results = probe.test_feature_usage(
    test_data,
    expected_features=["digit_sum_mod_2"],
    spurious_features=["first_digit", "last_digit"]
)
```

### 3. Algorithmic Scoring

Get interpretable pass/fail verdicts:

```python
from symbolic_mechanistic_eval import AlgorithmicEvaluator

evaluator = AlgorithmicEvaluator(model, rules=[parity_rule])
verdict = evaluator.evaluate(test_data)

print(f"Generalization Score: {verdict.generalization_score:.2f}")
print(f"Shortcut Detection: {verdict.shortcut_detected}")
print(f"Memorization Risk: {verdict.memorization_risk}")
```

## Example: Detecting Memorization

```python
from symbolic_mechanistic_eval import detect_memorization

# Compare performance on training vs. novel examples
memorization_score = detect_memorization(
    model=my_model,
    train_data=train_set,
    test_data=test_set,
    similarity_threshold=0.9
)

if memorization_score > 0.7:
    print("⚠️  High memorization detected!")
```

## Example: Detecting Shortcuts

```python
from symbolic_mechanistic_eval import detect_shortcuts

# Test if model relies on spurious correlations
shortcut_analysis = detect_shortcuts(
    model=my_model,
    test_data=test_set,
    spurious_features=["background_color", "image_position"]
)

for feature, reliance in shortcut_analysis.items():
    if reliance > 0.5:
        print(f"⚠️  Model relies on spurious feature: {feature}")
```

## Use Cases

### Safety-Critical Applications
Verify that medical diagnosis models learn genuine disease markers, not dataset artifacts.

### Small-Data Regimes
Catch overfitting early when you have limited training examples.

### Domain-Specific Tasks
Ensure models learn domain-relevant features, not superficial patterns.

### Production Debugging
Diagnose why models fail on specific inputs despite high overall accuracy.

## Framework Architecture

```
symbolic_mechanistic_eval/
├── symbolic_rules.py      # Rule definition and extraction
├── mechanistic_probes.py  # Internal representation analysis
├── evaluator.py           # Algorithmic scoring and verdicts
├── detectors.py           # Memorization and shortcut detection
└── utils.py               # Helper functions
```

## Advanced Usage

### Custom Rules

Define domain-specific rules for your task:

```python
from symbolic_mechanistic_eval import SymbolicRule, RuleType

custom_rule = SymbolicRule(
    name="monotonicity",
    rule_type=RuleType.CONSTRAINT,
    test_fn=lambda x, y: model(x) <= model(y) if x <= y else True,
    description="Output should be monotonic with respect to input"
)
```

### Multi-Layer Probing

Analyze representations across multiple layers:

```python
from symbolic_mechanistic_eval import MultiLayerProbe

probe = MultiLayerProbe(model, layers=["layer1", "layer2", "layer3"])
layer_analysis = probe.analyze_feature_evolution(test_data)
```

### Ensemble Evaluation

Evaluate multiple models simultaneously:

```python
from symbolic_mechanistic_eval import EnsembleEvaluator

evaluator = EnsembleEvaluator(models=[model1, model2, model3])
comparison = evaluator.compare_mechanisms(test_data)
```

## Interpreting Results

The framework provides several key metrics:

- **Generalization Score** (0-1): How well the model satisfies symbolic rules on novel data
- **Shortcut Detection** (bool): Whether the model relies on spurious features
- **Memorization Risk** (0-1): Likelihood the model is memorizing rather than learning
- **Feature Attribution**: Which internal features contribute to predictions
- **Rule Compliance**: Per-rule pass/fail verdicts

### Example Output

```
═══════════════════════════════════════════════════
Evaluation Report: Parity Detection Model
═══════════════════════════════════════════════════

Accuracy: 94.5%

Symbolic Rule Compliance:
  ✓ permutation_invariance: PASS (98.2%)
  ✗ negation_handling: FAIL (45.3%)
  ✓ compositional_generalization: PASS (89.1%)

Mechanistic Analysis:
  Expected Features:
    ✓ digit_sum_mod_2: High usage (0.87)
  Spurious Features:
    ✗ first_digit: Moderate usage (0.43) ⚠️
    ✓ sequence_length: Low usage (0.12)

Verdict:
  Generalization Score: 0.76
  Shortcut Detected: True (first_digit)
  Memorization Risk: 0.23 (Low)

Recommendation: Model shows good generalization but relies
partially on spurious 'first_digit' feature. Consider
data augmentation or architectural changes.
═══════════════════════════════════════════════════
```

## Research Background

This framework implements ideas from:

> **Beyond Accuracy: Introducing a Symbolic-Mechanistic Approach to Interpretable Evaluation**  
> arXiv:2603.23517

The paper argues that accuracy-based evaluation cannot reliably distinguish genuine generalization from shortcuts, especially in small-data regimes. By combining symbolic rules with mechanistic interpretability, we can provide algorithmic pass/fail verdicts that reveal *how* models make predictions, not just *whether* they're accurate.

## Contributing

Contributions welcome! Areas of interest:
- Additional symbolic rule types
- New mechanistic probing techniques
- Domain-specific evaluation suites
- Visualization tools

## License

MIT License - see LICENSE file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{symbolic_mechanistic_eval,
  title={Symbolic-Mechanistic Model Evaluation Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/symbolic-mechanistic-model-evaluation}
}
```

## Acknowledgments

Inspired by recent work in mechanistic interpretability and the need for more rigorous evaluation methods beyond accuracy metrics.