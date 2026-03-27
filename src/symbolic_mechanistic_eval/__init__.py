"""
Symbolic-Mechanistic Model Evaluation Framework

A mechanism-aware evaluation framework combining symbolic rules with
mechanistic interpretability to detect shortcuts, memorization, and
brittle heuristics beyond accuracy.
"""

from .symbolic_rules import SymbolicRule, RuleType, RuleSet
from .mechanistic_probes import MechanisticProbe, MultiLayerProbe
from .evaluator import AlgorithmicEvaluator, EvaluationVerdict
from .detectors import detect_memorization, detect_shortcuts, ShortcutAnalysis
from .utils import generate_counterfactuals, compute_similarity

__version__ = "0.1.0"

__all__ = [
    "SymbolicRule",
    "RuleType",
    "RuleSet",
    "MechanisticProbe",
    "MultiLayerProbe",
    "AlgorithmicEvaluator",
    "EvaluationVerdict",
    "detect_memorization",
    "detect_shortcuts",
    "ShortcutAnalysis",
    "generate_counterfactuals",
    "compute_similarity",
]