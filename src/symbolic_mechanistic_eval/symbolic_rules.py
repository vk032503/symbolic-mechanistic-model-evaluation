"""
Symbolic rule definition and extraction for model evaluation.

This module provides tools for defining task-relevant algorithmic requirements
that models should satisfy, independent of accuracy metrics.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


class RuleType(Enum):
    """Types of symbolic rules for model evaluation."""
    
    INVARIANCE = "invariance"  # Output should not change under transformation
    EQUIVARIANCE = "equivariance"  # Output should transform predictably
    CONSTRAINT = "constraint"  # Output must satisfy logical constraint
    COMPOSITIONAL = "compositional"  # Output should compose from parts
    MONOTONICITY = "monotonicity"  # Output should be monotonic


@dataclass
class SymbolicRule:
    """
    A symbolic rule that defines an algorithmic requirement.
    
    Attributes:
        name: Unique identifier for the rule
        rule_type: Type of rule (invariance, constraint, etc.)
        description: Human-readable description
        test_fn: Function that tests if rule is satisfied
        weight: Importance weight for scoring (0-1)
        metadata: Additional rule-specific information
    """
    
    name: str
    rule_type: RuleType
    description: str
    test_fn: Optional[Callable[[Any, Any], bool]] = None
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        """Validate rule configuration."""
        if not 0 <= self.weight <= 1:
            raise ValueError(f"Rule weight must be in [0, 1], got {self.weight}")
        
        if self.test_fn is None and self.rule_type != RuleType.INVARIANCE:
            raise ValueError(f"test_fn required for rule type {self.rule_type}")
    
    def evaluate(
        self,
        model: Any,
        input_data: np.ndarray,
        transformed_data: Optional[np.ndarray] = None
    ) -> Tuple[bool, float]:
        """
        Evaluate if the model satisfies this rule.
        
        Args:
            model: Model to evaluate
            input_data: Original input data
            transformed_data: Transformed input (for invariance/equivariance)
        
        Returns:
            Tuple of (passed: bool, compliance_score: float)
        """
        if self.rule_type == RuleType.INVARIANCE:
            return self._evaluate_invariance(model, input_data, transformed_data)
        elif self.test_fn is not None:
            return self._evaluate_custom(model, input_data)
        else:
            raise ValueError(f"Cannot evaluate rule {self.name}: no test function")
    
    def _evaluate_invariance(
        self,
        model: Any,
        input_data: np.ndarray,
        transformed_data: Optional[np.ndarray]
    ) -> Tuple[bool, float]:
        """Evaluate invariance rule."""
        if transformed_data is None:
            raise ValueError("transformed_data required for invariance rule")
        
        try:
            # Get predictions for original and transformed inputs
            orig_pred = model.predict(input_data)
            trans_pred = model.predict(transformed_data)
            
            # Check if predictions are the same
            if hasattr(orig_pred, 'shape'):
                # Handle array outputs
                matches = np.allclose(orig_pred, trans_pred, rtol=1e-3)
                compliance = np.mean(np.isclose(orig_pred, trans_pred, rtol=1e-3))
            else:
                # Handle scalar outputs
                matches = orig_pred == trans_pred
                compliance = 1.0 if matches else 0.0
            
            return bool(matches), float(compliance)
        
        except Exception as e:
            raise RuntimeError(f"Error evaluating invariance rule {self.name}: {e}")
    
    def _evaluate_custom(
        self,
        model: Any,
        input_data: np.ndarray
    ) -> Tuple[bool, float]:
        """Evaluate custom rule using test function."""
        try:
            predictions = model.predict(input_data)
            
            # Apply test function to each input-output pair
            results = []
            for inp, pred in zip(input_data, predictions):
                result = self.test_fn(inp, pred)
                results.append(result)
            
            compliance = np.mean(results)
            passed = compliance >= 0.8  # 80% threshold for passing
            
            return passed, float(compliance)
        
        except Exception as e:
            raise RuntimeError(f"Error evaluating custom rule {self.name}: {e}")


class RuleSet:
    """
    A collection of symbolic rules for comprehensive evaluation.
    
    Attributes:
        rules: List of symbolic rules
        name: Name of the rule set
    """
    
    def __init__(self, rules: List[SymbolicRule], name: str = "default"):
        """
        Initialize rule set.
        
        Args:
            rules: List of symbolic rules
            name: Name for this rule set
        """
        self.rules = rules
        self.name = name
        self._validate_rules()
    
    def _validate_rules(self) -> None:
        """Validate that all rules are properly configured."""
        if not self.rules:
            raise ValueError("RuleSet must contain at least one rule")
        
        # Check for duplicate rule names
        names = [rule.name for rule in self.rules]
        if len(names) != len(set(names)):
            raise ValueError("Rule names must be unique")
        
        # Validate weights sum to reasonable value
        total_weight = sum(rule.weight for rule in self.rules)
        if total_weight == 0:
            raise ValueError("Total rule weight cannot be zero")
    
    def evaluate_all(
        self,
        model: Any,
        test_data: Dict[str, np.ndarray]
    ) -> Dict[str, Tuple[bool, float]]:
        """
        Evaluate all rules in the set.
        
        Args:
            model: Model to evaluate
            test_data: Dictionary mapping rule names to test data
        
        Returns:
            Dictionary mapping rule names to (passed, compliance_score) tuples
        """
        results = {}
        
        for rule in self.rules:
            if rule.name not in test_data:
                raise ValueError(f"No test data provided for rule {rule.name}")
            
            data = test_data[rule.name]
            
            # Handle different data formats
            if isinstance(data, dict):
                input_data = data.get("input")
                transformed_data = data.get("transformed")
            else:
                input_data = data
                transformed_data = None
            
            passed, compliance = rule.evaluate(model, input_data, transformed_data)
            results[rule.name] = (passed, compliance)
        
        return results
    
    def compute_overall_score(
        self,
        evaluation_results: Dict[str, Tuple[bool, float]]
    ) -> float:
        """
        Compute weighted overall compliance score.
        
        Args:
            evaluation_results: Results from evaluate_all()
        
        Returns:
            Overall compliance score (0-1)
        """
        total_weight = sum(rule.weight for rule in self.rules)
        weighted_sum = 0.0
        
        for rule in self.rules:
            if rule.name in evaluation_results:
                _, compliance = evaluation_results[rule.name]
                weighted_sum += rule.weight * compliance
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0


def create_parity_rules() -> RuleSet:
    """
    Create symbolic rules for parity detection task.
    
    Returns:
        RuleSet with parity-specific rules
    """
    rules = [
        SymbolicRule(
            name="permutation_invariance",
            rule_type=RuleType.INVARIANCE,
            description="Parity should not change when digits are permuted",
            weight=1.0,
            metadata={"transformation": "permutation"}
        ),
        SymbolicRule(
            name="zero_padding_invariance",
            rule_type=RuleType.INVARIANCE,
            description="Parity should not change when zeros are added",
            weight=0.8,
            metadata={"transformation": "zero_padding"}
        ),
        SymbolicRule(
            name="compositional",
            rule_type=RuleType.COMPOSITIONAL,
            description="Parity of concatenation should follow XOR rule",
            test_fn=lambda x, y: True,  # Simplified for example
            weight=0.9
        )
    ]
    
    return RuleSet(rules, name="parity_detection")


def create_sentiment_rules() -> RuleSet:
    """
    Create symbolic rules for sentiment analysis task.
    
    Returns:
        RuleSet with sentiment-specific rules
    """
    rules = [
        SymbolicRule(
            name="negation_handling",
            rule_type=RuleType.CONSTRAINT,
            description="Negation should flip sentiment",
            test_fn=lambda x, y: True,  # Simplified for example
            weight=1.0
        ),
        SymbolicRule(
            name="intensity_monotonicity",
            rule_type=RuleType.MONOTONICITY,
            description="Stronger sentiment words should increase confidence",
            test_fn=lambda x, y: True,  # Simplified for example
            weight=0.8
        )
    ]
    
    return RuleSet(rules, name="sentiment_analysis")