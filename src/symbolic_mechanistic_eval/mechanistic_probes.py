"""
Mechanistic interpretability probes for analyzing internal model representations.

This module provides tools for inspecting what features and computations
models actually learn, beyond just their input-output behavior.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


@dataclass
class ProbeResult:
    """
    Result from probing a model's internal representations.
    
    Attributes:
        feature_name: Name of the probed feature
        usage_score: How much the model uses this feature (0-1)
        layer_name: Which layer was probed
        probe_accuracy: Accuracy of the linear probe
        metadata: Additional probe-specific information
    """
    
    feature_name: str
    usage_score: float
    layer_name: str
    probe_accuracy: float
    metadata: Dict[str, Any]


class MechanisticProbe:
    """
    Probe for analyzing internal representations of a model.
    
    This class uses linear probes to test whether specific features
    are represented in a model's hidden layers.
    """
    
    def __init__(
        self,
        model: Any,
        layer_name: str,
        extract_fn: Optional[callable] = None
    ):
        """
        Initialize mechanistic probe.
        
        Args:
            model: Model to probe
            layer_name: Name of layer to extract representations from
            extract_fn: Custom function to extract representations
        """
        self.model = model
        self.layer_name = layer_name
        self.extract_fn = extract_fn or self._default_extract
    
    def _default_extract(self, inputs: np.ndarray) -> np.ndarray:
        """
        Default representation extraction.
        
        Args:
            inputs: Input data
        
        Returns:
            Hidden representations
        """
        # This is a simplified version - real implementation would
        # hook into the model's internal layers
        if hasattr(self.model, 'extract_features'):
            return self.model.extract_features(inputs, self.layer_name)
        else:
            # Fallback: use model predictions as proxy
            return self.model.predict(inputs).reshape(-1, 1)
    
    def test_feature_usage(
        self,
        test_data: np.ndarray,
        feature_labels: np.ndarray,
        feature_name: str
    ) -> ProbeResult:
        """
        Test if a specific feature is represented in the model.
        
        Args:
            test_data: Input data
            feature_labels: Ground truth labels for the feature
            feature_name: Name of the feature being tested
        
        Returns:
            ProbeResult with usage score and metadata
        """
        try:
            # Extract representations
            representations = self.extract_fn(test_data)
            
            # Train linear probe
            probe = LogisticRegression(max_iter=1000, random_state=42)
            
            # Split data for probe training/testing
            split_idx = int(0.7 * len(representations))
            X_train, X_test = representations[:split_idx], representations[split_idx:]
            y_train, y_test = feature_labels[:split_idx], feature_labels[split_idx:]
            
            probe.fit(X_train, y_train)
            predictions = probe.predict(X_test)
            
            # Compute metrics
            probe_accuracy = accuracy_score(y_test, predictions)
            
            # Usage score: how well we can linearly decode the feature
            # High accuracy means the feature is linearly represented
            usage_score = probe_accuracy
            
            return ProbeResult(
                feature_name=feature_name,
                usage_score=usage_score,
                layer_name=self.layer_name,
                probe_accuracy=probe_accuracy,
                metadata={
                    "train_size": len(X_train),
                    "test_size": len(X_test),
                    "baseline_accuracy": np.mean(y_test)  # Majority class baseline
                }
            )
        
        except Exception as e:
            raise RuntimeError(f"Error probing feature {feature_name}: {e}")
    
    def test_multiple_features(
        self,
        test_data: np.ndarray,
        feature_dict: Dict[str, np.ndarray]
    ) -> Dict[str, ProbeResult]:
        """
        Test multiple features simultaneously.
        
        Args:
            test_data: Input data
            feature_dict: Dictionary mapping feature names to labels
        
        Returns:
            Dictionary mapping feature names to ProbeResults
        """
        results = {}
        
        for feature_name, feature_labels in feature_dict.items():
            result = self.test_feature_usage(test_data, feature_labels, feature_name)
            results[feature_name] = result
        
        return results
    
    def compare_expected_vs_spurious(
        self,
        test_data: np.ndarray,
        expected_features: Dict[str, np.ndarray],
        spurious_features: Dict[str, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Compare usage of expected vs spurious features.
        
        Args:
            test_data: Input data
            expected_features: Features the model should use
            spurious_features: Features the model should not use
        
        Returns:
            Analysis comparing expected and spurious feature usage
        """
        expected_results = self.test_multiple_features(test_data, expected_features)
        spurious_results = self.test_multiple_features(test_data, spurious_features)
        
        # Compute aggregate scores
        expected_avg = np.mean([r.usage_score for r in expected_results.values()])
        spurious_avg = np.mean([r.usage_score for r in spurious_results.values()])
        
        # Determine if model relies on shortcuts
        shortcut_detected = spurious_avg > 0.5  # Threshold for concern
        
        return {
            "expected_results": expected_results,
            "spurious_results": spurious_results,
            "expected_avg_usage": expected_avg,
            "spurious_avg_usage": spurious_avg,
            "shortcut_detected": shortcut_detected,
            "usage_ratio": expected_avg / (spurious_avg + 1e-6)  # Higher is better
        }


class MultiLayerProbe:
    """
    Probe multiple layers to analyze feature evolution.
    
    This class helps understand how features are processed
    across different layers of a model.
    """
    
    def __init__(
        self,
        model: Any,
        layer_names: List[str],
        extract_fn: Optional[callable] = None
    ):
        """
        Initialize multi-layer probe.
        
        Args:
            model: Model to probe
            layer_names: List of layer names to probe
            extract_fn: Custom function to extract representations
        """
        self.model = model
        self.layer_names = layer_names
        self.probes = [
            MechanisticProbe(model, layer, extract_fn)
            for layer in layer_names
        ]
    
    def analyze_feature_evolution(
        self,
        test_data: np.ndarray,
        feature_labels: np.ndarray,
        feature_name: str
    ) -> Dict[str, ProbeResult]:
        """
        Analyze how a feature evolves across layers.
        
        Args:
            test_data: Input data
            feature_labels: Ground truth labels for the feature
            feature_name: Name of the feature
        
        Returns:
            Dictionary mapping layer names to ProbeResults
        """
        results = {}
        
        for probe in self.probes:
            result = probe.test_feature_usage(test_data, feature_labels, feature_name)
            results[probe.layer_name] = result
        
        return results
    
    def find_feature_emergence(
        self,
        test_data: np.ndarray,
        feature_labels: np.ndarray,
        feature_name: str,
        threshold: float = 0.7
    ) -> Optional[str]:
        """
        Find the first layer where a feature emerges.
        
        Args:
            test_data: Input data
            feature_labels: Ground truth labels for the feature
            feature_name: Name of the feature
            threshold: Usage score threshold for "emergence"
        
        Returns:
            Name of first layer where feature emerges, or None
        """
        evolution = self.analyze_feature_evolution(
            test_data, feature_labels, feature_name
        )
        
        for layer_name in self.layer_names:
            if evolution[layer_name].usage_score >= threshold:
                return layer_name
        
        return None


def create_feature_labels(
    inputs: np.ndarray,
    feature_fn: callable
) -> np.ndarray:
    """
    Create ground truth labels for a feature.
    
    Args:
        inputs: Input data
        feature_fn: Function that extracts feature from input
    
    Returns:
        Array of feature labels
    """
    try:
        labels = np.array([feature_fn(x) for x in inputs])
        return labels
    except Exception as e:
        raise ValueError(f"Error creating feature labels: {e}")