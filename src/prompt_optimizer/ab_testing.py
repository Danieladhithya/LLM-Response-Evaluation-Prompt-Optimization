"""A/B testing framework for prompt optimization."""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from scipy import stats
import pandas as pd


@dataclass
class PromptVariant:
    """Represents a prompt variant for A/B testing."""
    
    name: str
    prompt: str
    results: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_result(self, score: float) -> None:
        """Add a result score."""
        self.results.append(score)
    
    def get_mean_score(self) -> float:
        """Get mean score."""
        return np.mean(self.results) if self.results else 0.0
    
    def get_std(self) -> float:
        """Get standard deviation."""
        return np.std(self.results) if self.results else 0.0
    
    def get_sample_size(self) -> int:
        """Get number of results."""
        return len(self.results)


class ABTester:
    """A/B testing framework for comparing prompt variants."""
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize A/B tester.
        
        Args:
            significance_level: Statistical significance level (default: 0.05)
        """
        self.significance_level = significance_level
        self.variants: Dict[str, PromptVariant] = {}
        self.test_history: List[Dict[str, Any]] = []
    
    def add_variant(self, name: str, prompt: str, metadata: Optional[Dict] = None) -> None:
        """
        Add a prompt variant to test.
        
        Args:
            name: Variant name
            prompt: Prompt text
            metadata: Optional metadata
        """
        self.variants[name] = PromptVariant(
            name=name,
            prompt=prompt,
            metadata=metadata or {}
        )
    
    def record_result(self, variant_name: str, score: float) -> None:
        """
        Record a result for a variant.
        
        Args:
            variant_name: Name of the variant
            score: Evaluation score
        """
        if variant_name not in self.variants:
            raise ValueError(f"Variant {variant_name} not found")
        
        self.variants[variant_name].add_result(score)
    
    def compare_variants(
        self,
        variant_a: str,
        variant_b: str
    ) -> Dict[str, Any]:
        """
        Compare two variants using t-test.
        
        Args:
            variant_a: Name of first variant
            variant_b: Name of second variant
            
        Returns:
            Dictionary with comparison results
        """
        if variant_a not in self.variants or variant_b not in self.variants:
            raise ValueError("One or both variants not found")
        
        var_a = self.variants[variant_a]
        var_b = self.variants[variant_b]
        
        if not var_a.results or not var_b.results:
            raise ValueError("Both variants need results to compare")
        
        # Perform t-test
        t_stat, p_value = stats.ttest_ind(var_a.results, var_b.results)
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt(
            ((len(var_a.results) - 1) * var_a.get_std()**2 +
             (len(var_b.results) - 1) * var_b.get_std()**2) /
            (len(var_a.results) + len(var_b.results) - 2)
        )
        
        cohens_d = (var_a.get_mean_score() - var_b.get_mean_score()) / pooled_std if pooled_std > 0 else 0
        
        # Determine winner
        is_significant = p_value < self.significance_level
        winner = None
        
        if is_significant:
            if var_a.get_mean_score() > var_b.get_mean_score():
                winner = variant_a
            else:
                winner = variant_b
        
        # Calculate improvement percentage
        improvement = (
            (var_a.get_mean_score() - var_b.get_mean_score()) / var_b.get_mean_score() * 100
            if var_b.get_mean_score() > 0 else 0
        )
        
        result = {
            "variant_a": {
                "name": variant_a,
                "mean": var_a.get_mean_score(),
                "std": var_a.get_std(),
                "n": var_a.get_sample_size(),
            },
            "variant_b": {
                "name": variant_b,
                "mean": var_b.get_mean_score(),
                "std": var_b.get_std(),
                "n": var_b.get_sample_size(),
            },
            "t_statistic": t_stat,
            "p_value": p_value,
            "cohens_d": cohens_d,
            "is_significant": is_significant,
            "winner": winner,
            "improvement_percentage": improvement,
            "timestamp": datetime.now().isoformat(),
        }
        
        self.test_history.append(result)
        return result
    
    def find_best_variant(self) -> Tuple[str, PromptVariant]:
        """
        Find the best performing variant.
        
        Returns:
            Tuple of (name, variant) for best performer
        """
        if not self.variants:
            raise ValueError("No variants to compare")
        
        best_name = max(
            self.variants.keys(),
            key=lambda k: self.variants[k].get_mean_score()
        )
        
        return best_name, self.variants[best_name]
    
    def get_summary(self) -> pd.DataFrame:
        """
        Get summary of all variants.
        
        Returns:
            DataFrame with variant statistics
        """
        data = []
        
        for name, variant in self.variants.items():
            data.append({
                "variant": name,
                "mean_score": variant.get_mean_score(),
                "std": variant.get_std(),
                "sample_size": variant.get_sample_size(),
                "min": min(variant.results) if variant.results else 0,
                "max": max(variant.results) if variant.results else 0,
            })
        
        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values("mean_score", ascending=False)
        
        return df
    
    def calculate_sample_size(
        self,
        effect_size: float = 0.2,
        power: float = 0.8
    ) -> int:
        """
        Calculate required sample size for A/B test.
        
        Args:
            effect_size: Expected effect size (Cohen's d)
            power: Statistical power (default: 0.8)
            
        Returns:
            Required sample size per variant
        """
        # Using power analysis
        alpha = self.significance_level
        
        # Approximate formula for sample size
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)
        
        n = 2 * ((z_alpha + z_beta) / effect_size) ** 2
        
        return int(np.ceil(n))
    
    def export_results(self, filepath: str) -> None:
        """Export test history to CSV."""
        if not self.test_history:
            print("No test history to export")
            return
        
        df = pd.DataFrame(self.test_history)
        df.to_csv(filepath, index=False)
        print(f"Results exported to {filepath}")
