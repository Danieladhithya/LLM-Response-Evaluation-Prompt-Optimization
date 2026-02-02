"""Base evaluator class for all evaluation metrics."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import pandas as pd
from dataclasses import dataclass
from datetime import datetime


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    
    score: float
    metric_name: str
    details: Dict[str, Any]
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "score": self.score,
            "metric_name": self.metric_name,
            "details": self.details,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata or {},
        }


class BaseEvaluator(ABC):
    """Abstract base class for all evaluators."""
    
    def __init__(self, name: str, weight: float = 1.0):
        """
        Initialize evaluator.
        
        Args:
            name: Name of the evaluator
            weight: Weight for this metric in overall scoring (default: 1.0)
        """
        self.name = name
        self.weight = weight
        self.results: List[EvaluationResult] = []
    
    @abstractmethod
    def evaluate(
        self,
        response: str,
        reference: Optional[str] = None,
        context: Optional[str] = None,
        **kwargs
    ) -> EvaluationResult:
        """
        Evaluate a single response.
        
        Args:
            response: The LLM response to evaluate
            reference: Optional reference/ground truth response
            context: Optional context or prompt used
            **kwargs: Additional evaluator-specific parameters
            
        Returns:
            EvaluationResult object with score and details
        """
        pass
    
    def evaluate_batch(
        self,
        responses: List[str],
        references: Optional[List[str]] = None,
        contexts: Optional[List[str]] = None,
        **kwargs
    ) -> List[EvaluationResult]:
        """
        Evaluate multiple responses.
        
        Args:
            responses: List of LLM responses
            references: Optional list of reference responses
            contexts: Optional list of contexts/prompts
            **kwargs: Additional parameters
            
        Returns:
            List of EvaluationResult objects
        """
        results = []
        
        for i, response in enumerate(responses):
            ref = references[i] if references else None
            ctx = contexts[i] if contexts else None
            
            result = self.evaluate(response, ref, ctx, **kwargs)
            results.append(result)
            self.results.append(result)
        
        return results
    
    def get_average_score(self) -> float:
        """Calculate average score across all evaluations."""
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)
    
    def get_statistics(self) -> Dict[str, float]:
        """Get statistical summary of all evaluations."""
        if not self.results:
            return {}
        
        scores = [r.score for r in self.results]
        df = pd.Series(scores)
        
        return {
            "mean": df.mean(),
            "median": df.median(),
            "std": df.std(),
            "min": df.min(),
            "max": df.max(),
            "count": len(scores),
        }
    
    def export_results(self, filepath: str) -> None:
        """Export results to CSV file."""
        if not self.results:
            print("No results to export")
            return
        
        data = [r.to_dict() for r in self.results]
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        print(f"Results exported to {filepath}")
    
    def clear_results(self) -> None:
        """Clear all stored results."""
        self.results = []
