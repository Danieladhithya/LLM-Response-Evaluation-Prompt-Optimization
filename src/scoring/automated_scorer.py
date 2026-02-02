"""Automated scoring system for batch evaluation."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from datetime import datetime
import json

from ..evaluators import BaseEvaluator


class AutomatedScorer:
    """Automated scoring system for batch LLM evaluation."""
    
    def __init__(
        self,
        evaluators: List[BaseEvaluator],
        weights: Optional[Dict[str, float]] = None,
        parallel: bool = True,
        max_workers: int = 4
    ):
        """
        Initialize automated scorer.
        
        Args:
            evaluators: List of evaluators to use
            weights: Optional weights for each evaluator (by name)
            parallel: Whether to use parallel processing
            max_workers: Maximum number of parallel workers
        """
        self.evaluators = evaluators
        self.weights = weights or {}
        self.parallel = parallel
        self.max_workers = max_workers
        
        # Normalize weights
        self._normalize_weights()
    
    def _normalize_weights(self):
        """Normalize evaluator weights."""
        # Use evaluator weights if not specified
        for evaluator in self.evaluators:
            if evaluator.name not in self.weights:
                self.weights[evaluator.name] = evaluator.weight
        
        # Normalize to sum to 1
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}
    
    def score_batch(
        self,
        data: pd.DataFrame,
        response_col: str = "response",
        reference_col: Optional[str] = None,
        context_col: Optional[str] = None,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Score a batch of responses.
        
        Args:
            data: DataFrame with responses to evaluate
            response_col: Column name for responses
            reference_col: Optional column name for references
            context_col: Optional column name for contexts
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with scores added
        """
        results = data.copy()
        
        # Initialize score columns
        for evaluator in self.evaluators:
            results[f"{evaluator.name}_score"] = 0.0
        results["overall_score"] = 0.0
        
        # Process each row
        if self.parallel:
            results = self._score_parallel(
                results, response_col, reference_col, context_col, show_progress
            )
        else:
            results = self._score_sequential(
                results, response_col, reference_col, context_col, show_progress
            )
        
        return results
    
    def _score_sequential(
        self,
        data: pd.DataFrame,
        response_col: str,
        reference_col: Optional[str],
        context_col: Optional[str],
        show_progress: bool
    ) -> pd.DataFrame:
        """Score sequentially."""
        iterator = tqdm(data.iterrows(), total=len(data)) if show_progress else data.iterrows()
        
        for idx, row in iterator:
            response = row[response_col]
            reference = row[reference_col] if reference_col else None
            context = row[context_col] if context_col else None
            
            scores = self._evaluate_single(response, reference, context)
            
            for evaluator_name, score in scores.items():
                data.at[idx, f"{evaluator_name}_score"] = score
            
            # Calculate weighted overall score
            overall = sum(
                scores[name] * self.weights.get(name, 0)
                for name in scores
            )
            data.at[idx, "overall_score"] = overall
        
        return data
    
    def _score_parallel(
        self,
        data: pd.DataFrame,
        response_col: str,
        reference_col: Optional[str],
        context_col: Optional[str],
        show_progress: bool
    ) -> pd.DataFrame:
        """Score in parallel."""
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            
            for idx, row in data.iterrows():
                response = row[response_col]
                reference = row[reference_col] if reference_col else None
                context = row[context_col] if context_col else None
                
                future = executor.submit(self._evaluate_single, response, reference, context)
                futures[future] = idx
            
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures))
            
            for future in iterator:
                idx = futures[future]
                scores = future.result()
                
                for evaluator_name, score in scores.items():
                    data.at[idx, f"{evaluator_name}_score"] = score
                
                # Calculate weighted overall score
                overall = sum(
                    scores[name] * self.weights.get(name, 0)
                    for name in scores
                )
                data.at[idx, "overall_score"] = overall
        
        return data
    
    def _evaluate_single(
        self,
        response: str,
        reference: Optional[str],
        context: Optional[str]
    ) -> Dict[str, float]:
        """Evaluate a single response with all evaluators."""
        scores = {}
        
        for evaluator in self.evaluators:
            try:
                result = evaluator.evaluate(
                    response=response,
                    reference=reference,
                    context=context
                )
                scores[evaluator.name] = result.score
            except Exception as e:
                print(f"Error with {evaluator.name}: {e}")
                scores[evaluator.name] = 0.0
        
        return scores
    
    def get_statistics(self, scored_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Get statistical summary of scores.
        
        Args:
            scored_data: DataFrame with scores
            
        Returns:
            Dictionary with statistics
        """
        stats = {}
        
        # Overall statistics
        if "overall_score" in scored_data.columns:
            stats["overall"] = {
                "mean": scored_data["overall_score"].mean(),
                "median": scored_data["overall_score"].median(),
                "std": scored_data["overall_score"].std(),
                "min": scored_data["overall_score"].min(),
                "max": scored_data["overall_score"].max(),
            }
        
        # Per-evaluator statistics
        for evaluator in self.evaluators:
            col = f"{evaluator.name}_score"
            if col in scored_data.columns:
                stats[evaluator.name] = {
                    "mean": scored_data[col].mean(),
                    "median": scored_data[col].median(),
                    "std": scored_data[col].std(),
                    "min": scored_data[col].min(),
                    "max": scored_data[col].max(),
                }
        
        return stats
    
    def export_results(
        self,
        scored_data: pd.DataFrame,
        output_path: str,
        format: str = "csv"
    ) -> None:
        """
        Export scored results.
        
        Args:
            scored_data: DataFrame with scores
            output_path: Output file path
            format: Output format ('csv', 'json', 'excel')
        """
        if format == "csv":
            scored_data.to_csv(output_path, index=False)
        elif format == "json":
            scored_data.to_json(output_path, orient="records", indent=2)
        elif format == "excel":
            scored_data.to_excel(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Results exported to {output_path}")
