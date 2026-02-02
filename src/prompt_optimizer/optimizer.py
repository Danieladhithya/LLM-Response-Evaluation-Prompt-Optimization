"""Prompt optimization engine."""

import numpy as np
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import pandas as pd

from .templates import PromptTemplate, PromptLibrary
from .ab_testing import ABTester


@dataclass
class OptimizationResult:
    """Result of prompt optimization."""
    
    original_prompt: str
    optimized_prompt: str
    original_score: float
    optimized_score: float
    improvement_percentage: float
    iterations: int
    optimization_history: List[Dict[str, Any]]


class PromptOptimizer:
    """Automated prompt optimization engine."""
    
    def __init__(
        self,
        evaluator: Optional[Callable] = None,
        library: Optional[PromptLibrary] = None
    ):
        """
        Initialize prompt optimizer.
        
        Args:
            evaluator: Function to evaluate prompts (takes prompt, returns score)
            library: Prompt library for templates
        """
        self.evaluator = evaluator
        self.library = library or PromptLibrary()
        self.optimization_history: List[OptimizationResult] = []
    
    def optimize(
        self,
        initial_prompt: str,
        test_data: List[Dict[str, Any]],
        max_iterations: int = 10,
        improvement_threshold: float = 0.05
    ) -> OptimizationResult:
        """
        Optimize a prompt through iterative refinement.
        
        Args:
            initial_prompt: Starting prompt
            test_data: List of test cases with inputs and expected outputs
            max_iterations: Maximum optimization iterations
            improvement_threshold: Minimum improvement to continue
            
        Returns:
            OptimizationResult with optimization details
        """
        if not self.evaluator:
            raise ValueError("Evaluator function required for optimization")
        
        current_prompt = initial_prompt
        current_score = self._evaluate_prompt(current_prompt, test_data)
        
        history = [{
            "iteration": 0,
            "prompt": current_prompt,
            "score": current_score,
            "strategy": "initial"
        }]
        
        for iteration in range(1, max_iterations + 1):
            # Generate candidate prompts using different strategies
            candidates = self._generate_candidates(current_prompt, iteration)
            
            # Evaluate all candidates
            best_candidate = None
            best_score = current_score
            best_strategy = None
            
            for candidate, strategy in candidates:
                score = self._evaluate_prompt(candidate, test_data)
                
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
                    best_strategy = strategy
            
            # Check if we found an improvement
            if best_candidate is None:
                print(f"No improvement found at iteration {iteration}")
                break
            
            improvement = (best_score - current_score) / current_score
            
            history.append({
                "iteration": iteration,
                "prompt": best_candidate,
                "score": best_score,
                "strategy": best_strategy,
                "improvement": improvement
            })
            
            # Update current best
            current_prompt = best_candidate
            current_score = best_score
            
            # Check if improvement is below threshold
            if improvement < improvement_threshold:
                print(f"Improvement below threshold at iteration {iteration}")
                break
        
        # Calculate final results
        original_score = history[0]["score"]
        final_score = history[-1]["score"]
        improvement_pct = ((final_score - original_score) / original_score) * 100
        
        result = OptimizationResult(
            original_prompt=initial_prompt,
            optimized_prompt=current_prompt,
            original_score=original_score,
            optimized_score=final_score,
            improvement_percentage=improvement_pct,
            iterations=len(history) - 1,
            optimization_history=history
        )
        
        self.optimization_history.append(result)
        return result
    
    def _evaluate_prompt(
        self,
        prompt: str,
        test_data: List[Dict[str, Any]]
    ) -> float:
        """Evaluate a prompt on test data."""
        scores = []
        
        for test_case in test_data:
            score = self.evaluator(prompt, test_case)
            scores.append(score)
        
        return np.mean(scores)
    
    def _generate_candidates(
        self,
        prompt: str,
        iteration: int
    ) -> List[tuple]:
        """
        Generate candidate prompts using various strategies.
        
        Returns:
            List of (candidate_prompt, strategy_name) tuples
        """
        candidates = []
        
        # Strategy 1: Add clarity instructions
        clarity_variants = [
            f"{prompt}\n\nPlease provide a clear and concise answer.",
            f"{prompt}\n\nBe specific and accurate in your response.",
            f"Please answer the following carefully:\n\n{prompt}",
        ]
        for variant in clarity_variants:
            candidates.append((variant, "clarity"))
        
        # Strategy 2: Add structure
        structure_variants = [
            f"{prompt}\n\nProvide your answer in a structured format.",
            f"{prompt}\n\nLet's approach this step by step.",
        ]
        for variant in structure_variants:
            candidates.append((variant, "structure"))
        
        # Strategy 3: Add constraints
        constraint_variants = [
            f"{prompt}\n\nKeep your answer factual and grounded.",
            f"{prompt}\n\nOnly include information you are certain about.",
        ]
        for variant in constraint_variants:
            candidates.append((variant, "constraints"))
        
        # Strategy 4: Rephrase
        if iteration > 3:
            rephrase_variants = [
                prompt.replace("Answer", "Respond to"),
                prompt.replace("question", "query"),
            ]
            for variant in rephrase_variants:
                if variant != prompt:
                    candidates.append((variant, "rephrase"))
        
        return candidates
    
    def compare_prompts(
        self,
        prompts: List[str],
        test_data: List[Dict[str, Any]],
        names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Compare multiple prompts.
        
        Args:
            prompts: List of prompts to compare
            test_data: Test data for evaluation
            names: Optional names for prompts
            
        Returns:
            DataFrame with comparison results
        """
        if not self.evaluator:
            raise ValueError("Evaluator function required")
        
        if names is None:
            names = [f"Prompt_{i+1}" for i in range(len(prompts))]
        
        results = []
        
        for name, prompt in zip(names, prompts):
            score = self._evaluate_prompt(prompt, test_data)
            results.append({
                "name": name,
                "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
                "score": score,
            })
        
        df = pd.DataFrame(results)
        df = df.sort_values("score", ascending=False)
        
        return df
    
    def get_best_practices(self) -> List[str]:
        """Get prompt engineering best practices."""
        return [
            "Be specific and clear in your instructions",
            "Provide examples when possible",
            "Use structured formats for complex tasks",
            "Add constraints to reduce hallucinations",
            "Request step-by-step reasoning for complex problems",
            "Specify the desired output format",
            "Include context and background information",
            "Use positive instructions (do X) rather than negative (don't do Y)",
            "Test prompts on diverse examples",
            "Iterate and refine based on results",
        ]
