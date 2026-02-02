"""Accuracy evaluation metrics for LLM responses."""

import numpy as np
from typing import Optional, Dict, Any
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

from .base_evaluator import BaseEvaluator, EvaluationResult


class AccuracyEvaluator(BaseEvaluator):
    """Evaluates accuracy of LLM responses using multiple metrics."""
    
    def __init__(
        self,
        weight: float = 1.0,
        use_semantic: bool = True,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize accuracy evaluator.
        
        Args:
            weight: Weight for this metric
            use_semantic: Whether to use semantic similarity (requires model)
            model_name: Sentence transformer model name
        """
        super().__init__("accuracy", weight)
        self.use_semantic = use_semantic
        
        if use_semantic:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception as e:
                print(f"Warning: Could not load semantic model: {e}")
                self.use_semantic = False
                self.model = None
        else:
            self.model = None
    
    def evaluate(
        self,
        response: str,
        reference: Optional[str] = None,
        context: Optional[str] = None,
        **kwargs
    ) -> EvaluationResult:
        """
        Evaluate response accuracy.
        
        Args:
            response: LLM response to evaluate
            reference: Ground truth reference response
            context: Optional context
            
        Returns:
            EvaluationResult with accuracy score
        """
        if not reference:
            raise ValueError("Reference response required for accuracy evaluation")
        
        details = {}
        scores = []
        
        # Exact match score
        exact_match = self._exact_match(response, reference)
        details["exact_match"] = exact_match
        scores.append(exact_match)
        
        # Token overlap (F1)
        f1_score = self._token_f1(response, reference)
        details["f1_score"] = f1_score
        scores.append(f1_score)
        
        # Semantic similarity
        if self.use_semantic and self.model:
            semantic_sim = self._semantic_similarity(response, reference)
            details["semantic_similarity"] = semantic_sim
            scores.append(semantic_sim * 2)  # Weight semantic more heavily
        
        # Character-level similarity
        char_sim = self._character_similarity(response, reference)
        details["character_similarity"] = char_sim
        scores.append(char_sim)
        
        # Calculate weighted average
        overall_score = np.mean(scores)
        details["component_scores"] = {
            "exact_match": exact_match,
            "f1": f1_score,
            "semantic": details.get("semantic_similarity", 0),
            "character": char_sim,
        }
        
        return EvaluationResult(
            score=overall_score,
            metric_name=self.name,
            details=details,
            timestamp=datetime.now(),
        )
    
    def _exact_match(self, response: str, reference: str) -> float:
        """Check for exact match (case-insensitive, whitespace normalized)."""
        resp_normalized = " ".join(response.lower().split())
        ref_normalized = " ".join(reference.lower().split())
        return 1.0 if resp_normalized == ref_normalized else 0.0
    
    def _token_f1(self, response: str, reference: str) -> float:
        """Calculate token-level F1 score."""
        resp_tokens = set(self._tokenize(response.lower()))
        ref_tokens = set(self._tokenize(reference.lower()))
        
        if not resp_tokens or not ref_tokens:
            return 0.0
        
        common = resp_tokens & ref_tokens
        
        if not common:
            return 0.0
        
        precision = len(common) / len(resp_tokens)
        recall = len(common) / len(ref_tokens)
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    def _semantic_similarity(self, response: str, reference: str) -> float:
        """Calculate semantic similarity using sentence embeddings."""
        if not self.model:
            return 0.0
        
        try:
            embeddings = self.model.encode([response, reference])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
        except Exception as e:
            print(f"Error calculating semantic similarity: {e}")
            return 0.0
    
    def _character_similarity(self, response: str, reference: str) -> float:
        """Calculate character-level similarity (Levenshtein-based)."""
        # Simple character overlap ratio
        resp_chars = set(response.lower())
        ref_chars = set(reference.lower())
        
        if not resp_chars or not ref_chars:
            return 0.0
        
        common = resp_chars & ref_chars
        union = resp_chars | ref_chars
        
        return len(common) / len(union)
    
    def _tokenize(self, text: str) -> list:
        """Simple tokenization."""
        # Split on whitespace and punctuation
        tokens = re.findall(r'\w+', text)
        return tokens
