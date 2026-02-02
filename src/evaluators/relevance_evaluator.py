"""Relevance evaluation for LLM responses."""

import numpy as np
from typing import Optional, Dict, Any, List
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

from .base_evaluator import BaseEvaluator, EvaluationResult


class RelevanceEvaluator(BaseEvaluator):
    """Evaluates relevance of LLM responses to the given context/query."""
    
    def __init__(
        self,
        weight: float = 1.0,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize relevance evaluator.
        
        Args:
            weight: Weight for this metric
            model_name: Sentence transformer model name
        """
        super().__init__("relevance", weight)
        
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            self.model = None
    
    def evaluate(
        self,
        response: str,
        reference: Optional[str] = None,
        context: Optional[str] = None,
        **kwargs
    ) -> EvaluationResult:
        """
        Evaluate response relevance.
        
        Args:
            response: LLM response to evaluate
            reference: Optional reference response
            context: Context/query/prompt (required for relevance)
            
        Returns:
            EvaluationResult with relevance score
        """
        if not context:
            raise ValueError("Context required for relevance evaluation")
        
        details = {}
        scores = []
        
        # Semantic relevance to context
        if self.model:
            semantic_relevance = self._semantic_relevance(response, context)
            details["semantic_relevance"] = semantic_relevance
            scores.append(semantic_relevance)
        
        # Keyword overlap
        keyword_score = self._keyword_overlap(response, context)
        details["keyword_overlap"] = keyword_score
        scores.append(keyword_score)
        
        # Topic coherence
        coherence_score = self._topic_coherence(response, context)
        details["topic_coherence"] = coherence_score
        scores.append(coherence_score)
        
        # Response completeness (checks if response addresses the query)
        completeness = self._check_completeness(response, context)
        details["completeness"] = completeness
        scores.append(completeness)
        
        # Calculate overall relevance score
        overall_score = np.mean(scores)
        
        details["component_scores"] = {
            "semantic": details.get("semantic_relevance", 0),
            "keywords": keyword_score,
            "coherence": coherence_score,
            "completeness": completeness,
        }
        
        return EvaluationResult(
            score=overall_score,
            metric_name=self.name,
            details=details,
            timestamp=datetime.now(),
        )
    
    def _semantic_relevance(self, response: str, context: str) -> float:
        """Calculate semantic relevance using embeddings."""
        if not self.model:
            return 0.0
        
        try:
            embeddings = self.model.encode([response, context])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
        except Exception as e:
            print(f"Error calculating semantic relevance: {e}")
            return 0.0
    
    def _keyword_overlap(self, response: str, context: str) -> float:
        """Calculate keyword overlap between response and context."""
        # Extract important keywords (simple approach: nouns and verbs)
        resp_keywords = set(self._extract_keywords(response.lower()))
        ctx_keywords = set(self._extract_keywords(context.lower()))
        
        if not ctx_keywords:
            return 0.0
        
        common = resp_keywords & ctx_keywords
        
        # Jaccard similarity
        union = resp_keywords | ctx_keywords
        if not union:
            return 0.0
        
        return len(common) / len(union)
    
    def _topic_coherence(self, response: str, context: str) -> float:
        """Evaluate topic coherence between response and context."""
        # Simple approach: check if response stays on topic
        # More sophisticated: use topic modeling
        
        resp_words = set(self._extract_keywords(response.lower()))
        ctx_words = set(self._extract_keywords(context.lower()))
        
        if not ctx_words or not resp_words:
            return 0.0
        
        # Calculate what percentage of context topics are addressed
        overlap = resp_words & ctx_words
        coverage = len(overlap) / len(ctx_words)
        
        return min(coverage, 1.0)
    
    def _check_completeness(self, response: str, context: str) -> float:
        """Check if response completely addresses the query."""
        # Look for question words in context
        question_words = ['what', 'why', 'how', 'when', 'where', 'who', 'which']
        
        context_lower = context.lower()
        has_question = any(qw in context_lower for qw in question_words)
        
        if not has_question:
            # If not a question, check if response is substantive
            return 1.0 if len(response.split()) > 10 else 0.5
        
        # Check if response provides an answer (has substantive content)
        response_length = len(response.split())
        
        if response_length < 5:
            return 0.3  # Too short
        elif response_length < 15:
            return 0.6  # Moderate
        else:
            return 1.0  # Comprehensive
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text (simple tokenization)."""
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this',
            'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
        }
        
        words = re.findall(r'\w+', text.lower())
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        return keywords
