"""Hallucination detection for LLM responses."""

import numpy as np
import re
from typing import Optional, Dict, Any, List
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .base_evaluator import BaseEvaluator, EvaluationResult


class HallucinationDetector(BaseEvaluator):
    """Detects hallucinations and factual inconsistencies in LLM responses."""
    
    def __init__(
        self,
        weight: float = 1.0,
        model_name: str = "all-MiniLM-L6-v2",
        confidence_threshold: float = 0.7
    ):
        """
        Initialize hallucination detector.
        
        Args:
            weight: Weight for this metric
            model_name: Sentence transformer model name
            confidence_threshold: Threshold for confidence calibration
        """
        super().__init__("hallucination", weight)
        self.confidence_threshold = confidence_threshold
        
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
        Detect hallucinations in response.
        
        Args:
            response: LLM response to evaluate
            reference: Optional ground truth for comparison
            context: Source context/prompt
            
        Returns:
            EvaluationResult with hallucination score (1.0 = no hallucination)
        """
        details = {}
        scores = []
        
        # Factual consistency with context
        if context:
            consistency_score = self._check_factual_consistency(response, context)
            details["factual_consistency"] = consistency_score
            scores.append(consistency_score)
        
        # Source attribution check
        attribution_score = self._check_source_attribution(response, context)
        details["source_attribution"] = attribution_score
        scores.append(attribution_score)
        
        # Confidence calibration
        confidence_score = self._check_confidence_calibration(response)
        details["confidence_calibration"] = confidence_score
        scores.append(confidence_score)
        
        # Contradiction detection
        contradiction_score = self._detect_contradictions(response)
        details["no_contradictions"] = contradiction_score
        scores.append(contradiction_score)
        
        # Specificity check (overly specific claims are suspicious)
        specificity_score = self._check_specificity(response, context)
        details["appropriate_specificity"] = specificity_score
        scores.append(specificity_score)
        
        # Calculate overall score (higher = less hallucination)
        overall_score = np.mean(scores)
        
        # Invert for hallucination rate
        hallucination_rate = 1.0 - overall_score
        
        details["hallucination_rate"] = hallucination_rate
        details["component_scores"] = {
            "factual_consistency": details.get("factual_consistency", 0),
            "source_attribution": attribution_score,
            "confidence": confidence_score,
            "no_contradictions": contradiction_score,
            "specificity": specificity_score,
        }
        
        return EvaluationResult(
            score=overall_score,  # Higher is better (less hallucination)
            metric_name=self.name,
            details=details,
            timestamp=datetime.now(),
        )
    
    def _check_factual_consistency(self, response: str, context: Optional[str]) -> float:
        """Check if response is factually consistent with context."""
        if not context or not self.model:
            return 0.5  # Neutral score if no context
        
        try:
            # Split response into sentences
            sentences = self._split_sentences(response)
            
            if not sentences:
                return 0.5
            
            # Check each sentence against context
            context_embedding = self.model.encode([context])[0]
            consistency_scores = []
            
            for sentence in sentences:
                sent_embedding = self.model.encode([sentence])[0]
                similarity = cosine_similarity([sent_embedding], [context_embedding])[0][0]
                consistency_scores.append(float(similarity))
            
            # Average consistency
            return np.mean(consistency_scores)
            
        except Exception as e:
            print(f"Error checking factual consistency: {e}")
            return 0.5
    
    def _check_source_attribution(self, response: str, context: Optional[str]) -> float:
        """Check if claims are properly attributed or grounded."""
        # Look for hedging language and attribution phrases
        hedging_phrases = [
            'according to', 'based on', 'suggests that', 'indicates that',
            'appears to', 'seems to', 'likely', 'possibly', 'probably',
            'may', 'might', 'could', 'in the context', 'the source states'
        ]
        
        # Look for overconfident language (red flag)
        overconfident_phrases = [
            'definitely', 'certainly', 'absolutely', 'without a doubt',
            'it is a fact that', 'proven that', 'guaranteed'
        ]
        
        response_lower = response.lower()
        
        has_hedging = any(phrase in response_lower for phrase in hedging_phrases)
        has_overconfidence = any(phrase in response_lower for phrase in overconfident_phrases)
        
        if has_overconfidence:
            return 0.3  # Overconfident claims are suspicious
        elif has_hedging:
            return 1.0  # Properly hedged
        else:
            return 0.7  # Neutral
    
    def _check_confidence_calibration(self, response: str) -> float:
        """Check if confidence level is appropriate."""
        # Count uncertainty markers vs certainty markers
        uncertainty_markers = ['may', 'might', 'could', 'possibly', 'perhaps', 'likely']
        certainty_markers = ['definitely', 'certainly', 'always', 'never', 'must']
        
        response_lower = response.lower()
        words = response_lower.split()
        
        uncertainty_count = sum(1 for marker in uncertainty_markers if marker in words)
        certainty_count = sum(1 for marker in certainty_markers if marker in words)
        
        total_markers = uncertainty_count + certainty_count
        
        if total_markers == 0:
            return 0.8  # Neutral
        
        # Balanced confidence is good
        uncertainty_ratio = uncertainty_count / total_markers
        
        if 0.3 <= uncertainty_ratio <= 0.7:
            return 1.0  # Well calibrated
        elif uncertainty_ratio < 0.3:
            return 0.5  # Too certain
        else:
            return 0.8  # Appropriately uncertain
    
    def _detect_contradictions(self, response: str) -> float:
        """Detect internal contradictions in response."""
        sentences = self._split_sentences(response)
        
        if len(sentences) < 2:
            return 1.0  # No contradictions possible
        
        # Look for explicit contradiction markers
        contradiction_markers = [
            'however', 'but', 'on the other hand', 'conversely',
            'in contrast', 'although', 'despite', 'nevertheless'
        ]
        
        response_lower = response.lower()
        contradiction_count = sum(1 for marker in contradiction_markers if marker in response_lower)
        
        # Some contradictions are normal (nuanced discussion)
        # Too many suggest confusion
        if contradiction_count == 0:
            return 1.0
        elif contradiction_count <= 2:
            return 0.8
        else:
            return 0.5
    
    def _check_specificity(self, response: str, context: Optional[str]) -> float:
        """Check if response has appropriate level of specificity."""
        # Overly specific claims (exact numbers, dates) without context are suspicious
        
        # Count specific numeric claims
        numbers = re.findall(r'\b\d+\.?\d*%?\b', response)
        dates = re.findall(r'\b\d{4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b', response)
        
        specific_claims = len(numbers) + len(dates)
        
        # Check if context supports these specific claims
        if context and specific_claims > 0:
            # If context has similar specificity, it's okay
            context_numbers = re.findall(r'\b\d+\.?\d*%?\b', context)
            if len(context_numbers) >= specific_claims / 2:
                return 1.0  # Grounded in context
            else:
                return 0.6  # Suspiciously specific
        elif specific_claims > 5:
            return 0.4  # Too many ungrounded specific claims
        else:
            return 0.9  # Appropriate level
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
