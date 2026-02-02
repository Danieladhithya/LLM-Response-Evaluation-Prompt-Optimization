"""Unit tests for evaluators."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluators import AccuracyEvaluator, RelevanceEvaluator, HallucinationDetector


class TestAccuracyEvaluator:
    """Tests for AccuracyEvaluator."""
    
    def test_exact_match(self):
        """Test exact match scoring."""
        evaluator = AccuracyEvaluator(use_semantic=False)
        
        result = evaluator.evaluate(
            response="Paris is the capital of France.",
            reference="Paris is the capital of France."
        )
        
        assert result.score > 0.8
        assert result.details["exact_match"] == 1.0
    
    def test_partial_match(self):
        """Test partial match scoring."""
        evaluator = AccuracyEvaluator(use_semantic=False)
        
        result = evaluator.evaluate(
            response="Paris is the capital.",
            reference="Paris is the capital of France."
        )
        
        assert 0.3 < result.score < 0.9
        assert result.details["exact_match"] == 0.0
    
    def test_batch_evaluation(self):
        """Test batch evaluation."""
        evaluator = AccuracyEvaluator(use_semantic=False)
        
        responses = ["Answer 1", "Answer 2", "Answer 3"]
        references = ["Answer 1", "Answer 2", "Answer 3"]
        
        results = evaluator.evaluate_batch(responses, references)
        
        assert len(results) == 3
        assert all(r.score > 0.8 for r in results)


class TestRelevanceEvaluator:
    """Tests for RelevanceEvaluator."""
    
    def test_relevant_response(self):
        """Test relevant response scoring."""
        evaluator = RelevanceEvaluator()
        
        result = evaluator.evaluate(
            response="Python is a programming language created by Guido van Rossum.",
            context="Who created Python?"
        )
        
        assert result.score > 0.5
    
    def test_irrelevant_response(self):
        """Test irrelevant response scoring."""
        evaluator = RelevanceEvaluator()
        
        result = evaluator.evaluate(
            response="The weather is nice today.",
            context="What is Python?"
        )
        
        assert result.score < 0.7


class TestHallucinationDetector:
    """Tests for HallucinationDetector."""
    
    def test_no_hallucination(self):
        """Test response without hallucination."""
        detector = HallucinationDetector()
        
        result = detector.evaluate(
            response="Paris is the capital of France.",
            context="Paris is the capital of France."
        )
        
        assert result.score > 0.6
        assert result.details["hallucination_rate"] < 0.4
    
    def test_with_hallucination(self):
        """Test response with hallucination."""
        detector = HallucinationDetector()
        
        result = detector.evaluate(
            response="Paris is the capital of France and was founded in 1850.",
            context="Paris is the capital of France."
        )
        
        # Should detect some level of hallucination
        assert result.details["hallucination_rate"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
