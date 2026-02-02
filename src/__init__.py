"""
LLM Response Evaluation & Prompt Optimization Framework

A comprehensive toolkit for evaluating LLM outputs, detecting hallucinations,
and optimizing prompts to improve response quality.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .evaluators import (
    AccuracyEvaluator,
    RelevanceEvaluator,
    HallucinationDetector,
)
from .prompt_optimizer import PromptOptimizer, ABTester
from .scoring import AutomatedScorer, ReportGenerator

__all__ = [
    "AccuracyEvaluator",
    "RelevanceEvaluator",
    "HallucinationDetector",
    "PromptOptimizer",
    "ABTester",
    "AutomatedScorer",
    "ReportGenerator",
]
