"""
Prompt optimization demonstration.

This example shows how to:
1. Create test data
2. Define an evaluation function
3. Optimize prompts iteratively
4. Compare prompt variants with A/B testing
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prompt_optimizer import PromptOptimizer, ABTester, PromptLibrary
from evaluators import AccuracyEvaluator, RelevanceEvaluator
import pandas as pd


def mock_llm_response(prompt: str, test_case: dict) -> str:
    """Mock LLM response for demonstration."""
    # In real use, this would call an actual LLM
    # For demo, we'll return the reference with some variation
    return test_case.get("expected_output", "Sample response")


def evaluate_prompt(prompt: str, test_case: dict) -> float:
    """Evaluation function for prompt optimization."""
    # Get LLM response
    response = mock_llm_response(prompt, test_case)
    
    # Evaluate with accuracy evaluator
    evaluator = AccuracyEvaluator(use_semantic=False)
    result = evaluator.evaluate(
        response=response,
        reference=test_case.get("expected_output", ""),
        context=test_case.get("context")
    )
    
    return result.score


def main():
    print("=" * 60)
    print("Prompt Optimization Demo")
    print("=" * 60)
    print()
    
    # Step 1: Create test data
    print("Step 1: Creating test data...")
    test_data = [
        {
            "input": "What is the capital of France?",
            "expected_output": "Paris is the capital of France.",
            "context": "France is a country in Western Europe."
        },
        {
            "input": "Who invented the telephone?",
            "expected_output": "Alexander Graham Bell invented the telephone.",
            "context": "The telephone was invented in 1876."
        },
        {
            "input": "What is photosynthesis?",
            "expected_output": "Photosynthesis is the process by which plants convert sunlight into energy.",
            "context": "Plants use chlorophyll to capture sunlight."
        },
    ]
    print(f"Created {len(test_data)} test cases")
    print()
    
    # Step 2: Optimize a prompt
    print("Step 2: Optimizing prompt...")
    initial_prompt = "Answer the question: {input}"
    
    optimizer = PromptOptimizer(evaluator=evaluate_prompt)
    
    result = optimizer.optimize(
        initial_prompt=initial_prompt,
        test_data=test_data,
        max_iterations=5,
        improvement_threshold=0.03
    )
    
    print(f"\nOptimization Results:")
    print(f"  Original Score: {result.original_score:.4f}")
    print(f"  Optimized Score: {result.optimized_score:.4f}")
    print(f"  Improvement: {result.improvement_percentage:.2f}%")
    print(f"  Iterations: {result.iterations}")
    print()
    
    print("Optimization History:")
    for entry in result.optimization_history:
        print(f"  Iteration {entry['iteration']}: {entry['score']:.4f} ({entry.get('strategy', 'N/A')})")
    print()
    
    # Step 3: A/B Testing
    print("Step 3: Running A/B tests...")
    ab_tester = ABTester(significance_level=0.05)
    
    # Add variants
    variants = {
        "basic": "Answer: {input}",
        "detailed": "Provide a detailed answer to: {input}",
        "structured": "Question: {input}\n\nAnswer: Provide a clear and accurate response.",
    }
    
    for name, prompt in variants.items():
        ab_tester.add_variant(name, prompt)
    
    # Simulate results (in real use, these would come from actual evaluations)
    import random
    random.seed(42)
    
    for _ in range(30):
        for name in variants.keys():
            # Simulate scores with different means
            if name == "basic":
                score = random.gauss(0.65, 0.1)
            elif name == "detailed":
                score = random.gauss(0.75, 0.08)
            else:  # structured
                score = random.gauss(0.80, 0.09)
            
            score = max(0, min(1, score))  # Clamp to [0, 1]
            ab_tester.record_result(name, score)
    
    # Compare variants
    print("\nA/B Test Results:")
    summary = ab_tester.get_summary()
    print(summary.to_string(index=False))
    print()
    
    # Find best variant
    best_name, best_variant = ab_tester.find_best_variant()
    print(f"Best Variant: {best_name}")
    print(f"  Mean Score: {best_variant.get_mean_score():.4f}")
    print(f"  Sample Size: {best_variant.get_sample_size()}")
    print()
    
    # Compare two specific variants
    comparison = ab_tester.compare_variants("basic", "structured")
    print(f"Comparison: basic vs structured")
    print(f"  P-value: {comparison['p_value']:.4f}")
    print(f"  Significant: {comparison['is_significant']}")
    print(f"  Winner: {comparison['winner']}")
    print(f"  Improvement: {comparison['improvement_percentage']:.2f}%")
    print()
    
    # Step 4: Prompt Library
    print("Step 4: Using Prompt Library...")
    library = PromptLibrary()
    
    print(f"Available templates: {', '.join(library.list_templates())}")
    
    # Get a template
    qa_template = library.get_template("qa_with_context")
    if qa_template:
        formatted = qa_template.format(
            context="Python is a programming language.",
            question="What is Python?"
        )
        print(f"\nFormatted template:\n{formatted}")
    
    print()
    print("=" * 60)
    print("Prompt Optimization Demo Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
