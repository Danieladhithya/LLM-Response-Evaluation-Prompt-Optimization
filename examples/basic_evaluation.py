"""
Basic evaluation example demonstrating the framework.

This example shows how to:
1. Create sample data
2. Initialize evaluators
3. Run evaluations
4. Generate reports
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluators import AccuracyEvaluator, RelevanceEvaluator, HallucinationDetector
from scoring import AutomatedScorer, ReportGenerator
from dataset import create_sample_dataset


def main():
    print("=" * 60)
    print("LLM Response Evaluation - Basic Example")
    print("=" * 60)
    print()
    
    # Step 1: Create sample dataset
    print("Step 1: Creating sample dataset...")
    data = create_sample_dataset(size=20)
    print(f"Created dataset with {len(data)} samples")
    print()
    
    # Step 2: Initialize evaluators
    print("Step 2: Initializing evaluators...")
    evaluators = [
        AccuracyEvaluator(weight=0.4, use_semantic=True),
        RelevanceEvaluator(weight=0.3),
        HallucinationDetector(weight=0.3),
    ]
    print(f"Initialized {len(evaluators)} evaluators")
    print()
    
    # Step 3: Create automated scorer
    print("Step 3: Running automated scoring...")
    scorer = AutomatedScorer(
        evaluators=evaluators,
        parallel=True,
        max_workers=4
    )
    
    # Score the dataset
    scored_data = scorer.score_batch(
        data,
        response_col="response",
        reference_col="reference",
        context_col="context",
        show_progress=True
    )
    print()
    
    # Step 4: Get statistics
    print("Step 4: Calculating statistics...")
    stats = scorer.get_statistics(scored_data)
    
    print("\nOverall Performance:")
    print(f"  Mean Score: {stats['overall']['mean']:.4f}")
    print(f"  Median Score: {stats['overall']['median']:.4f}")
    print(f"  Std Dev: {stats['overall']['std']:.4f}")
    print(f"  Min Score: {stats['overall']['min']:.4f}")
    print(f"  Max Score: {stats['overall']['max']:.4f}")
    print()
    
    print("Per-Metric Performance:")
    for metric in ['accuracy', 'relevance', 'hallucination']:
        if metric in stats:
            print(f"\n  {metric.upper()}:")
            print(f"    Mean: {stats[metric]['mean']:.4f}")
            print(f"    Std: {stats[metric]['std']:.4f}")
    print()
    
    # Step 5: Generate report
    print("Step 5: Generating report...")
    report_gen = ReportGenerator(output_dir="results")
    
    # Generate HTML report
    html_path = report_gen.generate_html_report(
        scored_data,
        stats,
        output_filename="basic_evaluation_report.html"
    )
    
    # Create visualizations
    viz_paths = report_gen.create_visualizations(
        scored_data,
        output_prefix="basic_eval"
    )
    
    # Export results
    scorer.export_results(scored_data, "results/basic_evaluation_results.csv")
    
    print()
    print("=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)
    print(f"\nGenerated files:")
    print(f"  - HTML Report: {html_path}")
    print(f"  - CSV Results: results/basic_evaluation_results.csv")
    print(f"  - Visualizations: {len(viz_paths)} files")
    print()


if __name__ == "__main__":
    main()
