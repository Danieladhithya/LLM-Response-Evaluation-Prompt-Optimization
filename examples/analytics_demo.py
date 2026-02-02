"""
Advanced analytics demonstration.

This example shows how to:
1. Track performance over time
2. Detect error patterns
3. Calculate ROI
4. Generate recommendations
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from scoring import PerformanceAnalytics
from dataset import create_sample_dataset
from evaluators import AccuracyEvaluator, RelevanceEvaluator, HallucinationDetector
from scoring import AutomatedScorer
import random


def main():
    print("=" * 60)
    print("Performance Analytics Demo")
    print("=" * 60)
    print()
    
    # Initialize analytics
    analytics = PerformanceAnalytics()
    
    # Simulate evaluations over time
    print("Simulating evaluations over time...")
    random.seed(42)
    
    for i in range(50):
        # Simulate improving performance
        base_score = 0.6 + (i * 0.004)  # Gradual improvement
        noise = random.gauss(0, 0.05)
        
        scores = {
            "overall_score": max(0, min(1, base_score + noise)),
            "accuracy": max(0, min(1, base_score + random.gauss(0, 0.04))),
            "relevance": max(0, min(1, base_score + random.gauss(0, 0.05))),
            "hallucination": max(0, min(1, base_score + random.gauss(0, 0.06))),
        }
        
        analytics.add_evaluation(scores, metadata={"iteration": i})
    
    print(f"Added {len(analytics.history)} evaluations")
    print()
    
    # Trend analysis
    print("Trend Analysis:")
    trend = analytics.get_trend_analysis(metric="overall_score", window_size=10)
    
    print(f"  Direction: {trend['trend_direction']}")
    print(f"  Slope: {trend['trend_slope']:.6f}")
    print(f"  Current Score: {trend['current_score']:.4f}")
    print(f"  Average Score: {trend['average_score']:.4f}")
    print(f"  Std Dev: {trend['std_dev']:.4f}")
    print(f"  Anomalies Detected: {trend['anomaly_count']}")
    print()
    
    # Error pattern detection
    print("Error Pattern Detection:")
    data = create_sample_dataset(size=100)
    
    evaluators = [
        AccuracyEvaluator(weight=0.4, use_semantic=False),
        RelevanceEvaluator(weight=0.3),
        HallucinationDetector(weight=0.3),
    ]
    
    scorer = AutomatedScorer(evaluators, parallel=False)
    scored_data = scorer.score_batch(
        data,
        response_col="response",
        reference_col="reference",
        context_col="context",
        show_progress=False
    )
    
    error_patterns = analytics.detect_error_patterns(scored_data, threshold=0.6)
    
    print(f"  Total Errors: {error_patterns['total_errors']}")
    print(f"  Error Rate: {error_patterns['error_rate']:.2%}")
    print(f"  Most Problematic Metric: {error_patterns.get('most_problematic_metric', 'N/A')}")
    print()
    
    if 'metric_contributions' in error_patterns:
        print("  Metric Contributions to Errors:")
        for metric, contrib in error_patterns['metric_contributions'].items():
            print(f"    {metric}:")
            print(f"      Avg Error Score: {contrib['avg_error_score']:.4f}")
            print(f"      Avg Success Score: {contrib['avg_success_score']:.4f}")
            print(f"      Gap: {contrib['gap']:.4f}")
    print()
    
    # ROI calculation
    print("ROI Calculation:")
    
    # Simulate before/after scores
    before_scores = [random.gauss(0.65, 0.08) for _ in range(50)]
    after_scores = [random.gauss(0.78, 0.07) for _ in range(50)]
    
    roi = analytics.calculate_roi(
        before_scores=before_scores,
        after_scores=after_scores,
        optimization_cost=10.0  # Arbitrary units
    )
    
    print(f"  Before Mean: {roi['before_mean']:.4f}")
    print(f"  After Mean: {roi['after_mean']:.4f}")
    print(f"  Absolute Improvement: {roi['absolute_improvement']:.4f}")
    print(f"  Percentage Improvement: {roi['percentage_improvement']:.2f}%")
    print(f"  ROI: {roi['roi_percentage']:.2f}%")
    print()
    
    # Generate recommendations
    print("Recommendations:")
    recommendations = analytics.generate_recommendations(error_patterns, trend)
    
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    print()
    
    print("=" * 60)
    print("Analytics Demo Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
