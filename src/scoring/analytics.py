"""Performance analytics and trend analysis."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns


class PerformanceAnalytics:
    """Analytics tools for LLM performance analysis."""
    
    def __init__(self):
        """Initialize analytics engine."""
        self.history: List[Dict[str, Any]] = []
    
    def add_evaluation(
        self,
        scores: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add an evaluation to history.
        
        Args:
            scores: Dictionary of scores
            metadata: Optional metadata (e.g., prompt version, model)
        """
        entry = {
            "timestamp": datetime.now(),
            "scores": scores,
            "metadata": metadata or {},
        }
        self.history.append(entry)
    
    def get_trend_analysis(
        self,
        metric: str = "overall_score",
        window_size: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze performance trends.
        
        Args:
            metric: Metric to analyze
            window_size: Moving average window size
            
        Returns:
            Dictionary with trend analysis
        """
        if not self.history:
            return {}
        
        # Extract scores over time
        timestamps = [entry["timestamp"] for entry in self.history]
        scores = [entry["scores"].get(metric, 0) for entry in self.history]
        
        # Calculate moving average
        df = pd.DataFrame({"timestamp": timestamps, "score": scores})
        df["moving_avg"] = df["score"].rolling(window=window_size, min_periods=1).mean()
        
        # Calculate trend (linear regression slope)
        x = np.arange(len(scores))
        slope = np.polyfit(x, scores, 1)[0]
        
        # Detect anomalies (scores > 2 std devs from mean)
        mean = np.mean(scores)
        std = np.std(scores)
        anomalies = [i for i, s in enumerate(scores) if abs(s - mean) > 2 * std]
        
        return {
            "trend_direction": "improving" if slope > 0 else "declining",
            "trend_slope": slope,
            "current_score": scores[-1] if scores else 0,
            "average_score": mean,
            "std_dev": std,
            "anomaly_count": len(anomalies),
            "anomaly_indices": anomalies,
            "moving_average": df["moving_avg"].tolist(),
        }
    
    def detect_error_patterns(
        self,
        scored_data: pd.DataFrame,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Detect common error patterns.
        
        Args:
            scored_data: DataFrame with evaluation results
            threshold: Score threshold for considering as error
            
        Returns:
            Dictionary with error pattern analysis
        """
        if "overall_score" not in scored_data.columns:
            return {}
        
        # Identify low-scoring responses
        errors = scored_data[scored_data["overall_score"] < threshold]
        
        patterns = {
            "total_errors": len(errors),
            "error_rate": len(errors) / len(scored_data) if len(scored_data) > 0 else 0,
        }
        
        # Analyze which metrics contribute most to errors
        score_cols = [col for col in scored_data.columns if col.endswith('_score')]
        
        if score_cols:
            metric_contributions = {}
            for col in score_cols:
                metric_name = col.replace('_score', '')
                avg_error_score = errors[col].mean() if len(errors) > 0 else 0
                avg_success_score = scored_data[scored_data["overall_score"] >= threshold][col].mean()
                
                metric_contributions[metric_name] = {
                    "avg_error_score": avg_error_score,
                    "avg_success_score": avg_success_score,
                    "gap": avg_success_score - avg_error_score,
                }
            
            patterns["metric_contributions"] = metric_contributions
            
            # Find most problematic metric
            most_problematic = max(
                metric_contributions.items(),
                key=lambda x: x[1]["gap"]
            )
            patterns["most_problematic_metric"] = most_problematic[0]
        
        return patterns
    
    def calculate_roi(
        self,
        before_scores: List[float],
        after_scores: List[float],
        optimization_cost: float = 1.0
    ) -> Dict[str, Any]:
        """
        Calculate ROI of optimization efforts.
        
        Args:
            before_scores: Scores before optimization
            after_scores: Scores after optimization
            optimization_cost: Cost/effort of optimization (arbitrary units)
            
        Returns:
            Dictionary with ROI metrics
        """
        before_mean = np.mean(before_scores)
        after_mean = np.mean(after_scores)
        
        improvement = after_mean - before_mean
        improvement_pct = (improvement / before_mean) * 100 if before_mean > 0 else 0
        
        # Simple ROI calculation
        roi = (improvement / optimization_cost) * 100
        
        return {
            "before_mean": before_mean,
            "after_mean": after_mean,
            "absolute_improvement": improvement,
            "percentage_improvement": improvement_pct,
            "optimization_cost": optimization_cost,
            "roi_percentage": roi,
        }
    
    def generate_recommendations(
        self,
        error_patterns: Dict[str, Any],
        trend_analysis: Dict[str, Any]
    ) -> List[str]:
        """
        Generate improvement recommendations based on analysis.
        
        Args:
            error_patterns: Error pattern analysis
            trend_analysis: Trend analysis results
            
        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Check error rate
        error_rate = error_patterns.get("error_rate", 0)
        if error_rate > 0.3:
            recommendations.append(
                f"High error rate ({error_rate:.1%}). Consider revising prompts or adding more constraints."
            )
        
        # Check trend
        trend_direction = trend_analysis.get("trend_direction", "")
        if trend_direction == "declining":
            recommendations.append(
                "Performance is declining over time. Review recent changes and consider A/B testing."
            )
        
        # Check problematic metrics
        most_problematic = error_patterns.get("most_problematic_metric")
        if most_problematic:
            recommendations.append(
                f"Focus on improving '{most_problematic}' metric, which shows the largest gap between success and failure cases."
            )
        
        # Check anomalies
        anomaly_count = trend_analysis.get("anomaly_count", 0)
        if anomaly_count > 0:
            recommendations.append(
                f"Detected {anomaly_count} anomalous results. Investigate these cases for insights."
            )
        
        # Check variability
        std_dev = trend_analysis.get("std_dev", 0)
        mean = trend_analysis.get("average_score", 1)
        cv = (std_dev / mean) if mean > 0 else 0
        
        if cv > 0.3:
            recommendations.append(
                "High variability in scores. Consider adding more specific instructions for consistency."
            )
        
        if not recommendations:
            recommendations.append("Performance is stable. Continue monitoring and consider incremental optimizations.")
        
        return recommendations
    
    def plot_performance_over_time(
        self,
        metric: str = "overall_score",
        output_path: Optional[str] = None
    ) -> None:
        """
        Plot performance over time.
        
        Args:
            metric: Metric to plot
            output_path: Optional path to save plot
        """
        if not self.history:
            print("No history to plot")
            return
        
        timestamps = [entry["timestamp"] for entry in self.history]
        scores = [entry["scores"].get(metric, 0) for entry in self.history]
        
        plt.figure(figsize=(12, 6))
        plt.plot(timestamps, scores, marker='o', linestyle='-', linewidth=2, markersize=6)
        plt.xlabel("Time")
        plt.ylabel(f"{metric} Score")
        plt.title(f"Performance Over Time: {metric}")
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")
        else:
            plt.show()
        
        plt.close()
