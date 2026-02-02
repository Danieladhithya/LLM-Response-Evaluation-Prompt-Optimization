"""Report generation for evaluation results."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
from pathlib import Path


class ReportGenerator:
    """Generate comprehensive evaluation reports."""
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style for plots
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def generate_html_report(
        self,
        scored_data: pd.DataFrame,
        statistics: Dict[str, Any],
        output_filename: str = "evaluation_report.html"
    ) -> str:
        """
        Generate HTML report.
        
        Args:
            scored_data: DataFrame with evaluation scores
            statistics: Statistical summary
            output_filename: Output filename
            
        Returns:
            Path to generated report
        """
        output_path = self.output_dir / output_filename
        
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>LLM Evaluation Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .metric {{
            display: inline-block;
            margin: 15px;
            padding: 20px;
            background-color: #e8f5e9;
            border-radius: 5px;
            min-width: 200px;
        }}
        .metric-value {{
            font-size: 32px;
            font-weight: bold;
            color: #2e7d32;
        }}
        .metric-label {{
            font-size: 14px;
            color: #666;
            margin-top: 5px;
        }}
        .timestamp {{
            color: #999;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>LLM Evaluation Report</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>Overall Performance</h2>
        <div>
            {self._generate_metrics_html(statistics.get('overall', {}))}
        </div>
        
        <h2>Detailed Statistics</h2>
        {self._generate_statistics_table(statistics)}
        
        <h2>Score Distribution</h2>
        <p>Total evaluations: {len(scored_data)}</p>
        
        <h2>Sample Results</h2>
        {scored_data.head(10).to_html(index=False, classes='results-table')}
    </div>
</body>
</html>
"""
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"HTML report generated: {output_path}")
        return str(output_path)
    
    def _generate_metrics_html(self, metrics: Dict[str, float]) -> str:
        """Generate HTML for metrics display."""
        html = ""
        for key, value in metrics.items():
            html += f"""
            <div class="metric">
                <div class="metric-value">{value:.3f}</div>
                <div class="metric-label">{key.upper()}</div>
            </div>
            """
        return html
    
    def _generate_statistics_table(self, statistics: Dict[str, Any]) -> str:
        """Generate statistics table HTML."""
        rows = []
        
        for metric_name, stats in statistics.items():
            if isinstance(stats, dict):
                row = f"<tr><td><strong>{metric_name}</strong></td>"
                for stat_name, value in stats.items():
                    if isinstance(value, (int, float)):
                        row += f"<td>{value:.4f}</td>"
                    else:
                        row += f"<td>{value}</td>"
                row += "</tr>"
                rows.append(row)
        
        if not rows:
            return "<p>No statistics available</p>"
        
        # Get column headers from first metric
        first_metric = next(iter(statistics.values()))
        if isinstance(first_metric, dict):
            headers = "<tr><th>Metric</th>" + "".join(f"<th>{k}</th>" for k in first_metric.keys()) + "</tr>"
        else:
            headers = ""
        
        return f"<table>{headers}{''.join(rows)}</table>"
    
    def create_visualizations(
        self,
        scored_data: pd.DataFrame,
        output_prefix: str = "viz"
    ) -> List[str]:
        """
        Create visualization plots.
        
        Args:
            scored_data: DataFrame with scores
            output_prefix: Prefix for output files
            
        Returns:
            List of generated file paths
        """
        generated_files = []
        
        # 1. Score distribution histogram
        if "overall_score" in scored_data.columns:
            plt.figure(figsize=(10, 6))
            plt.hist(scored_data["overall_score"], bins=20, edgecolor='black', alpha=0.7)
            plt.xlabel("Overall Score")
            plt.ylabel("Frequency")
            plt.title("Distribution of Overall Scores")
            plt.grid(True, alpha=0.3)
            
            path = self.output_dir / f"{output_prefix}_score_distribution.png"
            plt.savefig(path, dpi=300, bbox_inches='tight')
            plt.close()
            generated_files.append(str(path))
        
        # 2. Metric comparison boxplot
        score_cols = [col for col in scored_data.columns if col.endswith('_score')]
        if score_cols:
            plt.figure(figsize=(12, 6))
            scored_data[score_cols].boxplot()
            plt.ylabel("Score")
            plt.title("Score Distribution by Metric")
            plt.xticks(rotation=45, ha='right')
            plt.grid(True, alpha=0.3)
            
            path = self.output_dir / f"{output_prefix}_metric_comparison.png"
            plt.savefig(path, dpi=300, bbox_inches='tight')
            plt.close()
            generated_files.append(str(path))
        
        # 3. Correlation heatmap
        if len(score_cols) > 1:
            plt.figure(figsize=(10, 8))
            correlation = scored_data[score_cols].corr()
            sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0,
                       square=True, linewidths=1)
            plt.title("Correlation Between Metrics")
            
            path = self.output_dir / f"{output_prefix}_correlation_heatmap.png"
            plt.savefig(path, dpi=300, bbox_inches='tight')
            plt.close()
            generated_files.append(str(path))
        
        print(f"Generated {len(generated_files)} visualizations")
        return generated_files
    
    def generate_summary_json(
        self,
        statistics: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        output_filename: str = "summary.json"
    ) -> str:
        """
        Generate JSON summary.
        
        Args:
            statistics: Statistical summary
            metadata: Optional metadata
            output_filename: Output filename
            
        Returns:
            Path to generated file
        """
        output_path = self.output_dir / output_filename
        
        summary = {
            "timestamp": datetime.now().isoformat(),
            "statistics": statistics,
            "metadata": metadata or {},
        }
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Summary JSON generated: {output_path}")
        return str(output_path)
    
    def generate_comparison_report(
        self,
        before_data: pd.DataFrame,
        after_data: pd.DataFrame,
        output_filename: str = "comparison_report.html"
    ) -> str:
        """
        Generate before/after comparison report.
        
        Args:
            before_data: DataFrame with scores before optimization
            after_data: DataFrame with scores after optimization
            output_filename: Output filename
            
        Returns:
            Path to generated report
        """
        output_path = self.output_dir / output_filename
        
        # Calculate improvements
        before_mean = before_data["overall_score"].mean()
        after_mean = after_data["overall_score"].mean()
        improvement = ((after_mean - before_mean) / before_mean) * 100
        
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Optimization Comparison Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #2196F3;
            padding-bottom: 10px;
        }}
        .improvement {{
            font-size: 48px;
            font-weight: bold;
            color: {'#4CAF50' if improvement > 0 else '#f44336'};
            text-align: center;
            margin: 30px 0;
        }}
        .comparison-table {{
            width: 100%;
            margin: 20px 0;
        }}
        .comparison-table td {{
            padding: 15px;
            border: 1px solid #ddd;
        }}
        .before {{
            background-color: #ffebee;
        }}
        .after {{
            background-color: #e8f5e9;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Optimization Comparison Report</h1>
        <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="improvement">
            {improvement:+.2f}% Improvement
        </div>
        
        <table class="comparison-table">
            <tr>
                <td class="before">
                    <h3>Before Optimization</h3>
                    <p>Mean Score: {before_mean:.4f}</p>
                    <p>Std Dev: {before_data['overall_score'].std():.4f}</p>
                    <p>Samples: {len(before_data)}</p>
                </td>
                <td class="after">
                    <h3>After Optimization</h3>
                    <p>Mean Score: {after_mean:.4f}</p>
                    <p>Std Dev: {after_data['overall_score'].std():.4f}</p>
                    <p>Samples: {len(after_data)}</p>
                </td>
            </tr>
        </table>
    </div>
</body>
</html>
"""
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Comparison report generated: {output_path}")
        return str(output_path)
