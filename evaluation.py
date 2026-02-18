"""
AdkACoPP Evaluation Module

Comprehensive evaluation framework for comparing synthetic data generation methods.
Includes statistical significance testing, visualization, and detailed reporting.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
import warnings
from pathlib import Path

from adkacopp import (
    AdkACoPP, SyntheticDataResult,
    generate_financial_dataset, generate_healthcare_dataset
)


@dataclass
class ExperimentConfig:
    """Configuration for experimental evaluation."""
    n_runs: int = 30  # Number of runs for statistical significance
    k_base: int = 5
    alpha: float = 0.7
    tau: float = 0.5
    significance_level: float = 0.05
    random_seed_base: int = 42


@dataclass
class StatisticalTestResult:
    """Results from statistical significance testing."""
    method1: str
    method2: str
    metric: str
    method1_mean: float
    method1_std: float
    method2_mean: float
    method2_std: float
    t_statistic: float
    p_value: float
    effect_size: float  # Cohen's d
    is_significant: bool


class ExperimentEvaluator:
    """
    Comprehensive evaluation of AdkACoPP algorithms.
    
    Provides:
    - Multiple run evaluation for statistical significance
    - Paired t-tests between methods
    - Effect size calculations
    - Comprehensive visualizations
    - Detailed reporting
    """
    
    def __init__(self, config: ExperimentConfig = None):
        self.config = config or ExperimentConfig()
        self.results_history: Dict[str, List[Dict]] = {}
    
    def run_experiment(self, data: pd.DataFrame, 
                       dataset_name: str) -> Dict[str, List[SyntheticDataResult]]:
        """
        Run multiple trials of all methods for statistical evaluation.
        
        Args:
            data: Input dataset
            dataset_name: Name identifier for the dataset
            
        Returns:
            Dictionary mapping method names to lists of results
        """
        all_results = {
            "Baseline (Uniform k)": [],
            "Adaptive k-Values": [],
            "Correlation-Preserving": [],
            "Random k-Allocation": []
        }
        
        print(f"\nRunning {self.config.n_runs} trials for {dataset_name}...")
        
        for run in range(self.config.n_runs):
            seed = self.config.random_seed_base + run
            framework = AdkACoPP(
                alpha=self.config.alpha, 
                tau=self.config.tau, 
                random_state=seed
            )
            
            results = framework.generate_all(data, k_base=self.config.k_base)
            
            for method_name, result in results.items():
                all_results[method_name].append(result)
            
            if (run + 1) % 10 == 0:
                print(f"  Completed {run + 1}/{self.config.n_runs} trials")
        
        self.results_history[dataset_name] = all_results
        return all_results
    
    def compute_statistics(self, results: Dict[str, List[SyntheticDataResult]],
                          metric: str = "cpe") -> pd.DataFrame:
        """
        Compute descriptive statistics for each method.
        
        Args:
            results: Results from run_experiment
            metric: Metric to analyze ("cpe", "utility_measure", "propensity_score")
            
        Returns:
            DataFrame with statistics for each method
        """
        stats_data = []
        
        for method_name, result_list in results.items():
            values = [getattr(r, metric) for r in result_list]
            
            stats_data.append({
                "Method": method_name,
                "Mean": np.mean(values),
                "Std": np.std(values),
                "Min": np.min(values),
                "Max": np.max(values),
                "Median": np.median(values),
                "Q1": np.percentile(values, 25),
                "Q3": np.percentile(values, 75),
                "N": len(values)
            })
        
        return pd.DataFrame(stats_data)
    
    def paired_ttest(self, results: Dict[str, List[SyntheticDataResult]],
                     method1: str, method2: str,
                     metric: str = "cpe") -> StatisticalTestResult:
        """
        Perform paired t-test between two methods.
        
        Args:
            results: Results from run_experiment
            method1, method2: Methods to compare
            metric: Metric to test
            
        Returns:
            StatisticalTestResult with test outcomes
        """
        values1 = [getattr(r, metric) for r in results[method1]]
        values2 = [getattr(r, metric) for r in results[method2]]
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(values1, values2)
        
        # Effect size (Cohen's d for paired samples)
        diff = np.array(values1) - np.array(values2)
        effect_size = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0
        
        return StatisticalTestResult(
            method1=method1,
            method2=method2,
            metric=metric,
            method1_mean=np.mean(values1),
            method1_std=np.std(values1),
            method2_mean=np.mean(values2),
            method2_std=np.std(values2),
            t_statistic=t_stat,
            p_value=p_value,
            effect_size=effect_size,
            is_significant=p_value < self.config.significance_level
        )
    
    def full_comparison(self, results: Dict[str, List[SyntheticDataResult]],
                        baseline: str = "Baseline (Uniform k)") -> List[StatisticalTestResult]:
        """
        Compare all methods against baseline for all metrics.
        """
        comparisons = []
        metrics = ["cpe", "utility_measure", "propensity_score"]
        
        for method in results.keys():
            if method != baseline:
                for metric in metrics:
                    comparisons.append(
                        self.paired_ttest(results, baseline, method, metric)
                    )
        
        return comparisons
    
    def create_comparison_table(self, results: Dict[str, List[SyntheticDataResult]],
                                 dataset_name: str) -> pd.DataFrame:
        """
        Create comparison table similar to paper's Table 1 and Table 2.
        """
        table_data = []
        
        # Get baseline CPE for improvement calculation
        baseline_cpe = np.mean([r.cpe for r in results["Baseline (Uniform k)"]])
        
        for method_name, result_list in results.items():
            cpe_values = [r.cpe for r in result_list]
            um_values = [r.utility_measure for r in result_list]
            prop_values = [r.propensity_score for r in result_list]
            
            mean_cpe = np.mean(cpe_values)
            
            # Calculate improvement over baseline
            if method_name == "Baseline (Uniform k)":
                improvement = "Baseline"
            else:
                pct_change = (baseline_cpe - mean_cpe) / baseline_cpe * 100
                improvement = f"+{pct_change:.1f}%" if pct_change > 0 else f"{pct_change:.1f}%"
            
            table_data.append({
                "Dataset": dataset_name,
                "Method": method_name,
                "CPE Mean": np.mean(cpe_values),
                "CPE Std": np.std(cpe_values),
                "UM Score Mean": np.mean(um_values),
                "UM Score Std": np.std(um_values),
                "Propensity Mean": np.mean(prop_values),
                "Propensity Std": np.std(prop_values),
                "Improvement": improvement
            })
        
        return pd.DataFrame(table_data)


class Visualizer:
    """
    Visualization utilities for AdkACoPP experiments.
    """
    
    def __init__(self, style: str = "seaborn-v0_8-whitegrid"):
        """Initialize visualizer with style settings."""
        try:
            plt.style.use(style)
        except:
            plt.style.use('seaborn-v0_8-whitegrid')
        
        self.colors = {
            "Baseline (Uniform k)": "#3498db",
            "Adaptive k-Values": "#e74c3c",
            "Correlation-Preserving": "#2ecc71",
            "Random k-Allocation": "#9b59b6"
        }
    
    def plot_cpe_comparison(self, results_dict: Dict[str, Dict[str, List[SyntheticDataResult]]],
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        Create CPE comparison bar chart (Figure 2 in paper).
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        datasets = list(results_dict.keys())
        methods = list(results_dict[datasets[0]].keys())
        
        x = np.arange(len(methods))
        width = 0.35
        
        for i, dataset in enumerate(datasets):
            means = [np.mean([r.cpe for r in results_dict[dataset][m]]) for m in methods]
            stds = [np.std([r.cpe for r in results_dict[dataset][m]]) for m in methods]
            
            offset = (i - len(datasets)/2 + 0.5) * width
            bars = ax.bar(x + offset, means, width, label=dataset, 
                         yerr=stds, capsize=3, alpha=0.8)
        
        ax.set_xlabel('Method', fontsize=12)
        ax.set_ylabel('CPE (Correlation Preservation Error) ↓', fontsize=12)
        ax.set_title('CPE Comparison Across Methods and Datasets', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" ", "\n") for m in methods], fontsize=10)
        ax.legend(title="Dataset")
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_k_allocation(self, result: SyntheticDataResult,
                          save_path: Optional[str] = None) -> plt.Figure:
        """
        Create k-value allocation visualization (Figure 3a in paper).
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Extract data
        attrs = list(result.attribute_metrics.keys())
        k_values = [result.attribute_metrics[a].assigned_k for a in attrs]
        importance = [result.attribute_metrics[a].composite_importance for a in attrs]
        
        # Color by tier
        tier_colors = {
            "high": "#e74c3c",
            "medium": "#f39c12", 
            "low": "#3498db"
        }
        colors = [tier_colors[result.attribute_metrics[a].privacy_tier.value] for a in attrs]
        
        # Plot k-values
        ax1 = axes[0]
        bars = ax1.bar(range(len(attrs)), k_values, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_xlabel('Attribute Index', fontsize=11)
        ax1.set_ylabel('Assigned k-Value', fontsize=11)
        ax1.set_title('(a) k-Value Allocation by Attribute', fontsize=12)
        ax1.set_xticks(range(len(attrs)))
        ax1.set_xticklabels([f'A{i}' for i in range(len(attrs))])
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#e74c3c', label='High Importance'),
            Patch(facecolor='#f39c12', label='Medium Importance'),
            Patch(facecolor='#3498db', label='Low Importance')
        ]
        ax1.legend(handles=legend_elements, loc='upper right')
        
        # Plot importance scores
        ax2 = axes[1]
        ax2.bar(range(len(attrs)), importance, color='#2ecc71', alpha=0.8, edgecolor='black')
        ax2.set_xlabel('Attribute Index', fontsize=11)
        ax2.set_ylabel('Importance Score', fontsize=11)
        ax2.set_title('(b) Composite Importance Scores', fontsize=12)
        ax2.set_xticks(range(len(attrs)))
        ax2.set_xticklabels([f'A{i}' for i in range(len(attrs))])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_correlation_heatmaps(self, result: SyntheticDataResult,
                                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Create correlation matrix comparison (Figure 4 in paper).
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Original correlation matrix
        ax1 = axes[0]
        mask = np.triu(np.ones_like(result.correlation_matrix_original, dtype=bool), k=1)
        sns.heatmap(result.correlation_matrix_original, 
                   mask=mask, cmap='RdBu_r', center=0,
                   vmin=-1, vmax=1, annot=False,
                   square=True, ax=ax1,
                   cbar_kws={"shrink": 0.8})
        ax1.set_title('(a) Original Correlations', fontsize=12)
        
        # Synthetic correlation matrix
        ax2 = axes[1]
        sns.heatmap(result.correlation_matrix_synthetic,
                   mask=mask, cmap='RdBu_r', center=0,
                   vmin=-1, vmax=1, annot=False,
                   square=True, ax=ax2,
                   cbar_kws={"shrink": 0.8})
        ax2.set_title(f'(b) {result.method_name}', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_utility_metrics(self, results_dict: Dict[str, Dict[str, List[SyntheticDataResult]]],
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Create utility metrics comparison (Figure 5 in paper).
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Combine all results for the plot
        all_data = []
        for dataset, results in results_dict.items():
            for method, result_list in results.items():
                for r in result_list:
                    all_data.append({
                        "Dataset": dataset,
                        "Method": method,
                        "UM Score": r.utility_measure,
                        "Propensity": r.propensity_score
                    })
        
        df = pd.DataFrame(all_data)
        
        # UM Score comparison
        ax1 = axes[0]
        sns.barplot(data=df, x="Method", y="UM Score", hue="Dataset", ax=ax1)
        ax1.set_title('(a) Utility Measure Score', fontsize=12)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
        ax1.legend(title="Dataset")
        
        # Propensity score comparison
        ax2 = axes[1]
        sns.barplot(data=df, x="Method", y="Propensity", hue="Dataset", ax=ax2)
        ax2.set_title('(b) Propensity Score', fontsize=12)
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
        ax2.legend(title="Dataset")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_strong_vs_weak_correlation(self, result: SyntheticDataResult,
                                         tau: float = 0.5,
                                         save_path: Optional[str] = None) -> plt.Figure:
        """
        Create scatter plot of strong vs weak correlation preservation (Figure 6).
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        corr_orig = result.correlation_matrix_original
        corr_synth = result.correlation_matrix_synthetic
        m = corr_orig.shape[0]
        
        strong_orig, strong_synth = [], []
        weak_orig, weak_synth = [], []
        
        for i in range(m):
            for j in range(i + 1, m):
                orig_val = corr_orig[i, j]
                synth_val = corr_synth[i, j]
                
                if np.isnan(orig_val) or np.isnan(synth_val):
                    continue
                
                if abs(orig_val) > tau:
                    strong_orig.append(orig_val)
                    strong_synth.append(synth_val)
                else:
                    weak_orig.append(orig_val)
                    weak_synth.append(synth_val)
        
        # Plot
        ax.scatter(strong_orig, strong_synth, c='#e74c3c', alpha=0.6, 
                  s=60, label=f'Strong (|ρ|>{tau})', edgecolors='black', linewidths=0.5)
        ax.scatter(weak_orig, weak_synth, c='#3498db', alpha=0.6,
                  s=60, label=f'Weak (|ρ|≤{tau})', edgecolors='black', linewidths=0.5)
        
        # Perfect preservation line
        ax.plot([-1, 1], [-1, 1], 'k--', alpha=0.5, label='Perfect Preservation')
        
        ax.set_xlabel('Original Correlation', fontsize=12)
        ax.set_ylabel('Synthetic Correlation', fontsize=12)
        ax.set_title('Strong vs Weak Correlation Preservation', fontsize=14)
        ax.legend()
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_performance_improvement(self, results_dict: Dict[str, Dict[str, List[SyntheticDataResult]]],
                                      save_path: Optional[str] = None) -> plt.Figure:
        """
        Create performance improvement bar chart (Figure 3b in paper).
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        improvements = {"Adaptive k-Values": [], "Correlation-Preserving": []}
        datasets = list(results_dict.keys())
        
        for dataset in datasets:
            baseline_cpe = np.mean([r.cpe for r in results_dict[dataset]["Baseline (Uniform k)"]])
            
            for method in ["Adaptive k-Values", "Correlation-Preserving"]:
                method_cpe = np.mean([r.cpe for r in results_dict[dataset][method]])
                improvement = (baseline_cpe - method_cpe) / baseline_cpe * 100
                improvements[method].append(improvement)
        
        x = np.arange(len(datasets))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, improvements["Adaptive k-Values"], width, 
                      label='Adaptive k-Values', color='#e74c3c', alpha=0.8)
        bars2 = ax.bar(x + width/2, improvements["Correlation-Preserving"], width,
                      label='Correlation-Preserving', color='#2ecc71', alpha=0.8)
        
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel('CPE Improvement (%)', fontsize=12)
        ax.set_title('Performance Improvement Over Baseline', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def generate_full_report(results_dict: Dict[str, Dict[str, List[SyntheticDataResult]]],
                         evaluator: ExperimentEvaluator,
                         output_dir: str = "results") -> str:
    """
    Generate comprehensive markdown report with all results.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    report = []
    report.append("# AdkACoPP Experimental Evaluation Report\n")
    report.append("## Overview\n")
    report.append(f"- Number of experimental runs per method: {evaluator.config.n_runs}")
    report.append(f"- Base k-value: {evaluator.config.k_base}")
    report.append(f"- Alpha (importance weight): {evaluator.config.alpha}")
    report.append(f"- Tau (correlation threshold): {evaluator.config.tau}")
    report.append(f"- Significance level: {evaluator.config.significance_level}\n")
    
    # Results for each dataset
    for dataset_name, results in results_dict.items():
        report.append(f"\n## {dataset_name} Dataset\n")
        
        # Comparison table
        table = evaluator.create_comparison_table(results, dataset_name)
        report.append("\n### Performance Comparison\n")
        report.append(table.to_markdown(index=False))
        
        # Statistical significance tests
        report.append("\n### Statistical Significance Tests\n")
        comparisons = evaluator.full_comparison(results)
        
        for test in comparisons:
            if test.metric == "cpe":
                sig_str = "✓ Significant" if test.is_significant else "✗ Not Significant"
                report.append(f"\n**{test.method1} vs {test.method2} ({test.metric})**")
                report.append(f"- t-statistic: {test.t_statistic:.4f}")
                report.append(f"- p-value: {test.p_value:.6f}")
                report.append(f"- Effect size (Cohen's d): {test.effect_size:.4f}")
                report.append(f"- {sig_str} (α = {evaluator.config.significance_level})\n")
    
    # Summary
    report.append("\n## Summary of Key Findings\n")
    
    for dataset_name, results in results_dict.items():
        baseline_cpe = np.mean([r.cpe for r in results["Baseline (Uniform k)"]])
        adaptive_cpe = np.mean([r.cpe for r in results["Adaptive k-Values"]])
        corrpres_cpe = np.mean([r.cpe for r in results["Correlation-Preserving"]])
        
        adaptive_imp = (baseline_cpe - adaptive_cpe) / baseline_cpe * 100
        corrpres_imp = (baseline_cpe - corrpres_cpe) / baseline_cpe * 100
        
        report.append(f"\n### {dataset_name}")
        report.append(f"- Adaptive k-Values improvement: {adaptive_imp:.1f}%")
        report.append(f"- Correlation-Preserving improvement: {corrpres_imp:.1f}%")
        
        if corrpres_imp > adaptive_imp:
            report.append(f"- **Best method**: Correlation-Preserving Permutation")
        else:
            report.append(f"- **Best method**: Adaptive k-Value Allocation")
    
    report_text = "\n".join(report)
    
    # Save report
    with open(f"{output_dir}/evaluation_report.md", "w") as f:
        f.write(report_text)
    
    return report_text


if __name__ == "__main__":
    print("AdkACoPP Evaluation Module")
    print("=" * 60)
    
    # Generate datasets
    print("\nGenerating datasets...")
    financial_data = generate_financial_dataset(n=1000, random_state=42)
    healthcare_data = generate_healthcare_dataset(n=1500, random_state=42)
    
    print(f"Financial dataset: {financial_data.shape}")
    print(f"Healthcare dataset: {healthcare_data.shape}")
    
    # Run evaluation
    config = ExperimentConfig(n_runs=10, k_base=5)  # Reduced for demo
    evaluator = ExperimentEvaluator(config)
    
    print("\nRunning experiments...")
    financial_results = evaluator.run_experiment(financial_data, "Financial")
    healthcare_results = evaluator.run_experiment(healthcare_data, "Healthcare")
    
    results_dict = {
        "Financial": financial_results,
        "Healthcare": healthcare_results
    }
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    viz = Visualizer()
    
    viz.plot_cpe_comparison(results_dict, "results/cpe_comparison.png")
    viz.plot_performance_improvement(results_dict, "results/performance_improvement.png")
    
    # Get a single result for detailed plots
    adaptive_result = financial_results["Adaptive k-Values"][0]
    viz.plot_k_allocation(adaptive_result, "results/k_allocation.png")
    viz.plot_correlation_heatmaps(adaptive_result, "results/correlation_heatmaps.png")
    
    corrpres_result = financial_results["Correlation-Preserving"][0]
    viz.plot_strong_vs_weak_correlation(corrpres_result, "results/strong_weak_correlation.png")
    
    # Generate report
    print("\nGenerating report...")
    report = generate_full_report(results_dict, evaluator, "results")
    
    print("\n" + "=" * 60)
    print("Evaluation complete! Results saved to ./results/")
