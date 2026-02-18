"""
AdkACoPP: Complete Experimental Pipeline

This script reproduces all experiments from the paper:
"AdkACoPP: Improving Privacy-Utility Trade-offs in Rank-Based Synthetic Data Generation"

Author: Emmanuel Nana Kwame Adom
Institution: Kwame Nkrumah University of Science and Technology

Usage:
    python run_experiments.py [--n_runs 30] [--k_base 5] [--output_dir results]
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import time
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

from adkacopp import (
    AdkACoPP, 
    AdaptiveKValueAllocation, 
    CorrelationPreservingPermutation,
    UniformKGenerator,
    RandomKGenerator,
    generate_financial_dataset,
    generate_healthcare_dataset,
    SyntheticDataResult
)

from evaluation import (
    ExperimentConfig,
    ExperimentEvaluator,
    Visualizer,
    generate_full_report
)


def print_header(text: str):
    """Print formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80)


def create_table1(results_dict: dict, evaluator: ExperimentEvaluator) -> pd.DataFrame:
    """
    Create Table 1: Correlation Preservation Error (CPE) Comparison
    """
    table_data = []
    
    methods = ["Baseline (Uniform k)", "Adaptive k-Values", 
               "Correlation-Preserving", "Random k-Allocation"]
    
    for method in methods:
        row = {"Method": method}
        
        total_cpe = []
        for dataset_name, results in results_dict.items():
            cpe_values = [r.cpe for r in results[method]]
            mean_cpe = np.mean(cpe_values)
            row[dataset_name] = mean_cpe
            total_cpe.extend(cpe_values)
        
        row["Average"] = np.mean(total_cpe)
        
        # Calculate improvement over baseline
        if method == "Baseline (Uniform k)":
            baseline_avg = row["Average"]
            row["Improvement"] = "Baseline"
        else:
            improvement = (baseline_avg - row["Average"]) / baseline_avg * 100
            row["Improvement"] = f"+{improvement:.1f}%" if improvement > 0 else f"{improvement:.1f}%"
        
        table_data.append(row)
    
    return pd.DataFrame(table_data)


def create_table2(results_dict: dict) -> pd.DataFrame:
    """
    Create Table 2: Comprehensive Utility Metrics
    """
    table_data = []
    
    methods = ["Baseline (Uniform k)", "Adaptive k-Values", 
               "Correlation-Preserving", "Random k-Allocation"]
    
    for dataset_name, results in results_dict.items():
        for method in methods:
            result_list = results[method]
            
            um_values = [r.utility_measure for r in result_list]
            prop_values = [r.propensity_score for r in result_list]
            cpe_values = [r.cpe for r in result_list]
            
            table_data.append({
                "Dataset": dataset_name,
                "Method": method,
                "UM Score (↑)": f"{np.mean(um_values):.4f}",
                "Propensity (↑)": f"{np.mean(prop_values):.4f}",
                "CPE (↓)": f"{np.mean(cpe_values):.4f}"
            })
    
    return pd.DataFrame(table_data)


def create_figure2(results_dict: dict, output_dir: str):
    """
    Create Figure 2: CPE Comparison Bar Chart
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    methods = ["Baseline (Uniform k)", "Adaptive k-Values", 
               "Correlation-Preserving", "Random k-Allocation"]
    short_names = ["Baseline", "Adaptive", "Corr-Pres", "Random"]
    
    x = np.arange(len(methods))
    width = 0.35
    
    colors = {'Financial': '#1f77b4', 'Healthcare': '#ff7f0e'}
    
    for i, (dataset_name, results) in enumerate(results_dict.items()):
        means = [np.mean([r.cpe for r in results[m]]) for m in methods]
        stds = [np.std([r.cpe for r in results[m]]) for m in methods]
        
        offset = (i - 0.5) * width
        ax.bar(x + offset, means, width, label=dataset_name, 
               yerr=stds, capsize=4, color=colors[dataset_name], alpha=0.8)
    
    ax.set_ylabel('CPE', fontsize=12)
    ax.set_xlabel('Method', fontsize=12)
    ax.set_title('Figure 2: CPE Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure2_cpe_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/figure2_cpe_comparison.pdf", bbox_inches='tight')
    plt.close()
    
    print("  ✓ Figure 2: CPE Comparison saved")


def create_figure3(results_dict: dict, output_dir: str):
    """
    Create Figure 3: Allocation Performance
    (a) k-Value Allocation by Attribute
    (b) Performance Improvement
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Get a representative result for k-allocation visualization
    financial_adaptive = results_dict["Financial"]["Adaptive k-Values"][0]
    
    # Panel (a): k-Value Allocation
    ax1 = axes[0]
    attrs = list(financial_adaptive.attribute_metrics.keys())
    k_values_baseline = [5] * len(attrs)
    k_values_adaptive = [financial_adaptive.attribute_metrics[a].assigned_k for a in attrs]
    
    # Get Correlation-Preserving k-values
    financial_corrpres = results_dict["Financial"]["Correlation-Preserving"][0]
    k_values_corrpres = [financial_corrpres.attribute_metrics[a].assigned_k for a in attrs]
    
    x = np.arange(len(attrs))
    width = 0.25
    
    ax1.bar(x - width, k_values_baseline, width, label='Baseline', color='#3498db', alpha=0.8)
    ax1.bar(x, k_values_adaptive, width, label='Adaptive', color='#e74c3c', alpha=0.8)
    ax1.bar(x + width, k_values_corrpres, width, label='Corr-Pres', color='#2ecc71', alpha=0.8)
    
    ax1.set_xlabel('Attribute Index', fontsize=11)
    ax1.set_ylabel('k-Value', fontsize=11)
    ax1.set_title('(a) k-Value Allocation', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'A{i}' for i in range(len(attrs))], fontsize=8)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Panel (b): Performance Improvement
    ax2 = axes[1]
    
    datasets = list(results_dict.keys())
    improvements = {"Adaptive": [], "Corr-Pres": []}
    
    for dataset in datasets:
        baseline_cpe = np.mean([r.cpe for r in results_dict[dataset]["Baseline (Uniform k)"]])
        
        adaptive_cpe = np.mean([r.cpe for r in results_dict[dataset]["Adaptive k-Values"]])
        corrpres_cpe = np.mean([r.cpe for r in results_dict[dataset]["Correlation-Preserving"]])
        
        improvements["Adaptive"].append((baseline_cpe - adaptive_cpe) / baseline_cpe * 100)
        improvements["Corr-Pres"].append((baseline_cpe - corrpres_cpe) / baseline_cpe * 100)
    
    x2 = np.arange(len(datasets))
    width2 = 0.35
    
    bars1 = ax2.bar(x2 - width2/2, improvements["Adaptive"], width2, 
                   label='Adaptive', color='#e74c3c', alpha=0.8)
    bars2 = ax2.bar(x2 + width2/2, improvements["Corr-Pres"], width2,
                   label='Corr-Pres', color='#2ecc71', alpha=0.8)
    
    ax2.set_xlabel('Dataset', fontsize=11)
    ax2.set_ylabel('CPE Improvement (%)', fontsize=11)
    ax2.set_title('(b) Performance Improvement', fontsize=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(datasets)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure3_allocation_performance.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/figure3_allocation_performance.pdf", bbox_inches='tight')
    plt.close()
    
    print("  ✓ Figure 3: Allocation Performance saved")


def create_figure4(results_dict: dict, output_dir: str):
    """
    Create Figure 4: Correlation Analysis (Heatmaps)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Get best performing result for visualization
    financial_corrpres = results_dict["Financial"]["Correlation-Preserving"][0]
    
    # Original correlation matrix
    ax1 = axes[0]
    n_attrs = financial_corrpres.correlation_matrix_original.shape[0]
    mask = np.triu(np.ones((n_attrs, n_attrs), dtype=bool))
    
    sns.heatmap(financial_corrpres.correlation_matrix_original,
               mask=mask, cmap='RdBu_r', center=0,
               vmin=-1, vmax=1, annot=False,
               square=True, ax=ax1,
               cbar_kws={"shrink": 0.8, "label": "Correlation"})
    ax1.set_title('(a) Original Correlations', fontsize=12)
    ax1.set_xlabel('Attribute')
    ax1.set_ylabel('Attribute')
    
    # Best method correlation matrix
    ax2 = axes[1]
    sns.heatmap(financial_corrpres.correlation_matrix_synthetic,
               mask=mask, cmap='RdBu_r', center=0,
               vmin=-1, vmax=1, annot=False,
               square=True, ax=ax2,
               cbar_kws={"shrink": 0.8, "label": "Correlation"})
    ax2.set_title('(b) Best Method: Correlation-Preserving', fontsize=12)
    ax2.set_xlabel('Attribute')
    ax2.set_ylabel('Attribute')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure4_correlation_analysis.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/figure4_correlation_analysis.pdf", bbox_inches='tight')
    plt.close()
    
    print("  ✓ Figure 4: Correlation Analysis saved")


def create_figure5(results_dict: dict, output_dir: str):
    """
    Create Figure 5: Utility Metrics
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Prepare data
    methods = ["Baseline (Uniform k)", "Adaptive k-Values", 
               "Correlation-Preserving", "Random k-Allocation"]
    short_names = ["Baseline", "Adaptive", "Corr-Pres", "Random"]
    
    # Panel (a): Importance Scores (for Financial dataset)
    ax1 = axes[0]
    financial_adaptive = results_dict["Financial"]["Adaptive k-Values"][0]
    attrs = list(financial_adaptive.attribute_metrics.keys())
    importance = [financial_adaptive.attribute_metrics[a].composite_importance for a in attrs]
    
    ax1.bar(range(len(attrs)), importance, color='#9b59b6', alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Attribute Index', fontsize=11)
    ax1.set_ylabel('Importance Score', fontsize=11)
    ax1.set_title('(a) Importance Scores', fontsize=12)
    ax1.set_xticks(range(len(attrs)))
    ax1.set_xticklabels([f'A{i}' for i in range(len(attrs))], fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    
    # Panel (b): Average Utility Metrics
    ax2 = axes[1]
    
    x = np.arange(2)  # UM Score and Propensity
    width = 0.18
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
    
    for i, method in enumerate(methods):
        um_vals = []
        prop_vals = []
        
        for dataset in results_dict.values():
            um_vals.extend([r.utility_measure for r in dataset[method]])
            prop_vals.extend([r.propensity_score for r in dataset[method]])
        
        values = [np.mean(um_vals), np.mean(prop_vals)]
        offset = (i - 1.5) * width
        ax2.bar(x + offset, values, width, label=short_names[i], color=colors[i], alpha=0.8)
    
    ax2.set_ylabel('Score', fontsize=11)
    ax2.set_title('(b) Average Utility Metrics', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['UM Score', 'Propensity'])
    ax2.legend(loc='lower right')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure5_utility_metrics.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/figure5_utility_metrics.pdf", bbox_inches='tight')
    plt.close()
    
    print("  ✓ Figure 5: Utility Metrics saved")


def create_figure6(results_dict: dict, output_dir: str, tau: float = 0.5):
    """
    Create Figure 6: Strong vs Weak Correlation Preservation
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Use Correlation-Preserving result from Financial dataset
    result = results_dict["Financial"]["Correlation-Preserving"][0]
    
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
    ax.scatter(strong_orig, strong_synth, c='#e74c3c', alpha=0.7, 
              s=80, label=f'Strong (|ρ|>{tau})', edgecolors='black', linewidths=0.5)
    ax.scatter(weak_orig, weak_synth, c='#3498db', alpha=0.7,
              s=80, label=f'Weak (|ρ|≤{tau})', edgecolors='black', linewidths=0.5)
    
    # Perfect preservation line
    ax.plot([-1, 1], [-1, 1], 'k--', alpha=0.6, linewidth=2, label='Perfect Preservation')
    
    ax.set_xlabel('Original Correlation', fontsize=12)
    ax.set_ylabel('Synthetic Correlation', fontsize=12)
    ax.set_title('Strong vs Weak Correlation Preservation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim(-0.3, 1.1)
    ax.set_ylim(-0.3, 1.1)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure6_strong_weak_correlation.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/figure6_strong_weak_correlation.pdf", bbox_inches='tight')
    plt.close()
    
    print("  ✓ Figure 6: Strong vs Weak Correlation saved")


def print_detailed_correlation_analysis(results_dict: dict):
    """Print detailed correlation analysis from financial dataset."""
    print("\n" + "-" * 60)
    print("Detailed Correlation Analysis (Financial Dataset)")
    print("-" * 60)
    
    result = results_dict["Financial"]["Correlation-Preserving"][0]
    corr_matrix = result.correlation_matrix_original
    attrs = list(result.attribute_metrics.keys())
    
    # Find and print strong correlations
    print("\nStrong Correlations (|ρ| > 0.5):")
    
    strong_pairs = []
    for i in range(len(attrs)):
        for j in range(i + 1, len(attrs)):
            if abs(corr_matrix[i, j]) > 0.5:
                strong_pairs.append((attrs[i], attrs[j], corr_matrix[i, j]))
    
    strong_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    
    for attr1, attr2, corr in strong_pairs[:10]:  # Top 10
        print(f"  • {attr1} ↔ {attr2}: ρ = {corr:.3f}")
    
    print(f"\nTotal strong correlations: {len(strong_pairs)}")


def save_results_json(results_dict: dict, output_dir: str):
    """Save numerical results to JSON for reproducibility."""
    output = {}
    
    for dataset_name, results in results_dict.items():
        output[dataset_name] = {}
        
        for method, result_list in results.items():
            output[dataset_name][method] = {
                "cpe": {
                    "mean": float(np.mean([r.cpe for r in result_list])),
                    "std": float(np.std([r.cpe for r in result_list])),
                    "values": [float(r.cpe) for r in result_list]
                },
                "utility_measure": {
                    "mean": float(np.mean([r.utility_measure for r in result_list])),
                    "std": float(np.std([r.utility_measure for r in result_list])),
                    "values": [float(r.utility_measure) for r in result_list]
                },
                "propensity_score": {
                    "mean": float(np.mean([r.propensity_score for r in result_list])),
                    "std": float(np.std([r.propensity_score for r in result_list])),
                    "values": [float(r.propensity_score) for r in result_list]
                }
            }
    
    with open(f"{output_dir}/results.json", 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"  ✓ Numerical results saved to {output_dir}/results.json")


def main():
    """Main experimental pipeline."""
    parser = argparse.ArgumentParser(description='AdkACoPP Experimental Pipeline')
    parser.add_argument('--n_runs', type=int, default=30, 
                       help='Number of experimental runs (default: 30)')
    parser.add_argument('--k_base', type=int, default=5,
                       help='Base k-value for k-anonymity (default: 5)')
    parser.add_argument('--alpha', type=float, default=0.7,
                       help='Importance weight for Algorithm 1 (default: 0.7)')
    parser.add_argument('--tau', type=float, default=0.5,
                       help='Correlation threshold for Algorithm 2 (default: 0.5)')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory (default: results)')
    parser.add_argument('--financial_n', type=int, default=1000,
                       help='Number of records in financial dataset')
    parser.add_argument('--healthcare_n', type=int, default=1500,
                       help='Number of records in healthcare dataset')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print_header("AdkACoPP: Complete Experimental Pipeline")
    print(f"\nExperiment Configuration:")
    print(f"  • Number of runs: {args.n_runs}")
    print(f"  • Base k-value: {args.k_base}")
    print(f"  • Alpha (importance weight): {args.alpha}")
    print(f"  • Tau (correlation threshold): {args.tau}")
    print(f"  • Output directory: {args.output_dir}")
    
    start_time = time.time()
    
    # Step 1: Generate Datasets
    print_header("Step 1: Dataset Generation")
    
    print(f"\nGenerating Financial dataset (n={args.financial_n})...")
    financial_data = generate_financial_dataset(n=args.financial_n, random_state=42)
    print(f"  Shape: {financial_data.shape}")
    print(f"  Attributes: {list(financial_data.columns)}")
    
    print(f"\nGenerating Healthcare dataset (n={args.healthcare_n})...")
    healthcare_data = generate_healthcare_dataset(n=args.healthcare_n, random_state=42)
    print(f"  Shape: {healthcare_data.shape}")
    print(f"  Attributes: {list(healthcare_data.columns)}")
    
    # Save datasets
    financial_data.to_csv(f"{args.output_dir}/financial_dataset.csv", index=False)
    healthcare_data.to_csv(f"{args.output_dir}/healthcare_dataset.csv", index=False)
    print(f"\n  ✓ Datasets saved to {args.output_dir}/")
    
    # Step 2: Run Experiments
    print_header("Step 2: Running Experiments")
    
    config = ExperimentConfig(
        n_runs=args.n_runs,
        k_base=args.k_base,
        alpha=args.alpha,
        tau=args.tau
    )
    
    evaluator = ExperimentEvaluator(config)
    
    financial_results = evaluator.run_experiment(financial_data, "Financial")
    healthcare_results = evaluator.run_experiment(healthcare_data, "Healthcare")
    
    results_dict = {
        "Financial": financial_results,
        "Healthcare": healthcare_results
    }
    
    # Step 3: Generate Tables
    print_header("Step 3: Generating Tables")
    
    print("\nTable 1: Correlation Preservation Error (CPE) Comparison")
    print("-" * 80)
    table1 = create_table1(results_dict, evaluator)
    print(table1.to_string(index=False))
    table1.to_csv(f"{args.output_dir}/table1_cpe_comparison.csv", index=False)
    
    print("\n\nTable 2: Comprehensive Utility Metrics")
    print("-" * 80)
    table2 = create_table2(results_dict)
    print(table2.to_string(index=False))
    table2.to_csv(f"{args.output_dir}/table2_utility_metrics.csv", index=False)
    
    # Step 4: Generate Figures
    print_header("Step 4: Generating Figures")
    
    # Set style for all figures
    plt.style.use('seaborn-v0_8-whitegrid')
    
    create_figure2(results_dict, args.output_dir)
    create_figure3(results_dict, args.output_dir)
    create_figure4(results_dict, args.output_dir)
    create_figure5(results_dict, args.output_dir)
    create_figure6(results_dict, args.output_dir, tau=args.tau)
    
    # Step 5: Detailed Analysis
    print_header("Step 5: Detailed Analysis")
    print_detailed_correlation_analysis(results_dict)
    
    # Step 6: Statistical Significance
    print_header("Step 6: Statistical Significance Testing")
    
    for dataset_name, results in results_dict.items():
        print(f"\n{dataset_name} Dataset:")
        print("-" * 40)
        
        comparisons = evaluator.full_comparison(results)
        
        for test in comparisons:
            if test.metric == "cpe":
                sig_marker = "***" if test.p_value < 0.001 else "**" if test.p_value < 0.01 else "*" if test.p_value < 0.05 else ""
                print(f"  {test.method2} vs Baseline:")
                print(f"    Δ CPE: {test.method1_mean - test.method2_mean:.4f}")
                print(f"    p-value: {test.p_value:.6f} {sig_marker}")
                print(f"    Effect size (d): {test.effect_size:.3f}")
    
    # Step 7: Save All Results
    print_header("Step 7: Saving Results")
    
    save_results_json(results_dict, args.output_dir)
    
    # Generate comprehensive report
    report = generate_full_report(results_dict, evaluator, args.output_dir)
    print(f"  ✓ Full report saved to {args.output_dir}/evaluation_report.md")
    
    # Timing
    elapsed_time = time.time() - start_time
    
    print_header("Experiment Complete!")
    print(f"\nTotal execution time: {elapsed_time:.1f} seconds")
    print(f"Results saved to: {args.output_dir}/")
    print("\nGenerated files:")
    
    for f in sorted(output_dir.glob("*")):
        print(f"  • {f.name}")
    
    # Final Summary
    print("\n" + "=" * 80)
    print("KEY FINDINGS SUMMARY")
    print("=" * 80)
    
    for dataset_name, results in results_dict.items():
        baseline_cpe = np.mean([r.cpe for r in results["Baseline (Uniform k)"]])
        adaptive_cpe = np.mean([r.cpe for r in results["Adaptive k-Values"]])
        corrpres_cpe = np.mean([r.cpe for r in results["Correlation-Preserving"]])
        
        adaptive_imp = (baseline_cpe - adaptive_cpe) / baseline_cpe * 100
        corrpres_imp = (baseline_cpe - corrpres_cpe) / baseline_cpe * 100
        
        print(f"\n{dataset_name} Dataset:")
        print(f"  • Baseline CPE: {baseline_cpe:.4f}")
        print(f"  • Adaptive k-Values: {adaptive_cpe:.4f} ({adaptive_imp:+.1f}% improvement)")
        print(f"  • Correlation-Preserving: {corrpres_cpe:.4f} ({corrpres_imp:+.1f}% improvement)")
        
        best_method = "Correlation-Preserving" if corrpres_imp > adaptive_imp else "Adaptive k-Values"
        print(f"  → Best method: {best_method}")


if __name__ == "__main__":
    main()
