# AdkACoPP: Adaptive k-Value Allocation and Correlation-Preserving Permutation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**Improving Privacy-Utility Trade-offs in Rank-Based Synthetic Data Generation**

## Overview

AdkACoPP is a novel attribute-adaptive k-anonymity framework for permutation-based synthetic data generation. It addresses the fundamental limitation of existing methods that apply uniform privacy protection to all data attributes, regardless of their analytical importance or correlation structure.

### Key Contributions

1. **Adaptive k-Value Allocation (Algorithm 1)**: Uses correlation centrality and information content to compute attribute importance scores, then assigns differentiated k-values that optimize utility preservation for analytically critical attributes.

2. **Correlation-Preserving Permutation (Algorithm 2)**: Specifically targets strong statistical relationships (|ρ| > 0.5) for preservation while allowing enhanced privacy protection for weakly correlated attributes.

### Results

- **6.1-9.6% improvement** in correlation preservation over uniform privacy approaches
- Strong k-anonymity guarantees maintained
- Minimal computational overhead (<5% increase over baseline)

## Installation

```bash
git clone https://github.com/yourusername/adkacopp.git
cd adkacopp
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from adkacopp import AdkACoPP, generate_financial_dataset

# Generate sample data
data = generate_financial_dataset(n=1000, random_state=42)

# Initialize framework
framework = AdkACoPP(alpha=0.7, tau=0.5, random_state=42)

# Analyze data characteristics
analysis = framework.analyze_data(data)
print(f"Recommended method: {analysis['recommendation']}")

# Generate synthetic data using all methods
results = framework.generate_all(data, k_base=5)

# Compare results
for method_name, result in results.items():
    print(f"{method_name}: CPE={result.cpe:.4f}, UM={result.utility_measure:.4f}")
```

### Using Individual Algorithms

```python
from adkacopp import AdaptiveKValueAllocation, CorrelationPreservingPermutation

# Algorithm 1: Adaptive k-Value Allocation
adaptive = AdaptiveKValueAllocation(alpha=0.7, random_state=42)
result1 = adaptive.generate(data, k_base=5)

# Algorithm 2: Correlation-Preserving Permutation
corr_pres = CorrelationPreservingPermutation(tau=0.5, random_state=42)
result2 = corr_pres.generate(data, k_base=5)

# Access detailed metrics
for attr, metrics in result1.attribute_metrics.items():
    print(f"{attr}: importance={metrics.composite_importance:.3f}, k={metrics.assigned_k}")
```

## Running Experiments

To reproduce all experiments from the paper:

```bash
# Full experimental pipeline (30 runs per method)
python run_experiments.py --n_runs 30 --output_dir results

# Quick test (10 runs)
python run_experiments.py --n_runs 10 --output_dir quick_test

# Custom configuration
python run_experiments.py \
    --n_runs 50 \
    --k_base 5 \
    --alpha 0.7 \
    --tau 0.5 \
    --financial_n 2000 \
    --healthcare_n 3000 \
    --output_dir my_experiments
```

### Output Files

The experiment generates:

```
results/
├── financial_dataset.csv       # Generated financial microdata
├── healthcare_dataset.csv      # Generated healthcare records
├── table1_cpe_comparison.csv   # Table 1 from paper
├── table2_utility_metrics.csv  # Table 2 from paper
├── figure2_cpe_comparison.png  # CPE comparison bar chart
├── figure3_allocation_performance.png
├── figure4_correlation_analysis.png
├── figure5_utility_metrics.png
├── figure6_strong_weak_correlation.png
├── results.json                # All numerical results
└── evaluation_report.md        # Comprehensive markdown report
```

## API Reference

### Core Classes

#### `AdkACoPP`
Main framework combining both algorithms with automatic method selection.

```python
AdkACoPP(alpha=0.7, tau=0.5, random_state=None)
```

**Parameters:**
- `alpha`: Weight for correlation centrality in importance calculation (default: 0.7)
- `tau`: Correlation threshold for strong relationships (default: 0.5)
- `random_state`: Random seed for reproducibility

**Methods:**
- `analyze_data(data)`: Analyze dataset characteristics and recommend method
- `generate_all(data, k_base)`: Generate synthetic data using all methods
- `generate_optimal(data, k_base)`: Generate using recommended method

#### `AdaptiveKValueAllocation`
Algorithm 1 implementation.

```python
AdaptiveKValueAllocation(alpha=0.7, random_state=None)
```

#### `CorrelationPreservingPermutation`
Algorithm 2 implementation.

```python
CorrelationPreservingPermutation(tau=0.5, random_state=None)
```

### Data Structures

#### `SyntheticDataResult`
Result container with all generated data and metrics.

```python
@dataclass
class SyntheticDataResult:
    synthetic_data: pd.DataFrame          # Generated synthetic data
    attribute_metrics: Dict[str, AttributeMetrics]
    correlation_matrix_original: np.ndarray
    correlation_matrix_synthetic: np.ndarray
    cpe: float                            # Correlation Preservation Error
    utility_measure: float                # UM score
    propensity_score: float               # Distribution similarity
    entropy_bounds: Dict[str, Tuple[float, float]]
    method_name: str
    parameters: Dict
```

#### `AttributeMetrics`
Per-attribute analysis results.

```python
@dataclass
class AttributeMetrics:
    name: str
    index: int
    correlation_centrality: float
    information_content: float
    composite_importance: float
    privacy_tier: PrivacyTier  # HIGH, MEDIUM, or LOW
    assigned_k: int
    strong_correlations: List[Tuple[str, float]]
```

## Method Selection Guidelines

| Dataset Characteristics | Recommended Method |
|------------------------|-------------------|
| Many strong correlations (>10) | Correlation-Preserving Permutation |
| High variance heterogeneity | Adaptive k-Value Allocation |
| Mixed characteristics | Use `analyze_data()` for recommendation |

## Evaluation Metrics

1. **Correlation Preservation Error (CPE)**: Measures how well correlations are preserved
   ```
   CPE = (1/m²) × Σᵢⱼ |ρᵢⱼ^(orig) - ρᵢⱼ^(synth)|
   ```

2. **Utility Measure (UM)**: Based on marginal distribution preservation

3. **Propensity Score**: Measures distribution similarity (closer to 0.5 is better)

4. **Entropy Bounds**: Privacy guarantee per attribute
   ```
   H(Zᵢ|Y) ∈ [log₂(kᵢ), log₂(n - ⌊n/kᵢ⌋kᵢ)] bits
   ```

## Citation

If you use AdkACoPP in your research, please cite:

```bibtex
@article{adom2024adkacopp,
  title={AdkACoPP: Improving Privacy-Utility Trade-offs in Rank-Based Synthetic Data Generation},
  author={Adom, Emmanuel Nana Kwame},
  journal={[Journal/Conference]},
  year={2024},
  institution={Kwame Nkrumah University of Science and Technology}
}
```

## References

- Domingo-Ferrer, J., Muralidhar, K., & Martínez, S. (2024). Synthetic data generation via the permutation paradigm with optional k-anonymity. *IEEE TDSC*.
- Zhang, S., et al. (2017). Efficient kNN classification with different numbers of nearest neighbors. *IEEE TNNLS*.
- McKenna, R., et al. (2018). Optimizing error of high-dimensional statistical queries under differential privacy. *VLDB*.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Emmanuel Nana Kwame Adom**  
Kwame Nkrumah University of Science and Technology  
Kumasi, Ghana

## Acknowledgments

This work builds upon the permutation paradigm introduced by Domingo-Ferrer et al. (2024) and extends it with adaptive privacy allocation mechanisms.
