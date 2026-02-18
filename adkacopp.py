"""
AdkACoPP: Adaptive k-Value Allocation and Correlation-Preserving Permutation
for Privacy-Utility Trade-offs in Rank-Based Synthetic Data Generation

Author: Emmanuel Nana Kwame Adom
Institution: Kwame Nkrumah University of Science and Technology

This implementation provides:
1. Adaptive k-Value Allocation (Algorithm 1)
2. Correlation-Preserving Permutation (Algorithm 2)
3. Baseline methods for comparison
4. Comprehensive evaluation metrics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import warnings
from scipy import stats
from abc import ABC, abstractmethod


class PrivacyTier(Enum):
    """Privacy tier classification for attributes."""
    HIGH_IMPORTANCE = "high"      # Lower k-value (less privacy, more utility)
    MEDIUM_IMPORTANCE = "medium"  # Base k-value
    LOW_IMPORTANCE = "low"        # Higher k-value (more privacy, less utility)


@dataclass
class AttributeMetrics:
    """Metrics computed for each attribute."""
    name: str
    index: int
    correlation_centrality: float
    information_content: float
    composite_importance: float
    privacy_tier: PrivacyTier
    assigned_k: int
    strong_correlations: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class SyntheticDataResult:
    """Result container for synthetic data generation."""
    synthetic_data: pd.DataFrame
    attribute_metrics: Dict[str, AttributeMetrics]
    correlation_matrix_original: np.ndarray
    correlation_matrix_synthetic: np.ndarray
    cpe: float  # Correlation Preservation Error
    utility_measure: float
    propensity_score: float
    entropy_bounds: Dict[str, Tuple[float, float]]
    method_name: str
    parameters: Dict


class BaseSyntheticGenerator(ABC):
    """Abstract base class for synthetic data generators."""
    
    def __init__(self, random_state: Optional[int] = None):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
    
    @abstractmethod
    def generate(self, data: pd.DataFrame, k_base: int = 5) -> SyntheticDataResult:
        """Generate synthetic data from original data."""
        pass
    
    def _compute_correlation_matrix(self, data: pd.DataFrame) -> np.ndarray:
        """Compute Pearson correlation matrix for numerical columns."""
        numeric_data = data.select_dtypes(include=[np.number])
        return numeric_data.corr().values
    
    def _controlled_permutation(self, ranks: np.ndarray, k: int, n: int) -> np.ndarray:
        """
        Implement controlled permutation within k-sized blocks.
        
        This is the core permutation mechanism from Domingo-Ferrer et al. (2024).
        Each value can only move within a window of size k, providing k-anonymity.
        
        Args:
            ranks: Original rank values
            k: Block size for permutation (k-anonymity parameter)
            n: Total number of records
            
        Returns:
            Permuted ranks
        """
        permuted = np.copy(ranks)
        
        # Process in blocks of size k
        num_blocks = n // k
        remainder = n % k
        
        for block_idx in range(num_blocks):
            start = block_idx * k
            end = start + k
            block_indices = np.arange(start, end)
            self.rng.shuffle(block_indices)
            permuted[start:end] = ranks[block_indices]
        
        # Handle remainder
        if remainder > 0:
            start = num_blocks * k
            remainder_indices = np.arange(start, n)
            self.rng.shuffle(remainder_indices)
            permuted[start:n] = ranks[remainder_indices]
        
        return permuted
    
    def _rank_to_value_mapping(self, original_values: np.ndarray, 
                                permuted_ranks: np.ndarray) -> np.ndarray:
        """
        Map permuted ranks back to values using the standard mapping procedure.
        
        Args:
            original_values: Original attribute values
            permuted_ranks: Permuted rank indices
            
        Returns:
            Synthetic values corresponding to permuted ranks
        """
        sorted_values = np.sort(original_values)
        return sorted_values[permuted_ranks.astype(int)]
    
    def _compute_cpe(self, corr_orig: np.ndarray, corr_synth: np.ndarray) -> float:
        """
        Compute Correlation Preservation Error (CPE).
        
        CPE = (1/m²) * Σᵢⱼ |ρᵢⱼ^(orig) - ρᵢⱼ^(synth)|
        """
        m = corr_orig.shape[0]
        # Handle NaN values (can occur with constant columns)
        diff = np.abs(corr_orig - corr_synth)
        diff = np.nan_to_num(diff, nan=0.0)
        return np.sum(diff) / (m * m)
    
    def _compute_utility_measure(self, original: pd.DataFrame, 
                                  synthetic: pd.DataFrame) -> float:
        """
        Compute Utility Measure (UM) following Domingo-Ferrer et al. (2024).
        
        Based on preservation of marginal distributions.
        """
        numeric_cols = original.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return 0.0
        
        utilities = []
        for col in numeric_cols:
            orig_vals = original[col].dropna()
            synth_vals = synthetic[col].dropna()
            
            if len(orig_vals) == 0 or len(synth_vals) == 0:
                continue
            
            # Compare means and standard deviations
            mean_diff = abs(orig_vals.mean() - synth_vals.mean()) / (orig_vals.std() + 1e-10)
            std_diff = abs(orig_vals.std() - synth_vals.std()) / (orig_vals.std() + 1e-10)
            
            # Utility is inverse of normalized difference
            col_utility = 1.0 / (1.0 + mean_diff + std_diff)
            utilities.append(col_utility)
        
        return np.mean(utilities) if utilities else 0.0
    
    def _compute_propensity_score(self, original: pd.DataFrame, 
                                   synthetic: pd.DataFrame) -> float:
        """
        Compute propensity score-based utility assessment.
        
        Measures how well synthetic data mimics real data distribution.
        A score close to 0.5 indicates perfect matching.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
        
        # Prepare data
        orig_numeric = original.select_dtypes(include=[np.number]).copy()
        synth_numeric = synthetic.select_dtypes(include=[np.number]).copy()
        
        common_cols = list(set(orig_numeric.columns) & set(synth_numeric.columns))
        if len(common_cols) == 0:
            return 0.5
        
        orig_numeric = orig_numeric[common_cols].dropna()
        synth_numeric = synth_numeric[common_cols].dropna()
        
        # Create labels (0 = original, 1 = synthetic)
        n_orig = len(orig_numeric)
        n_synth = len(synth_numeric)
        
        X = pd.concat([orig_numeric, synth_numeric], ignore_index=True)
        y = np.concatenate([np.zeros(n_orig), np.ones(n_synth)])
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train classifier with cross-validation
        try:
            clf = LogisticRegression(max_iter=1000, random_state=self.random_state)
            scores = cross_val_score(clf, X_scaled, y, cv=5, scoring='accuracy')
            
            # Perfect synthetic data would give accuracy of 0.5 (random guessing)
            # Transform to utility score where higher is better
            avg_accuracy = np.mean(scores)
            propensity_utility = 1 - 2 * abs(avg_accuracy - 0.5)
            return max(0, min(1, propensity_utility))
        except Exception:
            return 0.5
    
    def _compute_entropy_bounds(self, k_values: Dict[str, int], 
                                 n: int) -> Dict[str, Tuple[float, float]]:
        """
        Compute entropy-based privacy bounds for each attribute.
        
        H(Zᵢ|Y) ∈ [log₂(kᵢ), log₂(n - ⌊n/kᵢ⌋kᵢ)] bits
        """
        entropy_bounds = {}
        for attr, k in k_values.items():
            lower_bound = np.log2(k)
            remainder = n - (n // k) * k
            if remainder > 0:
                upper_bound = np.log2(max(k, remainder))
            else:
                upper_bound = np.log2(k)
            entropy_bounds[attr] = (lower_bound, upper_bound)
        return entropy_bounds


class UniformKGenerator(BaseSyntheticGenerator):
    """
    Baseline: Uniform k-value allocation (Domingo-Ferrer et al., 2024).
    
    Applies the same k-value to all attributes.
    """
    
    def generate(self, data: pd.DataFrame, k_base: int = 5) -> SyntheticDataResult:
        """Generate synthetic data using uniform k-values."""
        n = len(data)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        synthetic_data = data.copy()
        k_values = {}
        
        # Apply same k to all attributes
        for col in numeric_cols:
            k_values[col] = k_base
            original_values = data[col].values
            ranks = np.argsort(np.argsort(original_values))
            permuted_ranks = self._controlled_permutation(ranks, k_base, n)
            synthetic_data[col] = self._rank_to_value_mapping(original_values, permuted_ranks)
        
        # Compute metrics
        corr_orig = self._compute_correlation_matrix(data)
        corr_synth = self._compute_correlation_matrix(synthetic_data)
        
        # Create attribute metrics (uniform - no differentiation)
        attr_metrics = {}
        for col in numeric_cols:
            attr_metrics[col] = AttributeMetrics(
                name=col,
                index=numeric_cols.index(col),
                correlation_centrality=0.0,
                information_content=0.0,
                composite_importance=0.0,
                privacy_tier=PrivacyTier.MEDIUM_IMPORTANCE,
                assigned_k=k_base
            )
        
        return SyntheticDataResult(
            synthetic_data=synthetic_data,
            attribute_metrics=attr_metrics,
            correlation_matrix_original=corr_orig,
            correlation_matrix_synthetic=corr_synth,
            cpe=self._compute_cpe(corr_orig, corr_synth),
            utility_measure=self._compute_utility_measure(data, synthetic_data),
            propensity_score=self._compute_propensity_score(data, synthetic_data),
            entropy_bounds=self._compute_entropy_bounds(k_values, n),
            method_name="Uniform k-Value (Baseline)",
            parameters={"k_base": k_base}
        )


class RandomKGenerator(BaseSyntheticGenerator):
    """
    Control: Random k-value allocation.
    
    Assigns random k-values to demonstrate need for principled allocation.
    """
    
    def generate(self, data: pd.DataFrame, k_base: int = 5, 
                 k_range: Tuple[int, int] = (2, 10)) -> SyntheticDataResult:
        """Generate synthetic data using random k-values."""
        n = len(data)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        synthetic_data = data.copy()
        k_values = {}
        
        # Assign random k to each attribute
        for col in numeric_cols:
            k = self.rng.integers(k_range[0], k_range[1] + 1)
            k_values[col] = k
            original_values = data[col].values
            ranks = np.argsort(np.argsort(original_values))
            permuted_ranks = self._controlled_permutation(ranks, k, n)
            synthetic_data[col] = self._rank_to_value_mapping(original_values, permuted_ranks)
        
        corr_orig = self._compute_correlation_matrix(data)
        corr_synth = self._compute_correlation_matrix(synthetic_data)
        
        attr_metrics = {}
        for col in numeric_cols:
            attr_metrics[col] = AttributeMetrics(
                name=col,
                index=numeric_cols.index(col),
                correlation_centrality=0.0,
                information_content=0.0,
                composite_importance=0.0,
                privacy_tier=PrivacyTier.MEDIUM_IMPORTANCE,
                assigned_k=k_values[col]
            )
        
        return SyntheticDataResult(
            synthetic_data=synthetic_data,
            attribute_metrics=attr_metrics,
            correlation_matrix_original=corr_orig,
            correlation_matrix_synthetic=corr_synth,
            cpe=self._compute_cpe(corr_orig, corr_synth),
            utility_measure=self._compute_utility_measure(data, synthetic_data),
            propensity_score=self._compute_propensity_score(data, synthetic_data),
            entropy_bounds=self._compute_entropy_bounds(k_values, n),
            method_name="Random k-Allocation (Control)",
            parameters={"k_base": k_base, "k_range": k_range}
        )


class AdaptiveKValueAllocation(BaseSyntheticGenerator):
    """
    Algorithm 1: Adaptive k-Value Allocation
    
    Uses correlation centrality and information content to derive 
    attribute-specific k-values that optimize the privacy-utility trade-off.
    
    Attributes with high analytical importance receive lower k-values
    (better utility preservation), while less important attributes 
    receive higher k-values (stronger privacy protection).
    """
    
    def __init__(self, alpha: float = 0.7, random_state: Optional[int] = None):
        """
        Initialize Adaptive k-Value Allocation.
        
        Args:
            alpha: Weight for correlation centrality vs information content.
                   Higher alpha emphasizes correlation structure (default: 0.7)
            random_state: Random seed for reproducibility
        """
        super().__init__(random_state)
        self.alpha = alpha
    
    def _compute_correlation_centrality(self, corr_matrix: np.ndarray, 
                                         attr_idx: int) -> float:
        """
        Compute correlation centrality for an attribute.
        
        centrality(i) = Σⱼ |ρᵢⱼ| - 1
        
        Measures how strongly an attribute relates to other variables.
        """
        row = corr_matrix[attr_idx, :]
        centrality = np.sum(np.abs(row)) - 1  # Subtract self-correlation
        return centrality
    
    def _compute_information_content(self, data: pd.DataFrame, 
                                      col: str) -> float:
        """
        Compute normalized information content based on variance.
        
        information(i) = Var(Xᵢ) / max_j(Var(Xⱼ))
        
        Higher variance indicates greater information richness.
        """
        numeric_data = data.select_dtypes(include=[np.number])
        variances = numeric_data.var()
        max_var = variances.max()
        
        if max_var == 0:
            return 0.0
        
        return variances[col] / max_var
    
    def _compute_composite_importance(self, centrality: float, 
                                       information: float,
                                       max_centrality: float) -> float:
        """
        Compute composite importance score.
        
        importance(i) = α × centrality(i) + (1-α) × information(i)
        """
        # Normalize centrality to [0, 1]
        norm_centrality = centrality / max_centrality if max_centrality > 0 else 0
        
        return self.alpha * norm_centrality + (1 - self.alpha) * information
    
    def _assign_privacy_tier(self, importance: float, 
                              tertile_thresholds: Tuple[float, float]) -> PrivacyTier:
        """Assign privacy tier based on importance score tertiles."""
        low_threshold, high_threshold = tertile_thresholds
        
        if importance >= high_threshold:
            return PrivacyTier.HIGH_IMPORTANCE
        elif importance >= low_threshold:
            return PrivacyTier.MEDIUM_IMPORTANCE
        else:
            return PrivacyTier.LOW_IMPORTANCE
    
    def _compute_k_value(self, tier: PrivacyTier, k_base: int) -> int:
        """
        Compute k-value based on privacy tier.
        
        High importance: k = max(2, k_base - 2)
        Medium importance: k = k_base
        Low importance: k = k_base + 3
        """
        if tier == PrivacyTier.HIGH_IMPORTANCE:
            return max(2, k_base - 2)
        elif tier == PrivacyTier.MEDIUM_IMPORTANCE:
            return k_base
        else:  # LOW_IMPORTANCE
            return k_base + 3
    
    def generate(self, data: pd.DataFrame, k_base: int = 5) -> SyntheticDataResult:
        """
        Generate synthetic data using adaptive k-value allocation.
        
        Steps:
        1. Compute correlation matrix
        2. Calculate importance scores for all attributes
        3. Rank and partition into tertiles
        4. Assign differentiated k-values
        5. Apply controlled permutation
        6. Generate synthetic data
        """
        n = len(data)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        m = len(numeric_cols)
        
        # Step 1: Compute correlation matrix
        corr_matrix = self._compute_correlation_matrix(data)
        
        # Step 2: Calculate importance scores
        centralities = []
        informations = []
        
        for i, col in enumerate(numeric_cols):
            centralities.append(self._compute_correlation_centrality(corr_matrix, i))
            informations.append(self._compute_information_content(data, col))
        
        max_centrality = max(centralities) if centralities else 1.0
        
        importance_scores = []
        for cent, info in zip(centralities, informations):
            importance_scores.append(
                self._compute_composite_importance(cent, info, max_centrality)
            )
        
        # Step 3: Compute tertile thresholds
        sorted_scores = sorted(importance_scores)
        low_threshold = sorted_scores[m // 3] if m >= 3 else sorted_scores[0]
        high_threshold = sorted_scores[2 * m // 3] if m >= 3 else sorted_scores[-1]
        
        # Steps 4-6: Assign k-values and generate synthetic data
        synthetic_data = data.copy()
        attr_metrics = {}
        k_values = {}
        
        for i, col in enumerate(numeric_cols):
            # Assign tier and k-value
            tier = self._assign_privacy_tier(
                importance_scores[i], 
                (low_threshold, high_threshold)
            )
            k = self._compute_k_value(tier, k_base)
            k_values[col] = k
            
            # Find strong correlations for this attribute
            strong_corrs = []
            for j, other_col in enumerate(numeric_cols):
                if i != j and abs(corr_matrix[i, j]) > 0.5:
                    strong_corrs.append((other_col, corr_matrix[i, j]))
            
            attr_metrics[col] = AttributeMetrics(
                name=col,
                index=i,
                correlation_centrality=centralities[i],
                information_content=informations[i],
                composite_importance=importance_scores[i],
                privacy_tier=tier,
                assigned_k=k,
                strong_correlations=strong_corrs
            )
            
            # Apply controlled permutation
            original_values = data[col].values
            ranks = np.argsort(np.argsort(original_values))
            permuted_ranks = self._controlled_permutation(ranks, k, n)
            synthetic_data[col] = self._rank_to_value_mapping(original_values, permuted_ranks)
        
        # Compute evaluation metrics
        corr_synth = self._compute_correlation_matrix(synthetic_data)
        
        return SyntheticDataResult(
            synthetic_data=synthetic_data,
            attribute_metrics=attr_metrics,
            correlation_matrix_original=corr_matrix,
            correlation_matrix_synthetic=corr_synth,
            cpe=self._compute_cpe(corr_matrix, corr_synth),
            utility_measure=self._compute_utility_measure(data, synthetic_data),
            propensity_score=self._compute_propensity_score(data, synthetic_data),
            entropy_bounds=self._compute_entropy_bounds(k_values, n),
            method_name="Adaptive k-Value Allocation (AdkACoPP Algorithm 1)",
            parameters={"k_base": k_base, "alpha": self.alpha}
        )


class CorrelationPreservingPermutation(BaseSyntheticGenerator):
    """
    Algorithm 2: Correlation-Preserving Permutation
    
    Specifically targets strong statistical relationships (|ρ| > τ) for 
    preservation while allowing enhanced privacy protection for weakly 
    correlated attributes.
    """
    
    def __init__(self, tau: float = 0.5, random_state: Optional[int] = None):
        """
        Initialize Correlation-Preserving Permutation.
        
        Args:
            tau: Correlation threshold for "strong" relationships (default: 0.5)
            random_state: Random seed for reproducibility
        """
        super().__init__(random_state)
        self.tau = tau
    
    def _identify_strong_correlations(self, corr_matrix: np.ndarray, 
                                       col_names: List[str]) -> set:
        """
        Identify attribute pairs with strong correlations.
        
        S = {(i, j) : |ρᵢⱼ| > τ}
        """
        m = corr_matrix.shape[0]
        strong_pairs = set()
        
        for i in range(m):
            for j in range(i + 1, m):
                if abs(corr_matrix[i, j]) > self.tau:
                    strong_pairs.add((col_names[i], col_names[j]))
        
        return strong_pairs
    
    def _partition_attributes(self, strong_pairs: set, 
                               col_names: List[str]) -> Tuple[set, set]:
        """
        Partition attributes into strongly and weakly correlated sets.
        
        strong_attrs = {i : ∃j such that (i, j) ∈ S}
        weak_attrs = remaining attributes
        """
        strong_attrs = set()
        
        for pair in strong_pairs:
            strong_attrs.add(pair[0])
            strong_attrs.add(pair[1])
        
        weak_attrs = set(col_names) - strong_attrs
        
        return strong_attrs, weak_attrs
    
    def generate(self, data: pd.DataFrame, k_base: int = 5) -> SyntheticDataResult:
        """
        Generate synthetic data using correlation-preserving permutation.
        
        Steps:
        1. Compute pairwise correlation matrix
        2. Identify strong correlation set S
        3. Partition attributes into strong/weak
        4. Apply targeted permutation with differentiated k-values
        5. Generate synthetic data
        """
        n = len(data)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Step 1: Compute correlation matrix
        corr_matrix = self._compute_correlation_matrix(data)
        
        # Step 2: Identify strong correlations
        strong_pairs = self._identify_strong_correlations(corr_matrix, numeric_cols)
        
        # Step 3: Partition attributes
        strong_attrs, weak_attrs = self._partition_attributes(strong_pairs, numeric_cols)
        
        # Steps 4-5: Apply targeted permutation
        synthetic_data = data.copy()
        attr_metrics = {}
        k_values = {}
        
        for i, col in enumerate(numeric_cols):
            # Determine k-value based on partition
            if col in strong_attrs:
                k = max(2, k_base - 2)
                tier = PrivacyTier.HIGH_IMPORTANCE
            else:
                k = k_base + 2
                tier = PrivacyTier.LOW_IMPORTANCE
            
            k_values[col] = k
            
            # Find strong correlations for this attribute
            strong_corrs = []
            for j, other_col in enumerate(numeric_cols):
                if i != j and abs(corr_matrix[i, j]) > self.tau:
                    strong_corrs.append((other_col, corr_matrix[i, j]))
            
            # Compute centrality and information for reporting
            centrality = np.sum(np.abs(corr_matrix[i, :])) - 1
            
            attr_metrics[col] = AttributeMetrics(
                name=col,
                index=i,
                correlation_centrality=centrality,
                information_content=0.0,  # Not used in this algorithm
                composite_importance=1.0 if col in strong_attrs else 0.0,
                privacy_tier=tier,
                assigned_k=k,
                strong_correlations=strong_corrs
            )
            
            # Apply controlled permutation
            original_values = data[col].values
            ranks = np.argsort(np.argsort(original_values))
            permuted_ranks = self._controlled_permutation(ranks, k, n)
            synthetic_data[col] = self._rank_to_value_mapping(original_values, permuted_ranks)
        
        # Compute evaluation metrics
        corr_synth = self._compute_correlation_matrix(synthetic_data)
        
        return SyntheticDataResult(
            synthetic_data=synthetic_data,
            attribute_metrics=attr_metrics,
            correlation_matrix_original=corr_matrix,
            correlation_matrix_synthetic=corr_synth,
            cpe=self._compute_cpe(corr_matrix, corr_synth),
            utility_measure=self._compute_utility_measure(data, synthetic_data),
            propensity_score=self._compute_propensity_score(data, synthetic_data),
            entropy_bounds=self._compute_entropy_bounds(k_values, n),
            method_name="Correlation-Preserving Permutation (AdkACoPP Algorithm 2)",
            parameters={"k_base": k_base, "tau": self.tau}
        )


class AdkACoPP:
    """
    Main AdkACoPP Framework
    
    Combines both algorithms and provides automatic method selection
    based on data characteristics.
    """
    
    def __init__(self, alpha: float = 0.7, tau: float = 0.5, 
                 random_state: Optional[int] = None):
        """
        Initialize AdkACoPP framework.
        
        Args:
            alpha: Weight for correlation centrality in Algorithm 1
            tau: Correlation threshold for Algorithm 2
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.tau = tau
        self.random_state = random_state
        
        # Initialize all generators
        self.adaptive_k = AdaptiveKValueAllocation(alpha, random_state)
        self.corr_preserving = CorrelationPreservingPermutation(tau, random_state)
        self.baseline = UniformKGenerator(random_state)
        self.random = RandomKGenerator(random_state)
    
    def analyze_data(self, data: pd.DataFrame) -> Dict:
        """
        Analyze data characteristics to recommend optimal method.
        
        Returns:
            Dictionary with analysis results and recommendation
        """
        numeric_data = data.select_dtypes(include=[np.number])
        corr_matrix = numeric_data.corr().values
        m = corr_matrix.shape[0]
        
        # Count strong correlations
        strong_count = 0
        for i in range(m):
            for j in range(i + 1, m):
                if abs(corr_matrix[i, j]) > self.tau:
                    strong_count += 1
        
        # Compute variance heterogeneity
        variances = numeric_data.var()
        var_cv = variances.std() / variances.mean() if variances.mean() > 0 else 0
        
        # Recommendation logic
        if strong_count >= 10:
            recommendation = "Correlation-Preserving Permutation"
            reason = f"Dataset has {strong_count} strong correlations (|ρ| > {self.tau})"
        elif var_cv > 1.0:
            recommendation = "Adaptive k-Value Allocation"
            reason = f"High variance heterogeneity (CV = {var_cv:.2f})"
        else:
            recommendation = "Both methods viable"
            reason = "Dataset characteristics are balanced"
        
        return {
            "n_records": len(data),
            "n_numeric_attributes": m,
            "n_strong_correlations": strong_count,
            "variance_cv": var_cv,
            "recommendation": recommendation,
            "reason": reason
        }
    
    def generate_all(self, data: pd.DataFrame, 
                     k_base: int = 5) -> Dict[str, SyntheticDataResult]:
        """
        Generate synthetic data using all methods for comparison.
        
        Returns:
            Dictionary mapping method names to results
        """
        results = {}
        
        results["Baseline (Uniform k)"] = self.baseline.generate(data, k_base)
        results["Adaptive k-Values"] = self.adaptive_k.generate(data, k_base)
        results["Correlation-Preserving"] = self.corr_preserving.generate(data, k_base)
        results["Random k-Allocation"] = self.random.generate(data, k_base)
        
        return results
    
    def generate_optimal(self, data: pd.DataFrame, 
                         k_base: int = 5) -> SyntheticDataResult:
        """
        Generate synthetic data using the recommended method.
        """
        analysis = self.analyze_data(data)
        
        if "Correlation-Preserving" in analysis["recommendation"]:
            return self.corr_preserving.generate(data, k_base)
        else:
            return self.adaptive_k.generate(data, k_base)


def generate_financial_dataset(n: int = 1000, 
                                random_state: Optional[int] = None) -> pd.DataFrame:
    """
    Generate a CASC-style financial dataset with realistic correlations.
    
    Attributes include income, taxes, age, education, and administrative fields.
    """
    rng = np.random.default_rng(random_state)
    
    # Base attributes
    age = rng.integers(18, 80, n)
    education_years = rng.integers(8, 22, n)
    
    # Income with correlation to age and education
    base_income = 20000 + 1500 * education_years + 500 * age
    income = base_income + rng.normal(0, 10000, n)
    income = np.maximum(income, 15000)  # Minimum wage floor
    
    # Strongly correlated tax attributes
    taxable_income = income * rng.uniform(0.85, 0.98, n)
    federal_tax = taxable_income * rng.uniform(0.18, 0.25, n)
    state_tax = taxable_income * rng.uniform(0.04, 0.08, n)
    fica = taxable_income * rng.uniform(0.065, 0.075, n)
    
    # Moderately correlated attributes
    work_hours = 35 + rng.exponential(8, n)
    work_hours = np.minimum(work_hours, 80)
    
    # Weakly correlated administrative attributes
    record_id = np.arange(1, n + 1)
    zip_code = rng.integers(10000, 99999, n)
    household_size = rng.integers(1, 7, n)
    
    # Additional financial attributes
    savings = income * rng.uniform(0.05, 0.30, n)
    debt = income * rng.uniform(0.1, 0.8, n)
    
    return pd.DataFrame({
        'record_id': record_id,
        'age': age,
        'education_years': education_years,
        'income': income,
        'taxable_income': taxable_income,
        'federal_tax': federal_tax,
        'state_tax': state_tax,
        'fica': fica,
        'work_hours': work_hours,
        'zip_code': zip_code,
        'household_size': household_size,
        'savings': savings,
        'debt': debt
    })


def generate_healthcare_dataset(n: int = 1500, 
                                 random_state: Optional[int] = None) -> pd.DataFrame:
    """
    Generate a healthcare dataset with distinct attribute importance hierarchies.
    
    Contains diagnostic codes, treatment costs, demographics, and administrative fields.
    """
    rng = np.random.default_rng(random_state)
    
    # Patient demographics
    age = rng.integers(18, 90, n)
    gender = rng.integers(0, 2, n)  # Binary for simplicity
    bmi = rng.normal(26, 5, n)
    bmi = np.clip(bmi, 15, 50)
    
    # Diagnostic attributes (important)
    # Primary diagnosis code (categorical converted to numeric for correlation analysis)
    primary_diagnosis = rng.integers(1, 20, n)  # ICD category
    severity_score = rng.uniform(1, 10, n)
    
    # Treatment costs (strongly correlated with severity)
    base_cost = 500 + severity_score * 1000
    treatment_cost = base_cost + rng.exponential(2000, n)
    medication_cost = treatment_cost * rng.uniform(0.1, 0.4, n)
    procedure_cost = treatment_cost * rng.uniform(0.3, 0.7, n)
    
    # Lab values (moderately correlated)
    blood_pressure_systolic = 100 + age * 0.5 + rng.normal(0, 15, n)
    cholesterol = 150 + age * 0.8 + bmi * 2 + rng.normal(0, 30, n)
    blood_glucose = 80 + bmi * 1.5 + rng.normal(0, 20, n)
    
    # Administrative (low importance)
    patient_id = np.arange(1, n + 1)
    admission_day = rng.integers(1, 366, n)
    discharge_day = admission_day + rng.integers(1, 14, n)
    insurance_code = rng.integers(1, 10, n)
    
    return pd.DataFrame({
        'patient_id': patient_id,
        'age': age,
        'gender': gender,
        'bmi': bmi,
        'primary_diagnosis': primary_diagnosis,
        'severity_score': severity_score,
        'treatment_cost': treatment_cost,
        'medication_cost': medication_cost,
        'procedure_cost': procedure_cost,
        'blood_pressure': blood_pressure_systolic,
        'cholesterol': cholesterol,
        'blood_glucose': blood_glucose,
        'admission_day': admission_day,
        'discharge_day': discharge_day,
        'insurance_code': insurance_code
    })


if __name__ == "__main__":
    # Quick demonstration
    print("AdkACoPP: Adaptive k-Value Allocation and Correlation-Preserving Permutation")
    print("=" * 80)
    
    # Generate sample data
    financial_data = generate_financial_dataset(n=1000, random_state=42)
    print(f"\nGenerated financial dataset: {financial_data.shape}")
    
    # Initialize framework
    framework = AdkACoPP(alpha=0.7, tau=0.5, random_state=42)
    
    # Analyze data
    analysis = framework.analyze_data(financial_data)
    print(f"\nData Analysis:")
    for key, value in analysis.items():
        print(f"  {key}: {value}")
    
    # Generate synthetic data
    results = framework.generate_all(financial_data, k_base=5)
    
    print("\n" + "=" * 80)
    print("Results Summary:")
    print("-" * 80)
    print(f"{'Method':<40} {'CPE':>10} {'UM Score':>10} {'Propensity':>10}")
    print("-" * 80)
    
    for method_name, result in results.items():
        print(f"{method_name:<40} {result.cpe:>10.4f} {result.utility_measure:>10.4f} {result.propensity_score:>10.4f}")
