"""VarSh: Variance-Reduced Shapley Data Valuation on Small Validation Sets.

Reference implementation of Algorithm 1 (The VarSh Estimator), auxiliary signal
generators (Section 4.4), and paired-edge sampling / CaSh caching (Section 5.1).
"""

from .estimator import (
    VarShResult,
    balanced_jackknife_blocks,
    direct_probing_shapley,
    loco_utility_stratum_eb,
    prior_baseline_score,
    standard_shapley,
    varsh_payoffs,
    verify_adjustment_bound,
)
from .probing import (
    SIGMA_0,
    eval_empirical_and_jackknife,
    eval_probability_and_jackknife,
    eval_probed_and_jackknife,
    generate_embedding_gaussian_views,
    generate_tabular_block_views,
)
from .sampling import (
    CaShDirectCache,
    FullQueryMemoCache,
    StratumEdges,
    build_exact_strata,
    combinadic_slot,
    sample_paired_edges,
)

__version__ = "1.0.0"

__all__ = [
    "CaShDirectCache",
    "FullQueryMemoCache",
    "SIGMA_0",
    "StratumEdges",
    "VarShResult",
    "balanced_jackknife_blocks",
    "build_exact_strata",
    "combinadic_slot",
    "direct_probing_shapley",
    "eval_empirical_and_jackknife",
    "eval_probability_and_jackknife",
    "eval_probed_and_jackknife",
    "generate_embedding_gaussian_views",
    "generate_tabular_block_views",
    "loco_utility_stratum_eb",
    "prior_baseline_score",
    "sample_paired_edges",
    "standard_shapley",
    "varsh_payoffs",
    "verify_adjustment_bound",
]
