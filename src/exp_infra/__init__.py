"""MaskVal experiment infrastructure.

Start with GuardedDataset("adult"). Load dev_train_idx and dev_val_idx separately.
guarded_market returns seller rows relative to the training array. Pass them to
materialize_coalition_bank and evaluate a CompiledCoalitionBank on independent queries.
The first output axis follows bank.masks, the last probability axis uses global class
IDs. Evaluation flattens all query axes before the feature axis. Exact value solvers
take a dense mask-indexed utility table, including the contract-specific empty value.

Compiled inference defaults to sklearn-compatible precision. For float32 sklearn
weights the exact path preserves native CPU arithmetic. dtype="float32" selects the
fused exploration path on the resolved devices. BatchedTorchLR and BatchedTorchMLP
are separately fitted exploration models.
"""

from .hardware import (
    HardwareProfile,
    configure_single_thread_blas,
    probe_hardware,
    resolve_execution_plan,
)
from .access_guard import (
    AccessMode,
    BlindPoolAccessError,
    GuardedDataset,
    guarded_market,
)
from .parallel import SharedMemoryArena, ShmRef, lpt_parallel_map, MultiGPUDispatcher
from .coalition_bank import (
    CoalitionBank,
    CompiledCoalitionBank,
    materialize_coalition_bank,
)
from .torch_models import BatchedTorchLR, BatchedTorchMLP
from .cache import PredictionBank, CaShCache
from .mask_probing import MaskProber
from .utilities import hard_utility, soft_utility, calibrated_f1
from .solvers import solve, sample_game, permutation_stream
from .metrics_v2 import CostLedger, cluster_bootstrap

from .metrics_v2 import (
    fidelity,
    pcc,
    spearman,
    mae,
    median_cv_v2,
    procurement,
    wmd,
    equivalent_labels,
    paired_tests,
    holm,
)
from .baselines import (
    unmasked_cv,
    shrinkage_only,
    uncalibrated_mask,
    ridge_logdet,
    lava_class_distances,
    kairos_terms,
)
from .solvers import sample_cache_matrix
