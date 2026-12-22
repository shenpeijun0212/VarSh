# VarSh: Variance-Reduced Shapley Data Valuation on Small Validation Sets

Reference implementation, experimental infrastructure, and artifact reproduction scripts for **VarSh** (*"VarSh: Variance-Reduced Shapley Data Valuation on Small Validation Sets"*).

## Overview

In multi-seller data marketplaces, buyers estimate Shapley values on an internal labeled validation set $D_{\mathrm{val}}$ to price and select seller datasets. Even when all coalition classifiers are held fixed and exhaustively evaluated, small validation sets ($n_{\mathrm{val}} \in [50, 200]$) induce substantial seller-ranking reversals.

**VarSh** reduces finite-validation estimation variance at inference time without retraining models or altering the buyer's valuation target:
1. **Paired Differencing First (Section 4.1)**: Computes empirical marginal contributions $\hat{\Delta}_m(S) = \hat{u}(S \cup \{m\}) - \hat{u}(S)$ alongside paired auxiliary differences $\tilde{\Delta}_m(S)$ on the same validation set $D_{\mathrm{val}}$, mapping any null seller directly to $(0, \mathbf{0})$ in every coalition-size stratum.
2. **Stratum-Specific Origin Shrinkage (Sections 4.1–4.2)**: Fits leave-one-seller-out (LOSO) ridge regression through the origin (`Eq. 5`), selects the stratum borrowing step $\lambda_k$ via balanced block-Jackknife covariances (`Eq. 7`), and damps orthogonal residual noise via $\gamma_k$ (`Eq. 8`).
3. **Activity-Weighted Budget Restoration (Section 4.3)**: Restores the observed grand-coalition gain $\hat{B} = \hat{u}(\mathcal{M}) - u_0$ across active sellers (`Eq. 10`), preserving exact **Efficiency**, **Symmetry**, and **Null-Player** in finite samples (`Theorem 4.3`) as well as asymptotic consistency (`Theorem 4.4`).
4. **Paired Sampling, `CaSh` Caching & Multi-Buyer Reuse (Section 5)**: Supports on-demand `PermMC` and `Stratified-MC` paired-edge sampling (`Eq. 12`), $O(1)$ combinadic `CaSh` boundary caching, and zero-re-encoding multi-buyer queries over shared model banks.

---

## Repository Structure

```text
varsh-pvldb/
├── README.md                              # Setup, quickstart, API, and reproduction guide
├── LICENSE                                # MIT License
├── pyproject.toml                         # Package configuration (`pip install -e .`)
├── requirements.txt                       # Tested Python dependencies
├── src/
│   ├── varsh/                             # Clean reference implementation of VarSh (Algorithm 1)
│   │   ├── estimator.py                   # VarSh, VarSh-PF, VarSh-0, Paired-Shrink, Direct Probing, Standard Shapley
│   │   ├── probing.py                     # Section 4.4 probability & shared input-perturbation channels
│   │   └── sampling.py                    # Section 5.1 PermMC, Stratified-MC, memoization & CaSh Direct Mapping
│   ├── benchmark_v2/                      # Dataset preparation, splits, Dirichlet markets & frozen encoders
│   ├── exp_infra/                         # Parallel CoalitionBank materialization, GPU/CPU batched inference & solvers
│   ├── protocol_v3/                       # 8-benchmark schemas, sample-wise purity guards & statistical tests
│   └── maskval_dev/                       # Full 8-benchmark evaluation, buyer-shift, scaling & multi-buyer runners
├── examples/
│   └── quickstart_demo.py                 # Self-contained 8-seller valuation & CaSh demo (~2s, zero downloads)
├── scripts/
│   ├── reproduce_running_example.py       # Reproduces Example 3.1 (Table 2) & verifies Theorems 4.3, Prop. 5.1, Lemma A.1
│   ├── reproduce_paper_tables.py          # Prints Tables 4, 5, 6, 7, 8, and 9 from audited benchmark summaries
│   ├── generate_paper_figures.py          # Generates the manuscript TikZ figure sources (`results/figures_tikz/`)
│   ├── prepare_datasets.py                # Dataset status checker, UCI downloader & `benchmark_v2` builder
│   └── run_full_benchmarks.sh             # Fast verification and full 8-benchmark end-to-end execution script
├── results/                               # Sanitized audited JSON summaries across all 8 benchmarks (552 banks)
├── data/benchmark_v2/                     # Dataset column/group schemas (`schema.json`) for all benchmarks
└── tests/                                 # Unit test suite (`pytest`) for VarSh axioms, sampling, infra & guards
```

---

## Installation

Python **3.10+** (tested with Python 3.12 on Linux) is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## 30-Second Quickstart & Paper Verification (No Dataset Downloads Needed)

All four commands below run immediately after installation without downloading external datasets:

### 1. Run the Unit Test Suite
```bash
pytest -q
```
Verifies finite-sample **Efficiency**, **Symmetry**, and **Null-Player** (`Theorem 4.3`), sampled execution fairness (`Proposition 5.1`), the deterministic sample adjustment bound (`Lemma A.1`), exact numerical parity (`< 1e-15`) between `varsh` and the benchmark runner kernel, `CaSh` combinadic indexing, and sample-wise buyer purity guards.

### 2. Reproduce Example 3.1 (`Table 2`) from Scratch
```bash
python3 scripts/reproduce_running_example.py
```
Trains the 4-seller binary-$F_1$ game ($\{\textsf{A}, \textsf{B}, \textsf{C}, \textsf{D}\}$ where $\textsf{D}$ is null), evaluates the $20{,}000$-example reference payoffs $\phi^{\mathrm{ref}} = (0.429, 0.313, 0.077, 0.000)$, and reproduces both the original $6$-example validation draw and the single-label flip $y_6: 0 \to 1$ (`Table 2`).

### 3. Run the Multi-Seller Quickstart Demo
```bash
python3 examples/quickstart_demo.py
```
Trains an 8-seller coalition bank ($255$ classifiers), compares `Standard Shapley`, `Direct Probing`, `Paired-Shrink`, `VarSh-0`, `VarSh-PF`, and `VarSh` across $20$ disjoint small validation sets, and demonstrates `PermMC` with `CaShDirectCache`.

### 4. Verify Manuscript Tables (`Tables 4–9`) and Regenerate TikZ Figures
```bash
python3 scripts/reproduce_paper_tables.py
python3 scripts/generate_paper_figures.py
```

---

## Minimal Python API Usage

```python
import numpy as np
from varsh import (
    balanced_jackknife_blocks,
    eval_empirical_and_jackknife,
    eval_probability_and_jackknife,
    eval_probed_and_jackknife,
    generate_embedding_gaussian_views,
    prior_baseline_score,
    standard_shapley,
    varsh_payoffs,
)

# Suppose `hard_preds` has shape (255, n_val), `class_probs` has shape (255, n_val, C),
# and `view_preds` has shape (255, K, n_val) on shared perturbation views of X_val:
blocks = balanced_jackknife_blocks(len(y_val))
u0 = prior_baseline_score("macro_f1", n_classes=4)

u_emp, u_emp_j = eval_empirical_and_jackknife(hard_preds, y_val, blocks, "macro_f1", n_classes=4)
u_prb, u_prb_j = eval_probed_and_jackknife(view_preds, y_val, blocks, "macro_f1", n_classes=4)
u_prob, u_prob_j = eval_probability_and_jackknife(class_probs, y_val, blocks, "macro_f1", n_classes=4)

phi_std = standard_shapley(u_emp, u0=u0, m_sellers=8)
phi_varsh_pf = varsh_payoffs(u_emp, u_emp_j, [u_prb], [u_prb_j], u0=u0, m_sellers=8)
phi_varsh = varsh_payoffs(u_emp, u_emp_j, [u_prb, u_prob], [u_prb_j, u_prob_j], u0=u0, m_sellers=8)
```

For larger catalogs ($M \in \{14, \dots, 30\}$) with on-demand coalition training:
```python
from varsh import sample_paired_edges, varsh_payoffs

edges, required_masks = sample_paired_edges(m_sellers=20, n_passes=40, sampler="permmc", seed=0)
# Train & score only `required_masks` into dicts `u_emp_dict[mask]`, `u_emp_j_dict[mask]`, ...
phi_sampled = varsh_payoffs(
    u_emp_dict, u_emp_j_dict, [u_prb_dict, u_prob_dict], [u_prb_j_dict, u_prob_j_dict],
    u0=0.0, m_sellers=20, sampled_edges=edges,
)
```

---

## Reproducing the Full 8-Benchmark Suite from Raw Data

The full experimental suite evaluates **8 benchmarks** (`Adult`, `CIFAR-10`, `20-Newsgroups` development tasks; `Bank Marketing`, `Credit Default`, `Covertype`, `CivilComments`, `AG News` held-out tasks), spanning **$552$ coalition model banks** ($140{,}760$ trained classifiers across `LR`, `MLP`, `GBDT`, and `RBF-SVM`), $M \in \{14, 16, 20, 30\}$ sampled scaling markets, $9$ buyer-cohort shifts, and $50$-buyer concurrent query timings.

1. **Prepare datasets**:
   - Inspect expected dataset schemas and preparation status:
     ```bash
     python3 scripts/prepare_datasets.py --status
     ```
   - Download public UCI tabular sources and build standardized arrays:
     ```bash
     python3 scripts/prepare_datasets.py --download-uci
     ```
   - Place raw `CIFAR-10` (`cifar-10-batches-py`), `AG News` (`train.csv`, `test.csv`), and `CivilComments` (`all_data_with_identities.csv`) under `data/raw/` (or point `VARSH_RAW_DATA_DIR` and `VARSH_MINILM_SNAPSHOT` to existing local caches), then run:
     ```bash
     python3 scripts/prepare_datasets.py --prepare
     ```
     (`20-Newsgroups` is fetched automatically via `scikit-learn` during development runs.)

2. **Execute the full benchmark suite**:
   ```bash
   bash scripts/run_full_benchmarks.sh --full
   ```
   Multi-core CPU execution (`OMP_NUM_THREADS=1` with process-level LPT scheduling) and optional CUDA GPU acceleration (`CompiledCoalitionBank(..., device="auto")`) are detected and configured automatically.

---

## License

Released under the [MIT License](LICENSE).
