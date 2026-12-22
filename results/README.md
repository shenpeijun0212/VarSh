# Audited Benchmark Result Summaries

This directory stores sanitized JSON summaries of the 8-benchmark evaluation ($552$ coalition banks, $140{,}760$ trained classifiers) so that all manuscript tables and TikZ figures can be verified in seconds via `python3 scripts/reproduce_paper_tables.py` and `python3 scripts/generate_paper_figures.py`.

## Files

- `assay_v3_master_bundle.json`: Unified 8-benchmark metrics ($n_{\mathrm{val}} \in \{50, 100, 200\}$), 12-seed Holm-Bonferroni cluster sign-flip tests on the five held-out tasks, validation-size scaling curves ($n_{\mathrm{val}} \in [30, 300]$), $M \in \{14, 16, 20, 30\}$ sampled trajectories, $(K, \sigma)$ sensitivity grid, and Example 3.1 (`Table 2`) records.
- `mechanism_overhaul_numbers.json`: Shrinkage-level comparison (`Table 6a`), unified 8-task estimator comparison (`Table 4` and `Table 6b`), bias-variance-MSE decomposition (`Figure 4`), 9 buyer-cohort shift reversal recovery (`Table 7`), sampled runtime curves (`Figure 6`), and 50-buyer shared-bank runtime (`Table 9`).
- `precision_diagnostics.json`: Activity-weighted vs. equal-active WLS budget projection diagnostics, gap-stratified pairwise reversal rates (`< 2 SE`, `2-5 SE`, `> 5 SE`), reference-stable false-flip rates under buyer shifts (`Table 7`), and log-linear validation sample-efficiency interpolation (`Figure 5`).
- `precedent_tables.json`: Per-classifier-family breakdown across `LR`, `MLP`, `GBDT`, and `RBF-SVM` (`Table 5`), subset procurement `Overlap@k` and `Regret@k` for $k \in \{1, 2, 3, 4\}$ (`Table 8`), and perturbation view budget $K \in \{0, 4, 8, 16, 32\}$ sensitivity (`Figure 7`).

## Method Key Mapping

Earlier internal benchmark runs used the working codename `Assay` / `Plug-in`. Across the JSON bundles:

| Manuscript Name | JSON Bundle Key(s) |
|---|---|
| `Standard Shapley` | `Standard Shapley`, `Plug-in`, `Clean_Hard` |
| `Direct Probing` | `Direct Probing`, `Stage-1 Probe Only` |
| `Paired-Shrink` | `Paired-Shrink`, `Col_LOCO_EB` (held-out pre-registered control) |
| `VarSh-0` | `VarSh-0`, `Assay-0`, `Soft_LOCO_EB` (held-out pre-registered control) |
| `VarSh-PF` | `VarSh-PF`, `Assay-PF (Zero-ReEncode)` |
| `VarSh` | `VarSh`, `Assay (Zero-ReEncode)` |
| `Internal-CV` | `Internal-CV`, `Seller-CV`, `Seller_Internal_CV` |
