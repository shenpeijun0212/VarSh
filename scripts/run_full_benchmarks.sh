#!/usr/bin/env bash
# End-to-end benchmark execution pipeline for VarSh (PVLDB Volume 20).
#
# Quick verification without retraining 140,760 classifiers (< 5 seconds):
#   python scripts/reproduce_running_example.py
#   python scripts/reproduce_paper_tables.py
#   python examples/quickstart_demo.py
#
# Full 8-benchmark retraining & evaluation (requires prepared data/benchmark_v2 arrays):
#   bash scripts/run_full_benchmarks.sh --full

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "[1/3] Running fast self-contained reproductions & theoretical axiom checks..."
python3 "${REPO_ROOT}/scripts/reproduce_running_example.py"
python3 "${REPO_ROOT}/scripts/reproduce_paper_tables.py"

if [[ "${1:-}" != "--full" ]]; then
  echo ""
  echo "[Done] Fast reproduction & table verification complete."
  echo "       To run the full 8-benchmark training & evaluation suite (552 banks, 140,760 classifiers),"
  echo "       first prepare datasets via 'python3 scripts/prepare_datasets.py --status' and re-run with '--full'."
  exit 0
fi

echo "[2/3] Running development tasks, buyer-cohort shifts, validation scaling, and M=14..30 sampled markets..."
python3 -m maskval_dev.run_assay_v3_dev_supplements

echo "[3/3] Running pre-flight parity check, 5 held-out benchmarks (12 seeds x 2 skews x 4 families), and 50-buyer timings..."
python3 -m maskval_dev.run_v3_blind_confirmatory_eval --mode dev_dryrun
python3 -m maskval_dev.run_v3_blind_confirmatory_eval --mode blind_eval --i-confirm-single-shot-blind-eval \
  --audit-reason "Confirmatory 5-benchmark held-out evaluation for VarSh reproduction"
python3 -m maskval_dev.run_diag3_budget_surface_and_gpu_cost
