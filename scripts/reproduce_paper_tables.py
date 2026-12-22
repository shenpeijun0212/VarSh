#!/usr/bin/env python3
"""Verify and print the experimental tables reported in the VarSh PVLDB manuscript.

Reads the sanitized audited benchmark result summaries in `results/` and prints:
  - Table 4: Spearman correlation with reference F1 ranking across 8 benchmarks (n_val = 100)
  - Table 5: Mean F1 Spearman correlation by classifier family (LR, MLP, GBDT, RBF-SVM)
  - Table 6: Shrinkage-level comparison (3 dev tasks) and complete estimator comparison (all 8 tasks)
  - Table 7: Nine buyer-cohort shifts (F1 & Accuracy reversal recovery and false flips)
  - Table 8: Seller subset procurement (Overlap@k and Regret@k for k = 1, 2, 3, 4)
  - Table 9: Directly timed 50-buyer runtime sharing a 255-MLP bank
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def main() -> None:
    master = json.loads((RESULTS_DIR / "assay_v3_master_bundle.json").read_text())
    mech = json.loads((RESULTS_DIR / "mechanism_overhaul_numbers.json").read_text())
    diag5 = json.loads((RESULTS_DIR / "precision_diagnostics.json").read_text())
    prec8 = json.loads((RESULTS_DIR / "precedent_tables.json").read_text())

    # ------------------------------------------------------------------
    # Table 4: 8-Benchmark Spearman correlation at n_val = 100
    # ------------------------------------------------------------------
    t4_rows = {
        r["estimator"]: r
        for r in mech["experiment1_where_to_shrink_and_channel_ablation"][
            "eight_benchmark_unified_table4_and_channel_ablation_n100"
        ]["rows"]
    }
    b_rows = {
        r["method"]: r
        for r in master["table3_confirmatory_5blind_and_8bench_master"]["eight_benchmark_master_n100"]
    }
    ds_keys = [
        ("adult", "Adult"),
        ("cifar10", "CIFAR10"),
        ("newsgroups4_minilm_dev", "20News"),
        ("bank_marketing", "Bank"),
        ("credit_card_default", "Credit"),
        ("covertype", "Cover"),
        ("civilcomments", "Civil"),
        ("ag_news", "AGNews"),
    ]
    print("=== Table 4: Spearman Correlation with Reference F1 Ranking at n_val = 100 ===")
    hdr = f"{'Estimator':<24}" + "".join(f"{lbl:>8}" for _, lbl in ds_keys) + f"{'Mean':>8}"
    print(hdr)
    print("-" * len(hdr))
    t4_spec = [
        ("Standard Shapley", "t4", "Standard Shapley"),
        ("Internal-CV", "b", "Seller-CV"),
        ("Data Banzhaf", "b", "Data Banzhaf"),
        ("Beta Shapley", "b", "Beta-Shapley (16,1)"),
        ("P-Shapley", "b", "P-Shapley"),
        ("P-Shapley (Soft-F1)", "b", "P-Shapley (Soft-F1)"),
        ("Soft-Utility Shapley", "t4", "Soft-Utility Shapley"),
        ("VarSh-PF", "t4", "VarSh-PF"),
        ("VarSh", "t4", "VarSh"),
    ]
    for disp, src, key in t4_spec:
        rec = t4_rows[key] if src == "t4" else b_rows[key]
        vals = [rec["per_benchmark"][dk]["spearman"] for dk, _ in ds_keys]
        mean_v = rec["mean_8bench_spearman"] if src == "t4" else rec["mean_8bench_spearman_incl_cc16"]
        print(f"{disp:<24}" + "".join(f"{v:>8.3f}" for v in vals) + f"{mean_v:>8.3f}")

    # ------------------------------------------------------------------
    # Table 5: Mean F1 Spearman correlation by classifier family
    # ------------------------------------------------------------------
    print("\n=== Table 5: Mean F1 Spearman Correlation by Classifier Family (n_val = 100) ===")
    print(f"{'Estimator':<24} {'LR':>8} {'MLP':>8} {'GBDT':>8} {'RBF-SVM':>9}")
    print("-" * 61)
    for row in prec8["addition1_classifier_family_and_modality"]["classifier_family_table_n100"]:
        print(
            f"{row['estimator']:<24} {row['LR_8task_mean']:>8.3f} {row['MLP_8task_mean']:>8.3f} "
            f"{row['GBDT_8task_mean']:>8.3f} {row['RBF_SVM_7task_non_civilcomments_mean']:>9.3f}"
        )

    # ------------------------------------------------------------------
    # Table 6: Shrinkage Level (3 dev tasks) & Complete Estimators (8 tasks)
    # ------------------------------------------------------------------
    print("\n=== Table 6(a): Where to Shrink (Three Development Tasks, Dual Signals, n_val = 100) ===")
    print(f"{'Estimator':<28} {'Adult rho':>10} {'3-Task rho':>11} {'Diff PCC':>10} {'RMSE':>10}")
    print("-" * 73)
    t6a_map = {
        r["estimator"]: r
        for r in mech["experiment1_where_to_shrink_and_channel_ablation"][
            "table5_block1_where_to_shrink_n100_primary_f1"
        ]
    }
    t6a_order = [
        ("Standard Shapley (none)", "Standard Shapley"),
        ("Seller-Mean Shrinkage", "W_Space_EB_Joint [unit/emb/emb] (Global CV + JS Shrinkage)"),
        ("Pre-Ratio Confusion", "Confusion_EB_Joint [unit/emb/emb] (Pre-Ratio TP/FP/FN Shrinkage)"),
        ("Utility Stratum (LOCO-EB)", "Utility-Stratum Dual-Channel [unit/emb/emb] (LOCO-EB Joint)"),
        ("Paired Marginal (VarSh)", "VarSh [unit/emb/emb] (Stratum Paired-Marginal, Dual-Channel)"),
    ]
    for disp, key in t6a_order:
        row = t6a_map[key]
        m3 = row["mean_3benchmark"]
        ad = row["per_dataset"]["adult"]
        print(
            f"{disp:<28} {ad['spearman']:>10.3f} {m3['spearman']:>11.3f} "
            f"{m3['cross_arch_diff_pcc']:>10.3f} {m3['payoff_rmse_uncentered']:>10.4f}"
        )

    print("\n=== Table 6(b): Complete Estimator Comparison (All Eight Tasks, n_val = 100) ===")
    print(f"{'Estimator':<28} {'Mean rho':>10} {'PCC':>10} {'Diff PCC':>10} {'RMSE':>10}")
    print("-" * 72)
    t6b_order = [
        ("Standard Shapley", "Standard Shapley"),
        ("Soft-Utility Shapley", "Soft-Utility Shapley"),
        ("Direct Probing", "Direct Probing"),
        ("No auxiliary signal", "Paired-Shrink"),
        ("Probabilities only", "VarSh-0"),
        ("VarSh-PF (probes)", "VarSh-PF"),
        ("VarSh (both)", "VarSh"),
    ]
    for disp, key in t6b_order:
        if key not in t4_rows:
            continue
        r = t4_rows[key]
        print(
            f"{disp:<28} {r['mean_8bench_spearman']:>10.3f} {r['mean_8bench_pcc']:>10.3f} "
            f"{r['mean_8bench_cross_arch_diff_pcc']:>10.3f} {r['mean_8bench_payoff_rmse']:>10.4f}"
        )

    # ------------------------------------------------------------------
    # Table 7: Nine Buyer Shifts on the Three Development Tasks
    # ------------------------------------------------------------------
    print("\n=== Table 7: Nine Buyer Shifts on Three Development Tasks (n_val = 100) ===")
    rec_rows = {
        r["estimator"]: r
        for r in diag5["task3_gap_stratified_misranking_and_buyershift_false_flips"][
            "buyershift_9contrasts_n100_separated_flip_recovery"
        ]["recovery_rates_by_estimator"]
    }
    ff_rows = {
        r["estimator"]: r
        for r in diag5["task3_gap_stratified_misranking_and_buyershift_false_flips"][
            "buyershift_9contrasts_n100_reference_stable_false_flip_rate"
        ]["false_flip_rates_by_estimator"]
    }
    print(f"{'Estimator':<24} {'F1 rho':>8} {'F1 Recovered':>14} {'F1 False flips':>16} {'Acc Recovered':>15}")
    print("-" * 81)
    t7_order = [
        ("Standard Shapley", "Standard Shapley"),
        ("Internal-CV", "Internal-CV"),
        ("Beta Shapley", "Beta Shapley"),
        ("P-Shapley (Soft-F1)", "P-Shapley (Soft-F1)"),
        ("Soft-Utility Shapley", "Soft-Utility (TempCal)"),
        ("Paired-Shrink (d=0)", "Paired-Shrink"),
        ("VarSh-0 (probabilities)", "VarSh-0"),
        ("VarSh-PF (probes)", "VarSh-PF"),
        ("VarSh", "VarSh"),
    ]
    for disp, key in t7_order:
        sr = rec_rows[key]
        f1_b = sr["primary_f1_822_flips"]
        ac_b = sr["accuracy_1531_flips"]
        ff_pct = (
            0.0
            if key == "Internal-CV"
            else ff_rows[key]["primary_f1_stable_pairs"]["macro_3task_false_flip_pct"]
        )
        print(
            f"{disp:<24} {f1_b['macro_3task_shifted_spearman']:>8.3f} "
            f"{f1_b['macro_3task_recovery_pct']:>13.1f}% "
            f"{ff_pct:>15.1f}% "
            f"{ac_b['macro_3task_recovery_pct']:>14.1f}%"
        )

    # ------------------------------------------------------------------
    # Table 8: Seller Selection at Four Budgets (n_val = 100)
    # ------------------------------------------------------------------
    print("\n=== Table 8: Seller Selection Overlap (%) and Regret at n_val = 100 ===")
    print(
        f"{'Estimator':<24} {'k=1 Ov/Reg':>15} {'k=2 Ov/Reg':>15} "
        f"{'k=3 Ov/Reg':>15} {'k=4 (8-task) Ov/Reg':>21}"
    )
    print("-" * 94)
    for row in prec8["addition2_shift_physics_and_procurement_k1to4"]["procurement_k1to4_and_8task_top4_n100"]:
        d = row["dev_3task_by_k"]
        a8 = row["all_8task_top4"]
        c1 = f"{d['1']['overlap_pct']:.1f}%/{d['1']['regret']:.4f}"
        c2 = f"{d['2']['overlap_pct']:.1f}%/{d['2']['regret']:.4f}"
        c3 = f"{d['3']['overlap_pct']:.1f}%/{d['3']['regret']:.4f}"
        c4 = f"{a8['overlap_pct']:.1f}%/{a8['regret']:.4f}"
        print(f"{row['estimator']:<24} {c1:>15} {c2:>15} {c3:>15} {c4:>21}")

    # ------------------------------------------------------------------
    # Table 9: 50-Buyer Concurrent Multi-Buyer Runtime (MLP Bank)
    # ------------------------------------------------------------------
    print("\n=== Table 9: Runtime (s) for 50 Buyers Sharing a 255-MLP Bank (n_val = 100) ===")
    disagg_rows = {
        (r["dataset"], r["arch"]): r
        for r in mech["section6_6_systems_sampled_savings_and_wallclock"]["concurrent_multi_buyer_q50_latency"][
            "disaggregated_pool_encode_vs_online_valuation"
        ]["disaggregated_q50_cpu_latency"]
    }
    print(f"{'Task':<16} {'Pool Encode (Once)':>20} {'Standard (50q)':>16} {'VarSh (50q)':>14} {'VarSh Re-encode':>17}")
    print("-" * 87)
    for ds_k, disp in [("adult", "Adult"), ("cifar10", "CIFAR-10"), ("newsgroups4_minilm_dev", "20-News")]:
        row = disagg_rows[(ds_k, "MLP")]
        enc_once = row["one_time_shared_pool_backbone_encode_sec"]
        enc_str = "---" if enc_once == 0.0 else f"{enc_once:.1f}"
        std_s = row["pure_online_50buyer_std_shapley_sec"]
        vs_s = row["pure_online_50buyer_varsh_sec"]
        re_val = row["pure_online_50buyer_raw_reencode_sec"]
        re_s = "---" if re_val is None else f"{re_val:.1f}"
        print(f"{disp:<16} {enc_str:>20} {std_s:>16.1f} {vs_s:>14.1f} {re_s:>17}")


if __name__ == "__main__":
    main()
