"""Verify every CODE-AE number reported in the thesis case study.

Run from the 02_code_ae/ directory:
    python scripts/07_verify_thesis_claims.py
"""
import glob
import json
import os
import sys
import numpy as np
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import config


def main():
    print("=== 1. Cohort sizes & discrete AUROC grid denominators ===")
    for drug in config.DRUGS:
        n_pos, n_neg = config.DRUG_NPOS_NNEG[drug]
        print(
            f"  {config.DRUG_LABELS[drug]:15s}  n={n_pos + n_neg:2d} "
            f"(n+={n_pos:2d}, n-={n_neg:2d}, D=n+*n-={n_pos * n_neg})"
        )

    print("\n=== 2. Unbiased validation-selected hyperparameter evaluation (60 configs) ===")
    val_means, test_means, t_pvals = [], [], []
    for drug in config.DRUGS:
        pattern = os.path.join(config.RETRAINED_DIR, drug, "*_ft_evaluation_results.json")
        files = sorted(glob.glob(pattern))
        best_val = -1.0
        best_runs = None
        for path in files:
            with open(path) as f:
                d = json.load(f)
            vm = float(np.mean(d["val_auroc"]))
            if vm > best_val:
                best_val = vm
                best_runs = [float(x) for x in d["auroc"]]
        tm = float(np.mean(best_runs))
        t_stat, p_val = stats.ttest_1samp(best_runs, 0.5, alternative="greater")
        val_means.append(best_val)
        test_means.append(tm)
        t_pvals.append(float(p_val))
        print(
            f"  {config.DRUG_LABELS[drug]:15s}  configs={len(files):2d}  "
            f"val_AUROC={best_val:.3f}  test_AUROC={tm:.3f}  "
            f"one-sided t={t_stat:+.3f}, p={p_val:.4f}"
        )
    print(
        f"  Summary: val AUROC range [{min(val_means):.2f}, {max(val_means):.2f}] (thesis: 0.72--0.80); "
        f"test AUROC range [{min(test_means):.2f}, {max(test_means):.2f}] (thesis: 0.34--0.54); "
        f"min p = {min(t_pvals):.4f} (thesis: p >= 0.08)"
    )

    print("\n=== 3. Published sweep rank-1 fractional remainders (AUROC * n+ * n- mod 1) ===")
    for drug in config.DRUGS:
        n_pos, n_neg = config.DRUG_NPOS_NNEG[drug]
        D = n_pos * n_neg
        pattern = os.path.join(config.PUBLISHED_ADSN_AUC, drug, "*_ft_evaluation_results.json")
        configs_list = []
        for path in sorted(glob.glob(pattern)):
            with open(path) as f:
                d = json.load(f)
            aucs = [float(x) for x in d["auroc"]]
            configs_list.append((float(np.mean(aucs)), aucs, os.path.basename(path)))
        configs_list.sort(key=lambda x: x[0], reverse=True)
        top_mean, top_aucs, _ = configs_list[0]
        top_rems = [(a * D) % 1.0 for a in top_aucs]
        other_max_dev = max(
            min(abs((a * D) - round(a * D)), abs((a * D) - (round(a * D - 0.5) + 0.5)))
            for _, aucs, _ in configs_list[1:]
            for a in aucs
        )
        print(
            f"  {config.DRUG_LABELS[drug]:15s}  D={D:3d}  "
            f"rank-1 mean={top_mean:.3f}  remainders={[round(r, 2) for r in top_rems]}  "
            f"ranks 2..{len(configs_list)} max grid deviation={other_max_dev:.2e}"
        )


if __name__ == "__main__":
    main()
