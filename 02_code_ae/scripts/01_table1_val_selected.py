"""
Table 1: CODE-AE performance with validation-based hyperparameter selection.

 When hyperparameters are selected on the validation set
(cell-line held-out fold) instead of the test set (TCGA patients), CODE-AE
performance is indistinguishable from random for all five drugs.

Selects the configuration with the highest mean validation AUROC, then
reports that configuration's mean test AUROC. Per-run one-sided Mann-Whitney
U tests (AUROC > 0.5) confirm no run reaches significance for any drug.

The AUROC equals U / (n+ * n-), so the U statistic and its p-value can be
computed directly from the per-run AUROC and sample sizes.
"""

import sys, os
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    RETRAINED_DIR, OUTPUT_DIR, DRUGS, DRUG_LABELS, DRUG_D, DRUG_NPOS_NNEG,
    load_sweep_with_val, config_label, save_table,
)


def mwu_p_from_auroc(auroc, n1, n2):
    """One-sided p-value for Mann-Whitney U test (H1: AUROC > 0.5).

    Uses normal approximation with continuity correction.
    AUROC = U / (n1 * n2), so U = AUROC * n1 * n2.
    """
    U = auroc * n1 * n2
    mu = n1 * n2 / 2.0
    sigma = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = (U - mu - 0.5) / sigma  # continuity correction
    return 1.0 - norm.cdf(z)


def main():
    table_rows = []
    mwu_rows = []

    for drug in DRUGS:
        configs, test_vals, val_vals = load_sweep_with_val(RETRAINED_DIR, drug)
        n1, n2 = DRUG_NPOS_NNEG[drug]

        # Select config with highest mean validation AUROC
        mean_val = np.array([np.mean(v) for v in val_vals])
        best_idx = np.argmax(mean_val)

        best_config = configs[best_idx]
        best_val_auroc = mean_val[best_idx]
        best_test_aurocs = test_vals[best_idx]
        best_test_mean = np.mean(best_test_aurocs)

        table_rows.append({
            "Drug": DRUG_LABELS[drug],
            "Best Val AUROC": f"{best_val_auroc:.3f}",
            "Test AUROC": f"{best_test_mean:.3f}",
        })

        print(f"\n{DRUG_LABELS[drug]}:")
        print(f"  Selected config: {config_label(best_config)}")
        print(f"  Val AUROC (mean): {best_val_auroc:.3f}")
        print(f"  Test AUROC (mean): {best_test_mean:.3f}")
        print(f"  n+ = {n1}, n- = {n2}")
        print(f"  Per-run Mann-Whitney U tests (one-sided, H1: AUROC > 0.5):")

        for run_i, auroc in enumerate(best_test_aurocs):
            p = mwu_p_from_auroc(auroc, n1, n2)
            sig = "*" if p < 0.05 else ""
            print(f"    Run {run_i + 1}: AUROC = {auroc:.4f}, p = {p:.4f} {sig}")
            mwu_rows.append({
                "Drug": DRUG_LABELS[drug],
                "Run": run_i + 1,
                "AUROC": f"{auroc:.4f}",
                "p (one-sided)": f"{p:.4f}",
            })

    # Save Table 1
    df_table1 = pd.DataFrame(table_rows)
    print("\n=== Table 1 ===")
    print(df_table1.to_string(index=False))
    save_table(df_table1, "table1_val_selected")

    # Save per-run MWU results
    df_mwu = pd.DataFrame(mwu_rows)
    print("\n=== Per-run Mann-Whitney U tests ===")
    print(df_mwu.to_string(index=False))
    save_table(df_mwu, "table_s1_mwu_per_run",
               caption="Per-run one-sided Mann-Whitney U tests for the validation-selected "
                       "CODE-AE configuration on each drug (equivalent to testing "
                       "AUROC $> 0.5$). No run reaches significance at $\\alpha = 0.05$.",
               label="tab:mwu")

    # Summary check
    any_sig = any(float(row["p (one-sided)"]) < 0.05 for row in mwu_rows)
    print(f"\nAny run significant at p < 0.05?  {'YES' if any_sig else 'No'}")


if __name__ == "__main__":
    main()
