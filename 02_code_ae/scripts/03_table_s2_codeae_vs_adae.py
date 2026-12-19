"""
Table S2: CODE-AE vs ADAE using the published (incorrect) selection procedure.

On the inflated maximal mean AUROC there is no advantage
of CODE-AE over ADAE in the retrained results. Both use selection by maximum
mean test-set AUROC across 60 configurations.

CODE-AE values are from the retraining; ADAE values are from the published sweep.
"""

import sys, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    PUBLISHED_ADAE_AUC, RETRAINED_DIR, OUTPUT_DIR,
    DRUGS, DRUG_LABELS, load_sweep, load_sweep_with_val, save_table,
)


def main():
    rows = []

    for drug in DRUGS:
        # Retrained CODE-AE: best by test AUROC (mimicking published procedure)
        ret_configs, ret_test, _ = load_sweep_with_val(RETRAINED_DIR, drug)
        ret_means = np.array([np.mean(v) for v in ret_test])
        ret_best = ret_means.max()

        # Published ADAE: best by test AUROC
        adae_configs, adae_vals = load_sweep(PUBLISHED_ADAE_AUC, drug)
        adae_means = np.array([np.mean(v) for v in adae_vals])
        adae_best = adae_means.max() if len(adae_means) else float("nan")

        rows.append({
            "Drug": DRUG_LABELS[drug],
            "CODE-AE rank-1": f"{ret_best:.3f}",
            "ADAE rank-1": f"{adae_best:.3f}",
        })

        print(f"{DRUG_LABELS[drug]:<18}  CODE-AE={ret_best:.3f}  ADAE={adae_best:.3f}")

    df = pd.DataFrame(rows)
    print("\n=== Table S2 ===")
    print(df.to_string(index=False))
    save_table(df, "table_s2_codeae_vs_adae")


if __name__ == "__main__":
    main()
