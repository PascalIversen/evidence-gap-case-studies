"""
Table S3: Accuracy values from published rank-1 configurations.

Claim (Section 3): Despite reported AUROCs of 0.63-0.87 and test-set
selection, accuracies do not consistently outperform a majority-class baseline.
The accuracy values are valid k/n outputs (on-grid), unlike the AUROCs.
"""

import sys, os
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    PUBLISHED_ADSN_AUC, OUTPUT_DIR, DRUGS, DRUG_LABELS, DRUG_N, DRUG_NPOS_NNEG,
    published_best_configs, save_table,
)


def main():
    rows = []
    best = published_best_configs()

    for drug in DRUGS:
        config_file = os.path.join(
            PUBLISHED_ADSN_AUC, drug, best[drug]
        )
        with open(config_file) as f:
            d = json.load(f)

        n = DRUG_N[drug]
        n_pos, n_neg = DRUG_NPOS_NNEG[drug]
        majority = max(n_pos, n_neg) / n
        accs = d["acc"]
        mean_acc = np.mean(accs)

        row = {
            "Drug": DRUG_LABELS[drug],
            "n": n,
            "Majority": f"{majority:.3f}",
        }
        for i, a in enumerate(accs):
            row[f"Run {i + 1}"] = f"{a:.3f}"
        row["Mean"] = f"{mean_acc:.3f}"
        rows.append(row)

        print(f"{DRUG_LABELS[drug]:<18}  n={n}  majority={majority:.3f}  "
              f"accs={[round(a, 3) for a in accs]}  mean={mean_acc:.3f}")

    df = pd.DataFrame(rows)
    print("\n=== Table S3 ===")
    print(df.to_string(index=False))
    save_table(df, "table_s3_accuracy")


if __name__ == "__main__":
    main()
