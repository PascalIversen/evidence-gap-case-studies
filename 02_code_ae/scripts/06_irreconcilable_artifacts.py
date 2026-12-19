"""
Irreconcilable artifacts: three incompatible result sets.

Claim (Section 4): The paper's Figure 4 (Code Ocean capsule) and
Supplementary Table S3 (Zenodo sweep) report different CODE-AE AUROCs
for the same drugs. Neither matches the retrained values.

Loads:
  1. Published sweep rank-1 mean AUROCs (Zenodo / Table S3)
  2. Capsule mean AUROCs (Code Ocean / Figure 4)
  3. Retrained sweep rank-1 mean AUROCs

Outputs a comparison table as CSV and LaTeX.
"""

import sys, os
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    PUBLISHED_ADSN_AUC, CAPSULE_RESULTS, RETRAINED_DIR, OUTPUT_DIR,
    DRUGS, DRUG_LABELS, DRUG_D, published_best_configs,
    load_sweep, load_sweep_with_val, save_table,
)


def remainder(auroc, D):
    return round((auroc * D) % 1, 3)


def main():
    # Load capsule results
    capsule_auroc_path = os.path.join(CAPSULE_RESULTS, "CODEAE_Fig4_auroc")
    with open(capsule_auroc_path) as f:
        capsule_data = json.load(f)

    rows = []
    best = published_best_configs()

    for drug in DRUGS:
        D = DRUG_D[drug]

        # 1. Published sweep rank-1
        config_file = os.path.join(
            PUBLISHED_ADSN_AUC, drug, best[drug]
        )
        with open(config_file) as f:
            d = json.load(f)
        pub_aurocs = np.array(d["auroc"])
        pub_mean = np.mean(pub_aurocs)
        pub_remainders = [remainder(a, D) for a in pub_aurocs]
        pub_offgrid = all(r not in (0.0, 0.5) for r in pub_remainders)

        # 2. Capsule Figure 4
        capsule_aurocs = np.array(capsule_data[drug][0])
        capsule_mean = np.mean(capsule_aurocs)
        capsule_remainders = [remainder(a, D) for a in capsule_aurocs]
        capsule_offgrid = any(r not in (0.0, 0.5) for r in capsule_remainders)

        # 3. Retrained best-of-60 (by test AUROC, mimicking published procedure)
        ret_configs, ret_test, _ = load_sweep_with_val(RETRAINED_DIR, drug)
        ret_means = np.array([np.mean(v) for v in ret_test])
        ret_best = ret_means.max()

        offgrid_tag = " (off-grid)" if pub_offgrid else ""

        rows.append({
            "Drug": DRUG_LABELS[drug],
            "Sweep (Table S3)": f"{pub_mean:.3f}{offgrid_tag}",
            "Capsule (Fig 4)": f"{capsule_mean:.3f}",
            "Retrained (best of 60)": f"{ret_best:.3f}",
        })

        print(f"{DRUG_LABELS[drug]:<18}  "
              f"Sweep={pub_mean:.3f}{offgrid_tag}  "
              f"Capsule={capsule_mean:.3f}  "
              f"Retrained={ret_best:.3f}")

    df = pd.DataFrame(rows)
    print("\n=== Irreconcilable Artifacts ===")
    print(df.to_string(index=False))
    save_table(df, "irreconcilable_artifacts")


if __name__ == "__main__":
    main()
