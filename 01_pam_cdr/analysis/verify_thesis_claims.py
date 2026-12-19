"""Verify every PAM-CDR number reported in the thesis case study.

Run from the 01_pam_cdr/ directory:
    python analysis/verify_thesis_claims.py
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
os.chdir(ROOT_DIR)
sys.path.insert(0, SCRIPT_DIR)

import reproduce_manuscript as rm


def main():
    sens, res = rm.load()
    all_rows = np.concatenate([sens, res], axis=0)
    drugs = sorted(set(all_rows[:, 0]))
    cells = sorted(set(all_rows[:, 1]))
    pred_drugs = pd.read_csv("drug_process/drugandsmile.csv").iloc[:, 0].astype(str).tolist()

    # 1. Label degeneracy
    by_drug = {}
    for row in all_rows:
        by_drug.setdefault(row[0], []).append(int(row[2]))
    n_const = sum(len(set(v)) == 1 for v in by_drug.values())
    print(f"Label-constant drugs: {n_const} / {len(drugs)}  (thesis: 173 / 263)")

    # 2. Naive drug-sensitivity-rate lookup on random split (mean over 5 seeds)
    lookup_aucs = []
    for s in rm.SEEDS:
        train, test = rm.random_split(sens, res, s)
        scores = rm.naive_scores(train, test)
        lookup_aucs.append(rm.all_metrics(test, scores)["auc"])
    print(
        f"Naive lookup AUROC (random split, 5 seeds): "
        f"{np.mean(lookup_aucs):.3f} (sd={np.std(lookup_aucs, ddof=1):.3f})  "
        f"(thesis: 0.973)"
    )

    # 3. PAM-CDR on leave-cell-line-out split, drug-stratified AUROC (5 seeds)
    lco_per_drug = []
    for s in rm.SEEDS:
        rows, scores = rm.pamcdr("lco", s, pred_drugs, cells)
        lco_per_drug.append(rm.all_metrics(rows, scores)["per_drug"])
    lco_arr = np.asarray(lco_per_drug, dtype=float)
    mean_auc = float(lco_arr.mean())
    sd_samp = float(lco_arr.std(ddof=1))
    ci_lo, ci_hi = stats.t.interval(
        0.95, df=len(lco_arr) - 1, loc=mean_auc, scale=sd_samp / np.sqrt(len(lco_arr))
    )
    print(f"LCO per-drug AUROCs across 5 seeds: {np.round(lco_arr, 4).tolist()}")
    print(
        f"LCO drug-stratified AUROC: mean={mean_auc:.3f}, "
        f"sd(ddof=1)={sd_samp:.3f}  (thesis: 0.528, sd 0.099)"
    )
    print(
        f"95% t-interval across the 5 splits: [{ci_lo:.3f}, {ci_hi:.3f}]  "
        f"(thesis: 0.405 to 0.650)"
    )


if __name__ == "__main__":
    main()
