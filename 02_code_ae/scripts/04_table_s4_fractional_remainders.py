"""
Table S4: Fractional remainder analysis of published AUROC values.

For every drug, the rank-1 configuration's AUROC values
multiplied by D = n+ * n- all share the same non-integer fractional remainder.
Ranks 2-60 and all baseline methods produce remainder 0 (valid roc_auc_score).

Shows top 5 configs per drug with per-run AUROCs and remainders.
"""

import sys, os
from decimal import Decimal, ROUND_HALF_EVEN
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    PUBLISHED_ADSN_AUC, RETRAINED_DIR, OUTPUT_DIR, DRUGS, DRUG_LABELS, DRUG_D,
    load_sweep, load_sweep_with_val, save_table,
)

# Tolerance for deciding that AUROC*D is "on the grid" (a valid integer U).
# Binary float drift after multiplying a 3-decimal AUROC by D is at most ~1e-12.
ON_GRID_TOL = 1e-6

Q = Decimal("0.001")

DRUG_SHORT = {"fu": "5-Fl.", "gem": "Gem.", "tem": "Tem.",
              "sor": "Sor.", "cis": "Cis."}
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th"}


def _exact_decimal(auroc, D):
    """Reconstruct the AUROC's true decimal value, avoiding binary float drift.

    For on-grid cases (auroc*D within tolerance of an integer k), the true
    value is exactly k/D — a ratio of small integers. For off-grid cases
    (the anomalous rank-1 configs), the value is still a short decimal
    (k+offset)/D, which the shortest-roundtripping repr() recovers.
    """
    prod = auroc * D
    k = round(prod)
    if abs(prod - k) < ON_GRID_TOL:
        return Decimal(k) / Decimal(D)
    return Decimal(repr(float(auroc)))  # float() needed: numpy repr includes dtype prefix


def fmt3(auroc, D):
    """Display AUROC to 3 decimals, half-to-even rounding of the true decimal."""
    return str(_exact_decimal(auroc, D).quantize(Q, rounding=ROUND_HALF_EVEN))


def remainder(auroc, D):
    """Fractional remainder of AUROC*D in [0, 1), treating near-integer as 0.

    A naive (auroc*D) % 1 returns 0.99999... for values just below an integer
    due to binary float representation, which would wrongly show as 1.000.
    Mathematically, remainder 1.0 == remainder 0.0 — both mean on-grid.
    """
    x = auroc * D
    if abs(x - round(x)) < ON_GRID_TOL:
        return 0.0
    frac = Decimal(repr(float(x))) - int(x)
    return float(frac.quantize(Q, rounding=ROUND_HALF_EVEN))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_rows = []

    for drug in DRUGS:
        D = DRUG_D[drug]
        configs, values = load_sweep(PUBLISHED_ADSN_AUC, drug)
        means = np.array([np.mean(v) for v in values])

        # Rank by mean AUROC descending
        ranking = np.argsort(-means)

        print(f"\n{'='*70}")
        print(f"{DRUG_LABELS[drug]} (D={D})")
        print(f"{'='*70}")

        for rank_pos in range(min(5, len(ranking))):
            idx = ranking[rank_pos]
            fold_aurocs = values[idx]
            fold_remainders = [remainder(a, D) for a in fold_aurocs]
            mean_auroc = means[idx]

            rank_label = f"{rank_pos + 1}"

            # Check if all remainders are the same
            unique_remainders = set(fold_remainders)
            constant = len(unique_remainders) == 1
            valid = all(r in (0.0, 0.5) for r in fold_remainders)

            status = ""
            if constant and not valid:
                status = "ANOMALOUS"
            elif valid:
                status = "valid"

            print(f"  Rank {rank_label}: mean={mean_auroc:.3f}  "
                  f"remainders={fold_remainders}  {status}")

            for run_i, (auc, rem) in enumerate(zip(fold_aurocs, fold_remainders)):
                all_rows.append({
                    "Drug": DRUG_LABELS[drug],
                    "D": D,
                    "Rank": rank_pos + 1,
                    "Run": run_i + 1,
                    "AUROC": fmt3(auc, D),
                    "Remainder": f"{rem:.3f}",
                    "Valid": "Yes" if rem in (0.0, 0.5) else "No",
                })

    df = pd.DataFrame(all_rows)
    print("\n=== Table S4 ===")
    print(df.to_string(index=False))
    save_table(df, "table_s4_fractional_remainders")


    compact_rows = []       # plain-text / CSV version
    compact_tex_body = []   # custom LaTeX body (rows only, no preamble)

    for drug_idx, drug in enumerate(DRUGS):
        D = DRUG_D[drug]
        configs, values = load_sweep(PUBLISHED_ADSN_AUC, drug)
        means = np.array([np.mean(v) for v in values])
        ranking = np.argsort(-means)

        for rank_pos in range(min(5, len(ranking))):
            idx = ranking[rank_pos]
            fold_aurocs = values[idx]
            fold_remainders = [remainder(a, D) for a in fold_aurocs]
            is_anomalous = (len({*fold_remainders}) == 1
                            and fold_remainders[0] not in (0.0, 0.5))

            drug_cell = DRUG_SHORT[drug] if rank_pos == 0 else ""
            d_cell    = str(D) if rank_pos == 0 else ""
            rank_cell = ORDINAL[rank_pos + 1]

            row_csv = {"Drug": drug_cell, "D": d_cell, "Rank": rank_cell}
            tex_cells = [drug_cell, d_cell, rank_cell]

            for run_i in range(5):
                r = fold_remainders[run_i]
                auc_str = fmt3(fold_aurocs[run_i], D)
                rem_str = f"{r:.3f}".lstrip("0")  # 0.830 -> .830 ; 0.000 -> .000
                cell_plain = f"{auc_str} ({rem_str})"
                row_csv[f"Run {run_i + 1}"] = cell_plain
                cell_tex = f"{auc_str} ({rem_str})"
                if is_anomalous:
                    cell_tex = f"{auc_str} \\textcolor{{red}}{{({rem_str})}}"
                tex_cells.append(cell_tex)

            compact_rows.append(row_csv)
            compact_tex_body.append(" & ".join(tex_cells) + r" \\")

        # \midrule between drugs (but not after the last)
        if drug_idx < len(DRUGS) - 1:
            compact_tex_body.append(r"\midrule")

    # Write CSV (human-readable, parenthesised as in the table)
    df_compact = pd.DataFrame(compact_rows)
    csv_path = os.path.join(OUTPUT_DIR, "table_s4_fractional_remainders_compact.csv")
    df_compact.to_csv(csv_path, index=False)
    print(f"  -> {csv_path}")

    # Write the supplement-style LaTeX
    tex_path = os.path.join(OUTPUT_DIR, "table_s4_fractional_remainders_compact.tex")
    with open(tex_path, "w") as f:
        f.write(r"""\begin{table}[h]
\centering
\caption{AUROC values and fractional remainders in parentheses ($\text{AUROC} \times D \bmod 1$) for the top 5 of 60 configurations, as published by the authors, ranked by mean test AUROC. Valid \texttt{roc\_auc\_score} outputs produce remainder 0 (or 0.5 with ties). Only the 1st-ranked configuration shows a constant, non-zero remainder for every drug. Remainders are calculated using unrounded values. Ranks 6--60 are omitted; all produce remainders of 0.}
\label{tab:offgrid_suppl}
\scriptsize
\begin{tabular}{llc ccccc}
\toprule
Drug & $D$ & Rank & Run 1 & Run 2 & Run 3 & Run 4 & Run 5 \\
\midrule
""")
        f.write("\n".join(compact_tex_body) + "\n")
        f.write(r"""\bottomrule
\end{tabular}
\end{table}
""")
    print(f"  -> {tex_path}")

    # Verify all 1,500 retrained AUROCs are on-grid
    print("\n=== Retrained sweep on-grid check ===")
    n_total = 0
    n_offgrid = 0
    tol = 1e-6
    for drug in DRUGS:
        D = DRUG_D[drug]
        _, ret_values, _ = load_sweep_with_val(RETRAINED_DIR, drug)
        for fold_aurocs in ret_values:
            for auc in fold_aurocs:
                n_total += 1
                r = (auc * D) % 1
                on_grid = (r < tol or abs(r - 0.5) < tol or abs(r - 1.0) < tol)
                if not on_grid:
                    n_offgrid += 1
                    print(f"  OFF-GRID: {DRUG_LABELS[drug]} AUROC={auc:.6f} remainder={r:.6f}")
    print(f"  Checked {n_total} retrained AUROCs: {n_offgrid} off-grid")
    assert n_offgrid == 0, f"{n_offgrid} retrained AUROCs are off-grid!"


if __name__ == "__main__":
    main()
