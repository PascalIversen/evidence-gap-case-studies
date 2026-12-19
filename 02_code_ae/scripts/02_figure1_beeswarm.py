"""
Figure 1: Beeswarm plot of AUROC distributions across hyperparameter configs.

All three distributions (published CODE-AE, ADAE,
retrained CODE-AE) center near 0.5. The reported advantage of CODE-AE
over ADAE depends on irreproducible single best configurations.

Plots mean AUROC (5 runs) for all 60 configs x 5 drugs for:
  - Published CODE-AE-ADV sweep
  - Published ADAE sweep
  - Retrained CODE-AE-ADV sweep
Diamonds = best by test AUROC; Stars = best by validation AUROC.
"""

import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

matplotlib.rcParams["font.family"] = "sans-serif"

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    PUBLISHED_ADSN_AUC, PUBLISHED_ADAE_AUC, RETRAINED_DIR, OUTPUT_DIR,
    DRUGS, DRUG_LABELS, published_best_configs,
    load_sweep, load_sweep_with_val,
)

PUBLISHED_BEST = published_best_configs()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharey=False)
    axes_flat = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    axes[1, 2].axis("off")

    for drug_idx, drug in enumerate(DRUGS):
        ax = axes_flat[drug_idx]

        # Published CODE-AE-ADV
        orig_configs, orig_vals = load_sweep(PUBLISHED_ADSN_AUC, drug)
        orig_means = np.array([np.mean(v) for v in orig_vals])
        orig_best_idx = None
        for i, c in enumerate(orig_configs):
            if c == PUBLISHED_BEST[drug]:
                orig_best_idx = i

        # Published ADAE
        adae_configs, adae_vals = load_sweep(PUBLISHED_ADAE_AUC, drug)
        adae_means = np.array([np.mean(v) for v in adae_vals])

        # Retrained CODE-AE-ADV
        ret_configs, ret_test, ret_val = load_sweep_with_val(RETRAINED_DIR, drug)
        ret_means = np.array([np.mean(v) for v in ret_test])
        ret_val_means = np.array([np.mean(v) for v in ret_val])

        rng = np.random.default_rng(42 + drug_idx)

        # --- Position 0: Published CODE-AE ---
        x0 = rng.uniform(-0.22, 0.22, size=len(orig_means))
        mask = np.ones(len(orig_means), dtype=bool)
        if orig_best_idx is not None:
            mask[orig_best_idx] = False
        ax.scatter(x0[mask], orig_means[mask], alpha=0.5, s=22, color="C0", zorder=2)
        if orig_best_idx is not None:
            ax.scatter([x0[orig_best_idx]], [orig_means[orig_best_idx]],
                       s=80, color="C0", edgecolors="black", linewidths=1.5,
                       marker="D", zorder=4)

        # --- Position 1: ADAE ---
        x1 = 1 + rng.uniform(-0.22, 0.22, size=len(adae_means))
        if len(adae_means):
            b = np.argmax(adae_means)
            m = np.ones(len(adae_means), dtype=bool); m[b] = False
            ax.scatter(x1[m], adae_means[m], alpha=0.5, s=22, color="C1", zorder=2)
            ax.scatter([x1[b]], [adae_means[b]], s=80, color="C1",
                       edgecolors="black", linewidths=1.5, marker="D", zorder=4)

        # --- Position 2: Retrained CODE-AE ---
        x2 = 2 + rng.uniform(-0.22, 0.22, size=len(ret_means))
        if len(ret_means):
            b_test = np.argmax(ret_means)
            valid = ~np.isnan(ret_val_means)
            b_val = np.where(valid)[0][np.argmax(ret_val_means[valid])]

            highlight = {b_test, b_val}
            m = np.ones(len(ret_means), dtype=bool)
            for i in highlight:
                m[i] = False
            ax.scatter(x2[m], ret_means[m], alpha=0.5, s=22, color="C2", zorder=2)
            ax.scatter([x2[b_test]], [ret_means[b_test]], s=80, color="C2",
                       edgecolors="black", linewidths=1.5, marker="D", zorder=4)
            if b_val != b_test:
                ax.scatter([x2[b_val]], [ret_means[b_val]], s=140, color="purple",
                           edgecolors="black", linewidths=1.5, marker="*", zorder=5)
            else:
                ax.scatter([x2[b_val]], [ret_means[b_val]], s=200, color="purple",
                           edgecolors="black", linewidths=1.5, marker="*",
                           zorder=3, alpha=0.6)

        ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["CODE-AE\npublished", "ADAE", "CODE-AE\nretrained"],
                           fontsize=12)
        ax.set_title(DRUG_LABELS[drug], fontsize=15)
        ax.tick_params(axis="y", labelsize=11)
        if drug_idx in [0, 3]:
            ax.set_ylabel("Mean AUROC (across 5 runs)", fontsize=13)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0.2, 1.0)

    # Place legend in the empty 6th panel (row 2, col 3)
    ax_legend = axes[1, 2]
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="C0",
               markersize=9, alpha=0.6, label="CODE-AE published"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="C1",
               markersize=9, alpha=0.6, label="ADAE"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="C2",
               markersize=9, alpha=0.6, label="CODE-AE retrained"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="gray",
               markeredgecolor="black", markersize=11, markeredgewidth=1.5,
               label="Best by test AUROC"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="purple",
               markeredgecolor="black", markersize=16, markeredgewidth=1.0,
               label="Best by val AUROC"),
        Line2D([0], [0], color="gray", linestyle="--", alpha=0.5,
               label="Random (0.5)"),
    ]
    ax_legend.legend(handles=legend_elements, loc="center", fontsize=13,
                     frameon=False, handletextpad=0.8, borderpad=1.0)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(OUTPUT_DIR, f"figure1_beeswarm.{ext}")
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  -> {path}")

    # Print summary
    print("\n--- Summary: best mean test AUROC per method ---")
    print(f"{'Drug':<18} {'Published':>10} {'ADAE':>10} {'Retrained':>10}")
    for drug in DRUGS:
        o, ov = load_sweep(PUBLISHED_ADSN_AUC, drug)
        a, av = load_sweep(PUBLISHED_ADAE_AUC, drug)
        r, rv, _ = load_sweep_with_val(RETRAINED_DIR, drug)
        om = max(np.mean(v) for v in ov)
        am = max(np.mean(v) for v in av) if av else float("nan")
        rm = max(np.mean(v) for v in rv)
        print(f"{DRUG_LABELS[drug]:<18} {om:>10.3f} {am:>10.3f} {rm:>10.3f}")


if __name__ == "__main__":
    main()
