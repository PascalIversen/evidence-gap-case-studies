"""Minimal self-contained reproduction of the silent AnnData view-assignment bug in PrePR-CT.

Target publication:
    Alsulami et al., "PrePR-CT: ...", Nature Machine Intelligence (2026),
    doi:10.1038/s42256-026-01202-2
Upstream repository (commit 85bed30):
    https://github.com/reem12345/Cell-Type-Specific-Graphs

In all six upstream preprocessing notebooks (Data_Notebooks/Chang_graphs.ipynb,
McFarland_graphs.ipynb, Kang_graphs.ipynb, Nault_graphs.ipynb, NeurIPS_Data.ipynb,
L1000.ipynb), the input control-expression layer `ctrl_x` is initialized to the
perturbed expression matrix `stim_data.X` and then overwritten via a view slice:

    stim_data.layers['ctrl_x'] = stim_data.X.toarray()  # placeholder (y_ij, y_ij)
    ...
    stim_data[ad_stim.obs.index.values, :].layers['ctrl_x'] = ad_ctrl[sele_samples, :].copy().X.toarray()

In AnnData, `stim_data[idx, :]` returns a view. Assigning into `.layers['ctrl_x']`
on a view triggers an ImplicitModificationWarning and converts only that temporary
view into an actual copy, leaving `stim_data.layers['ctrl_x']` unmodified.
Downstream (`utils.py`, `create_cells`, line 195), each training tuple `(x, y)` reads
`x = torch.tensor(sample.layers['ctrl_x'])` and `y = torch.tensor(sample.X.A)`,
so `x == y` for every cell.

Run:
    python verify_anndata_view_bug.py
"""
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad


def make_synthetic_dataset(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_genes = 20
    # Clearly distinct control (~0..1) and perturbed (~10..11) expression profiles
    ctrl_expr = rng.uniform(0.0, 1.0, size=(30, n_genes)).astype(np.float32)
    stim_expr = rng.uniform(10.0, 11.0, size=(40, n_genes)).astype(np.float32)

    X = sp.csr_matrix(np.vstack([ctrl_expr, stim_expr]))
    obs = pd.DataFrame(
        {
            "cell_type": ["CellTypeA"] * 15 + ["CellTypeB"] * 15 + ["CellTypeA"] * 20 + ["CellTypeB"] * 20,
            "condition": ["control"] * 30 + ["drug1"] * 20 + ["drug2"] * 20,
        },
        index=[f"cell_{i}" for i in range(70)],
    )
    obs["cov_drug"] = obs["cell_type"] + "_" + obs["condition"]
    return ad.AnnData(X=X, obs=obs)


def run_upstream_buggy_pattern(adata: ad.AnnData):
    """Exact two-step pattern from upstream Data_Notebooks/*.ipynb."""
    stim_data = adata[adata.obs.condition != "control"].copy()
    stim_data.layers["ctrl_x"] = stim_data.X.toarray()
    ctrl_data = adata[adata.obs.condition == "control"].copy()

    rng = np.random.default_rng(0)
    captured_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for cov_drug in stim_data.obs["cov_drug"].unique():
            cell_type = cov_drug.split("_", 1)[0]
            ad_ctrl = ctrl_data[ctrl_data.obs.cell_type == cell_type].copy()
            ad_stim = stim_data[stim_data.obs.cov_drug == cov_drug].copy()
            sele_samples = rng.integers(0, ad_ctrl.n_obs, size=ad_stim.n_obs)
            # BUG: slicing stim_data returns a view; assigning to .layers on the view
            # materializes a discarded temporary copy and never mutates stim_data.
            stim_data[ad_stim.obs.index.values, :].layers["ctrl_x"] = (
                ad_ctrl[sele_samples, :].copy().X.toarray()
            )
        captured_warnings = [
            f"{w.category.__name__}: {w.message}" for w in caught
        ]
    return stim_data, captured_warnings


def run_fixed_pattern(adata: ad.AnnData):
    """In-place assignment into the underlying layer array (the intended behavior)."""
    stim_data = adata[adata.obs.condition != "control"].copy()
    stim_data.layers["ctrl_x"] = np.empty_like(stim_data.X.toarray())
    ctrl_data = adata[adata.obs.condition == "control"].copy()

    rng = np.random.default_rng(0)
    for cov_drug in stim_data.obs["cov_drug"].unique():
        cell_type = cov_drug.split("_", 1)[0]
        ad_ctrl = ctrl_data[ctrl_data.obs.cell_type == cell_type].copy()
        mask = (stim_data.obs.cov_drug == cov_drug).to_numpy()
        sele_samples = rng.integers(0, ad_ctrl.n_obs, size=int(mask.sum()))
        stim_data.layers["ctrl_x"][mask] = ad_ctrl[sele_samples, :].X.toarray()
    return stim_data


def main():
    adata = make_synthetic_dataset()

    buggy_stim, warns = run_upstream_buggy_pattern(adata)
    X_target = buggy_stim.X.toarray()
    X_input = buggy_stim.layers["ctrl_x"]
    identical_rows = int(np.all(X_input == X_target, axis=1).sum())

    print("=== Upstream PrePR-CT view-assignment pattern ===")
    unique_warns = list(dict.fromkeys(warns))
    print(f"Captured {len(warns)} warning(s) ({len(unique_warns)} unique):")
    for w in unique_warns:
        print(f"  - {w}")
    print(f"Cells with input (ctrl_x) == target (X): {identical_rows} / {buggy_stim.n_obs}")
    assert identical_rows == buggy_stim.n_obs, "Expected 100% input == target under upstream bug"

    fixed_stim = run_fixed_pattern(adata)
    fixed_identical = int(
        np.all(fixed_stim.layers["ctrl_x"] == fixed_stim.X.toarray(), axis=1).sum()
    )
    print("\n=== Fixed in-place layer assignment ===")
    print(f"Cells with input (ctrl_x) == target (X): {fixed_identical} / {fixed_stim.n_obs}")
    assert fixed_identical == 0, "Expected 0% input == target after fix"


if __name__ == "__main__":
    main()
