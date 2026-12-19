"""
Shared configuration for all matters-arising analysis scripts.

All paths are relative to CODE-AE-REPRODUCTION/ (one level above scripts/).
The folder is self-contained: all data are in data/, all outputs go to outputs/.
"""

import os
import json
import glob
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Root of the self-contained reproduction folder
# ---------------------------------------------------------------------------
REPRODUCTION_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ---------------------------------------------------------------------------
# Data directories (all inside data/)
# ---------------------------------------------------------------------------
PUBLISHED_ADSN_AUC = os.path.join(REPRODUCTION_ROOT, "data", "published_sweep", "adsn_norm")
PUBLISHED_ADAE_AUC = os.path.join(REPRODUCTION_ROOT, "data", "published_sweep", "adae")
RETRAINED_DIR = os.path.join(REPRODUCTION_ROOT, "data", "retrained_sweep")
CAPSULE_RESULTS = os.path.join(REPRODUCTION_ROOT, "data", "capsule")

TCGA_DIR = os.path.join(REPRODUCTION_ROOT, "data", "tcga")
TCGA_TREATMENT_FILE = os.path.join(TCGA_DIR, "tcga_drug_first_treatment.csv")
TCGA_RESPONSE_FILE = os.path.join(TCGA_DIR, "tcga_drug_first_response.csv")
TCGA_GEX_BARCODES_FILE = os.path.join(TCGA_DIR, "tcga_patients_with_expression.txt")

OUTPUT_DIR = os.path.join(REPRODUCTION_ROOT, "outputs")

# ---------------------------------------------------------------------------
# Drug metadata
# ---------------------------------------------------------------------------
DRUGS = ["fu", "gem", "tem", "sor", "cis"]

DRUG_LABELS = {
    "fu": "5-Fluorouracil",
    "gem": "Gemcitabine",
    "tem": "Temozolomide",
    "sor": "Sorafenib",
    "cis": "Cisplatin",
}

# TCGA drug name as it appears in tcga_drug_first_treatment.csv
DRUG_TCGA_NAME = {
    "fu": "Fluorouracil",
    "gem": "Gemcitabine",
    "tem": "Temozolomide",
    "sor": "Sorafenib",
    "cis": "Cisplatin",
}


def compute_tcga_class_counts():
    """Derive per-drug (n+, n-) from TCGA metadata + Xena expression barcodes.

    Mirrors the filtering in code/data.py:get_tcga_labeled_dataloaders:
      1. Deduplicate treatment and response tables by patient barcode.
      2. Filter treatment by drug name.
      3. Intersect with response table and with patients that have expression.
      4. Label = (days_to_new_tumor_event > median(days_to_new_tumor_event)).

    Returns {drug_code: (n_pos, n_neg)}.
    """
    treatment = pd.read_csv(TCGA_TREATMENT_FILE)
    response = pd.read_csv(TCGA_RESPONSE_FILE)
    treatment.drop_duplicates(subset=["bcr_patient_barcode"], keep=False, inplace=True)
    treatment.set_index("bcr_patient_barcode", inplace=True)
    response.drop_duplicates(inplace=True)
    response.drop_duplicates(subset=["bcr_patient_barcode"], inplace=True)
    response.set_index("bcr_patient_barcode", inplace=True)

    with open(TCGA_GEX_BARCODES_FILE) as f:
        gex_barcodes = {line.strip() for line in f if line.strip()}

    counts = {}
    for code, drug in DRUG_TCGA_NAME.items():
        bars = treatment.index[treatment["pharmaceutical_therapy_drug_name"] == drug]
        merged = response.loc[bars.intersection(response.index)]
        merged = merged.loc[merged.index.intersection(gex_barcodes)]
        days = merged["days_to_new_tumor_event_after_initial_treatment"]
        thresh = np.median(days)
        label = (days > thresh).astype(int)
        counts[code] = (int(label.sum()), int(len(label) - label.sum()))
    return counts


# Class counts derived at import time from data/tcga/.
# DRUG_N  = n+ + n- ; DRUG_D = n+ * n- (grid spacing 1/D for valid roc_auc_score).
DRUG_NPOS_NNEG = compute_tcga_class_counts()
DRUG_N = {d: sum(DRUG_NPOS_NNEG[d]) for d in DRUGS}
DRUG_D = {d: DRUG_NPOS_NNEG[d][0] * DRUG_NPOS_NNEG[d][1] for d in DRUGS}


def published_best_configs():
    """Return {drug_code: filename} for the rank-1 config (argmax of mean test
    AUROC) in the published CODE-AE-ADV sweep. Recomputed from data each call."""
    best = {}
    for drug in DRUGS:
        configs, values = load_sweep(PUBLISHED_ADSN_AUC, drug)
        means = np.array([np.mean(v) for v in values])
        best[drug] = configs[int(np.argmax(means))]
    return best


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_sweep(directory, drug, metric="auroc"):
    """Load all configs for a drug. Returns (config_names, list_of_fold_arrays)."""
    pattern = os.path.join(directory, drug, "*_ft_evaluation_results.json")
    files = sorted(glob.glob(pattern))
    configs, values = [], []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        configs.append(os.path.basename(f))
        values.append(np.array(d[metric]))
    return configs, values


def load_sweep_with_val(directory, drug, metric="auroc"):
    """Load test + validation metrics from retrained sweep."""
    pattern = os.path.join(directory, drug, "*_ft_evaluation_results.json")
    files = sorted(glob.glob(pattern))
    configs, test_vals, val_vals = [], [], []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        configs.append(os.path.basename(f))
        test_vals.append(np.array(d[metric]))
        val_key = f"val_{metric}"
        val_vals.append(np.array(d[val_key]) if val_key in d else np.full(5, np.nan))
    return configs, test_vals, val_vals


def config_label(config_name):
    """Parse config filename into 'pretrain=X, train=Y, dop=Z'."""
    s = config_name.replace("_ft_evaluation_results.json", "")
    parts = s.split("_")
    pretrain = train = dop = ""
    i = 0
    while i < len(parts):
        if parts[i] == "pretrain" and i + 3 < len(parts):
            pretrain = parts[i + 3]
            i += 4
        elif parts[i] == "train" and i + 3 < len(parts):
            train = parts[i + 3]
            i += 4
        elif parts[i] == "dop":
            dop = parts[i + 1] if i + 1 < len(parts) else ""
            i += 2
        else:
            i += 1
    return f"pretrain={pretrain}, train={train}, dop={dop}"


def df_to_latex(df, caption=None, label=None):
    """Convert a DataFrame to a booktabs LaTeX table string."""
    cols = df.columns.tolist()
    header = " & ".join(cols) + r" \\"
    lines = []
    if caption is not None:
        lines.append(r"\begin{table}[h]")
        lines.append(r"\centering")
        lines.append(r"\caption{" + caption + "}")
        if label is not None:
            lines.append(r"\label{" + label + "}")
    lines.extend([
        r"\begin{tabular}{" + "l" * len(cols) + "}",
        r"\toprule",
        header,
        r"\midrule",
    ])
    for _, row in df.iterrows():
        lines.append(" & ".join(str(row[c]) for c in cols) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if caption is not None:
        lines.append(r"\end{table}")
    return "\n".join(lines)


def save_table(df, name, output_dir=None, caption=None, label=None):
    """Save a DataFrame as both CSV and LaTeX."""
    out = output_dir or OUTPUT_DIR
    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, f"{name}.csv")
    tex_path = os.path.join(out, f"{name}.tex")
    df.to_csv(csv_path, index=False)
    with open(tex_path, "w") as f:
        f.write(df_to_latex(df, caption=caption, label=label))
    print(f"  -> {csv_path}")
    print(f"  -> {tex_path}")
