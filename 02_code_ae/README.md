# Reproduction package for "No evidence that CODE-AE predicts clinical drug response"

This folder is self-contained. It includes all data, analysis scripts, and
adapted training code needed to reproduce every table and figure in the
matters arising.

## Installation

```bash
pip install -r requirements.txt
```

This installs `numpy`, `pandas`, `scipy`, and `matplotlib`. Python 3.9+ is required.

## Quick start

```bash
python scripts/01_table1_val_selected.py
python scripts/02_figure1_beeswarm.py
python scripts/03_table_s2_codeae_vs_adae.py
python scripts/04_table_s4_fractional_remainders.py
python scripts/05_table_s3_accuracy.py
python scripts/06_irreconcilable_artifacts.py
python scripts/07_verify_thesis_claims.py
```

All outputs are written to `outputs/`.

## Directory structure

```
02_code_ae/
├── README.md
├── LICENSE_UPSTREAM_CC_BY_NC_4.0.txt
├── data/
│   ├── published_sweep/     Published hyperparameter sweep results (from Zenodo)
│   │   ├── adsn_norm/       CODE-AE-ADV: 5 drugs x 60 JSON files
│   │   └── adae/            ADAE baseline: 5 drugs x 60 JSON files
│   ├── retrained_sweep/     Our retraining: 5 drugs x 60 JSON files (with val metrics)
│   ├── capsule/             Code Ocean capsule Figure 4 results (2 JSON files)
│   └── tcga/                TCGA patient metadata for deriving per-drug n+, n-
├── code/                    Adapted training code (4 files changed from original)
├── scripts/
│   ├── config.py            Shared paths, drug metadata, helper functions
│   ├── 01_table1_val_selected.py
│   ├── 02_figure1_beeswarm.py
│   ├── 03_table_s2_codeae_vs_adae.py
│   ├── 04_table_s4_fractional_remainders.py
│   ├── 05_table_s3_accuracy.py
│   ├── 06_irreconcilable_artifacts.py
│   └── 07_verify_thesis_claims.py
└── outputs/                 Generated tables (CSV + LaTeX) and figures (PNG + PDF)
```

## Scripts and claims

| Script | Output | Claim |
|--------|--------|-------|
| `01_table1_val_selected.py` | Table 1 (main), Table S1 | With validation-based hyperparameter selection, CODE-AE is indistinguishable from random on all 5 drugs. All 25 per-run one-sided Mann-Whitney U tests yield p > 0.05. |
| `02_figure1_beeswarm.py` | Figure 1 (main) | All three AUROC distributions (published CODE-AE, ADAE, retrained CODE-AE) center near 0.5. The published advantage depends on single irreproducible outlier configurations. |
| `03_table_s2_codeae_vs_adae.py` | Table S2 | Even under the inflated test-set selection, retrained CODE-AE does not outperform ADAE. |
| `04_table_s4_fractional_remainders.py` | Table S4 (long and compact) | The rank-1 AUROCs have a constant non-zero fractional remainder when multiplied by D = n+ * n-, which is impossible for `roc_auc_score`. Ranks 2-60 are on-grid. |
| `05_table_s3_accuracy.py` | Table S3 | Accuracy of published rank-1 configurations does not consistently exceed the majority-class baseline. |
| `06_irreconcilable_artifacts.py` | Comparison table | Three incompatible result sets (Zenodo sweep, Code Ocean capsule, retraining) that do not agree. |

## Data sources

### `data/published_sweep/`

AUROC evaluation results from the published CODE-AE hyperparameter sweep,
extracted from the Zenodo archive (He et al., v1.0,
doi:10.5281/zenodo.7027757, commit `6dc17a5f`). Contains the TCGA test-set
metrics for CODE-AE-ADV (`adsn_norm/`) and ADAE (`adae/`), 60 configurations
per drug. Each JSON file contains per-run AUROCs, accuracies, F1 scores,
APS, and AUPRC, but no validation-set metrics (these were not saved by the
original code).

### `data/retrained_sweep/`

Our retraining of the full 60-configuration CODE-AE-ADV sweep for all 5
drugs (300 evaluations total, 5 runs each = 1,500 individual evaluations).
Each JSON includes all test-set metrics plus `val_auroc`, `val_acc`,
`val_aps`, `val_f1`, and `val_auprc` at the best validation epoch. Only the
JSON evaluation results are included (1.6 MB); the model weight files
(`.pt`, ~7 GB total) are omitted.

The input data used for the retraining (CCLE gene expression, Xena TCGA gene
expression, GDSC drug responses, TCGA drug responses) is not shipped in
this folder, because it is uploaded by the authors of the original work.
Instead, see [Re-running the retraining](#re-running-the-retraining)
below for how to obtain it and reproduce these JSONs from scratch.

### `data/capsule/`

AUROC and AUPRC results from the Code Ocean capsule (doi:10.24433/CO.4762159.v1),
which evaluates pre-saved model weights for CODE-AE Figure 4. The capsule
uses hyperparameters (pretrain=500, train=1000, dop=0.1) that are not in the
published sweep grid, and the sweep that produced these weights is not
published.

### `data/tcga/`

TCGA patient metadata used to derive the class-balance per drug
(n+, n-, and therefore D = n+ * n- for the fractional remainder check):

- `tcga_drug_first_treatment.csv` — patient barcode -> drug name (from the
  original CODE-AE data distribution).
- `tcga_drug_first_response.csv` — patient barcode -> days_to_new_tumor_event
  (label source: label = days > median(days)).
- `tcga_patients_with_expression.txt` — 9,735 barcodes that have gene
  expression in the Xena TCGA feature matrix used by CODE-AE. Extracted from
  `uq1000_feature.csv` to avoid shipping the full 311 MB feature file; the
  labels only depend on the *intersection*, not the expression values.

`config.py` reads these at import time via `compute_tcga_class_counts()` and
sets `DRUG_NPOS_NNEG`, `DRUG_N`, and `DRUG_D`, so these values are derived,
not hardcoded.

## Adapted training code

The `code/` directory contains the 4 files modified from the original
CODE-AE repository (commit `6dc17a5f`) to perform the retraining. Changes:

| File | Change | Purpose |
|------|--------|---------|
| `drug_ft_hyper_main.py` | Save `val_*` metrics, per-config save folders, `--config-start/end` args, full hyperparameter grid | Record validation metrics for proper selection; enable parallel execution across GPUs |
| `train_code_adv.py` | Cache encoder if already saved | Avoid redundant encoder retraining when the same pretrain config is used across drugs |
| `data.py` | `DataFrame.append` -> `pd.concat`, `shuffle=True` in `StratifiedKFold` | Fix deprecated pandas API; match sklearn default |
| `evaluation_utils.py` | `probas_pred=` -> `y_score=` | Fix deprecated sklearn API |

No changes were made to the encoder architecture, training procedure,
fine-tuning logic, loss functions, or evaluation functions.

## Re-running the retraining

The analyses above operate on the JSONs in `data/retrained_sweep/`. To
regenerate those JSONs from scratch, you need the full upstream training
pipeline and the input data, neither of which is shipped here.

1. **Clone the upstream repo at the exact commit used:**
   ```bash
   git clone https://github.com/XieResearchGroup/CODE-AE.git
   cd CODE-AE && git checkout 6dc17a5f
   ```

2. **Obtain the training data** from the He et al. Zenodo archive
   (v2.0, [doi:10.5281/zenodo.4776448](https://doi.org/10.5281/zenodo.4776448)).
   Unpack under `data/` as the upstream `code/data_config.py` expects. This
   provides the CCLE gene expression (`uq1000_feature.csv`), the Xena TCGA
   expression, GDSC drug responses, and the TCGA drug treatment/response
   metadata. The TCGA CSVs shipped in `data/tcga/` of this reproduction are
   the same files and can be used directly.

3. **Overwrite** the four files from this reproduction's `code/` folder into
   the upstream `code/` folder: `drug_ft_hyper_main.py`, `train_code_adv.py`,
   `data.py`, `evaluation_utils.py`. All other upstream modules (encoder,
   fine-tuning, loss functions, evaluation) are unchanged.

4. **Run the sweep.** A single invocation iterates over the hardcoded drug
   list (`tgem`, `tfu`, `tem`, `gem`, `cis`, `sor`, `fu`) in
   `drug_ft_hyper_main.py`, and `--config-start/--config-end` slices the
   60-config grid so runs can be parallelized across GPUs:
   ```bash
   python code/drug_ft_hyper_main.py --method code_adv --norm \
       --config-start 0 --config-end 60
   ```
   Each configuration writes one JSON per drug matching the schema in
   `data/retrained_sweep/<drug>/`.

Hardware used: single NVIDIA GTX 1080 Ti (11 GB); ~2 days wall time for the
full sweep (300 encoder trainings, 1,500 fine-tuning runs). Software
versions: Python 3.11.14, PyTorch 2.6.0 (CUDA 12.4), scikit-learn 1.8.0,
NumPy 2.4.2, pandas 3.0.0.

## Outputs

```
outputs/
  table1_val_selected.{csv,tex}                     Table 1 (main text)
  figure1_beeswarm.{png,pdf}                        Figure 1 (main text)
  table_s1_mwu_per_run.{csv,tex}                    Table S1: 25 per-run MWU p-values
  table_s2_codeae_vs_adae.{csv,tex}                 Table S2: CODE-AE vs ADAE
  table_s3_accuracy.{csv,tex}                       Table S3: accuracy vs majority
  table_s4_fractional_remainders.{csv,tex}          Table S4: fractional remainders (long form)
  table_s4_fractional_remainders_compact.{csv,tex}  Table S4: fractional remainders (compact, as in supplement)
  irreconcilable_artifacts.{csv,tex}                Section 4 comparison
```
