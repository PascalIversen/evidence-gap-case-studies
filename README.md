# evidence-gap-case-studies

Reproducibility code for the three case studies in my PhD thesis.

## Folders

- `01_pam_cdr/` — PAM-CDR (Li et al., *IEEE JBHI* 2026)
- `02_code_ae/` — CODE-AE (He et al., *Nature Machine Intelligence* 2022)
- `03_prepr_ct/` — PrePR-CT (Alsulami et al., *Nature Machine Intelligence* 2026)

## Reproduce

Python 3.9+ required. Each folder has its own `requirements.txt` and `README.md`.

### 1. PAM-CDR

Upstream files from `catly/PAM-CDR` (commit `bd2119c141`) are not redistributed because the upstream repository has no license. Fetch its label/SMILES files first:

```bash
cd 01_pam_cdr
git clone https://github.com/catly/PAM-CDR.git _upstream
git -C _upstream checkout bd2119c141
cp -r _upstream/cell_data _upstream/drug_process .
rm -rf _upstream

pip install -r requirements.txt
python analysis/verify_thesis_claims.py
python analysis/reproduce_manuscript.py
```

### 2. CODE-AE

```bash
cd 02_code_ae
pip install -r requirements.txt
python scripts/07_verify_thesis_claims.py
```

Full table/figure scripts: `scripts/01_table1_val_selected.py` through `scripts/06_irreconcilable_artifacts.py`.

### 3. PrePR-CT

```bash
cd 03_prepr_ct
pip install -r requirements.txt
python verify_anndata_view_bug.py
```

To check preprocessed upstream pickles (`Data/cells_*.pkl`, requires `torch` and `torch_geometric`):

```bash
python verify_shipped_pickles.py /path/to/Data/cells_*.pkl
```
