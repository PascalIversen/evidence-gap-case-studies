# PAM-CDR (`01_pam_cdr`)

Reproducibility analysis for Li et al., *IEEE Journal of Biomedical and Health Informatics* (2026), `doi:10.1109/JBHI.2026.3658090` (upstream: `https://github.com/catly/PAM-CDR`, commit `bd2119c141`).

Upstream files are not redistributed here because `catly/PAM-CDR` has no license file. Only our analysis scripts and saved test predictions (`predictions/preds_pub_*.npz`) are included.

## Dependencies

```bash
pip install -r requirements.txt
```

(`numpy`, `pandas`, `scikit-learn`, `scipy`.)

## Reproduce

Fetch the upstream label and SMILES files at commit `bd2119c141` (January 2026 release, before the August 2026 re-processed data), then run the verification scripts:

```bash
git clone https://github.com/catly/PAM-CDR.git _upstream
git -C _upstream checkout bd2119c141
cp -r _upstream/cell_data _upstream/drug_process .
rm -rf _upstream

python analysis/verify_thesis_claims.py
python analysis/reproduce_manuscript.py
```

## Notes on Upstream Model Repairs (if Retraining from Scratch)

To re-run upstream `main_0529.py` / `model_0529.py` from `bd2119c141` instead of using the saved predictions in `predictions/`:

- `model_0529.py`: fix dimension mismatch (`GCNEncoder` `out_dim=75` vs `Drug_CrossAttention` `dim1=72`).
- `main_0529.py`: unpack all four return values of `model.forward` (upstream unpacks three).
- `collator_CDR.py`: placeholder included here (imported by upstream but unused).
- `build_data.py`: rebuilds GDSC1 omics matrices from Zenodo (`10.5281/zenodo.17611663`) + Sanger Cell Model Passports `model_list_latest.csv`.
- `analysis/patch_published.py`: adds `--seed`/`--tag` and `.npz` prediction export to the training scripts.
