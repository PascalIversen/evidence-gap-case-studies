# PrePR-CT (`03_prepr_ct`)

Bug verification for Alsulami et al., *Nature Machine Intelligence* (2026), `doi:10.1038/s42256-026-01202-2` (upstream: `https://github.com/reem12345/Cell-Type-Specific-Graphs`, commit `85bed30`).

## Dependencies

```bash
pip install -r requirements.txt
```

(`anndata`, `numpy`, `scipy`. Checking serialized `cells_*.pkl` files additionally requires `torch` and `torch_geometric`.)

## Reproduce

Minimal reproduction of the AnnData view-assignment bug (no external data required):

```bash
python verify_anndata_view_bug.py
```

Check upstream preprocessed pickles (`Data/cells_*.pkl`):

```bash
python verify_shipped_pickles.py /path/to/Data/cells_*.pkl
```

## Upstream Bug Locations (`85bed30`)

In all six `Data_Notebooks/*.ipynb` files, `stim_data.layers['ctrl_x']` is initialized to `stim_data.X` and overwritten via a view slice (`stim_data[ad_stim.obs.index.values, :].layers['ctrl_x'] = ...`), which mutates a discarded copy and leaves `x == y` in `utils.py:195`:

- `Data_Notebooks/Chang_graphs.ipynb`: L959, L989
- `Data_Notebooks/McFarland_graphs.ipynb`: L1658, L1691
- `Data_Notebooks/Kang_graphs.ipynb`: L1430, L1446
- `Data_Notebooks/Nault_graphs.ipynb`: L1430, L1459
- `Data_Notebooks/NeurIPS_Data.ipynb`: L1935, L1984
- `Data_Notebooks/L1000.ipynb`: L396, L431
