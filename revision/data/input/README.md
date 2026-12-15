# Inputs of the AWR1129A reproducibility package

This package uses **no external input data**. Every calculation starts from

* the deposited release `lfspin_v1.1.1/` (code imported by `src/awr1129a/` and deposited
  results used for comparison: `lfspin_v1.1.1/results/*.json`, `pinn_main_model.pt`), verified
  against its own `MANIFEST.sha256` by `reproduce_all.py` before any step runs;
* the configurations in `configs/` (one JSON file per analysis, including the random seeds);
* for `scripts/check_manuscript_numbers.py` only, the LaTeX sources in `manuscript_snapshot/`.

Nothing has to be downloaded. The directory is kept so that the layout requested for the
submission package (`data/input/`, `data/results/`) is complete.
