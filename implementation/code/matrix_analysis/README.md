# Matrix analysis

From the repository root, run:

```sh
implementation/code/.venv/bin/python implementation/code/matrix_analysis/matrix_cleanup_audit.py
implementation/code/.venv/bin/python implementation/code/matrix_analysis/matrix_scaling_analysis.py
```

The notebook `matrix_scaling_analysis.ipynb` contains the same analysis as the Python script and can also be run from this folder. Both read `../shared/matrices/user_matrices/`. They write an 80-query HTML report and matching 400-pair quality CSV to `results/matrix_analysis/`. The analysis also regenerates `../shared/matrices/matrix_manifest.json` and `matrix_links.md` for all 400 selected query–C pairs. The cleanup audit writes its CSV to `results/matrix_analysis/`. See that results folder's `readme.md` for file meanings.
