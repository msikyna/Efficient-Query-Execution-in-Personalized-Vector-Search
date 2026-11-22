# HPC Profimedia runs

The `run_*` folders are saved Profimedia test and full cluster runs. Each contains its own log, run note, and `Profimedia_<dataset_size>_k<k>_spectral.csv` files for `k` = 10, 20, 50, and 100. The CSVs compare original and spectral refinement on the same candidate IDs for the selected query–C matrices and Ritz settings.

The test run uses the source files `001.txt`–`010.txt` and records its actual selected-vector count. Full runs use the nominal 20M dataset label. The runner searches the existing FAISS index and refines vectors loaded from stored source files. See `implementation/code/spectral_interval_filtering/HPC_Profimedia/` for submission scripts and setup.
