# HPC LAION results

The `run_*` folders hold saved LAION 100M, 200M, and 400M cluster runs. Each run has an `output_log.txt`, a run note, and `LAION_<size>_k<k>_spectral.csv` files for `k` = 10, 20, 50, and 100. Each CSV compares original and spectral refinement on the same candidate stream for the selected query–C matrices and Ritz settings.

The cluster runner prepares source vectors and builds or reuses an AutoFaiss inner-product index. Persistent indices stay outside this results tree. Setup and submission scripts are in `implementation/code/spectral_interval_filtering/HPC_LAION/`.
