# HPC Profimedia eigenvalue-clipping results

This folder contains saved Profimedia full-run directories from `implementation/code/eigenvalue_clipping/HPC_Profimedia/submit_experiment.sh`.

Each run directory contains `output_log.txt` (environment setup, source-vector loading progress, per-matrix progress, errors, and completion), a run-specific `readme.md` (job ID, scope, revision, and file descriptions), and four `Profimedia_<dataset_size>_k{k}_eigenvalue_clipping.csv` files for `k ∈ {10, 20, 50, 100}`. Each selected-cohort CSV contains 42,000 data rows, one for each of 400 query–C matrices and 105 separate clipping settings. The CSV columns follow the full field guide in `../Mock/readme.md`.

The runner uses the existing 19,569,280-vector FAISS index to obtain candidates and matches its IDs to raw vectors loaded from Profimedia source files. The CSV retains the nominal 20,000,000 size for full runs; test runs record the count of index IDs selected by the test files. The `*_faiss_reconstruct_vectors_time` headers are inherited from the notebook but measure raw stored-vector lookup here. The quality columns use feedback logs and the previous matrix-analysis quality CSV. A false `original_quality_matches_previous` value flags a ranking-metric difference from that historical reference; it does not by itself indicate a loader failure.

The selected-cohort CSVs are complete at 42,000 rows each. Check the run's `output_log.txt` for execution completion. Test-mode searches use restricted index IDs and a higher `nprobe`, so their timings should not be combined with full-run timings.
