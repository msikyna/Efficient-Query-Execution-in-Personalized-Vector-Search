# Standalone Mock run

The four `Mock_10000_k*_spectral.csv` files are the standalone Python version of Section 6, one file per `k` with 4,000 query–C–Ritz-pair rows. They contain original and spectral counts, ID agreement, interval audit fields, and measured timings. They were generated with `ANON_RUN_DATASETS=Mock` and `ANON_RESULTS_DIR` pointing to this folder. To regenerate them, run the same script, now located at `implementation/code/spectral_interval_filtering/HPC_Profimedia/spectral_interval_filtering.py`.

`output_log.txt` is the same run's appended stdout and stderr: startup, selected-matrix and embedding checks, per-pair progress, CSV completion, and any errors. Repeated standalone runs in this folder overwrite the CSVs and append to the log. Compare categorical/count fields with the notebook CSVs in the parent folder; timing fields can differ.

The selected CSVs contain 16,000 rows across four files. All shared non-timing fields matched the notebook's Section 6 output row for row. The notebook calls vector lookup time `faiss_reconstruct_vectors_time`; the standalone script calls it `stored_vector_lookup_time` because its Profimedia path reads stored source vectors.
