# Spectral interval filtering results

- `Mock/` contains freshly rerun 10,000-vector baseline and Ritz comparison CSVs. Its `standalone/` subfolder contains a separate run of the Python script.
- `audit/` contains Profimedia index comparisons with historical query sessions, final learned-matrix results, and the live demo.
- `HPC_Profimedia/` stores Profimedia test and full runs using stored source vectors. It has its own run instructions and status.
- `HPC_LAION/` receives the 100M, 200M, and 400M HPC runs. Its AutoFaiss indexes persist separately on LAION storage.
- `analysis/` contains the HTML agreement report with one-to-three-field grouping, paired field comparisons, and 86 figures including PDF-inspired Ritz analyses. It also contains the merged full-run CSV and a 400-matrix spectrum summary CSV.

The notebook is in `implementation/code/spectral_interval_filtering/`; the standalone Profimedia code is in its `HPC_Profimedia/` subfolder. All current experiments read the same 400 matrix selections for 80 queries from `implementation/code/shared/matrices/matrix_links.md` and the cached normalized CLIP query embeddings under `implementation/code/shared/query_embeddings/`. Timing values are measured afresh on each run, so they are not expected to be identical between runs or machines.
