# Query-adjusted top-k

`query_adjusted_top_k.ipynb` contains the local Mock experiment and Profimedia checks. Section 6 compares direct Mahalanobis refinement, cached scoring with the original candidate search, and cached scoring with an adjusted-center candidate search. All three methods share one initial kNN result for each query–C–k case.

`hpc_common.py` ports the Section 6 comparison and CSV schema to the batch runners. It selects the same 400 matrices from `../shared/matrices/matrix_links.md`, uses the same cached CLIP query embeddings, builds float64 and float32 scalar caches from source vectors for each matrix, and releases the caches before loading the next matrix. The adjusted-center range query sends `A @ q` to the IP index without normalizing it.

- [`HPC_Profimedia/README.md`](HPC_Profimedia/README.md) explains the existing Profimedia index, stored vectors, restricted test job, full 8-CPU job, and full 1-CPU job.
- [`HPC_Profimedia_Flat/README.md`](HPC_Profimedia_Flat/README.md) explains the separate 8-CPU Profimedia FlatIP run and its persistent index build/reuse path.
- [`HPC_LAION/README.md`](HPC_LAION/README.md) explains the persistent LAION indices and independent 100M, 200M, and 400M jobs.

Each batch run writes CSVs and `output_log.txt` to a unique folder under its corresponding `results/query_adjusted_top_k/HPC_*/` directory. CSVs flush after each query–C pair or cache block size. The result-folder readmes explain the files and completion checks.

## Results analysis

`query_adjusted_top_k_analysis.ipynb` merges and validates the saved real-data
results using `merge_results.py`, then generates the interactive HTML report
and summary CSVs in `results/query_adjusted_top_k/analysis/`. Run all notebook
cells with Python, pandas and NumPy. No index, dataset-vector loading, CLIP
model, or experiment rerun is required.

The analysis covers score/threshold agreement, baseline-relative candidate,
refined, and top-k ID overlap, candidate-change attribution, scoring work,
measured complete query times, and cache construction/storage/reuse. It separates the four 8-CPU
corpus configurations from Profimedia's 1-CPU run and distinguishes measured
warm-query savings from projected future cache amortization. The results-folder
`readme.md` describes each generated file and the counting conventions.

The notebook also loads the completed Profimedia FlatIP run directly from
`results/query_adjusted_top_k/HPC_Profimedia_Flat/`. Its separate
report section checks cached-versus-adjusted refined-set membership, complete
refined order, and final top-k order, then compares their measured refinement
times by cache precision, requested k, and model C. The FlatIP CSVs omit dense
direct-refinement measurements, so they are not part of `merge_results.py`.
