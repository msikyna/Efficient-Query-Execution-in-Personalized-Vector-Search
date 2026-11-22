# Query-adjusted top-k results

`Mock/` contains the 10,000-vector baseline from Section 3, the three-mode comparison from Section 6, and a separate cache block-size benchmark from `implementation/code/query_adjusted_top_k/query_adjusted_top_k.ipynb`. Section 6 compares direct refinement, cached scoring after the same `q`-centered retrieval, and adjusted-center retrieval using both float64 and float32 score caches. Section 6 measures the initial kNN call once per query–C–`k` and reuses its result and duration for all three methods; each method’s remaining work is timed once. Both per-matrix caches live only in memory and are released before the next matrix; no cache files are created. See `Mock/README.md` for the independent adjusted-distance audit, top-`k` mismatch attribution, score-work counts, total query times, and cache-economics fields.

`HPC_Profimedia/` and `HPC_LAION/` hold saved approximate-index cluster runs. The Profimedia runs include both 8-CPU and 1-CPU configurations. Their folder READMEs describe the CSVs and source data.

`HPC_Profimedia_Flat/` is a separate 8-CPU Profimedia run with a persistent FAISS FlatIP index. The first run builds and saves the index if it is absent; later runs reuse it. Its results are kept apart from the approximate-index runs so they cannot be merged or labeled as the same backend accidentally.

`analysis/query_adjusted_top_k_merged.csv` combines the selected query–C rows
from both full Profimedia runs and the three LAION sizes. It preserves
the source measurements and identifies each source run; see
`analysis/readme.md` for the merge rules and regeneration command.
