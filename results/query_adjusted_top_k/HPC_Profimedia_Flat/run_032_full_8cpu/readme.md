# Profimedia FlatIP query-adjustment full 8-CPU run

Started: 2000-01-01T00:42:03Z UTC. PBS job: ANON_JOB_ID.
Code revision: ANON_REVISION.
Persistent index: /path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss.

- output_log.txt records PBS setup, index and vector loading, cache preparation, matrix progress, and errors.
- Profimedia_20000000_k{k}_query_adjusted.csv contains one row per query–C matrix and cache dtype, for each k = 10, 20, 50, 100. A completed run has 800 data rows in each of four CSVs (400 matrices × one block size × two cache dtypes).

The runner is implementation/code/query_adjusted_top_k/HPC_Profimedia_Flat/query_adjusted_top_k.py. If the persistent FAISS IndexFlatIP file is absent, it builds and saves it from raw stored Profimedia vectors aligned to FAISS IDs; later runs reuse it. Index construction and saving occur before query measurements. Each query–C–k comparison shares one initial kNN result between cached original-center and cached adjusted-center refinement. Dense direct refinement is skipped; its CSV fields are blank. Both index construction and cache construction use 4,096-vector blocks only. CSV rows are flushed after each query–C pair. A partial CSV is not a completed experiment; check the final completion line in output_log.txt.
