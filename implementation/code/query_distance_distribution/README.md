# Query distance distributions

This experiment describes how all indexed images are distributed relative to the 80 selected text queries. It is independent of the three personalized-search methods.

- `distribution.py`: shared streaming moment, histogram, percentile-estimate, and extreme-ID calculations, plus CSV/HTML output.
- `preflight.py`: lightweight input, output, and dependency checks executed before submitting a job. It reads the FlatIP header and nine vectors, not the full index.
- `report_template.html`: offline viewer for the computed distributions. No external JavaScript dependencies.
- `result_readme.md`: file/field documentation copied into each result directory.
- `HPC_Profimedia_Flat/`: production runner based on the existing Profimedia FlatIP setup. See its [run guide](HPC_Profimedia_Flat/README.md).
- `test_distribution.py`: real-FlatIP tests against independent NumPy calculations, including non-unit norms, tied vectors, histogram boundaries, and multiple block sizes. Integration tests execute the production entry function in a subprocess on a small file, verify CSV/HTML output and logging, and check that invalid inputs block submission.

Results go to `results/query_distance_distribution/HPC_Profimedia_Flat/<run>/`. The existing FlatIP index is read only; the runner does not build or modify an index. The independent scan does not run personalized searches. The local report builder below joins its measurements with previously recorded personalized searches.

## Query and matrix explorer

`build_query_matrix_report.py` combines the exhaustive scan with the completed Profimedia FlatIP query-adjustment CSVs. `query_matrix_report_template.html` renders a separate offline report with query, C, and k selectors; IP and Euclidean histograms; cutoff/radius overlays; histogram predictions and their count bounds; observed original-center and adjusted-center candidates/refined sets; and sortable summaries by C, k, and query.

Run from the repository root with Python 3 (standard library only):

```bash
python3 implementation/code/query_distance_distribution/build_query_matrix_report.py
```

The defaults use the distribution run `run_034_full_8cpu` and the FlatIP search run `run_032_full_8cpu`. The command writes `results/query_distance_distribution/analysis/query_matrix_distribution.html` and the supporting CSVs. Use `--distribution <directory-or-zip>`, `--flat-results <directory>`, and `--output <html-path>` to select explicit inputs/output.

No index or raw vector files are needed to regenerate this report. All numerical calculations and summaries run in Python; HTML JavaScript only selects, sorts, formats, and plots the prepared values. The builder validates all 80 queries × five C values × four k values, source hashes, histogram totals, and identical candidate counts between cache dtypes. It uses one float64-cache row per distinct search. Predictions from the q-centered distribution are never applied to Aq-centered retrieval.

`test_query_matrix_report.py` checks histogram boundary/tie behavior, float32 cutoffs, escaping, and reconciliation with the real saved data. Run these focused tests without NumPy or FAISS:

```bash
python3 -m unittest discover -s implementation/code/query_distance_distribution -p 'test_query_matrix_report.py' -v
```

Run the local numerical checks with a Python environment containing NumPy and FAISS:

```bash
python -m unittest discover -s implementation/code/query_distance_distribution -p 'test_*.py' -v
```

The full 19,569,280-image production run needs the existing index and ID mapping on HPC. A synthetic validation run is not evidence about the actual Profimedia distribution.

## Validation

During local validation, all nine automated tests passed. An additional run executed the production entry function with 50,003 synthetic 768D FlatIP vectors, all 80 real query embeddings, eight threads, and the default 4,096-vector blocks and 1,000 bins. It completed 4,000,240 query/image comparisons and generated all CSV/HTML/log outputs. All 160 distributions accounted for every image, and persisted statistics for a complete query matched an independent direct NumPy calculation. A deliberately non-unit vector was included and counted. Only the expected input population was changed for this local fixture; the production entry point still requires 19,569,280 vectors.

Shell checks also verified that failed preflight prevents `qsub`, and that the same interpreter and expected thread counts reach the compute wrapper. These tests do not claim that the full remote index has been scanned or that cluster infrastructure cannot fail.
