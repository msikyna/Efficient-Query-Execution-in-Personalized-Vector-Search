# Query distributions and matrix ranges

Open [query_matrix_distribution.html](query_matrix_distribution.html). Select one of the 80 queries, its learned matrix by C, and k. The report is self-contained and works offline; supporting CSV links require this directory to remain alongside the HTML.

## Inputs and population

- Exhaustive scan: `../HPC_Profimedia_Flat/run_034_full_8cpu/`.
- Saved search results: `../../query_adjusted_top_k/HPC_Profimedia_Flat/run_032_full_8cpu/`, all four k CSVs.
- Matrix identities: `implementation/code/shared/matrices/matrix_manifest.json`; associated matrix metadata supplies a scaling-factor cross-check.
- The scan covers 19,569,280 stored FlatIP vectors, each compared with every query. The nominal `dataset_size=20000000` search label is preserved as `nominal_dataset_size`; all fractions use the actual 19,569,280 denominator.
- The report uses the float64-cache search row only: 80 queries × five C values × four k values = 1,600 searches. The builder verifies that float32-cache candidate counts agree. Each query has five matrices and 20 searches.

## Generated files

- `query_matrix_distribution.html`: query/matrix/k explorer; per-query IP and actual-norm Euclidean distributions; radius/cutoff overlays; measured and predicted candidate counts; original-center versus adjusted-center results; sortable grouped summaries.
- `query_matrix_searches.csv`: one row per query–C–k with source geometry, measured counts, predictions, saturation diagnostics, and saved timings.
- `query_matrix_summary_overall.csv`: overall search aggregates plus global and pooled IP/L2 distribution statistics.
- `query_matrix_summary_by_C.csv`: five groups, each containing 320 searches.
- `query_matrix_summary_by_k.csv`: four groups, each containing 400 searches.
- `query_matrix_summary_by_C_k.csv`: 20 groups, each containing 80 searches.
- `query_matrix_summary_by_query.csv`: 80 groups, each containing 20 searches.

## Joined CSV fields

- `query_id`, `query`, `C`, `matrix_path`, `k`: identify the query, learned matrix, and initial kNN request.
- `dataset_size`, `nominal_dataset_size`, `cache_dtype`: actual corpus size, source dataset label, and selected scalar-cache precision.
- `scaling_factor`, `rM`, `rE`: saved factor and radii; the builder checks `rE = scaling_factor * rM`.
- `threshold`: personalized squared-distance threshold `rM**2`, shared by the variants.
- `ip_cutoff`: `clip(1-rE**2/2,-1,1)`, before float32 conversion.
- `faiss_ip_cutoff`: that cutoff rounded to float32, as accepted by FAISS range search.
- `adjusted_radius_squared`, `adjusted_radius`, `adjusted_ip_cutoff`: saved adjusted-center geometry. The adjusted center is the unnormalized `Aq`.
- `adjusted_faiss_ip_cutoff`: saved adjusted cutoff rounded to float32.
- `a_min`, `min_vector_norm_squared`: saved global scalar-cache correction minimum and vector-norm minimum used for the adjusted bound.
- `cached_candidates`, `adjusted_candidates`: exact candidate counts recorded in the two FlatIP searches.
- `cached_refined`, `adjusted_refined`: exact recorded complete personalized refined-set counts.
- `cached_top_k_returned`, `adjusted_top_k_returned`: recorded final output sizes.
- `same_cached_adjusted_refined_set`, `same_cached_adjusted_top_k`: recorded agreement of complete refined membership and ordered top-k output, respectively.
- `cached_fraction`, `adjusted_fraction`: candidates divided by actual corpus size.
- `refined_fraction`, `adjusted_refined_fraction`: complete refined counts divided by actual corpus size.
- `candidate_reduction_fraction`: `1 - adjusted_candidates/cached_candidates`, calculated per search. Positive values mean fewer adjusted candidates. Every recorded original candidate count is positive.
- `full_corpus_observed`, `adjusted_full_corpus_observed`: whether the respective measured candidate count equals the actual corpus size.
- `minimum_ip`, `maximum_l2`: observed original-query IP minimum and actual-norm Euclidean-distance maximum from the exhaustive scan.
- `full_corpus_ip_predicted`: whether the implemented float32 original cutoff is strictly below `minimum_ip`.
- `full_corpus_l2_predicted`: whether `rE >= maximum_l2`, a separate actual-norm Euclidean diagnostic.
- `full_corpus_radius_ip`: `sqrt(max(0, 2-2*minimum_ip))`, the IP saturation boundary expressed using the unit-norm radius conversion. Strict comparison and float32 rounding matter at equality.
- `full_corpus_scaling_ip`: that boundary divided by the recorded rM.
- `full_corpus_scaling_l2`: actual maximum L2 distance divided by rM.
- `ip_prediction_lower`, `ip_prediction_estimate`, `ip_prediction_upper`: count bounds and interpolated estimate for scanned IP scores strictly above the float32 cutoff. Bounds account for observed extrema and histogram edge/tie semantics.
- `ip_prediction_fraction_lower`, `ip_prediction_fraction_estimate`, `ip_prediction_fraction_upper`: the same counts divided by corpus size.
- `ip_prediction_contains_measured`: whether the recorded original FlatIP count lies inside the IP histogram count interval.
- The corresponding `l2_prediction_*` fields concern actual Euclidean distance `<= rE`. Their `contains_measured` field is only a diagnostic comparison with the saved IP count; equality is not expected by construction.
- Nonempty source fields ending in `_time` or `_saving_ms` are copied unchanged for traceability. Their unit is milliseconds; they are not new measurements or estimated from the distribution. Their original semantics are defined in the query-adjustment experiment documentation.

## Summary fields and weighting

Each saved search has equal weight. `searches` is the group denominator. `full_corpus_count`, `full_corpus_fraction`, and `full_corpus_percent` count full original-center retrievals; `adjusted_full_corpus_count` counts adjusted-center full retrievals. `rE_ge_2_count` counts radii at least 2. `full_corpus_below_2_count` counts full original retrievals with rE below 2.

`ip_prediction_contains_measured_count` and `l2_prediction_contains_measured_count` count interval compatibility. `same_refined_set_count` and `same_top_k_count` count saved agreement flags. `mean_*` and `median_*` are arithmetic means and medians of the named per-search fields. In particular, mean candidate reduction is the mean of `1-adjusted_candidates/cached_candidates`, not a ratio of pooled counts.

Overall `global_ip_minimum/maximum` and `global_l2_minimum/maximum` are extrema over all scanned query–image pairs. `pooled_ip_mean/std_population` and `pooled_l2_mean/std_population` combine the per-query population moments with equal image counts, including between-query mean differences in the pooled variance.

## Interpretation limits

The scan uses float64 arithmetic on the index's stored float32 coordinates. FAISS evaluates float32 inner products and uses strict `score > cutoff`. Histogram bounds describe the scanned population; they are not formal rounding guarantees for FAISS. The point estimate assumes a uniform distribution within the occupied portion of the boundary bin. It must be read with its interval, which can be wide in dense parts of the distribution.

Euclidean scan values use actual vector norms. The original search converts the radius using the unit-norm formula. Consequently, true L2 coverage and observed IP candidate counts may differ. The original-query histogram must not be used to predict candidates for the different center Aq. Refined sets also cannot be inferred from an unpersonalized distance histogram.

All statistics, interval predictions, and aggregate values are generated in Python. Browser JavaScript only handles selection, sorting, numerical formatting, and rendering. Plot lines connect precomputed histogram-edge values; no new searches occur in the browser.

## Regenerate

From the repository root:

```bash
python3 implementation/code/query_distance_distribution/build_query_matrix_report.py
```

The standard library is sufficient; no raw vectors, FAISS index, or HPC allocation is needed. The builder records source SHA-256 hashes inside the HTML and validates all query/matrix/k combinations and histogram totals before writing the report.
