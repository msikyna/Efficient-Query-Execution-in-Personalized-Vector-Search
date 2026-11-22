# Query-adjusted refinement analysis

Open `query_adjusted_top_k_analysis.html` for the self-contained interactive
report. It follows the layout of the spectral and clipping analyses, with
separate field tables, sortable statistics, up to five grouping dimensions,
drill-down, absolute-mean plots and separate paired-ratio plots. Field tables
default to dataset, dataset size, k and cache precision where applicable, and
show the method for every measure. The candidate-count plot is visible on page
load; other visualizations are initially collapsed. The source notebook is
`implementation/code/query_adjusted_top_k/query_adjusted_top_k_analysis.ipynb`.

The four main sections cover score agreement and candidate coverage,
baseline-relative ID overlap, scoring work and complete online query cost,
and cache construction/storage/reuse.
The four 8-CPU corpus configurations form the main comparison. Profimedia's
1-CPU run remains separate. A fifth section analyzes the exact Profimedia
FlatIP run separately, using cached original-center refinement as its reference.
Every source field from the main merge is described after the analyses.

## Generated files

- `query_adjusted_top_k_analysis.html`: complete report, including its data and
  JavaScript; requires a modern browser and no external chart service.
- `agreement_by_corpus_k_dtype.csv`: complete refined membership/order,
  final top-k membership/order, threshold disagreements, and missing/added
  top-k counts, separately by corpus, CPU setup, k, precision, and method.
- `baseline_relative_overlap.csv`: candidate, complete refined, and final top-k
  overlap with direct refinement for both alternatives. It includes original,
  alternative, shared, missing, and added set sizes; equal-weight per-search
  retention and precision; size-weighted retention; and exact membership/order
  rates. Groupings include corpus, C, k, and their combinations, with CPU setup
  and cache precision kept separate.
- `query_cost_by_corpus_k_dtype.csv`: distributions of measured complete
  online query times and paired comparisons against direct refinement.
- `scoring_work_by_corpus_k_dtype.csv`: candidate counts, dense/cached score
  work, scalar reads, and timing-component distributions.
- `cache_construction_summary.csv`: one observation per matrix's joint cache
  build, summarized by corpus and CPU setup; includes storage and measured
  construction time.
- `observed_four_query_cache_economics.csv`: one matrix/precision/method per
  row, charging the joint build once against savings over its four measured
  k workloads. These are four different queries for k, not timing repetitions.
- `cache_break_even_summary.csv`: distributions of projected break-even query
  counts, including cases with no positive online saving.
- `projected_cache_reuse.csv`: distributions of build/Q + online query cost
  for explicitly stated reuse counts. This is a projection under an unchanged
  matrix, not a measurement of future queries.
- `threshold_disagreement_details.csv`: saved candidate IDs and squared scores
  for threshold disagreements. Independent formula audits may record the same
  candidate event more than once.
- `flat_refined_agreement.csv`: exact FlatIP cached-versus-adjusted candidate and
  refined-set agreement by cache precision, k, model C, and their combinations.
  It distinguishes set membership, complete refined order, and final top-k order.
- `flat_refinement_time.csv`: paired cached-versus-adjusted refinement-time
  distributions and ratios for the same FlatIP groupings. The timer covers
  scoring and radius filtering of all candidates, excluding index search,
  vector lookup, and sorting.
- `flat_order_mismatches.csv`: the FlatIP comparisons where the complete refined
  lists differ in order. The source rows do not retain the full ordered ID lists.
- `query_adjusted_top_k_merged.csv`: unaggregated real-data source rows, as
  detailed below.

Run all cells of the analysis notebook with Python, pandas and NumPy to merge
the inputs, validate coverage, regenerate these CSVs and write the HTML. The
notebook works from the repository root or its own directory. It analyzes saved
results; it does not rerun searches or construct caches.

## Interpretation and counting

The overlap section uses actual direct set size as the denominator for
baseline-relative retention, including final top-k searches that returned fewer
than requested k. Alternative precision divides by the alternative set size
and remains undefined for an empty result. Equal-weight per-search mean
retention and size-weighted retention answer different questions and are labeled
separately. The main overlap tables use float64 and the four 8-CPU corpora so
each search is counted once; the float32 and 1-CPU runs remain available
separately. These are baseline-relative comparisons, not whole-corpus recall.

The candidate-count plot groups searches into logarithmic count intervals. Its
x-coordinate is mean actual candidate count in that interval, and its y-coordinate
is mean measured refinement time. The adjacent table gives search counts and time
percentiles, so the displayed trend can be inspected without interpreting a dense
cloud of overlapping points.

Direct search measurements repeat across the two cache precisions; cache builds
repeat across all four k values and both precisions. Build summaries count each
matrix once. Paired comparisons retain the shared direct observation alongside
each precision. Build panels cannot group by k or query-dependent candidate
count. Both scalar precisions were constructed together, so measured build time
is charged in full; it is not an isolated float32 or float64 construction time.

Ratios of mean times, mean/median paired ratios, and mean per-search percentage
reductions are reported separately. Undefined ratios remain missing. Complete
query timers include the shared initial kNN/radius step and the method's online
work through top-k selection; they exclude offline matrix preparation, cache
construction, embedding/model loading, and correctness audits. Logical vector
and scalar byte counts are not disk-I/O measurements. Allocation tracing is
not peak process RAM.

The saved runs use one measurement per configuration and a fixed method order.
The two precisions and the separate CPU runs are not controlled repeated timing
studies. Candidate-local agreement does not establish whole-corpus exactness;
adjusted-center retrieval can change the approximate index's candidate stream.

## Merged input

`query_adjusted_top_k_merged.csv` combines the Section 6 comparison CSVs from
both full Profimedia runs and all LAION 100M, 200M, and 400M jobs, including
their continuation jobs. Mock, the restricted Profimedia test, logs, and other
experiments are not included. The exact FlatIP run is loaded directly by the
notebook from
`HPC_Profimedia_Flat/run_032_full_8cpu/`
and never pooled into this merge. Its four source CSVs contain 3,200 complete
comparisons. Dense direct-refinement columns are intentionally blank there.

The merge retains the 80 queries and 400 query–C pairs in
`implementation/code/shared/matrices/matrix_manifest.json`. Each of the five
dataset/run configurations has 400 pairs × four `k` values × two cache dtypes,
giving 3,200 rows per configuration and 16,000 rows in total. Every saved row
uses cache block size 4,096. Rows are copied without aggregating measurements.

The original 130 columns keep their source values. Two columns are appended:

- `run_configuration` distinguishes Profimedia 1-CPU, Profimedia 8-CPU,
  and LAION HPC measurements. Keep the two Profimedia runs separate
  when comparing latency.
- `source_csv` identifies the source file relative to `results/query_adjusted_top_k/`.
  LAION's interrupted and continuation runs are disjoint after merging.

Run `python3 implementation/code/query_adjusted_top_k/merge_results.py` from
the repository root to regenerate the file. The script checks matching CSV
headers, rejects duplicate experiment keys, and requires complete query–C,
`k`, dtype, and block-size coverage for every run configuration. It does not
change the source CSVs.
