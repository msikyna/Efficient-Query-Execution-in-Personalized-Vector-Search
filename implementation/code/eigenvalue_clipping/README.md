# Eigenvalue clipping experiment

`eigenvalue_clipping.ipynb` develops the experiment, runs the 10,000-vector Mock case, and retains the local Profimedia index and logged-session audits. Its Section 6 compares raw filter-and-refine with learned matrix A against raw filter-and-refine with each clipped matrix B. The two clipping methods are separate: five intervals relative to A's original mean eigenvalue, and a grid that increases selected small eigenvalues and decreases selected large eigenvalues by a percentage. The fixed inputs are 80 text queries and their 400 linked query–C matrices.

The HPC scripts are standalone versions of Section 6. They read the same matrix links and cached ViT-L/14 query embeddings, but use dataset-specific storage and batch launchers rather than the notebook's local Mock loader. They write their CSVs and `output_log.txt` in a new run directory under `results/eigenvalue_clipping/`:

- [Profimedia runner](HPC_Profimedia/README.md): uses the existing inner-product FAISS index and raw stored vectors aligned to the image-ID mapping. Separate small test and full PBS scripts are available. Profimedia feedback labels can support the notebook's quality fields.
- [LAION runner](HPC_LAION/README.md): prepares source shards and persistent AutoFaiss inner-product indexes at 100M, 200M, and 400M, and submits an independent job per size. Profimedia feedback labels do not apply to LAION.

The notebook remains the reference for the experiment's clipping settings, formulas, and CSV fields. The standalone scripts adapt input loading and output locations to HPC. See [the results guide](../../../results/eigenvalue_clipping/readme.md) for the output folders and the [Mock field dictionary](../../../results/eigenvalue_clipping/Mock/readme.md) for metric definitions.

`eigenvalue_clipping_analysis.ipynb` merges the 16 complete HPC CSVs,
uses all 80 experiment queries and generates an
HTML report. Its seven result sections provide a separate, pre-rendered mean
chart and statistics table for every field and grouping. The tables include
paired original-versus-clipped comparisons, followed by a separate chart of
the mean paired original ÷ clipped ratio. The clipping-setting grouping uses
the five recorded `(clip_lower, clip_upper)` pairs for relative intervals and
the 100 recorded `(smallest_count, largest_count, change_percent)` tuples for
extreme percentages. Its percentage views show count-grid heatmaps for each
change percentage. Optional drill-down tables add sorting, all combinations
of the ordinary grouping factors, and clipping setting combined with one
ordinary factor. Section 7 plots each of the six Profimedia feedback measures
separately against changes in candidate count, refined-set size, refinement-only
time, or scaling factor. Every point is an exact clipping setting; hovering shows
its parameters and paired values. Select k, feedback cutoff, cost field,
percentage reduction or raw clipped-minus-original difference, and method.
The decision aid ranks settings that actually change the matrix and meet
user-chosen mean feedback-loss limits. It can require no loss in the number of
defined cutoff scores, and ranks qualifying settings by aggregate cost
reduction. This makes the acceptable quality tradeoff explicit.
Four tables below the plots cover every exact setting, k, feedback cutoff, and
feedback measure, one table for each cost field. They show the P25/P50/P75/P90/mean
of paired feedback change, per-search percentage reduction, and raw
clipped-minus-original change, plus the aggregate percentage reduction used in
the plots. Tables support filtering, sorting, and pagination.
The 420-row summary is saved as `results/eigenvalue_clipping/analysis/clipping_setting_tradeoffs_profimedia.csv`.
`inner_product_api_baseline.py` captures the live demo's unpersonalized top-100
cosine/inner-product ranking once per Profimedia text query, preserves the API
responses in `results/eigenvalue_clipping/analysis/inner_product_api/`, and scores
each list against the query–C feedback positives used for A and B. Section 7 of
the analysis notebook adds B−IP quality-versus-work plots and a sortable table
with IP, A, and B means plus paired feedback differences. These quality
comparisons use the same 80 experiment queries as the rest of the report; their
work reductions continue to compare B with A.
The 124-field glossary follows the results.
