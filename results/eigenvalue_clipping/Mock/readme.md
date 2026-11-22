# Mock eigenvalue-clipping CSVs: field guide

## Files and notation

The saved Mock CSVs cover 80 text queries and 400 learned query–`C` matrices. The 10,000 synthetic normalized 768-dimensional vectors were built from CLIP query embeddings and searched by an exact NumPy inner-product scan. Each file fixes `k` at 10, 20, 50, or 100.

- `Mock_10000_k{10,20,50,100}.csv`: Section 3 baseline; 400 selected query–`C` rows per file.
- `Mock_10000_k{10,20,50,100}_eigenvalue_clipping.csv`: Section 6 comparison; 400 selected query–`C` pairs × 105 separate settings = 42,000 rows per file. The notebook retains the run output.

Both come from `implementation/code/eigenvalue_clipping/eigenvalue_clipping.ipynb`. `A` means the original learned matrix; `B` means one clipped matrix. In column patterns, `{original,clipped}` expands to **both** prefixes, and `_at_{t}` expands to cutoffs **1, 5, 10, and 20**. `{k}` is the file's requested k: for example, `intersection_at_10` occurs in the k=10 file. These rules cover every actual CSV header, including the repeated quality fields. All `*_time` fields are **milliseconds**. A blank value means inapplicable or undefined, not zero.

A **candidate** is an ID returned by the inner-product range filter. A **refined** ID is a candidate whose Mahalanobis distance passes the estimated radius; the complete refined set may contain more than k IDs. The **final top-k output** sorts refined IDs by `(Mahalanobis distance, ID)` and retains at most k. Set comparisons use IDs, not human relevance labels.

## Section 3 baseline: all 14 fields

| Field | Meaning |
| --- | --- |
| `query` | Text query. |
| `C` | Learning-model parameter for this matrix; not the radius scaling factor. |
| `dataset` | `Mock`. |
| `dataset_size` | Number of Mock vectors: `10000`. |
| `k` | Requested maximum number of final results. |
| `scaling_factor` | Euclidean-radius multiplier derived from A's minimum eigenvalue and checked against saved metadata. |
| `rM` | Estimated Mahalanobis radius, equal to the kth Euclidean-neighbor distance. |
| `rE` | Euclidean candidate radius: `rM × scaling_factor`. |
| `candidates` | Distinct IDs emitted by the range filter. |
| `original_refined` | IDs passing A's Mahalanobis threshold, before top-k truncation. |
| `faiss_knn_query_time` | Time to obtain the kth inner-product score. On Mock this is NumPy, despite the inherited FAISS name. |
| `faiss_range_query_time` | Time to retrieve candidate IDs by inner-product cutoff. On Mock this is NumPy. |
| `faiss_reconstruct_vectors_time` | Time to retrieve candidate vectors. On Mock this is array lookup, not FAISS reconstruction. |
| `original_filter_and_refine_time` | Time to score **all** candidates under A and apply the Mahalanobis threshold. Excludes kNN, range search, vector lookup, final sorting, and output. |

## Section 6 paired comparison: all 124 fields

The five identification fields `query`, `C`, `dataset`, `dataset_size`, and `k` have the baseline meanings above. Original-stage measurements are repeated across the 105 settings for a given query–`C`–k trial.

### Clipping setting

| Field | Meaning |
| --- | --- |
| `clipping_method` | `relative_interval` or the separate `extreme_percent` rule; they are not combined. |
| `clip_lower` | Relative lower multiplier; actual floor is this value times `original_mean_eigenvalue`. Blank for percentage settings. |
| `clip_upper` | Relative upper multiplier; actual cap is this value times `original_mean_eigenvalue`. Blank for percentage settings. |
| `original_mean_eigenvalue` | `tr(A)/768`, computed once from A and reused for all its settings. B is not rescaled back to this mean. |
| `smallest_count` | Number of A's smallest eigenvalues increased under `extreme_percent`; blank for intervals. |
| `largest_count` | Number of A's largest eigenvalues decreased under `extreme_percent`; blank for intervals. |
| `change_percent` | Percentage z: selected smallest values are multiplied by `1+z/100`, and selected largest by `1-z/100`. Blank for intervals. A separate `1e-8` positive floor applies to percentage targets. |

### Search under A and B

Every row has both versions of every pattern below, such as `original_rE` and `clipped_rE`.

| Field pattern | Meaning |
| --- | --- |
| `{original,clipped}_scaling_factor` | That target's Euclidean-radius multiplier computed from its minimum eigenvalue. |
| `{original,clipped}_rM` | Estimated Mahalanobis radius from the kth Euclidean neighbor. |
| `{original,clipped}_rE` | Euclidean candidate radius: that target's `rM × scaling_factor`. |
| `{original,clipped}_candidates` | Number of distinct candidate IDs returned for that target. |
| `{original,clipped}_refined` | Number passing that target's Mahalanobis threshold, **before** top-k truncation. |
| `{original,clipped}_faiss_knn_query_time` | Kth inner-product lookup time. Mock uses a NumPy scan. |
| `{original,clipped}_faiss_range_query_time` | Candidate range lookup time. Mock uses a NumPy scan. |
| `{original,clipped}_faiss_reconstruct_vectors_time` | Candidate-vector retrieval time. Mock uses array lookup. |
| `{original,clipped}_filter_and_refine_time` | Mahalanobis scoring and thresholding time for **all** candidates. Excludes kNN, range search, vector lookup, top-k sorting, and output. |

### Complete candidate and refined sets

These compare unordered ID sets. Refined-set measures include **all** threshold-passing IDs, even when there are more than k.

| Field | Meaning |
| --- | --- |
| `candidate_sets_shared` | Candidate IDs in both A and B sets. |
| `refined_sets_shared` | Refined IDs in both A and B sets. |
| `candidate_sets_missing_in_clipped` | Candidate IDs in A but not B: `original_candidates − candidate_sets_shared`. |
| `refined_sets_missing_in_clipped` | Refined IDs in A but not B: `original_refined − refined_sets_shared`. |
| `candidate_sets_added_in_clipped` | Candidate IDs in B but not A: `clipped_candidates − candidate_sets_shared`. |
| `refined_sets_added_in_clipped` | Refined IDs in B but not A: `clipped_refined − refined_sets_shared`. |
| `candidate_baseline_relative_recall` | `candidate_sets_shared / original_candidates`. |
| `candidate_baseline_relative_precision` | `candidate_sets_shared / clipped_candidates`. |
| `candidate_jaccard` | Candidate intersection size divided by candidate union size. |
| `baseline_relative_recall` | `refined_sets_shared / original_refined`. Uses the **complete refined set**, not final top-k. |
| `baseline_relative_precision` | `refined_sets_shared / clipped_refined`. |
| `jaccard` | Refined intersection size divided by refined union size. |
| `radius_reduction` | `1 − clipped_rE / original_rE`; negative means B's radius increased. |
| `candidate_set_reduction` | `1 − clipped_candidates / original_candidates`; negative means more B candidates. |
| `refined_set_reduction` | `1 − clipped_refined / original_refined`; negative means more B refined IDs. |

Ratios with zero denominators are blank; Jaccard is blank when both sets are empty. These recall and precision values compare B with **A as an operational reference**, not with all true neighbors or human judgments.

### Final top-k outputs

The two outputs are ordered by `(Mahalanobis distance, ID)` outside the measured refinement time. These fields use their final ID lists after truncation to at most k.

| Field | Meaning |
| --- | --- |
| `intersection_at_{k}` | IDs shared by the two final top-k outputs. |
| `ordered_top_k_agreement` | Fraction of k rank positions holding the same ID in both outputs; missing positions in a short output count as disagreements. |
| `original_top_k_returned` | Number of IDs in A's final output, at most k. |
| `clipped_top_k_returned` | Number of IDs in B's final output, at most k. |
| `original_top_k_shortfall` | `k − original_top_k_returned`. |
| `clipped_top_k_shortfall` | `k − clipped_top_k_returned`. |
| `top_k_missing_in_clipped` | A final-output IDs absent from B: `original_top_k_returned − intersection_at_{k}`. |
| `top_k_added_in_clipped` | B final-output IDs absent from A: `clipped_top_k_returned − intersection_at_{k}`. |
| `top_k_baseline_relative_recall` | Final intersection divided by `original_top_k_returned`. |
| `top_k_baseline_relative_precision` | Final intersection divided by `clipped_top_k_returned`. |
| `top_k_jaccard` | Final intersection divided by final-ID union size. |
| `spearman_at_{k}` | Spearman rank correlation among **shared top-k IDs only**, reranked within that shared subset. Missing IDs are represented separately by the intersection and missing/added counts. |
| `kendall_tau_at_{k}` | Kendall rank correlation among **shared top-k IDs only**, from concordant and discordant pairs. |

Top-k recall/precision are blank when their respective output is empty; top-k Jaccard is blank when both outputs are empty. Spearman and Kendall are blank if fewer than two IDs are shared.

### Matrix preparation and geometry

These values are computed once per matrix or setting and repeated across the four k files. Eigenvalue fractions divide counts by the 768 matrix dimensions.

| Field | Meaning |
| --- | --- |
| `shared_eigendecomposition_time` | Time to diagonalize symmetric A once; reused by all settings for that A. |
| `clipped_matrix_clipping_time` | Standalone preparation time: shared eigendecomposition **plus** this setting's eigenvalue adjustment and B reconstruction. Do not sum it across settings as actual sweep time. Factor and other postconstruction bookkeeping are outside this timer. |
| `original_min_eigenvalue` | Minimum eigenvalue of symmetric A. |
| `original_max_eigenvalue` | Maximum eigenvalue of symmetric A. |
| `clipped_min_eigenvalue` | Minimum eigenvalue in the spectrum used to construct B. |
| `clipped_max_eigenvalue` | Maximum eigenvalue in the spectrum used to construct B. |
| `fraction_floored` | Under `relative_interval`, fraction of A's eigenvalues below the actual floor and therefore raised. Blank for percentage settings. |
| `fraction_capped` | Under `relative_interval`, fraction of A's eigenvalues above the actual cap and therefore lowered. Blank for percentage settings. |
| `fraction_changed` | Fraction of eigenvalues whose weights actually changed under either method. |
| `original_condition_number` | `original_max_eigenvalue / original_min_eigenvalue`. |
| `clipped_condition_number` | `clipped_max_eigenvalue / clipped_min_eigenvalue`. |
| `relative_frobenius_matrix_change` | `||B−A||_F / ||A||_F`, using the symmetric A diagonalized for clipping. The Frobenius norm is the square root of the sum of squared matrix entries; orthogonal invariance lets the notebook compute this ratio from eigenvalue differences. |

### Feedback-quality columns

The 24 metric names below occur under **both** `original_` and `clipped_` prefixes, at each `t ∈ {1, 5, 10, 20}`. For example, `original_ndcg_at_5` and `clipped_ndcg_at_5` are different columns. All quality metrics and the two `quality_result_count` fields are blank on Mock; the quality-status fields read `not_applicable_mock`.

| Field pattern | Meaning in the current notebook |
| --- | --- |
| `{original,clipped}_quality_status` | `not_applicable_mock` here. On Profimedia, `all_cutoffs` for at least 20 results; otherwise `partial_cutoffs`. |
| `{original,clipped}_quality_result_count` | Final result count used in feedback-quality calculations; blank on Mock. |
| `original_quality_matches_previous` | On Profimedia at k=100, whether all 24 original-output metrics match the prior matrix-analysis metrics; blank for Mock or other k. |
| `original_quality_differing_fields` | Semicolon-separated fields that differ in that k=100 check; empty if none or inapplicable. |
| `{original,clipped}_precision_at_{t}` | Known positives in first t outputs divided by t. Unjudged output images lower this current output-based score. |
| `{original,clipped}_recall_at_{t}` | Known positives in first t outputs divided by the total known-positive count for this query–matrix pair. |
| `{original,clipped}_f1_at_{t}` | Harmonic mean of the above precision and recall; zero if both are zero. |
| `{original,clipped}_ndcg_at_{t}` | Binary discounted gain in first t outputs divided by ideal gain for the known-positive count. |
| `{original,clipped}_ap_at_{t}` | Sum of precision values at positive ranks in first t outputs divided by the **total** known-positive count. |
| `{original,clipped}_rr_at_{t}` | Reciprocal rank of the first known positive among first t outputs, or zero if none appears. |

A cutoff-t metric is blank if fewer than t results were returned. On Profimedia the current notebook treats unjudged output images as zero-label items; these output-based fields are **not** the separate fixed-feedback-pool evaluation described in the experiment plan. Timings vary across runs. The CIKM estimated radius and index candidate filter do not establish whole-corpus Mahalanobis top-k correctness.
