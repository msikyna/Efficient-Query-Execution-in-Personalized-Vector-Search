"""Shared Section 6 query-adjustment comparison for HPC datasets."""

import csv
import json
import math
import os
import re
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import numpy as np


C_VALUES = (0.008, 0.04, 0.12, 0.4, 0.9)
K_VALUES = (10, 20, 50, 100)
CACHE_DTYPES = (np.float64, np.float32)
CACHE_BLOCK_SIZE = int(os.environ.get("ANON_CACHE_BLOCK_SIZE", "4096"))
CACHE_BLOCK_SIZES_TO_TEST = (512, 1024, 2048, 4096, 8192, 16384, 32768)
LINE = re.compile(r"^- Q(\d{3}) (.+?) · C = ([\d.]+) · "
                  r"\[matrix.npy\]\(([^)]+)\) · "
                  r"\[metadata\]\(([^)]+)\)( · mixed logged C)?$")


def start_log(results_dir, dataset):
    results_dir.mkdir(parents=True, exist_ok=True)
    log = (results_dir / "output_log.txt").open("a", buffering=1)
    sys.stdout = log
    os.dup2(log.fileno(), 1)
    if os.environ.get("ANON_RUN_KIND") != "full_1cpu":
        sys.stderr = log
        os.dup2(log.fileno(), 2)
    print(f"\n=== Query adjustment {dataset} run started "
          f"{datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)
    return log


def matrix_catalog(links):
    """Read exactly the 400 selected query–C snapshots, as in notebook Section 1."""
    if not links.is_file():
        raise FileNotFoundError(f"Matrix catalog not found: {links}")
    root = (links.parent / "user_matrices").resolve()
    records, seen = [], set()
    for line_number, line in enumerate(links.read_text().splitlines(), 1):
        if not line.startswith("- "):
            continue
        match = LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"Malformed matrix link at line {line_number}")
        query_id, query, C_text, matrix_link, metadata_link, mixed_note = match.groups()
        C = float(C_text)
        key = (int(query_id), query.casefold(), C)
        if C not in C_VALUES or key in seen:
            raise ValueError(f"Duplicate or unexpected query–C pair: {key}")
        seen.add(key)
        matrix = (links.parent / matrix_link).resolve()
        metadata = (links.parent / metadata_link).resolve()
        folder = matrix.parent
        folder.relative_to(root)
        if (matrix.name != "matrix.npy" or metadata != folder / "matrix_metadata.json" or
            not matrix.is_file() or not metadata.is_file() or
            not (folder / "feedback_log.json").is_file()):
            raise ValueError(f"Missing or mismatched files at line {line_number}")
        meta = json.loads(metadata.read_text())
        log = json.loads((folder / "feedback_log.json").read_text())
        factor = meta.get("scaling_factor")
        logged_C = {event.get("model_params", {}).get("C") for event in log}
        if (not log or meta.get("model_params", {}).get("C") != C or
            not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor <= 0 or
            log[-1].get("query_text", "").casefold() != query.casefold() or
            log[-1].get("model_params", {}).get("C") != C or
            log[-1].get("scaling_factor_after") != factor or
            (len(logged_C) > 1) != bool(mixed_note)):
            raise ValueError(f"Metadata or feedback disagrees with line {line_number}")
        dimension = meta.get("dimension")
        A = np.load(matrix, mmap_mode="r", allow_pickle=False)
        if (not isinstance(dimension, int) or A.shape != (dimension, dimension) or
            A.dtype.kind != "f"):
            raise ValueError(f"Invalid matrix at line {line_number}")
        records.append(dict(query_id=int(query_id), query=query, C=C, factor=float(factor),
                            folder=str(folder.relative_to(root)), matrix=str(matrix),
                            dimension=dimension))
    ids = {record["query_id"] for record in records}
    if (len(records) != 400 or len(ids) != 80 or
        len({record["query"].casefold() for record in records}) != 80 or
        len({record["matrix"] for record in records}) != 400 or
        any({record["C"] for record in records if record["query_id"] == i} != set(C_VALUES)
            for i in ids) or
        any(len({record["query"].casefold() for record in records
                 if record["query_id"] == i}) != 1 for i in ids)):
        raise ValueError("matrix_links.md must contain one matrix per 80 queries × 5 C values")
    return tuple(records)


def load_query_vectors(queries, clip_cache, extractor):
    """Validate the single-query ViT-L/14 embeddings used by the notebook."""
    if not clip_cache.is_file():
        subprocess.run([sys.executable, str(extractor), str(clip_cache)],
                       input=json.dumps(list(queries)), text=True, check=True)
    with np.load(clip_cache, allow_pickle=False) as saved:
        texts = saved["queries"].tolist()
        vectors = saved["vectors"]
        model = saved["model"].item()
        method = saved["extractor"].item()
    if (texts != list(queries) or model != "ViT-L/14" or
        method != "CLIPService.text_to_vector" or
        vectors.shape != (len(texts), 768) or vectors.dtype != np.float32 or
        not np.isfinite(vectors).all() or
        not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)):
        raise ValueError("Cached CLIP embeddings do not match the selected queries")
    return dict(zip(texts, vectors))


def calculated_scaling_factor(A):
    minimum = float(np.linalg.eigvalsh(A)[0])
    return float(min(10.0 if minimum < 1e-20 else 1.0 / np.sqrt(minimum), 20.0))


# Section 6 score, cache, and comparison functions, kept aligned with the notebook.

def build_matrix_caches(A, source_blocks, vector_count, block_size):
    """Build both cache precisions in one source pass; release both after this matrix."""
    if block_size <= 0:
        raise ValueError("Cache block size must be positive")
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    memory_before = tracemalloc.get_traced_memory()[0]
    start_time = time.perf_counter_ns()
    caches = {np.dtype(dtype).name: np.empty(vector_count, dtype=dtype)
              for dtype in CACHE_DTYPES}
    a_min = np.inf
    norm_min = np.inf
    next_id = 0
    for start, values in source_blocks(block_size):
        if start != next_id or values.ndim != 2 or values.shape[1] != A.shape[0]:
            raise ValueError("Source-vector blocks are not contiguous in FAISS-ID order")
        x = np.asarray(values, dtype=np.float64)
        stop = start + len(x)
        b = np.sum((x @ A) * x, axis=1)
        norms = np.sum(x * x, axis=1)
        if not np.isfinite(b).all() or not np.isfinite(norms).all():
            raise ValueError("Non-finite source-vector cache value")
        for cache in caches.values():
            cache[start:stop] = b
        a_min = min(a_min, float(np.min(b - norms)))
        norm_min = min(norm_min, float(np.min(norms)))
        next_id = stop
    if next_id != vector_count:
        raise ValueError(f"Cached {next_id} vectors; expected {vector_count}")
    elapsed_ms = (time.perf_counter_ns() - start_time) / 1_000_000
    peak_additional_bytes = max(0, tracemalloc.get_traced_memory()[1] - memory_before)
    if not tracing:
        tracemalloc.stop()
    return caches, a_min, norm_min, elapsed_ms, peak_additional_bytes


def refine(q, A, g, c, ids, values, cache, threshold, direct):
    """Time score calculation and radius filtering, then time sorting separately."""
    start = time.perf_counter_ns()
    if direct:
        delta = values - q
        squared = np.sum((delta @ A) * delta, axis=1)
    else:
        squared = cache[ids] - 2.0 * (values @ g) + c
    if not np.isfinite(squared).all():
        raise ValueError("Non-finite refinement score")
    keep = np.flatnonzero(np.sqrt(np.maximum(squared, 0.0)) <= np.sqrt(threshold))
    refine_ms = (time.perf_counter_ns() - start) / 1_000_000
    sort_start = time.perf_counter_ns()
    ordered = sorted(((int(ids[i]), float(squared[i])) for i in keep),
                     key=lambda item: (item[1], item[0]))
    sort_ms = (time.perf_counter_ns() - sort_start) / 1_000_000
    return squared, ordered, refine_ms, sort_ms


def max_normalized_score_error(direct, cached, b, dot, c):
    """Predeclared cancellation-aware score comparison, outside query timing."""
    if not len(direct):
        return 0.0
    scale = 1.0 + np.abs(b) + 2.0 * np.abs(dot) + abs(c)
    return float(np.max(np.abs(direct - cached) / scale))


def threshold_disagreements(ids, direct, cached, threshold):
    """Keep candidate-local evidence when cache precision changes a radius decision."""
    limit = np.sqrt(threshold)
    direct_kept = np.sqrt(np.maximum(direct, 0.0)) <= limit
    cached_kept = np.sqrt(np.maximum(cached, 0.0)) <= limit
    return [dict(id=int(ids[i]), direct_squared=float(direct[i]),
                 cached_squared=float(cached[i]), threshold_squared=float(threshold))
            for i in np.flatnonzero(direct_kept != cached_kept)]


def adjusted_distance_scores(ids, values, cache, g, c):
    """Independently evaluate ||x-Aq||² + (b-||x||²) - (||Aq||²-qᵀAq)."""
    distance_squared = np.sum((values - g) ** 2, axis=1)
    correction = cache[ids] - np.sum(values ** 2, axis=1)
    query_correction = float(g @ g) - c
    scores = distance_squared + correction - query_correction
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite adjusted-distance score")
    return scores


def missing_top_k_stages(reference_top, alternative):
    """Partition missing reference top-k IDs by their first failed pipeline stage."""
    missing = set(reference_top) - {id for id, _ in alternative["top_k"]}
    candidates = set(alternative["ids"].tolist())
    refined = {id for id, _ in alternative["ordered"]}
    return (len(missing - candidates),
            len((missing & candidates) - refined),
            len(missing & refined))


def added_top_k_sources(reference, alternative_top):
    """Partition added top-k IDs by where the original pipeline last saw them."""
    added = set(alternative_top) - {id for id, _ in reference["top_k"]}
    candidates = set(reference["ids"].tolist())
    refined = {id for id, _ in reference["ordered"]}
    return (len(added - candidates),
            len((added & candidates) - refined),
            len(added & refined))


def run_query_mode(q, A, k, factor, cache, a_min, norm_min,
                   r_M, knn_ms, initial_ms, range_ip, vectors_for, mode):
    """Run one mode after the shared initial kNN search; cache build is separate."""
    wall_start = time.perf_counter_ns()
    threshold = r_M ** 2
    r_E = r_M * factor
    g = c = None
    g_ms = radius_ms = 0.0
    adjusted_radius_squared = adjusted_cutoff = None

    if mode == "original":
        center = q
        cutoff = float(np.clip(1.0 - r_E ** 2 / 2.0, -1.0, 1.0))
    elif mode in ("cached", "adjusted"):
        start = time.perf_counter_ns()
        g = A @ q
        c = float(q @ g)
        g_norm_squared = float(g @ g)
        g_ms = (time.perf_counter_ns() - start) / 1_000_000
        if mode == "cached":
            center = q
            cutoff = float(np.clip(1.0 - r_E ** 2 / 2.0, -1.0, 1.0))
        else:
            start = time.perf_counter_ns()
            adjusted_radius_squared = float(threshold + g_norm_squared - c - a_min)
            # The all-record norm minimum makes the IP cutoff conservative.
            adjusted_cutoff = float(np.nextafter(
                (norm_min + g_norm_squared - adjusted_radius_squared) / 2.0, -np.inf))
            radius_ms = (time.perf_counter_ns() - start) / 1_000_000
            center, cutoff = g, adjusted_cutoff  # Do not normalize A @ q.
    else:
        raise ValueError(f"Unknown query mode: {mode}")

    if mode == "adjusted" and adjusted_radius_squared < 0.0:
        ids = np.empty(0, dtype=np.int64)
        range_ms = 0.0
    else:
        start = time.perf_counter_ns()
        lims, found = range_ip(center, cutoff)
        range_ms = (time.perf_counter_ns() - start) / 1_000_000
        ids = np.asarray(found[lims[0]:lims[1]], dtype=np.int64)
    start = time.perf_counter_ns()
    values = vectors_for(ids)
    lookup_ms = (time.perf_counter_ns() - start) / 1_000_000
    squared, ordered, refine_ms, sort_ms = refine(
        q, A, g, c, ids, values, cache, threshold, direct=(mode == "original"))
    top_k = ordered[:k]
    wall_ms = initial_ms + (time.perf_counter_ns() - wall_start) / 1_000_000
    return dict(ids=ids, values=values, squared=squared, ordered=ordered, top_k=top_k,
                g=g, c=c, rM=r_M, rE=r_E, threshold=threshold,
                adjusted_radius_squared=adjusted_radius_squared,
                adjusted_cutoff=adjusted_cutoff, knn_ms=knn_ms, g_ms=g_ms,
                radius_ms=radius_ms, range_ms=range_ms, lookup_ms=lookup_ms,
                refine_ms=refine_ms, sort_ms=sort_ms, wall_ms=wall_ms)


def compare_query_adjustment(q, A, k, factor, caches, a_min, norm_min, vector_count,
                             knn_ip, range_ip, vectors_for):
    # All routes use the same normalized CLIP coordinates and one execution each.
    q = np.asarray(q, dtype=np.float32)
    q = np.asarray(q / np.linalg.norm(q), dtype=np.float64)
    start = time.perf_counter_ns()
    kth_ip = knn_ip(q, k)
    knn_ms = (time.perf_counter_ns() - start) / 1_000_000
    r_M = float(np.sqrt(max(0.0, 2.0 - 2.0 * kth_ip)))
    initial_ms = (time.perf_counter_ns() - start) / 1_000_000
    arguments = (q, A, k, factor, None, a_min, norm_min, r_M, knn_ms, initial_ms,
                 range_ip, vectors_for)
    original = run_query_mode(*arguments, mode="original")
    original_full = [id for id, _ in original["ordered"]]
    original_top = [id for id, _ in original["top_k"]]
    rows = []
    for cache_dtype, cache in caches.items():
        arguments = (q, A, k, factor, cache, a_min, norm_min, r_M, knn_ms, initial_ms,
                     range_ip, vectors_for)
        cached = run_query_mode(*arguments, mode="cached")
        adjusted = run_query_mode(*arguments, mode="adjusted")
        if not np.array_equal(cached["ids"], original["ids"]):
            raise ValueError("Original and cached candidate streams differ")

        # Candidate-local score checks are outside all query wall timers.
        adjusted_delta = adjusted["values"] - q
        adjusted_direct = np.sum((adjusted_delta @ A) * adjusted_delta, axis=1)
        baseline_distance_score = adjusted_distance_scores(
            original["ids"], original["values"], cache, cached["g"], cached["c"])
        adjusted_distance_score = adjusted_distance_scores(
            adjusted["ids"], adjusted["values"], cache, adjusted["g"], adjusted["c"])
        baseline_distance_error = max_normalized_score_error(
            original["squared"], baseline_distance_score, cache[original["ids"]],
            original["values"] @ cached["g"], cached["c"])
        adjusted_distance_error = max_normalized_score_error(
            adjusted_direct, adjusted_distance_score, cache[adjusted["ids"]],
            adjusted["values"] @ adjusted["g"], adjusted["c"])
        baseline_distance_crossings = threshold_disagreements(
            original["ids"], original["squared"], baseline_distance_score,
            original["threshold"])
        adjusted_distance_crossings = threshold_disagreements(
            adjusted["ids"], adjusted_direct, adjusted_distance_score,
            original["threshold"])
        original_error = max_normalized_score_error(
            original["squared"], cached["squared"], cache[original["ids"]],
            original["values"] @ cached["g"], cached["c"])
        adjusted_error = max_normalized_score_error(
            adjusted_direct, adjusted["squared"], cache[adjusted["ids"]],
            adjusted["values"] @ adjusted["g"], adjusted["c"])
        original_crossings = threshold_disagreements(
            original["ids"], original["squared"], cached["squared"], original["threshold"])
        adjusted_crossings = threshold_disagreements(
            adjusted["ids"], adjusted_direct, adjusted["squared"], original["threshold"])
        cached_full = [id for id, _ in cached["ordered"]]
        adjusted_full = [id for id, _ in adjusted["ordered"]]
        cached_top = [id for id, _ in cached["top_k"]]
        adjusted_top = [id for id, _ in adjusted["top_k"]]
        original_candidates = set(original["ids"].tolist())
        adjusted_candidates = set(adjusted["ids"].tolist())
        original_refined = set(original_full)
        adjusted_refined = set(adjusted_full)
        original_top_ids = set(original_top)
        cached_top_ids = set(cached_top)
        adjusted_top_ids = set(adjusted_top)
        cached_missing_stages = missing_top_k_stages(original_top, cached)
        adjusted_missing_stages = missing_top_k_stages(original_top, adjusted)
        cached_added_sources = added_top_k_sources(original, cached_top)
        adjusted_added_sources = added_top_k_sources(original, adjusted_top)

        rows.append(dict(
            cache_dtype=cache_dtype, cache_bytes=cache.nbytes,
            original_candidate_fraction=len(original["ids"]) / vector_count,
            cached_candidate_fraction=len(cached["ids"]) / vector_count,
            adjusted_candidate_fraction=len(adjusted["ids"]) / vector_count,
            cached_cache_hits=len(cached["ids"]), cached_cache_misses=0,
            adjusted_cache_hits=len(adjusted["ids"]), adjusted_cache_misses=0,
            cached_cache_hit_rate=1.0 if len(cached["ids"]) else None,
            adjusted_cache_hit_rate=1.0 if len(adjusted["ids"]) else None,
            cached_cache_read_bytes=len(cached["ids"]) * cache.itemsize,
            adjusted_cache_read_bytes=len(adjusted["ids"]) * cache.itemsize,
            original_candidate_vector_bytes=original["values"].nbytes,
            cached_candidate_vector_bytes=cached["values"].nbytes,
            adjusted_candidate_vector_bytes=adjusted["values"].nbytes,
            rM=original["rM"], rE=original["rE"],
            adjusted_radius_squared=adjusted["adjusted_radius_squared"],
            adjusted_radius=float(np.sqrt(max(adjusted["adjusted_radius_squared"], 0.0))),
            adjusted_ip_cutoff=adjusted["adjusted_cutoff"],
            original_candidates=len(original["ids"]), cached_candidates=len(cached["ids"]),
            adjusted_candidates=len(adjusted["ids"]), original_refined=len(original_full),
            same_original_adjusted_candidate_stream=np.array_equal(original["ids"], adjusted["ids"]),
            original_adjusted_candidate_shared=len(original_candidates & adjusted_candidates),
            original_candidates_missing_in_adjusted=len(original_candidates - adjusted_candidates),
            adjusted_candidates_added=len(adjusted_candidates - original_candidates),
            cached_refined=len(cached_full), adjusted_refined=len(adjusted_full),
            original_top_k_returned=len(original_top), cached_top_k_returned=len(cached_top),
            adjusted_top_k_returned=len(adjusted_top),
            same_original_cached_refined_ids=original_full == cached_full,
            same_original_adjusted_refined_ids=original_full == adjusted_full,
            same_original_cached_refined_set=original_refined == set(cached_full),
            same_original_adjusted_refined_set=original_refined == adjusted_refined,
            same_original_cached_top_k=original_top == cached_top,
            same_original_adjusted_top_k=original_top == adjusted_top,
            cached_top_k_missing_original_ids=len(original_top_ids - cached_top_ids),
            cached_top_k_added_ids=len(cached_top_ids - original_top_ids),
            adjusted_top_k_missing_original_ids=len(original_top_ids - adjusted_top_ids),
            adjusted_top_k_added_ids=len(adjusted_top_ids - original_top_ids),
            cached_top_k_missing_at_candidate_search=cached_missing_stages[0],
            cached_top_k_missing_at_refinement=cached_missing_stages[1],
            cached_top_k_missing_at_ranking=cached_missing_stages[2],
            adjusted_top_k_missing_at_candidate_search=adjusted_missing_stages[0],
            adjusted_top_k_missing_at_refinement=adjusted_missing_stages[1],
            adjusted_top_k_missing_at_ranking=adjusted_missing_stages[2],
            cached_top_k_added_from_new_candidates=cached_added_sources[0],
            cached_top_k_added_from_original_unqualified_candidates=cached_added_sources[1],
            cached_top_k_added_from_original_lower_ranked_refined=cached_added_sources[2],
            adjusted_top_k_added_from_new_candidates=adjusted_added_sources[0],
            adjusted_top_k_added_from_original_unqualified_candidates=adjusted_added_sources[1],
            adjusted_top_k_added_from_original_lower_ranked_refined=adjusted_added_sources[2],
            cached_top_k_order_only_mismatch=(original_top_ids == cached_top_ids
                                              and original_top != cached_top),
            adjusted_top_k_order_only_mismatch=(original_top_ids == adjusted_top_ids
                                                and original_top != adjusted_top),
            original_ids_missing_from_adjusted_candidates=len(original_refined - adjusted_candidates),
            original_ids_missing_from_adjusted_refined=len(original_refined - adjusted_refined),
            adjusted_ids_added_to_refined=len(adjusted_refined - original_refined),
            original_cached_max_normalized_score_error=original_error,
            adjusted_max_normalized_score_error=adjusted_error,
            original_cached_max_absolute_score_error=float(
                np.max(np.abs(original["squared"] - cached["squared"]), initial=0.0)),
            adjusted_max_absolute_score_error=float(
                np.max(np.abs(adjusted_direct - adjusted["squared"]), initial=0.0)),
            baseline_stream_adjusted_distance_max_absolute_score_error=float(
                np.max(np.abs(original["squared"] - baseline_distance_score), initial=0.0)),
            baseline_stream_adjusted_distance_max_normalized_score_error=baseline_distance_error,
            baseline_stream_adjusted_distance_threshold_disagreements=len(baseline_distance_crossings),
            baseline_stream_adjusted_distance_threshold_disagreement_details=json.dumps(
                baseline_distance_crossings),
            adjusted_stream_adjusted_distance_max_absolute_score_error=float(
                np.max(np.abs(adjusted_direct - adjusted_distance_score), initial=0.0)),
            adjusted_stream_adjusted_distance_max_normalized_score_error=adjusted_distance_error,
            adjusted_stream_adjusted_distance_threshold_disagreements=len(adjusted_distance_crossings),
            adjusted_stream_adjusted_distance_threshold_disagreement_details=json.dumps(
                adjusted_distance_crossings),
            original_cached_threshold_disagreements=len(original_crossings),
            adjusted_cached_threshold_disagreements=len(adjusted_crossings),
            original_cached_threshold_disagreement_details=json.dumps(original_crossings),
            adjusted_cached_threshold_disagreement_details=json.dumps(adjusted_crossings),
            original_full_score_evaluations=len(original["ids"]),
            cached_full_score_evaluations=len(cached["ids"]),
            adjusted_full_score_evaluations=len(adjusted["ids"]),
            original_dense_score_evaluations=len(original["ids"]),
            cached_cached_score_evaluations=len(cached["ids"]),
            adjusted_cached_score_evaluations=len(adjusted["ids"]),
            cached_online_dense_cache_fills=0, adjusted_online_dense_cache_fills=0,
            original_online_dense_work=len(original["ids"]),
            cached_online_dense_work=0, adjusted_online_dense_work=0,
            faiss_knn_query_time=original["knn_ms"],
            cached_faiss_knn_query_time=cached["knn_ms"],
            adjusted_faiss_knn_query_time=adjusted["knn_ms"],
            original_faiss_range_query_time=original["range_ms"],
            cached_faiss_range_query_time=cached["range_ms"],
            adjusted_faiss_range_query_time=adjusted["range_ms"],
            original_vector_lookup_time=original["lookup_ms"],
            cached_vector_lookup_time=cached["lookup_ms"],
            adjusted_vector_lookup_time=adjusted["lookup_ms"],
            cached_query_adjustment_preparation_time=cached["g_ms"],
            query_adjustment_preparation_time=adjusted["g_ms"],
            adjusted_radius_preparation_time=adjusted["radius_ms"],
            original_filter_and_refine_time=original["refine_ms"],
            cached_filter_and_refine_time=cached["refine_ms"],
            adjusted_filter_and_refine_time=adjusted["refine_ms"],
            original_sort_time=original["sort_ms"],
            cached_sort_time=cached["sort_ms"],
            adjusted_sort_time=adjusted["sort_ms"],
            original_total_query_time=original["wall_ms"],
            cached_total_query_time=cached["wall_ms"],
            adjusted_total_query_time=adjusted["wall_ms"],
        ))
    return rows


def compare_cached_adjusted(q, A, k, factor, caches, a_min, norm_min, vector_count,
                            knn_ip, range_ip, vectors_for):
    """Compare the two cached modes without evaluating dense direct refinement."""
    q = np.asarray(q, dtype=np.float32)
    q = np.asarray(q / np.linalg.norm(q), dtype=np.float64)
    start = time.perf_counter_ns()
    kth_ip = knn_ip(q, k)
    knn_ms = (time.perf_counter_ns() - start) / 1_000_000
    r_M = float(np.sqrt(max(0.0, 2.0 - 2.0 * kth_ip)))
    initial_ms = (time.perf_counter_ns() - start) / 1_000_000
    rows = []
    for cache_dtype, cache in caches.items():
        arguments = (q, A, k, factor, cache, a_min, norm_min, r_M, knn_ms, initial_ms,
                     range_ip, vectors_for)
        cached = run_query_mode(*arguments, mode="cached")
        adjusted = run_query_mode(*arguments, mode="adjusted")
        cached_full = [id for id, _ in cached["ordered"]]
        adjusted_full = [id for id, _ in adjusted["ordered"]]
        cached_top = [id for id, _ in cached["top_k"]]
        adjusted_top = [id for id, _ in adjusted["top_k"]]
        cached_refined = set(cached_full)
        adjusted_refined = set(adjusted_full)
        adjusted_candidate_ids = set(adjusted["ids"].tolist())
        cached_top_ids = set(cached_top)
        adjusted_top_ids = set(adjusted_top)
        shared_candidates = int(np.isin(adjusted["ids"], cached["ids"],
                                        assume_unique=True).sum())
        missing_stages = missing_top_k_stages(cached_top, adjusted)

        rows.append(dict(
            cache_dtype=cache_dtype, cache_bytes=cache.nbytes,
            rM=cached["rM"], rE=cached["rE"],
            adjusted_radius_squared=adjusted["adjusted_radius_squared"],
            adjusted_radius=float(np.sqrt(max(adjusted["adjusted_radius_squared"], 0.0))),
            adjusted_ip_cutoff=adjusted["adjusted_cutoff"],
            cached_candidates=len(cached["ids"]),
            adjusted_candidates=len(adjusted["ids"]),
            cached_candidate_fraction=len(cached["ids"]) / vector_count,
            adjusted_candidate_fraction=len(adjusted["ids"]) / vector_count,
            same_cached_adjusted_candidate_stream=np.array_equal(cached["ids"], adjusted["ids"]),
            cached_adjusted_candidate_shared=shared_candidates,
            cached_candidates_missing_in_adjusted=len(cached["ids"]) - shared_candidates,
            adjusted_candidates_added_vs_cached=len(adjusted["ids"]) - shared_candidates,
            cached_refined=len(cached_full), adjusted_refined=len(adjusted_full),
            same_cached_adjusted_refined_ids=cached_full == adjusted_full,
            same_cached_adjusted_refined_set=cached_refined == adjusted_refined,
            cached_refined_ids_missing_from_adjusted_candidates=len(
                cached_refined - adjusted_candidate_ids),
            cached_refined_ids_missing_from_adjusted_refined=len(
                cached_refined - adjusted_refined),
            adjusted_ids_added_to_cached_refined=len(adjusted_refined - cached_refined),
            cached_top_k_returned=len(cached_top),
            adjusted_top_k_returned=len(adjusted_top),
            same_cached_adjusted_top_k=cached_top == adjusted_top,
            cached_top_k_missing_in_adjusted=len(cached_top_ids - adjusted_top_ids),
            adjusted_top_k_added_vs_cached=len(adjusted_top_ids - cached_top_ids),
            cached_top_k_missing_at_candidate_search=missing_stages[0],
            cached_top_k_missing_at_refinement=missing_stages[1],
            cached_top_k_missing_at_ranking=missing_stages[2],
            cached_cache_hits=len(cached["ids"]), cached_cache_misses=0,
            adjusted_cache_hits=len(adjusted["ids"]), adjusted_cache_misses=0,
            cached_cache_hit_rate=1.0 if len(cached["ids"]) else None,
            adjusted_cache_hit_rate=1.0 if len(adjusted["ids"]) else None,
            cached_cache_read_bytes=len(cached["ids"]) * cache.itemsize,
            adjusted_cache_read_bytes=len(adjusted["ids"]) * cache.itemsize,
            cached_candidate_vector_bytes=cached["values"].nbytes,
            adjusted_candidate_vector_bytes=adjusted["values"].nbytes,
            cached_full_score_evaluations=len(cached["ids"]),
            adjusted_full_score_evaluations=len(adjusted["ids"]),
            cached_cached_score_evaluations=len(cached["ids"]),
            adjusted_cached_score_evaluations=len(adjusted["ids"]),
            cached_online_dense_cache_fills=0, adjusted_online_dense_cache_fills=0,
            cached_online_dense_work=0, adjusted_online_dense_work=0,
            faiss_knn_query_time=knn_ms,
            cached_faiss_knn_query_time=knn_ms,
            adjusted_faiss_knn_query_time=knn_ms,
            cached_faiss_range_query_time=cached["range_ms"],
            adjusted_faiss_range_query_time=adjusted["range_ms"],
            cached_vector_lookup_time=cached["lookup_ms"],
            adjusted_vector_lookup_time=adjusted["lookup_ms"],
            cached_query_adjustment_preparation_time=cached["g_ms"],
            query_adjustment_preparation_time=adjusted["g_ms"],
            adjusted_radius_preparation_time=adjusted["radius_ms"],
            cached_filter_and_refine_time=cached["refine_ms"],
            adjusted_filter_and_refine_time=adjusted["refine_ms"],
            cached_sort_time=cached["sort_ms"],
            adjusted_sort_time=adjusted["sort_ms"],
            cached_total_query_time=cached["wall_ms"],
            adjusted_total_query_time=adjusted["wall_ms"],
            adjusted_vs_cached_total_query_time_saving_ms=(
                cached["wall_ms"] - adjusted["wall_ms"]),
        ))
    return rows


CSV_COLUMNS = (
    "query", "C", "dataset", "dataset_size", "k", "cache_dtype", "cache_block_size",
    "scaling_factor", "rM", "rE",
    "a_min", "min_vector_norm_squared", "adjusted_radius_squared",
    "adjusted_radius", "adjusted_ip_cutoff", "original_candidates", "cached_candidates",
    "adjusted_candidates", "original_candidate_fraction", "cached_candidate_fraction",
    "adjusted_candidate_fraction", "same_original_adjusted_candidate_stream",
    "original_adjusted_candidate_shared", "original_candidates_missing_in_adjusted",
    "adjusted_candidates_added",
    "original_refined", "cached_refined", "adjusted_refined", "original_top_k_returned",
    "cached_top_k_returned", "adjusted_top_k_returned", "same_original_cached_refined_ids",
    "same_original_adjusted_refined_ids", "same_original_cached_refined_set",
    "same_original_adjusted_refined_set", "same_original_cached_top_k",
    "same_original_adjusted_top_k", "cached_top_k_missing_original_ids",
    "cached_top_k_added_ids", "adjusted_top_k_missing_original_ids",
    "adjusted_top_k_added_ids",
    "cached_top_k_missing_at_candidate_search", "cached_top_k_missing_at_refinement",
    "cached_top_k_missing_at_ranking", "adjusted_top_k_missing_at_candidate_search",
    "adjusted_top_k_missing_at_refinement", "adjusted_top_k_missing_at_ranking",
    "cached_top_k_added_from_new_candidates",
    "cached_top_k_added_from_original_unqualified_candidates",
    "cached_top_k_added_from_original_lower_ranked_refined",
    "adjusted_top_k_added_from_new_candidates",
    "adjusted_top_k_added_from_original_unqualified_candidates",
    "adjusted_top_k_added_from_original_lower_ranked_refined",
    "cached_top_k_order_only_mismatch", "adjusted_top_k_order_only_mismatch",
    "original_ids_missing_from_adjusted_candidates",
    "original_ids_missing_from_adjusted_refined", "adjusted_ids_added_to_refined",
    "original_cached_max_normalized_score_error", "adjusted_max_normalized_score_error",
    "original_cached_max_absolute_score_error", "adjusted_max_absolute_score_error",
    "original_cached_threshold_disagreements", "adjusted_cached_threshold_disagreements",
    "original_cached_threshold_disagreement_details", "adjusted_cached_threshold_disagreement_details",
    "baseline_stream_adjusted_distance_max_absolute_score_error",
    "baseline_stream_adjusted_distance_max_normalized_score_error",
    "baseline_stream_adjusted_distance_threshold_disagreements",
    "baseline_stream_adjusted_distance_threshold_disagreement_details",
    "adjusted_stream_adjusted_distance_max_absolute_score_error",
    "adjusted_stream_adjusted_distance_max_normalized_score_error",
    "adjusted_stream_adjusted_distance_threshold_disagreements",
    "adjusted_stream_adjusted_distance_threshold_disagreement_details",
    "original_full_score_evaluations", "cached_full_score_evaluations",
    "adjusted_full_score_evaluations", "original_dense_score_evaluations",
    "cached_cached_score_evaluations", "adjusted_cached_score_evaluations",
    "cached_online_dense_cache_fills", "adjusted_online_dense_cache_fills",
    "original_online_dense_work", "cached_online_dense_work", "adjusted_online_dense_work",
    "cached_cache_hits", "cached_cache_misses", "adjusted_cache_hits",
    "adjusted_cache_misses", "cached_cache_hit_rate", "adjusted_cache_hit_rate",
    "cached_cache_read_bytes", "adjusted_cache_read_bytes",
    "original_candidate_vector_bytes", "cached_candidate_vector_bytes",
    "adjusted_candidate_vector_bytes",
    "cache_bytes", "cache_total_bytes", "cache_state", "cache_build_time",
    "cache_build_peak_traced_bytes", "cache_source_vector_bytes",
    "cached_warm_query_saving_ms", "adjusted_warm_query_saving_ms",
    "cached_one_query_net_saving_ms", "adjusted_one_query_net_saving_ms",
    "cached_break_even_queries", "adjusted_break_even_queries",
    "original_filter_and_refine_preparation_time",
    "faiss_knn_query_time", "cached_faiss_knn_query_time", "adjusted_faiss_knn_query_time",
    "original_faiss_range_query_time", "cached_faiss_range_query_time",
    "adjusted_faiss_range_query_time", "original_vector_lookup_time",
    "cached_vector_lookup_time", "adjusted_vector_lookup_time",
    "cached_query_adjustment_preparation_time", "query_adjustment_preparation_time",
    "adjusted_radius_preparation_time",
    "original_filter_and_refine_time", "cached_filter_and_refine_time",
    "adjusted_filter_and_refine_time", "original_sort_time", "cached_sort_time",
    "adjusted_sort_time", "original_total_query_time", "cached_total_query_time",
    "adjusted_total_query_time",
    "same_cached_adjusted_candidate_stream", "cached_adjusted_candidate_shared",
    "cached_candidates_missing_in_adjusted", "adjusted_candidates_added_vs_cached",
    "same_cached_adjusted_refined_ids", "same_cached_adjusted_refined_set",
    "cached_refined_ids_missing_from_adjusted_candidates",
    "cached_refined_ids_missing_from_adjusted_refined",
    "adjusted_ids_added_to_cached_refined", "same_cached_adjusted_top_k",
    "cached_top_k_missing_in_adjusted", "adjusted_top_k_added_vs_cached",
    "cached_top_k_missing_at_candidate_search",
    "cached_top_k_missing_at_refinement", "cached_top_k_missing_at_ranking",
    "adjusted_vs_cached_total_query_time_saving_ms",
)
def run_experiment(dataset, nominal_size, results_dir, loader, extractor, block_sizes,
                   test_run=False, matrix_start=1, matrix_end=400,
                   compare_direct=True):
    """Write four k files, flushing each matrix and block size before the next build."""
    block_sizes = tuple(block_sizes)
    if (not block_sizes or any(size <= 0 for size in block_sizes) or
        len(set(block_sizes)) != len(block_sizes)):
        raise ValueError("Cache block sizes must be distinct positive integers")
    shared = Path(__file__).resolve().parents[1] / "shared"
    links = Path(os.environ.get("ANON_MATRIX_LINKS", shared / "matrices/matrix_links.md")).expanduser().resolve()
    clip_cache = Path(os.environ.get(
        "ANON_CLIP_CACHE", shared / "query_embeddings/clip_query_vectors_vit_l14_single.npz"
    )).expanduser().resolve()
    records = matrix_catalog(links)
    if not (1 <= matrix_start <= matrix_end <= len(records)):
        raise ValueError(f"Invalid matrix range {matrix_start}-{matrix_end}; expected 1-{len(records)}")
    order = [(record["query_id"], record["C"]) for record in records]
    if order != sorted(order):
        raise ValueError("Matrix links must be ordered by query ID, then increasing C")
    selected_records = records[matrix_start - 1:matrix_end]
    queries = tuple(dict.fromkeys(record["query"] for record in records))
    query_vectors = load_query_vectors(queries, clip_cache, extractor)
    print(f"Ready: {len(records)} linked matrices, {len(queries)} CLIP queries; "
          f"running matrix ordinals {matrix_start}-{matrix_end} "
          f"({len(selected_records)} matrices); cache block sizes {block_sizes}", flush=True)

    knn_ip, range_ip, vectors_for, source_blocks, vector_count, source_vector_bytes = loader(
        nominal_size)
    label_size = vector_count if test_run else nominal_size
    if vector_count < max(K_VALUES):
        raise ValueError(f"Only {vector_count} vectors; need at least {max(K_VALUES)}")
    from contextlib import ExitStack
    largest_factor_error = 0.0
    with ExitStack() as stack:
        files = {}
        writers = {}
        for k in K_VALUES:
            path = results_dir / f"{dataset}_{label_size}_k{k}_query_adjusted.csv"
            files[k] = stack.enter_context(path.open("w", newline=""))
            writers[k] = csv.DictWriter(files[k], fieldnames=CSV_COLUMNS,
                                        lineterminator="\n")
            writers[k].writeheader()
            files[k].flush()
        for completed, record in enumerate(selected_records, matrix_start):
            q = query_vectors[record["query"]]
            A = np.array(np.load(record["matrix"], mmap_mode="r", allow_pickle=False),
                         dtype=np.float64, copy=True)
            start = time.perf_counter_ns()
            factor = calculated_scaling_factor(A)
            preparation_ms = (time.perf_counter_ns() - start) / 1_000_000
            difference = abs(factor - record["factor"])
            if not np.isclose(factor, record["factor"], rtol=1e-9, atol=1e-10):
                raise ValueError(f"Calculated scaling factor differs from metadata: {record['folder']}")
            largest_factor_error = max(largest_factor_error, difference)

            # Rotate the order so warm caches do not always favor the same block size.
            offset = (completed - 1) % len(block_sizes)
            for block_size in block_sizes[offset:] + block_sizes[:offset]:
                print(f"{dataset} {label_size:,}: preparing cache for "
                      f"Q{record['query_id']:03d}, C={record['C']} "
                      f"({completed}/{len(records)} matrices), "
                      f"block size {block_size}", flush=True)
                caches, a_min, norm_min, cache_build_ms, peak_bytes = build_matrix_caches(
                    A, source_blocks, vector_count, block_size)
                print(f"  Cache ready in {cache_build_ms / 1000:.1f} s; "
                      f"float64={caches['float64'].nbytes:,} B, "
                      f"float32={caches['float32'].nbytes:,} B", flush=True)
                try:
                    for k in K_VALUES:
                        compare = (compare_query_adjustment if compare_direct
                                   else compare_cached_adjusted)
                        comparisons = compare(
                            q, A, k, factor, caches, a_min, norm_min, vector_count,
                            knn_ip, range_ip, vectors_for)
                        for comparison in comparisons:
                            row = dict(
                                query=record["query"], C=record["C"], dataset=dataset,
                                dataset_size=label_size, k=k, cache_block_size=block_size,
                                scaling_factor=factor, a_min=a_min,
                                min_vector_norm_squared=norm_min, cache_state="full",
                                cache_total_bytes=sum(cache.nbytes for cache in caches.values()),
                                cache_build_time=cache_build_ms,
                                cache_build_peak_traced_bytes=peak_bytes,
                                cache_source_vector_bytes=source_vector_bytes,
                                **comparison)
                            if compare_direct:
                                cached_saving = (comparison["original_total_query_time"] -
                                                 comparison["cached_total_query_time"])
                                adjusted_saving = (comparison["original_total_query_time"] -
                                                   comparison["adjusted_total_query_time"])
                                row.update(
                                    cached_warm_query_saving_ms=cached_saving,
                                    adjusted_warm_query_saving_ms=adjusted_saving,
                                    cached_one_query_net_saving_ms=cached_saving - cache_build_ms,
                                    adjusted_one_query_net_saving_ms=adjusted_saving - cache_build_ms,
                                    cached_break_even_queries=(
                                        int(np.ceil(cache_build_ms / cached_saving))
                                        if cached_saving > 0 else None),
                                    adjusted_break_even_queries=(
                                        int(np.ceil(cache_build_ms / adjusted_saving))
                                        if adjusted_saving > 0 else None),
                                    original_filter_and_refine_preparation_time=preparation_ms)
                            writers[k].writerow(row)
                finally:
                    del caches
                for file in files.values():
                    file.flush()
                print(f"  Block size {block_size} complete "
                      f"({len(K_VALUES) * len(CACHE_DTYPES)} comparison rows)", flush=True)
            print(f"{dataset} {label_size:,}: Q{record['query_id']:03d}, C={record['C']}: "
                  f"{len(block_sizes) * len(K_VALUES) * len(CACHE_DTYPES)} comparison rows complete "
                  f"({completed}/{len(records)} matrices)", flush=True)
    print(f"Validated {len(selected_records)} scaling factors; largest metadata difference "
          f"{largest_factor_error:.3g}", flush=True)
    print(f"=== Query adjustment {dataset} run completed "
          f"{datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)
