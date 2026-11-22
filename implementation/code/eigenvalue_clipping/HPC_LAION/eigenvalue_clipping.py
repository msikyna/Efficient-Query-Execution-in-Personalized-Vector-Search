"""Run the 400-matrix original/eigenvalue-clipped comparison on LAION.

Build and retain one inner-product AutoFaiss index for each requested size.
The same normalized shard rows, in FAISS ID order, feed both metrics.
"""

# 1. Select the 400 learned matrices

import json
import hashlib
import fcntl
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / "shared"
RESULTS_DIR = Path(os.environ.get(
    "ANON_RESULTS_DIR", HERE.parents[3] / "results" / "eigenvalue_clipping" /
    "HPC_LAION"
)).expanduser().resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_LOG = (RESULTS_DIR / "output_log.txt").open("a", buffering=1)
sys.stdout = sys.stderr = RUN_LOG
os.dup2(RUN_LOG.fileno(), 1)
os.dup2(RUN_LOG.fileno(), 2)
print(f"\n=== Eigenvalue clipping run started {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)

import numpy as np

C_VALUES = (0.008, 0.04, 0.12, 0.4, 0.9)
LINKS = Path(os.environ.get("ANON_MATRIX_LINKS", SHARED / "matrices/matrix_links.md")).expanduser().resolve()
if not LINKS.is_file():
    raise FileNotFoundError(f"Matrix catalog not found: {LINKS}")
ROOT = (LINKS.parent / "user_matrices").resolve()
LINE = re.compile(r"^- Q(\d{3}) (.+?) · C = ([\d.]+) · "
                  r"\[matrix.npy\]\(([^)]+)\) · "
                  r"\[metadata\]\(([^)]+)\)( · mixed logged C)?$")


def matrix_catalog():
    """Read the exact 400 snapshots named in matrix_links.md; never auto-pick a duplicate."""
    records, seen = [], set()
    for line_number, line in enumerate(LINKS.read_text().splitlines(), 1):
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
        matrix = (LINKS.parent/matrix_link).resolve()
        metadata = (LINKS.parent/metadata_link).resolve()
        folder = matrix.parent
        folder.relative_to(ROOT)  # reject a link outside the selected matrix tree
        if (matrix.name!="matrix.npy" or metadata!=folder/"matrix_metadata.json" or
            not matrix.is_file() or not metadata.is_file() or
            not (folder/"feedback_log.json").is_file()):
            raise ValueError(f"Missing or mismatched files at line {line_number}")
        meta = json.loads(metadata.read_text())
        log = json.loads((folder/"feedback_log.json").read_text())
        factor = meta.get("scaling_factor")
        logged_C = {event.get("model_params",{}).get("C") for event in log}
        if (not log or meta.get("model_params",{}).get("C")!=C or
            not isinstance(factor,(int,float)) or not math.isfinite(factor) or factor<=0 or
            log[-1].get("query_text","").casefold()!=query.casefold() or
            log[-1].get("model_params",{}).get("C")!=C or
            log[-1].get("scaling_factor_after")!=factor or
            (len(logged_C)>1)!=bool(mixed_note)):
            raise ValueError(f"Metadata or feedback disagrees with line {line_number}")
        dimension = meta.get("dimension")
        A = np.load(matrix,mmap_mode="r",allow_pickle=False)
        if (not isinstance(dimension,int) or A.shape!=(dimension,dimension) or
            A.dtype.kind!="f"):
            raise ValueError(f"Invalid matrix at line {line_number}")
        records.append(dict(query_id=int(query_id),query=query,C=C,factor=float(factor),
                            folder=str(folder.relative_to(ROOT)),matrix=str(matrix),
                            dimension=dimension))
    ids = {record["query_id"] for record in records}
    if (len(records)!=400 or len(ids)!=80 or
        len({record["query"].casefold() for record in records})!=80 or
        len({record["matrix"] for record in records})!=400 or
        any({record["C"] for record in records if record["query_id"]==i}!=set(C_VALUES)
            for i in ids) or
        any(len({record["query"].casefold() for record in records
                 if record["query_id"]==i})!=1 for i in ids)):
        raise ValueError("matrix_links.md must contain one distinct matrix per 80 queries × 5 C values")
    return tuple(records)


MATRICES = matrix_catalog()
print(f"Ready: {len(MATRICES)} linked matrices, {len({r['query'] for r in MATRICES})} queries")


# 2. Experiment variables

import csv
import time
from bisect import bisect_right, insort
from contextlib import ExitStack

DATASETS = ("LAION",)
DATASET_SIZES = {"LAION": (100_000_000, 200_000_000, 400_000_000)}
RUN_LAION_SIZES = tuple(int(value.strip()) for value in
                        os.environ.get("ANON_LAION_SIZES", "100000000,200000000,400000000").split(",")
                        if value.strip())
if not RUN_LAION_SIZES or len(set(RUN_LAION_SIZES)) != len(RUN_LAION_SIZES) or any(
        size not in DATASET_SIZES["LAION"] for size in RUN_LAION_SIZES):
    raise ValueError("ANON_LAION_SIZES must select distinct values from 100000000,200000000,400000000")
DATASET_SIZES["LAION"] = RUN_LAION_SIZES
K_VALUES = (10, 20, 50, 100)
CLIP_INTERVALS = ((0.50, 1.50), (0.70, 1.30), (0.80, 1.20),
                  (0.90, 1.10), (0.95, 1.05))
SMALLEST_COUNTS = (0, 1, 2, 4, 8)
LARGEST_COUNTS = (0, 1, 2, 4, 8)
CHANGE_PERCENTAGES = (5, 10, 15, 20)
CLIPPING_SETTINGS = (
    tuple(("relative_interval", low, high, None, None, None)
          for low, high in CLIP_INTERVALS)
    + tuple(("extreme_percent", None, None, x, y, z)
            for x in SMALLEST_COUNTS
            for y in LARGEST_COUNTS
            for z in CHANGE_PERCENTAGES)
)
QUERIES = tuple(dict.fromkeys(record["query"] for record in MATRICES))
MODEL_C_VALUES = tuple(sorted({record["C"] for record in MATRICES}))
MATRIX_BY_QUERY_C = {(record["query"], record["C"]): record for record in MATRICES}
GRID = {
    "datasets": DATASETS,
    "dataset_sizes": DATASET_SIZES,
    "queries": QUERIES,
    "C_values": MODEL_C_VALUES,
    "matrices": MATRIX_BY_QUERY_C,
    "k_values": K_VALUES,
    "clipping_settings": CLIPPING_SETTINGS,
}


# 6. Original versus eigenvalue-clipped filter and refine

QUALITY_CUTOFFS = (1, 5, 10, 20)
QUALITY_FIELDS = tuple(f"{family}_at_{cutoff}"
                       for family in ("precision", "recall", "f1", "ndcg", "ap", "rr")
                       for cutoff in QUALITY_CUTOFFS)

CLIP_CACHE = Path(os.environ.get(
    "ANON_CLIP_CACHE", SHARED / "query_embeddings/clip_query_vectors_vit_l14_single.npz"
)).expanduser().resolve()
LAION_SOURCE = Path(os.environ.get(
    "ANON_LAION_SOURCE", "/path/to/laion_source"
)).expanduser().resolve()
LAION_WORK = Path(os.environ.get(
    "ANON_LAION_WORK", "/path/to/laion_work"
)).expanduser().resolve()
AUTOFAISS_PARAM_GRID = {
    "max_index_memory_usage": ["64G"],
    "current_memory_available": ["512G"],
    "max_index_query_time_ms": [10.0],
    "min_nearest_neighbors_to_retrieve": [100],
}
AUTOFAISS_PARAMS = {key: values[0] for key, values in AUTOFAISS_PARAM_GRID.items()}


def load_query_vectors():
    """Use the same normalized ViT-L/14 text extractor as the image-search project."""
    if not CLIP_CACHE.is_file():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(HERE.parent / "clip_text_extractor.py"),
                        str(CLIP_CACHE)], input=json.dumps(list(GRID["queries"])),
                       text=True, check=True)
    with np.load(CLIP_CACHE, allow_pickle=False) as saved:
        texts = saved["queries"].tolist()
        vectors = saved["vectors"]
        model = saved["model"].item()
        extractor = saved["extractor"].item()
    if (texts != list(GRID["queries"]) or model != "ViT-L/14" or
        extractor != "CLIPService.text_to_vector" or
        vectors.shape != (len(texts), 768) or vectors.dtype != np.float32 or
        not np.isfinite(vectors).all() or
        not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)):
        raise ValueError("Cached CLIP embeddings do not match the selected queries")
    return dict(zip(texts, vectors))


QUERY_VECTORS = load_query_vectors()
print(f"Loaded {len(QUERY_VECTORS)} single-query CLIP embeddings from {CLIP_CACHE}")


def laion_shards():
    """Use the paired embedding/metadata shards and numeric token order of the source job."""
    if not LAION_SOURCE.is_dir():
        raise FileNotFoundError(f"LAION shard directory not found: {LAION_SOURCE}")
    embeddings = {p.stem.removeprefix("img_emb_"): p for p in LAION_SOURCE.glob("img_emb_*.npy")}
    metadata = {p.stem.removeprefix("metadata_") for p in LAION_SOURCE.glob("metadata_*.parquet")}
    tokens = embeddings.keys() & metadata
    if not tokens:
        raise FileNotFoundError(f"No matching img_emb_*.npy / metadata_*.parquet shards in {LAION_SOURCE}")
    return [embeddings[token] for token in sorted(tokens,
            key=lambda token: (0, int(token)) if token.isdigit() else (1, token))]


def _prepare_shard_unlocked(source, ordinal):
    """Validate one shard and persist a normalized copy if needed."""
    source = source.resolve()
    raw = np.load(source, mmap_mode="r", allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] != 768 or raw.dtype.kind != "f":
        raise ValueError(f"Expected floating-point (N,768) embeddings in {source}")
    fingerprint = dict(path=str(source), bytes=source.stat().st_size,
                       mtime_ns=source.stat().st_mtime_ns, rows=len(raw), dtype=str(raw.dtype))
    prep_dir = LAION_WORK / "prepared_shards"
    prep_dir.mkdir(parents=True, exist_ok=True)
    note = prep_dir / f"shard_{ordinal:06d}.json"
    if note.is_file():
        saved = json.loads(note.read_text())
        if saved["source"] != fingerprint:
            raise ValueError(f"LAION shard changed after index preparation: {source}")
        prepared = Path(saved["prepared"])
        data = np.load(prepared, mmap_mode="r", allow_pickle=False)
        if data.shape != raw.shape or data.dtype != raw.dtype:
            raise ValueError(f"Prepared LAION shard has wrong shape/dtype: {prepared}")
        return prepared

    # AutoFaiss's numpy reader uses the first shard's dtype for every shard.
    unit_tolerance = 5e-4 if raw.dtype == np.float16 else 1e-5
    largest_error = 0.0
    for start in range(0, len(raw), 100_000):
        chunk = np.asarray(raw[start:start + 100_000], dtype=np.float32)
        norms = np.linalg.norm(chunk, axis=1)
        if not np.isfinite(chunk).all() or not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError(f"Non-finite or zero LAION embedding in {source}")
        largest_error = max(largest_error, float(np.max(np.abs(norms - 1.0), initial=0.0)))
    if largest_error <= unit_tolerance:
        prepared = source
    else:
        prepared = prep_dir / f"img_emb_{ordinal:06d}.npy"
        staging = LAION_WORK / "staging"
        staging.mkdir(parents=True, exist_ok=True)
        temporary = staging / f"normalize_{ordinal:06d}.npy"
        normalized = np.lib.format.open_memmap(temporary, mode="w+", dtype=raw.dtype,
                                               shape=raw.shape)
        for start in range(0, len(raw), 100_000):
            chunk = np.asarray(raw[start:start + 100_000], dtype=np.float32)
            prepared_chunk = (chunk / np.linalg.norm(chunk, axis=1)[:, None]).astype(raw.dtype)
            prepared_error = float(np.max(np.abs(
                np.linalg.norm(prepared_chunk.astype(np.float32), axis=1) - 1.0), initial=0.0))
            if prepared_error > unit_tolerance:
                raise ValueError(f"Normalized LAION shard still exceeds unit tolerance: {source}")
            normalized[start:start + len(chunk)] = prepared_chunk
        normalized.flush()
        del normalized
        os.replace(temporary, prepared)
    note.write_text(json.dumps(dict(source=fingerprint, prepared=str(prepared),
                                    max_source_norm_error=largest_error), indent=2) + "\n")
    print(f"Prepared {source.name}: {len(raw):,} vectors, max source norm error "
          f"{largest_error:.3g}; {'reused source' if prepared == source else 'normalized copy'}", flush=True)
    return prepared


def prepared_shard(source, ordinal):
    """Serialize preparation shared by independently submitted size jobs."""
    prep_dir = LAION_WORK / "prepared_shards"
    prep_dir.mkdir(parents=True, exist_ok=True)
    with (prep_dir / f"shard_{ordinal:06d}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _prepare_shard_unlocked(source, ordinal)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def laion_subset(size):
    """Expose exactly the first size rows to AutoFaiss and preserve its ID order."""
    sources = laion_shards()
    available, dtype = 0, None
    for source in sources:
        header = np.load(source, mmap_mode="r", allow_pickle=False)
        if header.ndim != 2 or header.shape[1] != 768 or header.dtype.kind != "f":
            raise ValueError(f"Expected floating-point (N,768) embeddings in {source}")
        if dtype is not None and header.dtype != dtype:
            raise ValueError("AutoFaiss requires the same dtype in every LAION shard")
        dtype = header.dtype
        available += len(header)
        if available >= size:
            break
    if available < size:
        raise ValueError(f"Requested {size:,} LAION vectors; only {available:,} available")
    subset = LAION_WORK / "subset_views" / f"LAION2B-en_{size}"
    subset.mkdir(parents=True, exist_ok=True)
    shards, ends, entries = [], [], []
    remaining = size
    for ordinal, source in enumerate(sources):
        if remaining == 0:
            break
        prepared = prepared_shard(source, ordinal)
        data = np.load(prepared, mmap_mode="r", allow_pickle=False)
        take = min(len(data), remaining)
        if take == 0:
            continue
        destination = subset / f"img_emb_{ordinal:06d}.npy"
        if not destination.exists():
            if take == len(data):
                try:
                    os.link(prepared, destination)
                except OSError:
                    os.symlink(prepared, destination)
            else:
                staging = LAION_WORK / "staging"
                staging.mkdir(parents=True, exist_ok=True)
                temporary = staging / f"subset_{size}_{ordinal:06d}.npy"
                part = np.lib.format.open_memmap(temporary, mode="w+", dtype=data.dtype,
                                                 shape=(take, 768))
                for start in range(0, take, 100_000):
                    part[start:start + 100_000] = data[start:min(start + 100_000, take)]
                part.flush()
                del part
                os.replace(temporary, destination)
        saved = np.load(destination, mmap_mode="r", allow_pickle=False)
        if saved.shape != (take, 768) or saved.dtype != data.dtype:
            raise ValueError(f"Subset shard does not match source: {destination}")
        if shards and saved.dtype != shards[0].dtype:
            raise ValueError("AutoFaiss requires the same dtype in every LAION shard")
        if take == len(data) and not os.path.samefile(prepared, destination):
            raise ValueError(f"Full subset shard does not link to prepared source: {destination}")
        shards.append(saved)
        ends.append((ends[-1] if ends else 0) + take)
        entries.append(dict(source=str(source), prepared=str(prepared), rows=take,
                            source_bytes=source.stat().st_size,
                            source_mtime_ns=source.stat().st_mtime_ns))
        remaining -= take
    if remaining:
        raise AssertionError("LAION source count changed during subset preparation")
    manifest = subset / "manifest.json"
    content = dict(size=size, dimension=768, shards=entries)
    if manifest.exists():
        if json.loads(manifest.read_text()) != content:
            raise ValueError(f"LAION subset changed since index creation: {manifest}")
    else:
        manifest.write_text(json.dumps(content, indent=2) + "\n")
    print(f"LAION subset {size:,}: {len(shards)} shards in {subset}", flush=True)
    return subset, shards, np.asarray(ends, dtype=np.int64)


def laion_index_path(size):
    params = "_".join(f"{key}-{value:g}" if isinstance(value, float) else f"{key}-{value}"
                      for key, value in sorted(AUTOFAISS_PARAMS.items()))
    return LAION_WORK / "indices" / f"LAION2B-en_AutofaissIP_{size}_{params}.faiss"


def load_index(dataset, dataset_size):
    """Build/reuse the persistent IP index; refine its IDs using the same shard rows."""
    if dataset != "LAION" or dataset_size not in DATASET_SIZES["LAION"]:
        raise ValueError(f"Unexpected LAION dataset/size: {dataset}, {dataset_size}")
    import faiss
    from autofaiss import build_index
    training_threads = int(os.environ.get("FAISS_THREADS", "8"))
    faiss.omp_set_num_threads(training_threads)
    print(f"FAISS OpenMP max threads: {faiss.omp_get_max_threads()}; "
          f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', 'unset')}; "
          f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}", flush=True)

    subset, shards, ends = laion_subset(dataset_size)
    index_path = laion_index_path(dataset_size)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(str(index_path) + ".manifest.json")
    identity = dict(subset_manifest_sha256=hashlib.sha256((subset / "manifest.json").read_bytes()).hexdigest(),
                    dataset_size=dataset_size, metric="ip", parameters=AUTOFAISS_PARAMS)
    built_here = not index_path.exists()
    if built_here:
        print(f"Building persistent AutoFaiss IP index: {index_path}", flush=True)
        index, _ = build_index(
            embeddings=str(subset), index_path=str(index_path),
            index_infos_path=str(index_path) + ".json", metric_type="ip",
            max_index_memory_usage=AUTOFAISS_PARAMS["max_index_memory_usage"],
            current_memory_available=AUTOFAISS_PARAMS["current_memory_available"],
            max_index_query_time_ms=AUTOFAISS_PARAMS["max_index_query_time_ms"],
            min_nearest_neighbors_to_retrieve=AUTOFAISS_PARAMS["min_nearest_neighbors_to_retrieve"],
            use_gpu=False, save_on_disk=True,
            nb_cores=training_threads,
        )
        if not index_path.is_file():
            if index is None:
                raise RuntimeError("AutoFaiss did not return or save an index")
            faiss.write_index(index, str(index_path))
        del index
    else:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != identity:
            raise ValueError(f"Existing LAION index lacks matching source/parameter manifest: {index_path}")
        print(f"Reusing persistent AutoFaiss IP index: {index_path}", flush=True)
    index = faiss.read_index(str(index_path))
    if (index.d != 768 or index.ntotal != dataset_size or
            index.metric_type != faiss.METRIC_INNER_PRODUCT):
        raise ValueError(f"LAION index dimension, row count, or metric differs from expected: {index_path}")
    if built_here:
        manifest_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(f"LAION index ready: {index.ntotal:,} vectors, IP metric", flush=True)

    def q32(q):
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        return (q / float(np.linalg.norm(q))).reshape(1, -1)

    def knn_ip(q, k):
        scores, ids = index.search(q32(q), k)
        if ids[0, -1] < 0:
            raise ValueError(f"LAION index returned fewer than {k} neighbours")
        return float(scores[0, -1])

    def range_ip(q, cutoff):
        return index.range_search(q32(q), cutoff)

    def keys_for(ids):
        return ids.tolist()

    def vectors_for(ids):
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        if np.any((ids < 0) | (ids >= dataset_size)):
            raise ValueError("FAISS returned an ID outside the LAION shard prefix")
        locations = np.searchsorted(ends, ids, side="right")
        values = np.empty((len(ids), 768), dtype=np.float64)
        for shard_no in np.unique(locations):
            at = np.flatnonzero(locations == shard_no)
            start = int(ends[shard_no - 1]) if shard_no else 0
            values[at] = shards[shard_no][ids[at] - start]
        return values

    return knn_ip, range_ip, keys_for, vectors_for, QUERY_VECTORS, dataset_size


def mahalanobis_distances(q, keys, values, A):
    delta = values - q
    distances = np.sqrt(np.sum(np.dot(delta, A) * delta, axis=1))
    return dict(zip(keys, distances))


def filter_refine_ip(q, A, k, factor, knn_ip, range_ip, keys_for, vectors_for):
    """Paper's kNN filter-and-refine steps, using the normalized IP index."""
    q = np.asarray(q)
    q = q / np.linalg.norm(q)  # IP and Euclidean radii agree for unit vectors

    # Eq. 9: estimate the Mahalanobis radius from the kth Euclidean neighbour.
    knn_start = time.perf_counter_ns()
    kth_ip = knn_ip(q, k)
    faiss_knn_query_time = (time.perf_counter_ns() - knn_start) / 1_000_000
    r_M = np.sqrt(max(0.0, 2.0 - 2.0 * kth_ip))

    # Eqs. 12–13: scale that radius and retrieve its Euclidean candidate set via IP.
    r_E = r_M * factor
    ip_cutoff = float(np.clip(1.0 - r_E * r_E / 2.0, -1.0, 1.0))
    range_start = time.perf_counter_ns()
    lims, _, idxs = range_ip(q, ip_cutoff)
    faiss_range_query_time = (time.perf_counter_ns() - range_start) / 1_000_000
    cand_idxs = idxs[lims[0]:lims[1]]
    cand_keys = keys_for(cand_idxs)
    candidate_ids = set(cand_keys)
    if len(candidate_ids) != len(cand_keys):
        raise ValueError("Candidate stream contains duplicate IDs")
    reconstruct_start = time.perf_counter_ns()
    cand_values = vectors_for(cand_idxs)
    faiss_reconstruct_vectors_time = (time.perf_counter_ns() - reconstruct_start) / 1_000_000

    # Eq. 15: score candidates and keep the Mahalanobis range answer.
    refine_start = time.perf_counter_ns()
    dists = mahalanobis_distances(q, cand_keys, cand_values, A)
    refined = [(key, d) for key, d in dists.items() if d <= r_M]
    filter_and_refine_time = (time.perf_counter_ns() - refine_start) / 1_000_000
    return dict(r_M=float(r_M), r_E=float(r_E), ip_cutoff=ip_cutoff,
                candidates=len(cand_keys), refined=len(refined),
                candidate_ids=candidate_ids,
                refined_ids={key for key, _ in refined},
                refined_results=refined,
                faiss_knn_query_time=faiss_knn_query_time,
                faiss_range_query_time=faiss_range_query_time,
                faiss_reconstruct_vectors_time=faiss_reconstruct_vectors_time,
                filter_and_refine_time=filter_and_refine_time)


def scaling_factor_from_eigenvalues(eigenvalues):
    """Apply the same minimum-eigenvalue rule to the clipped spectrum."""
    minimum = float(np.min(eigenvalues))
    factor = 10.0 if minimum < 1e-20 else 1.0 / np.sqrt(minimum)
    return float(min(factor, 20.0))


PSD_EIGENVALUE_FLOOR = 1e-8


def clipped_metric_matrix(symmetric_A, eigenvalues, eigenvectors, original_mean, setting):
    """Clip relative to A’s original mean, or apply the separate percentage rule."""
    method, low, high, x, y, z = setting
    clipped_values = eigenvalues.copy()
    if method == "relative_interval":
        if not (0 < low <= high and np.isfinite(original_mean) and original_mean > 0):
            raise ValueError("Relative clipping needs a positive original mean and valid multipliers")
        relative_values = eigenvalues / original_mean
        clipped_values[relative_values < low] = low * original_mean
        clipped_values[relative_values > high] = high * original_mean
    elif method == "extreme_percent":
        if x:
            clipped_values[:x] *= 1 + z / 100
        if y:
            clipped_values[-y:] *= 1 - z / 100
        clipped_values = np.maximum(clipped_values, PSD_EIGENVALUE_FLOOR)
    else:
        raise ValueError(f"Unknown clipping method: {method}")

    # Symmetric A = V diag(eigenvalues) V.T; change only selected directions.
    delta = clipped_values - eigenvalues
    changed = np.flatnonzero(delta)
    B = symmetric_A.copy()
    if len(changed):
        directions = eigenvectors[:, changed]
        B += (directions * delta[changed]) @ directions.T
    B = (B + B.T) / 2
    return B, clipped_values


def measured_columns(prefix, factor, result):
    """Keep the original and clipped pipeline measurements in separate columns."""
    return {
        f"{prefix}_scaling_factor": factor,
        f"{prefix}_rM": result["r_M"],
        f"{prefix}_rE": result["r_E"],
        f"{prefix}_candidates": result["candidates"],
        f"{prefix}_refined": result["refined"],
        f"{prefix}_faiss_knn_query_time": result["faiss_knn_query_time"],
        f"{prefix}_faiss_range_query_time": result["faiss_range_query_time"],
        f"{prefix}_faiss_reconstruct_vectors_time": result["faiss_reconstruct_vectors_time"],
        f"{prefix}_filter_and_refine_time": result["filter_and_refine_time"],
    }


def top_k_ids(result, k):
    """Order refined IDs by Mahalanobis distance, then ID."""
    return tuple(image_id for image_id, _ in
                 sorted(result["refined_results"], key=lambda item: (item[1], item[0]))[:k])


def ranking_quality(prefix, result, k):
    """LAION has no Profimedia feedback names; preserve the paired CSV schema."""
    return {f"{prefix}_{field}": "" for field in QUALITY_FIELDS} | {
        f"{prefix}_quality_status": "not_applicable_laion",
        f"{prefix}_quality_result_count": "",
    }


def overlap_ratios(original_count, clipped_count, shared):
    """Recall and precision relative to A, plus Jaccard; blank if undefined."""
    union = original_count + clipped_count - shared
    return (shared / original_count if original_count else "",
            shared / clipped_count if clipped_count else "",
            shared / union if union else "")


def set_comparison_columns(original, clipped):
    """Compare original and clipped candidate and refined sets by vector ID."""
    candidate_shared = len(original["candidate_ids"] & clipped["candidate_ids"])
    refined_shared = len(original["refined_ids"] & clipped["refined_ids"])
    candidate_recall, candidate_precision, candidate_jaccard = overlap_ratios(
        original["candidates"], clipped["candidates"], candidate_shared)
    refined_recall, refined_precision, refined_jaccard = overlap_ratios(
        original["refined"], clipped["refined"], refined_shared)
    return {
        "candidate_sets_shared": candidate_shared,
        "refined_sets_shared": refined_shared,
        "candidate_sets_missing_in_clipped": original["candidates"] - candidate_shared,
        "refined_sets_missing_in_clipped": original["refined"] - refined_shared,
        "candidate_sets_added_in_clipped": clipped["candidates"] - candidate_shared,
        "refined_sets_added_in_clipped": clipped["refined"] - refined_shared,
        "candidate_baseline_relative_recall": candidate_recall,
        "candidate_baseline_relative_precision": candidate_precision,
        "candidate_jaccard": candidate_jaccard,
        "baseline_relative_recall": refined_recall,
        "baseline_relative_precision": refined_precision,
        "jaccard": refined_jaccard,
    }


def relative_reduction(original, clipped):
    """Reduction relative to A; undefined when A has no radius or results."""
    return 1 - clipped / original if original else ""


def top_k_comparison_columns(original, clipped, k):
    """Compare top-k IDs and rank only the IDs present in both lists."""
    original_top = top_k_ids(original, k)
    clipped_top = top_k_ids(clipped, k)
    clipped_positions = {image_id: position for position, image_id in enumerate(clipped_top)}
    shared_ids = [image_id for image_id in original_top if image_id in clipped_positions]
    top_k_recall, top_k_precision, top_k_jaccard = overlap_ratios(
        len(original_top), len(clipped_top), len(shared_ids))
    spearman = kendall_tau = ""  # Rank correlation needs at least two common IDs.
    n = len(shared_ids)
    if n >= 2:
        positions = [clipped_positions[image_id] for image_id in shared_ids]
        clipped_ranks = {position: rank for rank, position in enumerate(sorted(positions))}
        ranks = [clipped_ranks[position] for position in positions]
        spearman = 1 - 6 * sum((i - rank) ** 2 for i, rank in enumerate(ranks)) / (n * (n * n - 1))
        seen = []
        inversions = 0
        for rank in ranks:
            insertion = bisect_right(seen, rank)
            inversions += len(seen) - insertion
            insort(seen, rank)
        kendall_tau = 1 - 4 * inversions / (n * (n - 1))
    return {
        f"intersection_at_{k}": n,
        "original_top_k_returned": len(original_top),
        "clipped_top_k_returned": len(clipped_top),
        "original_top_k_shortfall": k - len(original_top),
        "clipped_top_k_shortfall": k - len(clipped_top),
        "top_k_missing_in_clipped": len(original_top) - n,
        "top_k_added_in_clipped": len(clipped_top) - n,
        "top_k_baseline_relative_recall": top_k_recall,
        "top_k_baseline_relative_precision": top_k_precision,
        "top_k_jaccard": top_k_jaccard,
        "ordered_top_k_agreement": sum(a == b for a, b in zip(original_top, clipped_top)) / k,
        f"spearman_at_{k}": spearman,
        f"kendall_tau_at_{k}": kendall_tau,
    }


MEASURES = ("scaling_factor", "rM", "rE", "candidates", "refined",
            "faiss_knn_query_time", "faiss_range_query_time",
            "faiss_reconstruct_vectors_time", "filter_and_refine_time")
CSV_COLUMNS = (
    "query", "C", "dataset", "dataset_size", "k", "clipping_method",
    "clip_lower", "clip_upper", "original_mean_eigenvalue",
    "smallest_count", "largest_count", "change_percent",
    *(f"original_{name}" for name in MEASURES),
    *(f"clipped_{name}" for name in MEASURES),
    "candidate_sets_shared", "refined_sets_shared",
    "candidate_sets_missing_in_clipped", "refined_sets_missing_in_clipped",
    "candidate_sets_added_in_clipped", "refined_sets_added_in_clipped",
    "candidate_baseline_relative_recall", "candidate_baseline_relative_precision", "candidate_jaccard",
    "baseline_relative_recall", "baseline_relative_precision", "jaccard",
    "radius_reduction", "candidate_set_reduction", "refined_set_reduction",
    "intersection_at_{k}", "ordered_top_k_agreement",
    "original_top_k_returned", "clipped_top_k_returned",
    "original_top_k_shortfall", "clipped_top_k_shortfall",
    "top_k_missing_in_clipped", "top_k_added_in_clipped",
    "top_k_baseline_relative_recall", "top_k_baseline_relative_precision", "top_k_jaccard",
    "spearman_at_{k}", "kendall_tau_at_{k}",
    "shared_eigendecomposition_time", "clipped_matrix_clipping_time",
    "original_min_eigenvalue", "original_max_eigenvalue",
    "clipped_min_eigenvalue", "clipped_max_eigenvalue",
    "fraction_floored", "fraction_capped", "fraction_changed",
    "original_condition_number",
    "clipped_condition_number", "relative_frobenius_matrix_change",
    "original_quality_status", "clipped_quality_status",
    "original_quality_result_count", "clipped_quality_result_count",
    "original_quality_matches_previous", "original_quality_differing_fields",
    *(f"original_{field}" for field in QUALITY_FIELDS),
    *(f"clipped_{field}" for field in QUALITY_FIELDS),
)
for dataset_size in GRID["dataset_sizes"]["LAION"]:
    print(f"Loading LAION ({dataset_size:,} vectors)", flush=True)
    knn_ip, range_ip, keys_for, vectors_for, query_vectors, actual_size = load_index("LAION", dataset_size)
    with ExitStack() as files:
        writers = {}
        output_files = {}
        for k in GRID["k_values"]:
            path = RESULTS_DIR / f"LAION_{actual_size}_k{k}_eigenvalue_clipping.csv"
            file = files.enter_context(path.open("w", newline=""))
            output_files[k] = file
            writers[k] = csv.DictWriter(file, fieldnames=[name.format(k=k) for name in CSV_COLUMNS],
                                        lineterminator="\n")
            writers[k].writeheader()

        rows_per_k = 0
        largest_factor_error = 0.0
        for query_number, query in enumerate(GRID["queries"], 1):
            q = query_vectors[query]
            for C in GRID["C_values"]:
                record = GRID["matrices"][(query, C)]
                A = np.array(np.load(record["matrix"], mmap_mode="r"), dtype=np.float64)
                symmetric_A = (A + A.T) / 2
                eig_start = time.perf_counter_ns()
                eigenvalues, eigenvectors = np.linalg.eigh(symmetric_A)
                eigendecomposition_time = (time.perf_counter_ns() - eig_start) / 1_000_000
                original_mean = float(np.mean(eigenvalues))
                if eigenvalues[0] <= 0 or not np.isfinite(original_mean):
                    raise ValueError(f"Original matrix is not positive definite: {record['folder']}")
                original_min_eigenvalue = float(eigenvalues[0])
                original_max_eigenvalue = float(eigenvalues[-1])
                original_condition_number = original_max_eigenvalue / original_min_eigenvalue
                original_frobenius = float(np.linalg.norm(eigenvalues))
                factor = scaling_factor_from_eigenvalues(eigenvalues)
                error = abs(factor - record["factor"])
                if not np.isclose(factor, record["factor"], rtol=1e-9, atol=1e-10):
                    raise ValueError(f"Calculated scaling factor differs from saved metadata: {record['folder']}")
                largest_factor_error = max(largest_factor_error, error)

                original = {}
                original_results = {}
                for k in GRID["k_values"]:
                    result = filter_refine_ip(q, A, k, factor,
                                              knn_ip, range_ip, keys_for, vectors_for)
                    original_results[k] = result
                    original[k] = {**measured_columns("original", factor, result),
                                   **ranking_quality("original", result, k),
                                   "original_quality_matches_previous": "",
                                   "original_quality_differing_fields": ""}

                for setting in GRID["clipping_settings"]:
                    method, low, high, x, y, z = setting
                    clipping_start = time.perf_counter_ns()
                    clipped_A, clipped_values = clipped_metric_matrix(
                        symmetric_A, eigenvalues, eigenvectors, original_mean, setting)
                    clipping_time = eigendecomposition_time + (time.perf_counter_ns() - clipping_start) / 1_000_000
                    clipped_factor = scaling_factor_from_eigenvalues(clipped_values)
                    clipped_min_eigenvalue = float(np.min(clipped_values))
                    clipped_max_eigenvalue = float(np.max(clipped_values))
                    clipped_condition_number = clipped_max_eigenvalue / clipped_min_eigenvalue
                    fraction_changed = float(np.count_nonzero(clipped_values != eigenvalues) / len(eigenvalues))
                    fraction_floored = float(np.mean(eigenvalues < low * original_mean)) if method == "relative_interval" else ""
                    fraction_capped = float(np.mean(eigenvalues > high * original_mean)) if method == "relative_interval" else ""
                    relative_change = float(np.linalg.norm(
                        clipped_values - eigenvalues) / original_frobenius)

                    for k in GRID["k_values"]:
                        clipped_result = filter_refine_ip(
                            q, clipped_A, k, clipped_factor,
                            knn_ip, range_ip, keys_for, vectors_for)
                        writers[k].writerow({
                            "query": query, "C": C, "dataset": "LAION",
                            "dataset_size": actual_size, "k": k,
                            "clipping_method": method, "clip_lower": low,
                            "clip_upper": high, "original_mean_eigenvalue": original_mean,
                            "smallest_count": x, "largest_count": y, "change_percent": z,
                            **original[k],
                            **measured_columns("clipped", clipped_factor, clipped_result),
                            **set_comparison_columns(original_results[k], clipped_result),
                            "radius_reduction": relative_reduction(original_results[k]["r_E"], clipped_result["r_E"]),
                            "candidate_set_reduction": relative_reduction(original_results[k]["candidates"], clipped_result["candidates"]),
                            "refined_set_reduction": relative_reduction(original_results[k]["refined"], clipped_result["refined"]),
                            **top_k_comparison_columns(original_results[k], clipped_result, k),
                            "shared_eigendecomposition_time": eigendecomposition_time,
                            "clipped_matrix_clipping_time": clipping_time,
                            "original_min_eigenvalue": original_min_eigenvalue,
                            "original_max_eigenvalue": original_max_eigenvalue,
                            "clipped_min_eigenvalue": clipped_min_eigenvalue,
                            "clipped_max_eigenvalue": clipped_max_eigenvalue,
                            "fraction_floored": fraction_floored,
                            "fraction_capped": fraction_capped,
                            "fraction_changed": fraction_changed,
                            "original_condition_number": original_condition_number,
                            "clipped_condition_number": clipped_condition_number,
                            "relative_frobenius_matrix_change": relative_change,
                            **ranking_quality("clipped", clipped_result, k),
                        })
                    rows_per_k += 1
                for output_file in output_files.values():
                    output_file.flush()
                print(f"LAION {actual_size:,}: Q{record['query_id']:03}, C={C}, "
                      f"{len(GRID['clipping_settings'])} settings complete", flush=True)
            print(f"LAION {actual_size:,}: {query_number}/{len(GRID['queries'])} queries complete", flush=True)
        expected = len(GRID["matrices"]) * len(GRID["clipping_settings"])
        if rows_per_k != expected:
            raise ValueError(f"Expected {expected} rows per k, wrote {rows_per_k}")
    print(f"LAION {actual_size:,}: {rows_per_k} paired settings per k; "
          f"largest baseline scaling-factor difference: {largest_factor_error:.3g}; "
          f"CSVs under {RESULTS_DIR}", flush=True)
print(f"=== Eigenvalue clipping run completed {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)
