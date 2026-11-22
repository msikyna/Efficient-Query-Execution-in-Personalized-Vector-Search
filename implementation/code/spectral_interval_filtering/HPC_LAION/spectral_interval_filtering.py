"""Run the 400-matrix original/spectral comparison on LAION shard prefixes.

Build and retain one inner-product AutoFaiss index for each requested size.
The same normalized shard rows, in FAISS ID order, feed both refiners.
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
RUN_DATASETS = ("LAION",)
RESULTS_DIR = Path(os.environ.get(
    "ANON_RESULTS_DIR", HERE.parents[3] / "results" / "spectral_interval_filtering" /
    "HPC_LAION"
)).expanduser().resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_LOG = (RESULTS_DIR / "output_log.txt").open("a", buffering=1)
sys.stdout = sys.stderr = RUN_LOG
os.dup2(RUN_LOG.fileno(), 1)
os.dup2(RUN_LOG.fileno(), 2)
print(f"\n=== Spectral run started {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)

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
RITZ_PAIRS = (
    (0, 0), (2, 2), (4, 4), (8, 8), (16, 16), (32, 32),
    (16, 0), (12, 4), (4, 12), (0, 16),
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
    "ritz_pairs": RITZ_PAIRS,
}


# 6. Original versus spectral filter and refine

import csv
import time

BOUND_WIDTH_EPSILON = 1e-12  # Fixed squared-score reporting floor; not a bound tolerance.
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


def calculate_scaling_factor(eigenvalues):
    """Use the demo's minimum-eigenvalue rule, fallback, and cap."""
    minimum = float(eigenvalues[0])
    factor = 10.0 if minimum < 1e-20 else 1.0 / np.sqrt(minimum)
    return float(min(factor, 20.0))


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
    """Keep the Section 3 filter-and-refine path and return its candidate stream."""
    q = np.asarray(q)
    q = q / np.linalg.norm(q)

    knn_start = time.perf_counter_ns()
    kth_ip = knn_ip(q, k)
    faiss_knn_query_time = (time.perf_counter_ns() - knn_start) / 1_000_000
    r_M = np.sqrt(max(0.0, 2.0 - 2.0 * kth_ip))

    r_E = r_M * factor
    ip_cutoff = float(np.clip(1.0 - r_E * r_E / 2.0, -1.0, 1.0))
    range_start = time.perf_counter_ns()
    lims, _, idxs = range_ip(q, ip_cutoff)
    faiss_range_query_time = (time.perf_counter_ns() - range_start) / 1_000_000
    cand_idxs = idxs[lims[0]:lims[1]]
    cand_keys = keys_for(cand_idxs)
    lookup_start = time.perf_counter_ns()
    cand_values = vectors_for(cand_idxs)
    stored_vector_lookup_time = (time.perf_counter_ns() - lookup_start) / 1_000_000

    refine_start = time.perf_counter_ns()
    dists = mahalanobis_distances(q, cand_keys, cand_values, A)
    refined = [(key, d) for key, d in dists.items() if d <= r_M]
    original_filter_and_refine_time = (time.perf_counter_ns() - refine_start) / 1_000_000
    if len(dists) != len(cand_keys):
        raise ValueError("Candidate IDs must be unique for aligned score auditing")
    dense_distances = np.fromiter(dists.values(), dtype=np.float64)
    return dict(r_M=float(r_M), r_E=float(r_E), candidates=len(cand_keys),
                normalized_q=q,
                refined_ids=[key for key, _ in refined],
                dense_distances=dense_distances,
                dense_squared=np.square(dense_distances),
                candidate_keys=cand_keys, candidate_values=cand_values,
                faiss_knn_query_time=faiss_knn_query_time,
                faiss_range_query_time=faiss_range_query_time,
                stored_vector_lookup_time=stored_vector_lookup_time,
                original_filter_and_refine_time=original_filter_and_refine_time)


def spectral_refine(q, A, result, eigenvalues, eigenvectors,
                    reconstruction_error, orthogonality_error, s, h):
    """Use selected extreme eigendirections to bound each candidate's score."""
    d = len(eigenvalues)
    if s + h >= d:
        raise ValueError(f"Spectral bounds {(s, h)} need fewer than {d} directions")
    start = time.perf_counter_ns()
    delta = result["candidate_values"] - q
    energy = np.einsum("ij,ij->i", delta, delta)
    selected = np.r_[0:s, d-h:d]
    if len(selected):
        squared_projections = np.square(delta @ eigenvectors[:, selected])
        paid = squared_projections @ eigenvalues[selected]
        remaining = energy - squared_projections.sum(axis=1)
    else:
        paid = np.zeros(len(delta))
        remaining = energy

    # The unselected eigenvalues are in [lambda_s, lambda_{d-h-1}].
    # Widen the bounds for eigensolver reconstruction and orthogonality error.
    energy_error = orthogonality_error * energy
    roundoff = (32 * d * np.finfo(np.float64).eps *
                max(1.0, float(np.max(np.abs(eigenvalues)))) * energy)
    lower = np.nextafter(paid + eigenvalues[s] * np.maximum(remaining - energy_error, 0)
                         - reconstruction_error * energy - roundoff, -np.inf)
    upper = np.nextafter(paid + eigenvalues[d-h-1] * np.maximum(remaining + energy_error, 0)
                         + reconstruction_error * energy + roundoff, np.inf)
    threshold = result["r_M"] ** 2
    accepted = upper <= threshold
    unresolved = (lower <= threshold) & ~accepted
    keep = accepted.copy()
    if np.any(unresolved):
        pending = delta[unresolved]
        squared = np.einsum("ij,ij->i", pending @ A, pending)
        keep[unresolved] = np.sqrt(np.maximum(squared, 0)) <= result["r_M"]
    refined_ids = [result["candidate_keys"][i] for i in np.flatnonzero(keep)]
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    return dict(refined_ids=refined_ids, full_refinements=int(unresolved.sum()),
                bound_accepted=int(accepted.sum()),
                bound_rejected=int((lower > threshold).sum()),
                time_ms=elapsed_ms, lower=lower, upper=upper, energy=energy)


def audit_spectral_bounds(result, spectral, eigenvalues):
    """Audit all returned candidates outside the measured query timings."""
    direct = result["dense_squared"]
    lower, upper = spectral["lower"], spectral["upper"]
    if not (np.isfinite(direct).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("Non-finite candidate score or spectral bound")
    if np.any(upper < lower):
        raise ValueError("Inverted spectral interval")
    widths = (upper - lower) / np.maximum(direct, BOUND_WIDTH_EPSILON)
    threshold = result["r_M"] ** 2
    false_reject = (lower > threshold) & (result["dense_distances"] <= result["r_M"])
    false_upper_accept = (upper <= threshold) & (result["dense_distances"] > result["r_M"])
    lower_excess = np.maximum(lower - direct, 0.0)
    upper_excess = np.maximum(direct - upper, 0.0)
    excess = np.maximum(lower_excess, upper_excess)
    # Fixed before the run: score scale from ||A||₂ ||candidate-query||² and r_M².
    scale = np.maximum(np.maximum(np.max(np.abs(eigenvalues)) * spectral["energy"], threshold),
                       np.finfo(np.float64).tiny)
    normalized_excess = excess / scale
    offending = false_reject | false_upper_accept | (lower_excess > 0) | (upper_excess > 0)
    details = [dict(id=int(result["candidate_keys"][i]),
                    direct_score_squared=float(direct[i]),
                    lower_bound_squared=float(lower[i]), upper_bound_squared=float(upper[i]),
                    threshold_squared=float(threshold),
                    false_reject=bool(false_reject[i]),
                    false_upper_accept=bool(false_upper_accept[i]),
                    lower_violation=float(lower_excess[i]),
                    upper_violation=float(upper_excess[i]),
                    scale=float(scale[i]), normalized_violation=float(normalized_excess[i]))
               for i in np.flatnonzero(offending)]
    return dict(spectral_false_rejects=int(np.count_nonzero(false_reject)),
                spectral_false_upper_accepts=int(np.count_nonzero(false_upper_accept)),
                spectral_lower_bound_violations=int(np.count_nonzero(lower_excess)),
                spectral_upper_bound_violations=int(np.count_nonzero(upper_excess)),
                spectral_max_absolute_bound_violation=float(np.max(excess, initial=0.0)),
                spectral_max_scale_normalized_bound_violation=float(np.max(normalized_excess, initial=0.0)),
                bound_width_median=float(np.median(widths)) if len(widths) else "",
                bound_width_p95=float(np.percentile(widths, 95)) if len(widths) else "",
                spectral_audit_failures=json.dumps(details, separators=(",", ":")))


SPECTRAL_RESULTS = []
RUN_SIZES = {}
largest_factor_error = 0.0
for dataset in GRID["datasets"]:
    if dataset not in RUN_DATASETS:
        continue
    for dataset_size in GRID["dataset_sizes"][dataset]:
        print(f"Loading {dataset} ({dataset_size:,} vectors)", flush=True)
        knn_ip, range_ip, keys_for, vectors_for, query_vectors, actual_size = load_index(dataset, dataset_size)
        RUN_SIZES[dataset, dataset_size] = actual_size
        for query in GRID["queries"]:
            q = query_vectors[query]
            for C in GRID["C_values"]:
                record = GRID["matrices"][(query, C)]
                print(f"Q{record['query_id']:03} {query!r}, C={C}: preparing matrix", flush=True)
                A = np.array(np.load(record["matrix"], mmap_mode="r"), dtype=np.float64, copy=True)
                original_prep_start = time.perf_counter_ns()
                factor = calculate_scaling_factor(np.linalg.eigh(A)[0])
                original_filter_and_refine_preparation_time = (time.perf_counter_ns() - original_prep_start) / 1_000_000

                spectral_prep_start = time.perf_counter_ns()
                eigenvalues, eigenvectors = np.linalg.eigh(A)
                reconstruction_error = float(np.linalg.norm(
                    A - (eigenvectors * eigenvalues) @ eigenvectors.T, ord="fro"))
                orthogonality_error = float(np.linalg.norm(
                    eigenvectors.T @ eigenvectors - np.eye(len(eigenvalues)), ord="fro"))
                if eigenvalues[0] <= reconstruction_error:
                    raise ValueError(f"No positive spectral lower bound: {record['folder']}")
                spectral_factor = calculate_scaling_factor(eigenvalues)
                spectral_filter_and_refine_preparation_time = (time.perf_counter_ns() - spectral_prep_start) / 1_000_000
                if not np.isclose(factor, spectral_factor, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"Preparation methods disagree on scaling factor: {record['folder']}")
                error = abs(factor - record["factor"])
                if not np.isclose(factor, record["factor"], rtol=1e-9, atol=1e-10):
                    raise ValueError(f"Calculated scaling factor differs from metadata: {record['folder']}")
                largest_factor_error = max(largest_factor_error, error)

                for k in GRID["k_values"]:
                    result = filter_refine_ip(q, A, k, factor,
                                              knn_ip, range_ip, keys_for, vectors_for)
                    for s, h in GRID["ritz_pairs"]:
                        spectral = spectral_refine(result["normalized_q"], A, result, eigenvalues, eigenvectors,
                                                  reconstruction_error, orthogonality_error, s, h)
                        audit = audit_spectral_bounds(result, spectral, eigenvalues)
                        if (spectral["bound_accepted"] + spectral["bound_rejected"] +
                                spectral["full_refinements"] != result["candidates"]):
                            raise AssertionError(f"Candidate counts do not partition: {query}, {C}, {k}, {(s, h)}")
                        same_refined_ids = spectral["refined_ids"] == result["refined_ids"]
                        original_ids = set(result["refined_ids"])
                        spectral_ids = set(spectral["refined_ids"])
                        shared_ids = len(original_ids & spectral_ids)
                        SPECTRAL_RESULTS.append(dict(
                            query=query, C=C, dataset=dataset, dataset_size=actual_size,
                            k=k, spectral_bounds=f"({s}, {h})", scaling_factor=factor,
                            rM=result["r_M"], rE=result["r_E"],
                            candidates=result["candidates"],
                            original_refined=len(result["refined_ids"]),
                            spectral_refined=len(spectral["refined_ids"]),
                            same_refined_ids=same_refined_ids,
                            original_refined_ids_if_mismatch=json.dumps(result["refined_ids"]) if not same_refined_ids else "",
                            spectral_refined_ids_if_mismatch=json.dumps(spectral["refined_ids"]) if not same_refined_ids else "",
                            reference_IDs_missing=len(original_ids - spectral_ids),
                            reference_IDs_added=len(spectral_ids - original_ids),
                            original_spectral_recall=shared_ids / len(original_ids) if original_ids else "",
                            original_spectral_precision=shared_ids / len(spectral_ids) if spectral_ids else "",
                            spectral_full_refinements=spectral["full_refinements"],
                            spectral_bound_accepted=spectral["bound_accepted"],
                            spectral_bound_rejected=spectral["bound_rejected"],
                            **audit,
                            faiss_knn_query_time=result["faiss_knn_query_time"],
                            faiss_range_query_time=result["faiss_range_query_time"],
                            stored_vector_lookup_time=result["stored_vector_lookup_time"],
                            original_filter_and_refine_preparation_time=original_filter_and_refine_preparation_time,
                            spectral_filter_and_refine_preparation_time=spectral_filter_and_refine_preparation_time,
                            original_filter_and_refine_time=result["original_filter_and_refine_time"],
                            spectral_filter_and_refine_time=spectral["time_ms"]))
                    recent = SPECTRAL_RESULTS[-len(GRID["ritz_pairs"]):]
                    issues = sum(bool(not row["same_refined_ids"] or row["spectral_false_rejects"] or
                                      row["spectral_false_upper_accepts"] or row["spectral_lower_bound_violations"] or
                                      row["spectral_upper_bound_violations"]) for row in recent)
                    print(f"  k={k}: {result['candidates']} candidates, "
                          f"{len(result['refined_ids'])} original refined, "
                          f"{len(recent)} spectral bounds, {issues} rows with audit issues", flush=True)

CSV_COLUMNS = ("query", "C", "dataset", "dataset_size", "k", "spectral_bounds",
               "scaling_factor", "rM", "rE", "candidates", "original_refined",
               "spectral_refined", "same_refined_ids",
               "original_refined_ids_if_mismatch", "spectral_refined_ids_if_mismatch",
               "reference_IDs_missing", "reference_IDs_added", "original_spectral_recall",
               "original_spectral_precision", "spectral_full_refinements",
               "spectral_bound_accepted", "spectral_bound_rejected",
               "spectral_false_rejects", "spectral_false_upper_accepts",
               "spectral_lower_bound_violations", "spectral_upper_bound_violations",
               "spectral_max_absolute_bound_violation",
               "spectral_max_scale_normalized_bound_violation",
               "bound_width_median", "bound_width_p95", "spectral_audit_failures",
               "faiss_knn_query_time", "faiss_range_query_time",
               "stored_vector_lookup_time",
               "original_filter_and_refine_preparation_time",
               "spectral_filter_and_refine_preparation_time",
               "original_filter_and_refine_time", "spectral_filter_and_refine_time")
for dataset in RUN_DATASETS:
    for dataset_size in GRID["dataset_sizes"][dataset]:
        actual_size = RUN_SIZES[dataset, dataset_size]
        for k in GRID["k_values"]:
            rows = [row for row in SPECTRAL_RESULTS if (row["dataset"], row["dataset_size"], row["k"])
                    == (dataset, actual_size, k)]
            expected = len(GRID["matrices"]) * len(GRID["ritz_pairs"])
            if len(rows) != expected or len({(r["query"], r["C"], r["spectral_bounds"]) for r in rows}) != expected:
                raise ValueError(f"Expected {expected} query–C–bounds results for {dataset}, {actual_size}, k={k}")
            with (RESULTS_DIR / f"{dataset}_{actual_size}_k{k}_spectral.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(f"Wrote {len(rows)} rows: {dataset}_{actual_size}_k{k}_spectral.csv", flush=True)
print(f"Validated {len(GRID['matrices'])} calculated scaling factors; "
      f"largest difference from saved values: {largest_factor_error:.3g}")
print(f"Compared {len(SPECTRAL_RESULTS)} dense/spectral refinements across "
      f"{', '.join(RUN_DATASETS)}; CSVs in {RESULTS_DIR}")
print(f"=== Spectral run completed {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)
