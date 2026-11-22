"""Section 6 query adjustment on persistent LAION AutoFaiss IP indices."""

import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hpc_common as experiment

SHARED = HERE.parents[1] / "shared"
RESULTS_DIR = Path(os.environ.get(
    "ANON_RESULTS_DIR", HERE.parents[3] / "results/query_adjusted_top_k/HPC_LAION"
)).expanduser().resolve()
RUN_LOG = experiment.start_log(RESULTS_DIR, "LAION")
SIZE = int(os.environ.get("ANON_LAION_SIZES", "100000000"))
if SIZE not in (100_000_000, 200_000_000, 400_000_000):
    raise ValueError("ANON_LAION_SIZES must select one of 100M, 200M, 400M")
MATRIX_START = int(os.environ.get("ANON_MATRIX_START", "1"))
MATRIX_END = int(os.environ.get("ANON_MATRIX_END", "400"))
BLOCK_SIZES = tuple(int(value.strip()) for value in os.environ.get(
    "ANON_CACHE_BLOCK_SIZES", ",".join(map(str, experiment.CACHE_BLOCK_SIZES_TO_TEST))
).split(","))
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


def load_index(dataset_size):
    """Build or reuse the IP index; read the same prepared shard rows for scores."""
    if dataset_size != SIZE:
        raise ValueError(f"Unexpected LAION size: {dataset_size}")
    import faiss
    from autofaiss import build_index
    threads = int(os.environ.get("FAISS_THREADS", "8"))
    faiss.omp_set_num_threads(threads)
    print(f"FAISS OpenMP max threads: {faiss.omp_get_max_threads()}; "
          f"MKL={os.environ.get('MKL_NUM_THREADS', 'unset')}; "
          f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}", flush=True)

    subset, shards, ends = laion_subset(dataset_size)
    index_path = laion_index_path(dataset_size)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(str(index_path) + ".manifest.json")
    identity = dict(
        subset_manifest_sha256=hashlib.sha256((subset / "manifest.json").read_bytes()).hexdigest(),
        dataset_size=dataset_size, metric="ip", parameters=AUTOFAISS_PARAMS)
    built_here = not index_path.exists()
    if built_here and os.environ.get("ANON_REQUIRE_EXISTING_INDEX") == "1":
        raise FileNotFoundError(f"Continuation requires the existing LAION index: {index_path}")
    if built_here:
        print(f"Building persistent AutoFaiss IP index: {index_path}", flush=True)
        index, _ = build_index(
            embeddings=str(subset), index_path=str(index_path),
            index_infos_path=str(index_path) + ".json", metric_type="ip",
            max_index_memory_usage=AUTOFAISS_PARAMS["max_index_memory_usage"],
            current_memory_available=AUTOFAISS_PARAMS["current_memory_available"],
            max_index_query_time_ms=AUTOFAISS_PARAMS["max_index_query_time_ms"],
            min_nearest_neighbors_to_retrieve=AUTOFAISS_PARAMS["min_nearest_neighbors_to_retrieve"],
            use_gpu=False, save_on_disk=True, nb_cores=threads)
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
        raise ValueError(f"LAION index dimension, count, or metric differs: {index_path}")
    if built_here:
        manifest_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(f"LAION index ready: {index.ntotal:,} vectors, IP metric", flush=True)

    def q32(q):
        return np.ascontiguousarray(np.asarray(q, dtype=np.float32).reshape(1, -1))

    def knn_ip(q, k):
        query = q32(q)
        query /= np.linalg.norm(query)
        scores, ids = index.search(query, k)
        if ids[0, -1] < 0:
            raise ValueError(f"LAION index returned fewer than {k} neighbours")
        return float(scores[0, -1])

    def range_ip(center, cutoff):
        # Aq is deliberately unnormalized; its magnitude belongs in the cutoff.
        lims, _, ids = index.range_search(q32(center), cutoff)
        return lims, ids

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

    def source_blocks(block_size):
        start = 0
        for shard in shards:
            for offset in range(0, len(shard), block_size):
                yield start + offset, shard[offset:offset + block_size]
            start += len(shard)
        if start != dataset_size:
            raise ValueError(f"Prepared LAION shards contain {start:,}, expected {dataset_size:,}")

    return (knn_ip, range_ip, vectors_for, source_blocks, dataset_size,
            sum(shard.nbytes for shard in shards))


if __name__ == "__main__":
    experiment.run_experiment(
        "LAION", SIZE, RESULTS_DIR, load_index,
        HERE.parent / "clip_text_extractor.py",
        block_sizes=BLOCK_SIZES, matrix_start=MATRIX_START, matrix_end=MATRIX_END)
