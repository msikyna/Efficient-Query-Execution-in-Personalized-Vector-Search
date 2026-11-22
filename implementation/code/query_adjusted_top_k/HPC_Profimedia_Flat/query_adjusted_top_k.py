"""Section 6 query adjustment on a persistent Profimedia FlatIP index and raw vectors."""

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hpc_common as experiment

SHARED = HERE.parents[1] / "shared"
RESULTS_DIR = Path(os.environ.get(
    "ANON_RESULTS_DIR", HERE.parents[3] / "results/query_adjusted_top_k/HPC_Profimedia_Flat"
)).expanduser().resolve()
RUN_LOG = experiment.start_log(RESULTS_DIR, "Profimedia FlatIP")
PROFIMEDIA_INDEX = Path(os.environ.get(
    "ANON_PROFIMEDIA_FLAT_INDEX",
    "/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss"
)).expanduser().resolve()
PROFIMEDIA_COUNT = 19_569_280
PROFIMEDIA_DIMENSION = 768
FLAT_BUILD_BLOCK_SIZE = 4096
CACHE_BLOCK_SIZE = 4096
PROFIMEDIA_IDS = Path(os.environ.get(
    "ANON_PROFIMEDIA_IDS", SHARED / "index/21000000_ids.npy"
)).expanduser().resolve()
PROFIMEDIA_VECTORS = Path(os.environ.get(
    "ANON_PROFIMEDIA_VECTORS",
    "/path/to/experiment_data/dataset/vectors"
)).expanduser().resolve()
TEST_RUN = os.environ.get("ANON_TEST_RUN", "0")
if TEST_RUN != "0":
    raise ValueError("This FlatIP runner supports only the full 8-CPU Profimedia experiment")


def load_profimedia_vectors(count, dimension):
    """Load stored source vectors in FAISS ID order."""
    if not PROFIMEDIA_IDS.is_file():
        raise FileNotFoundError(f"Profimedia ID map not found: {PROFIMEDIA_IDS}")
    if not PROFIMEDIA_VECTORS.is_dir():
        raise FileNotFoundError(f"Profimedia vector directory not found: {PROFIMEDIA_VECTORS}")
    names = np.load(PROFIMEDIA_IDS, allow_pickle=True)
    if names.shape != (count,):
        raise ValueError(f"ID mapping has {len(names):,} names, index has {count:,} rows")
    positions = {str(name): i for i, name in enumerate(names)}
    if len(positions) != count:
        raise ValueError("ID mapping contains duplicate image names")
    files = sorted(PROFIMEDIA_VECTORS.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No vector .txt files in {PROFIMEDIA_VECTORS}")

    vectors = np.empty((len(names), dimension), dtype=np.float64)
    seen = np.zeros(len(names), dtype=bool)
    extra = 0
    for file in files:
        matched = 0
        with file.open() as source:
            while image_line := source.readline():
                vector_line = source.readline()
                if not image_line.startswith("#") or not vector_line:
                    raise ValueError(f"Expected an image line and vector line in {file}")
                image_name = f"{file.stem}/{image_line[1:].strip()}"
                row = positions.get(image_name)
                if row is None:
                    extra += 1
                    continue
                if seen[row]:
                    raise ValueError(f"Duplicate stored vector for {image_name}")
                vector = np.fromstring(vector_line, sep=",", dtype=np.float64)
                if vector.size != dimension or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid {dimension}D vector for {image_name}")
                vectors[row] = vector
                seen[row] = True
                matched += 1
        print(f"Loaded {matched:,} indexed vectors from {file.name}", flush=True)
    if not seen.all():
        missing = [str(names[i]) for i in np.flatnonzero(~seen)[:5]]
        raise ValueError(f"Storage lacks {len(names) - int(seen.sum()):,} indexed vectors, "
                         f"including {missing}")
    print(f"Aligned {len(names):,} stored vectors with FAISS IDs; "
          f"ignored {extra:,} other vectors", flush=True)
    return vectors


def load_index(dataset_size):
    """Build FlatIP once if needed, then search it with the stored source vectors."""
    import faiss
    faiss.omp_set_num_threads(int(os.environ.get("FAISS_THREADS", "1")))
    print(f"FAISS OpenMP max threads: {faiss.omp_get_max_threads()}; "
          f"MKL={os.environ.get('MKL_NUM_THREADS', 'unset')}; "
          f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}", flush=True)
    if dataset_size != 20_000_000:
        raise ValueError(f"Expected the Profimedia 20M configuration, got {dataset_size:,}")
    reused = PROFIMEDIA_INDEX.is_file()
    if reused:
        start = time.perf_counter()
        index = faiss.read_index(str(PROFIMEDIA_INDEX))
        if not isinstance(index, faiss.IndexFlatIP):
            raise TypeError(f"Expected a FAISS IndexFlatIP, got {type(index).__name__}")
        if (index.d != PROFIMEDIA_DIMENSION or
            index.metric_type != faiss.METRIC_INNER_PRODUCT or
            index.ntotal != PROFIMEDIA_COUNT):
            raise ValueError("Saved Profimedia FlatIP index dimension, metric, or count differs")
        print(f"Reused Profimedia FlatIP index from {PROFIMEDIA_INDEX}: "
              f"{index.ntotal:,} vectors, loaded in {time.perf_counter() - start:.1f} s",
              flush=True)
    start = time.perf_counter()
    vectors = load_profimedia_vectors(PROFIMEDIA_COUNT, PROFIMEDIA_DIMENSION)
    print(f"Stored-vector loading took {time.perf_counter() - start:.1f} s", flush=True)
    sample_ids = np.linspace(0, PROFIMEDIA_COUNT - 1, 9, dtype=np.int64)
    if not reused:
        print(f"FlatIP index not found at {PROFIMEDIA_INDEX}; building it once from "
              f"the ID-aligned source vectors", flush=True)
        index = faiss.IndexFlatIP(PROFIMEDIA_DIMENSION)
    start = time.perf_counter()
    largest_norm_error = 0.0
    for first in range(0, PROFIMEDIA_COUNT, FLAT_BUILD_BLOCK_SIZE):
        end = min(first + FLAT_BUILD_BLOCK_SIZE, PROFIMEDIA_COUNT)
        block = vectors[first:end]
        norm_error = np.abs(np.sqrt(np.einsum("ij,ij->i", block, block)) - 1.0)
        largest_norm_error = max(largest_norm_error, float(norm_error.max()))
        if np.any(norm_error > 1e-3):
            row = first + int(np.flatnonzero(norm_error > 1e-3)[0])
            raise ValueError(f"Stored Profimedia vector {row} is not unit length")
        if not reused:
            index.add(np.ascontiguousarray(block, dtype=np.float32))
            if end % 1_000_000 < FLAT_BUILD_BLOCK_SIZE or end == PROFIMEDIA_COUNT:
                print(f"  Added {end:,}/{PROFIMEDIA_COUNT:,} vectors to FlatIP", flush=True)
    print(f"Validated all source-vector norms (maximum deviation {largest_norm_error:.3g}); "
          f"{'vector addition' if not reused else 'norm scan'} took "
          f"{time.perf_counter() - start:.1f} s", flush=True)
    if (not isinstance(index, faiss.IndexFlatIP) or
        index.d != PROFIMEDIA_DIMENSION or
        index.metric_type != faiss.METRIC_INNER_PRODUCT or
        index.ntotal != PROFIMEDIA_COUNT):
        raise ValueError("Profimedia FlatIP index dimension, metric, or count differs")
    # Scalar caches use stored vectors, while FAISS returns row IDs. Verify they align.
    for row in sample_ids:
        indexed = index.reconstruct(int(row))
        if not np.allclose(indexed, vectors[row], rtol=1e-5, atol=1e-6):
            raise ValueError(f"FlatIP row {row} differs from the stored vector in ID-map order")
    print(f"Verified {len(sample_ids)} FlatIP rows against stored vectors", flush=True)
    if not reused:
        PROFIMEDIA_INDEX.parent.mkdir(parents=True, exist_ok=True)
        temporary = PROFIMEDIA_INDEX.with_name(
            f".{PROFIMEDIA_INDEX.name}.{os.getpid()}.tmp")
        try:
            start = time.perf_counter()
            faiss.write_index(index, str(temporary))
            os.replace(temporary, PROFIMEDIA_INDEX)
            print(f"Saved FlatIP index to {PROFIMEDIA_INDEX} in "
                  f"{time.perf_counter() - start:.1f} s", flush=True)
        finally:
            temporary.unlink(missing_ok=True)

    def q32(q):
        return np.ascontiguousarray(np.asarray(q, dtype=np.float32).reshape(1, -1))

    def knn_ip(q, k):
        query = q32(q)
        query /= np.linalg.norm(query)
        scores, ids = index.search(query, k)
        if ids[0, -1] < 0:
            raise ValueError(f"Profimedia index returned fewer than {k} neighbours")
        return float(scores[0, -1])

    def range_ip(center, cutoff):
        # Aq must stay unnormalized; its magnitude is part of the adjusted cutoff.
        lims, _, ids = index.range_search(q32(center), cutoff)
        return lims, ids

    def vectors_for(ids):
        ids = np.asarray(ids, dtype=np.int64)
        if np.any((ids < 0) | (ids >= len(vectors))):
            raise ValueError("FAISS returned an ID outside the stored vector array")
        return vectors[ids]

    def source_blocks(block_size):
        for start in range(0, len(vectors), block_size):
            yield start, vectors[start:start + block_size]

    return knn_ip, range_ip, vectors_for, source_blocks, len(vectors), vectors.nbytes


if __name__ == "__main__":
    experiment.run_experiment(
        "Profimedia", 20_000_000, RESULTS_DIR, load_index,
        HERE.parent / "clip_text_extractor.py",
        block_sizes=(CACHE_BLOCK_SIZE,), compare_direct=False)
