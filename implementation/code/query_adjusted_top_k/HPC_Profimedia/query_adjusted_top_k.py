"""Section 6 query adjustment on the existing Profimedia IP index and raw vectors."""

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
    "ANON_RESULTS_DIR", HERE.parents[3] / "results/query_adjusted_top_k/HPC_Profimedia"
)).expanduser().resolve()
RUN_LOG = experiment.start_log(RESULTS_DIR, "Profimedia")
PROFIMEDIA_INDEX = Path(os.environ.get(
    "ANON_PROFIMEDIA_INDEX", SHARED / "index" / (
        "Profimedia_AutofaissIP_21000000_current_memory_available-128G_"
        "max_index_memory_usage-8G_max_index_query_time_ms-0.1_"
        "min_nearest_neighbors_to_retrieve-10.faiss"
    )
)).expanduser().resolve()
PROFIMEDIA_IDS = Path(os.environ.get(
    "ANON_PROFIMEDIA_IDS", SHARED / "index/21000000_ids.npy"
)).expanduser().resolve()
PROFIMEDIA_VECTORS = Path(os.environ.get(
    "ANON_PROFIMEDIA_VECTORS",
    "/path/to/experiment_data/dataset/vectors"
)).expanduser().resolve()
TEST_RUN = os.environ.get("ANON_TEST_RUN", "0")
if TEST_RUN not in ("0", "1"):
    raise ValueError("ANON_TEST_RUN must be 0 or 1")
TEST_FILE_COUNT = int(os.environ.get("ANON_TEST_FILE_COUNT", "10"))
if not 1 <= TEST_FILE_COUNT <= 999:
    raise ValueError("ANON_TEST_FILE_COUNT must be between 1 and 999")
TEST_FILES = tuple(f"{i:03d}.txt" for i in range(1, TEST_FILE_COUNT + 1))
TEST_NPROBE = int(os.environ.get("ANON_TEST_NPROBE", "256"))
if TEST_NPROBE < 1:
    raise ValueError("ANON_TEST_NPROBE must be positive")


def load_profimedia_vectors(count, dimension):
    """Load stored source vectors in FAISS ID order, compacting only test-mode IDs."""
    if not PROFIMEDIA_IDS.is_file() or not PROFIMEDIA_VECTORS.is_dir():
        raise FileNotFoundError(
            f"Need ID mapping {PROFIMEDIA_IDS} and vector directory {PROFIMEDIA_VECTORS}")
    names = np.load(PROFIMEDIA_IDS, allow_pickle=True)
    if names.shape != (count,):
        raise ValueError(f"ID mapping has {len(names):,} names, index has {count:,} rows")
    if TEST_RUN == "1":
        files = [PROFIMEDIA_VECTORS / name for name in TEST_FILES]
        missing = [str(file) for file in files if not file.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing test vector files: {missing}")
        stems = {file.stem for file in files}
        positions, selected_ids, selected_names = {}, [], []
        for row, name in enumerate(names):
            name = str(name)
            if name.partition("/")[0] in stems:
                if name in positions:
                    raise ValueError(f"Duplicate image name in ID mapping: {name}")
                positions[name] = len(selected_ids)
                selected_ids.append(row)
                selected_names.append(name)
        if not selected_ids:
            raise ValueError(f"No index IDs match test files {TEST_FILES}")
        selected_ids = np.asarray(selected_ids, dtype=np.int64)
        names = selected_names
    else:
        positions = {str(name): i for i, name in enumerate(names)}
        if len(positions) != count:
            raise ValueError("ID mapping contains duplicate image names")
        files = sorted(PROFIMEDIA_VECTORS.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No vector .txt files in {PROFIMEDIA_VECTORS}")
        selected_ids = None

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
    return vectors, selected_ids


def load_index(dataset_size):
    """Search the existing IP index and score the matching stored source vectors."""
    import faiss
    faiss.omp_set_num_threads(int(os.environ.get("FAISS_THREADS", "1")))
    print(f"FAISS OpenMP max threads: {faiss.omp_get_max_threads()}; "
          f"MKL={os.environ.get('MKL_NUM_THREADS', 'unset')}; "
          f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}", flush=True)
    if dataset_size != 20_000_000 or not PROFIMEDIA_INDEX.is_file():
        raise FileNotFoundError(f"Expected existing Profimedia IP index at {PROFIMEDIA_INDEX}")
    index = faiss.read_index(str(PROFIMEDIA_INDEX))
    if (index.d != 768 or index.metric_type != faiss.METRIC_INNER_PRODUCT or
        index.ntotal != 19_569_280):
        raise ValueError("Profimedia index dimension, metric, or count differs")
    print(f"Loaded existing Profimedia IP index: {index.ntotal:,} vectors", flush=True)
    start = time.perf_counter()
    vectors, selected_ids = load_profimedia_vectors(index.ntotal, index.d)
    print(f"Stored-vector loading took {time.perf_counter() - start:.1f} s", flush=True)
    params = None
    if selected_ids is not None:
        ivf = faiss.extract_index_ivf(index)
        params = faiss.SearchParametersIVF(
            nprobe=min(TEST_NPROBE, ivf.nlist), sel=faiss.IDSelectorBatch(selected_ids))
        print(f"TEST RUN: {len(selected_ids):,} indexed vectors from "
              f"{', '.join(TEST_FILES)}; nprobe={params.nprobe}", flush=True)

    def q32(q):
        return np.ascontiguousarray(np.asarray(q, dtype=np.float32).reshape(1, -1))

    def knn_ip(q, k):
        query = q32(q)
        query /= np.linalg.norm(query)
        scores, ids = (index.search(query, k, params=params) if params else
                       index.search(query, k))
        if ids[0, -1] < 0:
            raise ValueError(f"Profimedia index returned fewer than {k} neighbours")
        return float(scores[0, -1])

    def range_ip(center, cutoff):
        # Aq must stay unnormalized; its magnitude is part of the adjusted cutoff.
        lims, _, ids = (index.range_search(q32(center), cutoff, params=params) if params else
                        index.range_search(q32(center), cutoff))
        if selected_ids is not None:
            local = np.searchsorted(selected_ids, ids)
            if (np.any(local >= len(selected_ids)) or
                np.any(selected_ids[local] != ids)):
                raise ValueError("FAISS returned an ID outside the selected test files")
            ids = local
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
        block_sizes=(experiment.CACHE_BLOCK_SIZES_TO_TEST
                     if os.environ.get("ANON_RUN_KIND") == "full_8cpu"
                     else (experiment.CACHE_BLOCK_SIZE,)),
        test_run=TEST_RUN == "1")
