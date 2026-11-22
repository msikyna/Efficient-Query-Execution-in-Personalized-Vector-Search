"""Run the notebook's original and spectral refiners without Jupyter.

Profimedia uses the existing IP index for search and the stored source vectors
for refinement. Its image-ID mapping aligns source vectors with FAISS row IDs.
The default run is Mock; set ANON_RUN_DATASETS=Profimedia on HPC.
LAION still needs its index loader.
"""

# 1. Select the 400 learned matrices

import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / "shared"
RUN_DATASETS = tuple(name.strip() for name in
                     os.environ.get("ANON_RUN_DATASETS", "Mock").split(",") if name.strip())
RESULTS_DIR = Path(os.environ.get(
    "ANON_RESULTS_DIR", HERE.parents[3] / "results" / "spectral_interval_filtering" /
    ("Mock" if RUN_DATASETS == ("Mock",) else "HPC_Profimedia")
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

DATASETS = ("Profimedia", "LAION", "Mock")
DATASET_SIZES = {
    "Profimedia": (20_000_000,),
    "LAION": (100_000_000, 200_000_000, 400_000_000),
    "Mock": (10_000,),
}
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

if not RUN_DATASETS or any(name not in DATASETS for name in RUN_DATASETS):
    raise ValueError(f"ANON_RUN_DATASETS must contain names from {DATASETS}")
BOUND_WIDTH_EPSILON = 1e-12  # Fixed squared-score reporting floor; not a bound tolerance.
CLIP_CACHE = Path(os.environ.get(
    "ANON_CLIP_CACHE", SHARED / "query_embeddings/clip_query_vectors_vit_l14_single.npz"
)).expanduser().resolve()
PROFIMEDIA_INDEX = Path(os.environ.get(
    "ANON_PROFIMEDIA_INDEX",
    SHARED / "index" / (
        "Profimedia_AutofaissIP_21000000_current_memory_available-128G_"
        "max_index_memory_usage-8G_max_index_query_time_ms-0.1_"
        "min_nearest_neighbors_to_retrieve-10.faiss"
    ),
)).expanduser().resolve()
PROFIMEDIA_IDS = Path(os.environ.get(
    "ANON_PROFIMEDIA_IDS", SHARED / "index" / "21000000_ids.npy"
)).expanduser().resolve()
PROFIMEDIA_VECTORS = Path(os.environ.get(
    "ANON_PROFIMEDIA_VECTORS",
    "/path/to/experiment_data/dataset/vectors",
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
if TEST_RUN == "1":
    print(f"Test mode: {', '.join(TEST_FILES)}; nprobe={TEST_NPROBE}", flush=True)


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


def load_profimedia_vectors(count, dimension):
    """Load source vectors in FAISS ID order, compacting selected test files."""
    if not PROFIMEDIA_IDS.is_file() or not PROFIMEDIA_VECTORS.is_dir():
        raise FileNotFoundError(
            f"Need the matching ID mapping {PROFIMEDIA_IDS} and vector directory {PROFIMEDIA_VECTORS}"
        )
    names = np.load(PROFIMEDIA_IDS, allow_pickle=True)
    if names.shape != (count,):
        raise ValueError(f"ID mapping has {len(names):,} names, but index has {count:,} rows")
    if TEST_RUN == "1":
        files = [PROFIMEDIA_VECTORS / name for name in TEST_FILES]
        missing_files = [str(file) for file in files if not file.is_file()]
        if missing_files:
            raise FileNotFoundError(f"Missing test vector files: {missing_files}")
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
                # Same folder/name convention as HPC's dataset_loader.py.
                image_name = f"{file.stem}/{image_line[1:].strip()}"
                row = positions.get(image_name)
                if row is None:
                    extra += 1  # The source collection may contain more images than this index.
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
        raise ValueError(f"Storage is missing {len(names) - int(seen.sum()):,} indexed vectors, including {missing}")
    print(f"Aligned {len(names):,} stored vectors with FAISS IDs; ignored {extra:,} other vectors", flush=True)
    return vectors, selected_ids


def load_index(dataset, dataset_size):
    """Supply IP kNN, IP range, key/vector lookup, and query vectors."""
    if dataset == "Profimedia":
        import faiss
        faiss.omp_set_num_threads(int(os.environ.get("FAISS_THREADS", "1")))
        print(f"FAISS OpenMP max threads: {faiss.omp_get_max_threads()}; "
              f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', 'unset')}; "
              f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}", flush=True)
        if dataset_size != 20_000_000 or not PROFIMEDIA_INDEX.is_file():
            raise FileNotFoundError(f"Expected the existing Profimedia IP index at {PROFIMEDIA_INDEX}")
        index = faiss.read_index(str(PROFIMEDIA_INDEX))
        if (index.d != 768 or index.metric_type != faiss.METRIC_INNER_PRODUCT or
            index.ntotal != 19_569_280):
            raise ValueError("Profimedia index dimension, metric, or vector count differs from the downloaded file")
        print(f"Loaded existing Profimedia IP index: {index.ntotal:,} vectors", flush=True)
        load_start = time.perf_counter()
        stored_vectors, selected_ids = load_profimedia_vectors(index.ntotal, index.d)
        print(f"Stored-vector loading took {time.perf_counter() - load_start:.1f} s", flush=True)
        params = None
        if selected_ids is not None:
            if len(selected_ids) < max(K_VALUES):
                raise ValueError(f"Only {len(selected_ids)} selected vectors; need at least {max(K_VALUES)}")
            ivf = faiss.extract_index_ivf(index)
            params = faiss.SearchParametersIVF(
                nprobe=min(TEST_NPROBE, ivf.nlist), sel=faiss.IDSelectorBatch(selected_ids)
            )
            print(f"TEST RUN: {len(selected_ids):,} indexed vectors from {', '.join(TEST_FILES)}; "
                  f"nprobe={params.nprobe} (full-run nprobe={ivf.nprobe})", flush=True)

        def q32(q):
            q = np.asarray(q, dtype=np.float32).reshape(-1)
            return (q / float(np.linalg.norm(q))).reshape(1, -1)

        def knn_ip(q, k):
            scores, ids = index.search(q32(q), k, params=params) if params else index.search(q32(q), k)
            if ids[0, -1] < 0:
                raise ValueError(f"Profimedia index returned fewer than {k} neighbours; "
                                 "increase ANON_TEST_NPROBE or ANON_TEST_FILE_COUNT")
            return float(scores[0, -1])

        def range_ip(q, cutoff):
            return (index.range_search(q32(q), cutoff, params=params) if params else
                    index.range_search(q32(q), cutoff))

        def keys_for(ids):
            return ids.tolist()

        def vectors_for(ids):
            ids = np.ascontiguousarray(ids, dtype=np.int64)
            if selected_ids is None:
                if np.any((ids < 0) | (ids >= len(stored_vectors))):
                    raise ValueError("FAISS returned an ID outside the stored vector array")
                return stored_vectors[ids]
            positions = np.searchsorted(selected_ids, ids)
            if (np.any(positions >= len(selected_ids)) or
                np.any(selected_ids[positions] != ids)):
                raise ValueError("FAISS returned an ID outside the selected test files")
            return stored_vectors[positions]

        return knn_ip, range_ip, keys_for, vectors_for, QUERY_VECTORS, (
            len(selected_ids) if selected_ids is not None else dataset_size
        )

    if dataset != "Mock":
        raise NotImplementedError(f"Provide the {dataset} IP index, vectors, and query embeddings")
    rng = np.random.default_rng(20261018)
    queries = np.asarray([QUERY_VECTORS[text] for text in GRID["queries"]], dtype=np.float64)
    vectors = np.repeat(queries, dataset_size // len(queries), axis=0)
    vectors += 0.01 * rng.normal(size=vectors.shape)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    cached_scores = {}

    def scores(q):
        key = q.tobytes()
        if key not in cached_scores:
            cached_scores[key] = vectors @ q
        return cached_scores[key]

    def knn_ip(q, k):
        return float(np.partition(scores(q), -k)[-k])

    def range_ip(q, cutoff):
        ids = np.flatnonzero(scores(q) >= cutoff)
        return np.array([0, len(ids)]), scores(q)[ids], ids

    def keys_for(ids):
        return ids.tolist()

    def vectors_for(ids):
        return vectors[ids]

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
