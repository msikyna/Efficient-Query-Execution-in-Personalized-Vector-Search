"""Run the notebook's original and eigenvalue-clipped refiners without Jupyter.

Profimedia uses the existing IP index for search and the stored source vectors
for refinement. Its image-ID mapping aligns source vectors with FAISS row IDs.
The existing Profimedia index is searched without rebuilding it.
A test mode restricts search to the source vectors in the first .txt files.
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
                     os.environ.get("ANON_RUN_DATASETS", "Profimedia").split(",") if name.strip())
RESULTS_DIR = Path(os.environ.get(
    "ANON_RESULTS_DIR", HERE.parents[3] / "results" / "eigenvalue_clipping" /
    "HPC_Profimedia"
)).expanduser().resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_LOG = (RESULTS_DIR / "output_log.txt").open("a", buffering=1)
sys.stdout = sys.stderr = RUN_LOG
os.dup2(RUN_LOG.fileno(), 1)
os.dup2(RUN_LOG.fileno(), 2)
print(f"\n=== Eigenvalue clipping Profimedia run started {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)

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

DATASETS = ("Profimedia", "Mock")
DATASET_SIZES = {
    "Profimedia": (20_000_000,),
    "Mock": (10_000,),
}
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

import csv
import time

if RUN_DATASETS != ("Profimedia",):
    raise ValueError("The Profimedia runner requires ANON_RUN_DATASETS=Profimedia")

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


def load_profimedia_vectors(count, dimension):
    """Load source vectors in FAISS ID order, compacting selected test files."""
    if not PROFIMEDIA_IDS.is_file() or not PROFIMEDIA_VECTORS.is_dir():
        raise FileNotFoundError(
            f"Need the matching ID mapping {PROFIMEDIA_IDS} and vector directory {PROFIMEDIA_VECTORS}"
        )
    names = np.load(PROFIMEDIA_IDS, allow_pickle=True)
    image_names = names  # retain FAISS-ID lookup when test vectors are compacted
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
    return vectors, selected_ids, image_names


def load_index(dataset, dataset_size):
    """Use the existing IP index and raw source vectors aligned to FAISS IDs."""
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
        stored_vectors, selected_ids, image_names = load_profimedia_vectors(index.ntotal, index.d)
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

        return knn_ip, range_ip, keys_for, vectors_for, QUERY_VECTORS, image_names, (
            len(selected_ids) if selected_ids is not None else dataset_size
        )

# 6.1. Feedback labels and ranking metrics

import csv
from datetime import datetime

QUALITY_CUTOFFS = (1, 5, 10, 20)
QUALITY_FIELDS = tuple(f"{family}_at_{cutoff}"
                       for family in ("precision", "recall", "f1", "ndcg", "ap", "rr")
                       for cutoff in QUALITY_CUTOFFS)
QUALITY_REFERENCE = Path(os.environ.get(
    "ANON_QUALITY_REFERENCE", HERE.parents[3] / "results/matrix_analysis/matrix_retrieval_quality.csv"
)).expanduser().resolve()
def event_time(event):
    return datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).replace(tzinfo=None)


def ranking_names(results):
    if not isinstance(results, list) or len(results) < max(QUALITY_CUTOFFS):
        raise ValueError("Retrieval quality requires at least 20 results")
    names = [item["image_name"] for item in results]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(names) != len(set(names)):
        raise ValueError("Missing or duplicate image name in a result ranking")
    return names


def explicit_names(event, field):
    items = (event.get("user_feedback") or {}).get(field, [])
    if not isinstance(items, list):
        raise ValueError(f"Invalid {field} feedback")
    names = set()
    for item in items:
        name = item.get("image_name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing image name in {field} feedback")
        names.add(name)
    return names

def latest_explicit_positives(events):
    """Use the latest unambiguous sign for each image, as in matrix_scaling_analysis."""
    signs = {}
    for event in events:
        positive = explicit_names(event, "selected_positives")
        negative = explicit_names(event, "selected_negatives")
        both = positive & negative
        for name in both:
            signs.pop(name, None)
        signs.update({name: 1 for name in positive - both})
        signs.update({name: -1 for name in negative - both})
    return {name for name, sign in signs.items() if sign == 1}


def binary_retrieval_metrics(ranking, relevant):
    """Match matrix_scaling_analysis at every cutoff present in the ranking."""
    if not relevant:
        raise ValueError("Metrics need at least one positive")
    metrics = {}
    for cutoff in QUALITY_CUTOFFS:
        if len(ranking) < cutoff:
            continue
        relevance = [int(name in relevant) for name in ranking[:cutoff]]
        hits = sum(relevance)
        precision = hits / cutoff
        recall = hits / len(relevant)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        discounts = [1 / math.log2(rank + 1) for rank in range(1, cutoff + 1)]
        dcg = sum(hit * discount for hit, discount in zip(relevance, discounts))
        idcg = sum(discounts[:min(len(relevant), cutoff)])
        running_hits = 0
        ap_numerator = 0.0
        for rank, hit in enumerate(relevance, 1):
            running_hits += hit
            if hit:
                ap_numerator += running_hits / rank
        metrics.update({
            f"precision_at_{cutoff}": precision,
            f"recall_at_{cutoff}": recall,
            f"f1_at_{cutoff}": f1,
            f"ndcg_at_{cutoff}": min(1.0, max(0.0, dcg / idcg)),
            f"ap_at_{cutoff}": ap_numerator / len(relevant),
            f"rr_at_{cutoff}": next((1 / rank for rank, hit in enumerate(relevance, 1) if hit), 0.0),
        })
    return metrics


with QUALITY_REFERENCE.open(newline="") as file:
    quality_reference = {(row["query"].strip().casefold(), float(row["C"])): row
                         for row in csv.DictReader(file)}
if len(quality_reference) != 400:
    raise ValueError("Expected the previous experiment's 400 quality rows")

# Include earlier feedback in the same session when the selected matrix folder
# starts after learning has already begun. The previous analysis uses this rule.
account_feedback = {}
for account in {record["folder"].split("/")[0] for record in MATRICES}:
    events = []
    for path in (ROOT / account).glob("matrix_*/feedback_log.json"):
        events.extend((path.parent, event) for event in json.loads(path.read_text()))
    account_feedback[account] = events

quality_context = {}
for record in MATRICES:
    key = (record["query"].strip().casefold(), record["C"])
    reference = quality_reference[key]
    folder = ROOT / record["folder"]
    account = folder.parent.name
    if (reference["account"] != account or reference["matrix"] != folder.name or
        reference["query_id"] != f"Q{record['query_id']:03d}"):
        raise ValueError(f"Previous quality row identifies a different matrix: {folder}")
    feedback = json.loads((folder / "feedback_log.json").read_text())
    sessions = json.loads((folder / "queries.json").read_text())
    baseline_time = datetime.fromisoformat(reference["baseline_timestamp"].replace("Z", "+00:00")).replace(tzinfo=None)
    first_time = event_time(feedback[0])
    inherited = sorted((event for source, event in account_feedback[account]
                        if source != folder
                        and event.get("session_id") == feedback[0].get("session_id")
                        and event.get("query_text", "").strip().casefold() == key[0]
                        and (event.get("model_params") or {}).get("C") == record["C"]
                        and baseline_time < event_time(event) < first_time), key=event_time)
    relevant = latest_explicit_positives(inherited + feedback)
    matching = [event for event in sessions
                if event.get("query_text", "").strip().casefold() == key[0]]
    last_ranking = max(matching, key=event_time)
    if (last_ranking["timestamp"] != reference["learned_timestamp"] or
        last_ranking.get("feedback_search_id") != feedback[-1].get("feedback_search_id") or
        int(reference["feedback_rounds"]) != len(inherited + feedback) or
        int(reference["positive_count"]) != len(relevant)):
        raise ValueError(f"Feedback or final ranking differs from previous analysis: {folder}")
    original = binary_retrieval_metrics(ranking_names(last_ranking["results"]), relevant)
    for field in QUALITY_FIELDS:
        if not math.isclose(original[field], float(reference[f"learned_{field}"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Original {field} differs from previous analysis: {folder}")
    quality_context[key] = (relevant, original)
print(f"Validated all {len(quality_context)} original rankings and 24 metrics against matrix_scaling_analysis")
# 6.2. Original versus eigenvalue-clipped filter and refine

import csv
import time
from bisect import bisect_right, insort
from contextlib import ExitStack

if any(dataset not in GRID["datasets"] for dataset in RUN_DATASETS):
    raise ValueError("Section 6 supports only Profimedia and Mock")
def mahalanobis_distances(q, keys, values, A):
    delta = values - q
    distances = np.sqrt(np.sum(np.dot(delta, A) * delta, axis=1))
    return dict(zip(keys, distances))


def filter_refine_ip(q, A, k, factor, knn_ip, range_ip, keys_for, vectors_for):
    """Paper's kNN filter-and-refine steps, using a normalized IP index."""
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


def ranking_quality(prefix, result, k, image_names, relevant):
    """Score the returned passing candidates after sorting, without timing this step."""
    if image_names is None:
        return {f"{prefix}_{field}": "" for field in QUALITY_FIELDS} | {
            f"{prefix}_quality_status": "not_applicable_mock",
            f"{prefix}_quality_result_count": "",
        }
    selected = top_k_ids(result, k)
    names = [str(image_names[int(image_id)]) for image_id in selected]
    if len(names) != len(set(names)):
        raise ValueError("The refined ranking contains duplicate image names")
    metrics = binary_retrieval_metrics(names, relevant)
    status = "all_cutoffs" if len(names) >= max(QUALITY_CUTOFFS) else "partial_cutoffs"
    return {f"{prefix}_{field}": metrics.get(field, "") for field in QUALITY_FIELDS} | {
        f"{prefix}_quality_status": status,
        f"{prefix}_quality_result_count": len(names),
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

for dataset in GRID["datasets"]:
    if dataset not in RUN_DATASETS:
        continue
    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    for dataset_size in GRID["dataset_sizes"][dataset]:
        knn_ip, range_ip, keys_for, vectors_for, query_vectors, image_names, actual_size = load_index(dataset, dataset_size)
        with ExitStack() as files:
            writers = {}
            for k in GRID["k_values"]:
                path = results_dir / f"{dataset}_{actual_size}_k{k}_eigenvalue_clipping.csv"
                file = files.enter_context(path.open("w", newline=""))
                writers[k] = csv.DictWriter(file, fieldnames=[name.format(k=k) for name in CSV_COLUMNS],
                                            lineterminator="\n")
                writers[k].writeheader()

            rows_per_k = 0
            largest_factor_error = 0.0
            quality_mismatches = []
            for query_number, query in enumerate(GRID["queries"], 1):
                q = query_vectors[query]
                for C in GRID["C_values"]:
                    record = GRID["matrices"][(query, C)]
                    relevant, previous_metrics = quality_context[(query.casefold(), C)]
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

                    # Run the unmodified matrix once per k, before any clipping.
                    original = {}
                    original_results = {}
                    for k in GRID["k_values"]:
                        result = filter_refine_ip(q, A, k, factor,
                                                  knn_ip, range_ip, keys_for, vectors_for)
                        original_results[k] = result
                        quality = ranking_quality("original", result, k, image_names, relevant)
                        differing = []
                        if image_names is not None and k == 100:
                            differing = [field for field in QUALITY_FIELDS
                                         if quality[f"original_{field}"] == "" or
                                         not math.isclose(quality[f"original_{field}"],
                                                          previous_metrics[field], rel_tol=0, abs_tol=1e-12)]
                            if differing:
                                quality_mismatches.append((query, C, differing))
                        original[k] = {**measured_columns("original", factor, result),
                                       **quality,
                                       "original_quality_matches_previous":
                                           not differing if image_names is not None and k == 100 else "",
                                       "original_quality_differing_fields": ";".join(differing)}

                    for setting in GRID["clipping_settings"]:
                        method, low, high, x, y, z = setting
                        clipping_start = time.perf_counter_ns()
                        clipped_A, clipped_values = clipped_metric_matrix(
                            symmetric_A, eigenvalues, eigenvectors, original_mean, setting)
                        # Full standalone preparation charges the shared eigendecomposition once.
                        clipping_time = eigendecomposition_time + (time.perf_counter_ns() - clipping_start) / 1_000_000
                        clipped_factor = scaling_factor_from_eigenvalues(clipped_values)
                        clipped_min_eigenvalue = float(np.min(clipped_values))
                        clipped_max_eigenvalue = float(np.max(clipped_values))
                        clipped_condition_number = clipped_max_eigenvalue / clipped_min_eigenvalue
                        fraction_changed = float(np.count_nonzero(clipped_values != eigenvalues) / len(eigenvalues))
                        fraction_floored = float(np.mean(eigenvalues < low * original_mean)) if method == "relative_interval" else ""
                        fraction_capped = float(np.mean(eigenvalues > high * original_mean)) if method == "relative_interval" else ""
                        # A is the symmetric metric that was diagonalized; orthogonal
                        # eigenvectors preserve the Frobenius norm of B - A.
                        relative_change = float(np.linalg.norm(
                            clipped_values - eigenvalues) / original_frobenius)

                        for k in GRID["k_values"]:
                            clipped_result = filter_refine_ip(
                                q, clipped_A, k, clipped_factor,
                                knn_ip, range_ip, keys_for, vectors_for)
                            writers[k].writerow({
                                "query": query, "C": C, "dataset": dataset,
                                "dataset_size": actual_size, "k": k,
                                "clipping_method": method, "clip_lower": low,
                                "clip_upper": high, "original_mean_eigenvalue": original_mean,
                                "smallest_count": x,
                                "largest_count": y, "change_percent": z,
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
                                **ranking_quality("clipped", clipped_result, k, image_names, relevant),
                            })
                        rows_per_k += 1
                    print(f"{dataset} {actual_size:,}: Q{record['query_id']:03d}, C={C}: "
                          f"{len(GRID['clipping_settings'])} settings complete", flush=True)
            expected = len(GRID["matrices"]) * len(GRID["clipping_settings"])
            if rows_per_k != expected:
                raise ValueError(f"Expected {expected} rows per k, wrote {rows_per_k}")
        print(f"{dataset} {actual_size:,}: {rows_per_k} paired settings per k; "
              f"largest baseline scaling-factor difference: {largest_factor_error:.3g}; "
              f"CSVs under {results_dir}")
        if image_names is not None and 100 in GRID["k_values"]:
            print(f"Original k=100 quality agrees with previous analysis for "
                  f"{len(GRID['matrices']) - len(quality_mismatches)}/{len(GRID['matrices'])} matrices")
            if quality_mismatches:
                print("Quality mismatches:", quality_mismatches[:10])
print(f"=== Eigenvalue clipping Profimedia run completed {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)
