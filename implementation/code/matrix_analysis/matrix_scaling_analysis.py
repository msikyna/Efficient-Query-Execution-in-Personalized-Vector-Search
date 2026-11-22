"""Explore query histories, final intents, scaling factors, and retrieval quality.

This file is also the source for the self-contained notebook with the same name.
JSON sidecars provide the measurements, and collection_state.json provides the
final learning intent for each query. Each selected .npy file is checked for
its header, shape, dtype, and expected payload size.
"""

# %% Imports and paths
from collections import defaultdict
from datetime import datetime, timezone
from html import escape
import ast
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, median, pstdev
import struct


def find_matrix_root():
    """Work when launched from the notebook folder or the repository root."""
    candidates = [
        Path.cwd() / "implementation/code/shared/matrices/user_matrices",
        Path.cwd() / "shared/matrices/user_matrices",
        Path.cwd().parent / "shared/matrices/user_matrices",
    ]
    if "__file__" in globals():
        candidates.insert(0, Path(__file__).resolve().parent.parent / "shared/matrices/user_matrices")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find shared/matrices/user_matrices. Run from the repository root, "
        "implementation/code, or implementation/code/matrix_analysis."
    )


MATRIX_ROOT = find_matrix_root()
RESULTS_DIR = MATRIX_ROOT.parents[4] / "results/matrix_analysis"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = RESULTS_DIR / "matrix_scaling_report.html"
QUALITY_CSV_PATH = RESULTS_DIR / "matrix_retrieval_quality.csv"
MATRIX_MANIFEST_PATH = MATRIX_ROOT.parent / "matrix_manifest.json"
MATRIX_LINKS_PATH = MATRIX_ROOT.parent / "matrix_links.md"
QUERY_GUIDE_PATH = MATRIX_ROOT.parents[3] / "QUERY_DRAFT.md"
COLLECTION_STATE_PATH = MATRIX_ROOT.parents[3] / "collection_state.json"


# %% Read all numbered matrix folders
def matrix_number(path):
    match = re.fullmatch(r"matrix_(\d+)", path.name)
    return int(match.group(1)) if match else None


def load_json(path, missing):
    if not path.is_file():
        return missing
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def flatten_metrics(values, prefix=""):
    """Keep each nested performance metric as its full dotted field name."""
    flattened = {}
    for name, value in values.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict):
            flattened.update(flatten_metrics(value, key))
        else:
            flattened[key] = value
    return flattened


def validate_matrix_file(path, dimension):
    """Check a saved NumPy matrix header, shape, dtype, and payload size."""
    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError(f"Invalid matrix dimension in metadata for {path}")
    with path.open("rb") as handle:
        version = handle.read(8)
        if version[:6] != b"\x93NUMPY" or version[6:8] not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
            raise ValueError(f"Invalid NumPy matrix header: {path}")
        length_size = 2 if version[6] == 1 else 4
        header_size = struct.unpack("<H" if length_size == 2 else "<I", handle.read(length_size))[0]
        header = ast.literal_eval(handle.read(header_size).decode("utf-8" if version[6] == 3 else "latin1"))
        if header.get("shape") != (dimension, dimension):
            raise ValueError(f"Unexpected matrix shape in {path}: {header.get('shape')}")
        dtype = header.get("descr")
        match = re.fullmatch(r"[<>=|]f(4|8)", dtype) if isinstance(dtype, str) else None
        if not match:
            raise ValueError(f"Unexpected matrix dtype in {path}: {dtype}")
        expected_bytes = handle.tell() + dimension * dimension * int(match.group(1))
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Incomplete or oversized matrix data in {path}")


matrix_dirs = sorted(
    (p for p in MATRIX_ROOT.glob("*/matrix_*") if p.is_dir() and matrix_number(p) is not None),
    key=lambda p: (p.parent.name.casefold(), matrix_number(p)),
)
rows = []
feedback_rows = []
for folder in matrix_dirs:
    metadata = load_json(folder / "matrix_metadata.json", {})
    events = load_json(folder / "queries.json", [])
    feedback_log = load_json(folder / "feedback_log.json", [])
    if not isinstance(metadata, dict) or not isinstance(events, list) or not isinstance(feedback_log, list):
        raise ValueError(f"Unexpected JSON structure in {folder}")

    query_texts = sorted(
        {
            event["query_text"].strip()
            for event in events
            if isinstance(event, dict)
            and isinstance(event.get("query_text"), str)
            and event["query_text"].strip()
        },
        key=str.casefold,
    )
    sf = metadata.get("scaling_factor")
    if isinstance(sf, bool) or not isinstance(sf, (int, float)) or not math.isfinite(sf):
        sf = None

    model_params = metadata.get("model_params") or {}
    last_feedback = feedback_log[-1] if feedback_log and isinstance(feedback_log[-1], dict) else {}
    rows.append(
        {
            "account": folder.parent.name,
            "matrix": folder.name,
            "matrix_number": matrix_number(folder),
            "query": last_feedback.get("query_text") or (query_texts[0] if len(query_texts) == 1 else None),
            "queries": query_texts,
            "scaling_factor": sf,
            "C": model_params.get("C"),
            "updated_at": metadata.get("updated_at"),
            "matrix_file_exists": (folder / "matrix.npy").is_file(),
            "matrix_path": folder / "matrix.npy",
            "dimension": metadata.get("dimension"),
            "last_feedback_C": (last_feedback.get("model_params") or {}).get("C"),
            "last_feedback_sf": last_feedback.get("scaling_factor_after"),
            "query_events": len(events),
            "feedback_events": len(feedback_log),
            "text_events": sum(e.get("query_type") == "text" for e in events if isinstance(e, dict)),
            "image_events": sum(e.get("query_type") == "image" for e in events if isinstance(e, dict)),
        }
    )
    # Read all logged events so the final round of each matrix folder can be
    # selected; summaries use only final rounds of selected snapshots.
    for event_number, event in enumerate(feedback_log, 1):
        if not isinstance(event, dict):
            raise ValueError(f"Unexpected feedback event in {folder}")
        performance_metrics = event.get("performance_metrics") or {}
        if not isinstance(performance_metrics, dict):
            raise ValueError(f"Unexpected performance_metrics in {folder}")
        event_model_params = event.get("model_params") or {}
        if not isinstance(event_model_params, dict):
            raise ValueError(f"Unexpected model_params in {folder}")
        feedback_rows.append(
            {
                "query": event.get("query_text") or (query_texts[0] if len(query_texts) == 1 else None),
                "account": folder.parent.name,
                "matrix": folder.name,
                "matrix_number": matrix_number(folder),
                "event_number": event_number,
                "timestamp": event.get("timestamp"),
                "sf_after": event.get("scaling_factor_after"),
                "C": event_model_params.get("C"),
                "matrix_C": model_params.get("C"),
                "metrics": flatten_metrics(performance_metrics),
            }
        )

if not rows:
    raise ValueError(f"No numbered matrix folders found in {MATRIX_ROOT}")


# %% Exploratory summary
query_terms = sorted({text for row in rows for text in row["queries"]}, key=str.casefold)


def load_final_intents(path, query_names):
    """Match each saved query to the final learning intent in the collection record."""
    state = load_json(path, None)
    if not isinstance(state, dict) or not isinstance(state.get("queries"), list):
        raise ValueError(f"Missing query collection record: {path}")
    intents = {}
    for query in state["queries"]:
        if not isinstance(query, dict):
            raise ValueError(f"Invalid query record in {path}")
        name, intent = query.get("text"), query.get("chosen_intent")
        if not isinstance(name, str) or not name.strip() or not isinstance(intent, str) or not intent.strip():
            raise ValueError(f"Missing query name or final intent in {path}: {query.get('id')}")
        key = name.strip().casefold()
        if key in intents:
            raise ValueError(f"Duplicate query in {path}: {name}")
        intents[key] = {"id": query.get("id"), "account": query.get("username"), "intent": intent.strip()}
    expected = {name.casefold() for name in query_names}
    if set(intents) != expected:
        raise ValueError(f"Collection intents do not match saved queries: missing {expected - set(intents)}, extra {set(intents) - expected}")
    return intents


final_intents = load_final_intents(COLLECTION_STATE_PATH, query_terms)


def has_numeric_scaling_factor(event):
    value = event["sf_after"]
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def metadata_time(row):
    """Use the snapshot update time, not the filesystem copy time."""
    value = row["updated_at"]
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


# Preserve the user's earlier choice of the measured matrix_6 for this pair.
# Later C=0.4 folders are SF=1.0 snapshots without refinement timing.
SNAPSHOT_OVERRIDES = {
    ("striking portrait", 0.4): ("performance_experiment_striking_portrait", "matrix_6"),
}

canonical_by_query_c = {}
eligible_rows = []
valid_snapshot_count = 0
for row in rows:
    c_value = row["C"]
    if not (
        isinstance(row["query"], str) and row["query"].strip()
        and isinstance(c_value, (int, float)) and not isinstance(c_value, bool) and math.isfinite(c_value)
        and row["scaling_factor"] is not None and metadata_time(row) is not None
        and row["matrix_file_exists"] and row["feedback_events"] > 0
        and c_value == row["last_feedback_C"]
        and row["scaling_factor"] == row["last_feedback_sf"]
    ):
        continue
    eligible_rows.append(row)
    valid_snapshot_count += 1
    key = (row["query"].strip().casefold(), c_value)
    current = canonical_by_query_c.get(key)
    if current is None or (metadata_time(row), row["matrix_number"], row["account"]) > (
        metadata_time(current), current["matrix_number"], current["account"]
    ):
        canonical_by_query_c[key] = row

for key, (account, matrix) in SNAPSHOT_OVERRIDES.items():
    matches = [
        row for row in eligible_rows
        if (row["query"].strip().casefold(), row["C"]) == key
        and (row["account"], row["matrix"]) == (account, matrix)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one valid snapshot for override {key}: {account}/{matrix}")
    canonical_by_query_c[key] = matches[0]

canonical_rows = sorted(
    canonical_by_query_c.values(), key=lambda row: (row["query"].casefold(), row["C"])
)
expected_cs = (0.008, 0.04, 0.12, 0.4, 0.9)
expected_pairs = {(query.casefold(), c_value) for query in query_terms for c_value in expected_cs}
actual_pairs = set(canonical_by_query_c)
missing_pairs = sorted(expected_pairs - actual_pairs)
extra_pairs = sorted(actual_pairs - expected_pairs)
if len(query_terms) != 80 or len(canonical_rows) != 400 or missing_pairs or extra_pairs:
    raise ValueError(
        f"Expected 80 queries × 5 C values = 400 saved matrices; found {len(query_terms)} queries "
        f"and {len(canonical_rows)} pairs. Missing: {missing_pairs}; extra: {extra_pairs}"
    )
if len({(row["account"], row["matrix"]) for row in canonical_rows}) != 400:
    raise ValueError("A saved matrix folder was selected for more than one query–C pair")
for row in canonical_rows:
    validate_matrix_file(row["matrix_path"], row["dimension"])

last_feedback_by_folder = {
    (event["account"], event["matrix"]): event
    for event in feedback_rows
}
canonical_feedback_rows = [
    last_feedback_by_folder[(row["account"], row["matrix"])] for row in canonical_rows
]
if any(not has_numeric_scaling_factor(event) for event in canonical_feedback_rows):
    raise ValueError("A selected matrix has no numeric final feedback scaling factor")

sf_values = [row["scaling_factor"] for row in canonical_rows]
scaling_feedback_rows = canonical_feedback_rows
feedback_sf_values = [event["sf_after"] for event in scaling_feedback_rows]
metric_names = list(dict.fromkeys(name for event in canonical_feedback_rows for name in event["metrics"]))
by_c = defaultdict(list)
feedback_by_c = defaultdict(list)
for event in scaling_feedback_rows:
    by_c[event["C"]].append(event["sf_after"])
for event in canonical_feedback_rows:
    feedback_by_c[event["C"]].append(event)
c_mismatches = [event for event in canonical_feedback_rows if event["C"] != event["matrix_C"]]
queries_with_feedback_sf = {event["query"].strip().casefold() for event in scaling_feedback_rows}
queries_without_feedback_sf = [
    query for query in query_terms
    if query.casefold() not in queries_with_feedback_sf
]

summary = {
    "queries": len(query_terms),
    "accounts": len({row["account"] for row in rows}),
    "matrix_folders": len(rows),
    "canonical_matrices": len(canonical_rows),
    "superseded_matrices": valid_snapshot_count - len(canonical_rows),
    "incomplete_matrices": len(rows) - valid_snapshot_count,
    "scaling_factors": len(sf_values),
    "query_events": sum(row["query_events"] for row in rows),
    "scaling_feedback_events": len(scaling_feedback_rows),
    "performance_metric_fields": len(metric_names),
    "minimum": min(sf_values) if sf_values else None,
    "median": median(sf_values) if sf_values else None,
    "mean": mean(sf_values) if sf_values else None,
    "maximum": max(sf_values) if sf_values else None,
    "at_least_two": sum(sf >= 2 for sf in sf_values),
}

print(f"Source: {MATRIX_ROOT}")
print(f"Queries used ({summary['queries']}): {', '.join(query_terms)}")
print(
    f"Matrix folders: {summary['matrix_folders']}; report matrices: {summary['canonical_matrices']}; "
    f"superseded: {summary['superseded_matrices']}; incomplete: {summary['incomplete_matrices']}"
)
print(
    f"Retained-matrix scaling factor: min {summary['minimum']:.6f}, median {summary['median']:.6f}, "
    f"mean {summary['mean']:.6f}, max {summary['maximum']:.6f}"
)
print(
    f"Retained final feedback rounds: {summary['scaling_feedback_events']}; "
    f"performance metric fields: {summary['performance_metric_fields']}"
)
print(
    f"Scaling factor distribution: {len(feedback_sf_values)} selected final values; "
    f"{len(queries_without_feedback_sf)} "
    f"{'query' if len(queries_without_feedback_sf) == 1 else 'queries'} without a numeric value"
)
print("Scaling factor and performance summaries use the same selected matrix snapshots")


# %% Build the standalone HTML report
def e(value):
    return escape(str(value), quote=True)


def fmt_sf(value, digits=None):
    if value is None:
        return "Unavailable"
    return repr(value) if digits is None else f"{value:.{digits}f}"


def percentile(values, percentage):
    """Linear interpolation between sorted observations (NumPy's default method)."""
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * percentage / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


# The six definitions and cutoffs follow prior_work/shared_matrix_evaluation.py,
# binary_retrieval_metrics. The comparison uses the unlearned inner-product
# ranking, logged by the API as cosine distance with dot-product mode.
QUALITY_CUTOFFS = (1, 5, 10, 20)
QUALITY_FAMILIES = {
    "precision": "Precision", "recall": "Recall", "f1": "F1",
    "ndcg": "nDCG", "ap": "AP", "rr": "RR",
}
QUALITY_FIELDS = [
    (f"{family}_at_{cutoff}", f"{label}@{cutoff}")
    for family, label in QUALITY_FAMILIES.items() for cutoff in QUALITY_CUTOFFS
]


def quality_ranking(event, folder):
    results = event.get("results")
    if not isinstance(results, list) or len(results) < max(QUALITY_CUTOFFS):
        raise ValueError(f"Fewer than 20 logged results in {folder}")
    names = []
    for result in results:
        name = result.get("image_name") if isinstance(result, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing image name in {folder}")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"Repeated image in a logged ranking in {folder}")
    return names


def explicit_names(feedback, field, folder):
    items = (feedback.get("user_feedback") or {}).get(field, [])
    if not isinstance(items, list):
        raise ValueError(f"Invalid {field} in {folder}")
    names = set()
    for item in items:
        name = item.get("image_name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing image name in {field} in {folder}")
        names.add(name)
    return names


def latest_explicit_positives(feedback_log, folder):
    """Most recent unambiguous explicit sign wins, as in the group experiment."""
    state = {}
    conflicts = 0
    for event in feedback_log:
        positives = explicit_names(event, "selected_positives", folder)
        negatives = explicit_names(event, "selected_negatives", folder)
        both = positives & negatives
        conflicts += len(both)
        for name in both:
            state.pop(name, None)
        for name in positives - both:
            state[name] = 1
        for name in negatives - both:
            state[name] = -1
    return {name for name, sign in state.items() if sign == 1}, conflicts


def binary_retrieval_metrics(ranking, relevant_ids):
    """Paper4's P, R, F1, nDCG, AP and RR at 1, 5, 10 and 20."""
    if not relevant_ids or len(ranking) < max(QUALITY_CUTOFFS):
        raise ValueError("Retrieval quality needs positives and at least 20 results")
    metrics = {}
    for cutoff in QUALITY_CUTOFFS:
        relevance = [int(name in relevant_ids) for name in ranking[:cutoff]]
        hits = sum(relevance)
        precision = hits / cutoff
        recall = hits / len(relevant_ids)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        discounts = [1 / math.log2(rank + 1) for rank in range(1, cutoff + 1)]
        dcg = sum(hit * discount for hit, discount in zip(relevance, discounts))
        idcg = sum(discounts[:min(len(relevant_ids), cutoff)])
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
            f"ap_at_{cutoff}": ap_numerator / len(relevant_ids),
            f"rr_at_{cutoff}": next((1 / rank for rank, hit in enumerate(relevance, 1) if hit), 0.0),
        })
    return metrics


def logged_event_time(event):
    value = event.get("timestamp")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid logged event timestamp: {value}") from error


def is_identity_baseline(event):
    return (
        event.get("distance_metric") == "cosine"
        and event.get("distance_mode") == "dot_product"
        and event.get("scaling_factor") == 1.0
        and event.get("search_pipeline") is None
    )


identity_candidates = defaultdict(list)
for source_row in rows:
    source_folder = source_row["matrix_path"].parent
    for event in load_json(source_folder / "queries.json", []):
        if is_identity_baseline(event) and isinstance(event.get("query_text"), str):
            # Query-only folders can contain the actual first search before a
            # matrix is saved. Use its logged C when metadata is absent.
            source_c = source_row["C"]
            if not isinstance(source_c, (int, float)) or isinstance(source_c, bool):
                source_c = (event.get("model_params") or {}).get("C")
            if not isinstance(source_c, (int, float)) or isinstance(source_c, bool):
                continue
            key = (source_row["account"], event["query_text"].strip().casefold(), source_c)
            identity_candidates[key].append((logged_event_time(event), source_row["matrix"], event))

quality_records = []
quality_conflicts = 0
inherited_baselines = []
baseline_first20_by_query = defaultdict(list)
for row in canonical_rows:
    folder = row["matrix_path"].parent
    query_log = load_json(folder / "queries.json", [])
    feedback_log = load_json(folder / "feedback_log.json", [])
    last_feedback = feedback_log[-1]
    query_key = row["query"].strip().casefold()
    first_feedback_time = logged_event_time(feedback_log[0])
    baseline_candidates = [
        candidate for candidate in identity_candidates[(row["account"], query_key, row["C"])]
        if candidate[0] < first_feedback_time
    ]
    same_folder = [candidate for candidate in baseline_candidates if candidate[1] == row["matrix"]]
    usable_baselines = same_folder or baseline_candidates
    if not usable_baselines:
        raise ValueError(f"No preceding logged identity baseline for {folder}")
    # Compare the first unlearned search in this learning run with its last ranking.
    baseline_time, baseline_folder_name, baseline_query = min(usable_baselines, key=lambda item: item[0])
    if baseline_folder_name != row["matrix"]:
        inherited_baselines.append((row["query"], row["C"], row["matrix"], baseline_folder_name))

    query_rankings = [
        event for event in query_log
        if isinstance(event, dict)
        and event.get("query_text", "").strip().casefold() == query_key
    ]
    if not query_rankings:
        raise ValueError(f"No logged query ranking for {folder}")
    last_ranking = max(query_rankings, key=logged_event_time)
    if not (
        last_ranking.get("distance_metric") == "mahalanobis"
        and (last_ranking.get("model_params") or {}).get("C") == row["C"]
        and last_ranking.get("feedback_search_id") == last_feedback.get("feedback_search_id")
        and last_ranking.get("scaling_factor") == row["scaling_factor"]
        and logged_event_time(last_ranking) > logged_event_time(last_feedback)
    ):
        raise ValueError(f"Last logged ranking does not match selected matrix metadata: {folder}")
    evaluation_feedback = list(feedback_log)
    if baseline_folder_name != row["matrix"]:
        # A run may pass through a query-only folder and then another saved
        # folder before the selected final matrix. Collect all intervening
        # feedback from that same session, not just feedback in the baseline folder.
        inherited_rounds = []
        for source_row in rows:
            if source_row["account"] != row["account"] or source_row["matrix"] == row["matrix"]:
                continue
            for event in load_json(source_row["matrix_path"].parent / "feedback_log.json", []):
                if (
                    event.get("session_id") == feedback_log[0].get("session_id")
                    and event.get("query_text", "").strip().casefold() == query_key
                    and (event.get("model_params") or {}).get("C") == row["C"]
                    and baseline_time < logged_event_time(event) < first_feedback_time
                ):
                    inherited_rounds.append(event)
        inherited_rounds.sort(key=logged_event_time)
        evaluation_feedback = inherited_rounds + evaluation_feedback
    relevant, conflicts = latest_explicit_positives(evaluation_feedback, folder)
    if not relevant:
        raise ValueError(f"No final explicit-positive image for {folder}")
    quality_conflicts += conflicts
    baseline_ranking = quality_ranking(baseline_query, folder)
    baseline_first20_by_query[query_key].append(tuple(
        (result["image_name"], float(result["distance"]))
        for result in baseline_query["results"][:20]
    ))
    learned_ranking = quality_ranking(last_ranking, folder)
    baseline_metrics = binary_retrieval_metrics(baseline_ranking, relevant)
    learned_metrics = binary_retrieval_metrics(learned_ranking, relevant)
    quality_records.append({
        "query_id": final_intents[query_key]["id"],
        "query": row["query"], "account": row["account"], "C": row["C"],
        "matrix": row["matrix"], "baseline_matrix": baseline_folder_name,
        "baseline_logged_C": (baseline_query.get("model_params") or {}).get("C"),
        "baseline_timestamp": baseline_query["timestamp"],
        "learned_timestamp": last_ranking["timestamp"],
        "positive_count": len(relevant), "feedback_rounds": len(evaluation_feedback),
        "feedback_C_sequence": tuple(
            (event.get("model_params") or {}).get("C") for event in evaluation_feedback
        ),
        "baseline_result_count": len(baseline_ranking),
        "learned_result_count": len(learned_ranking),
        "baseline": baseline_metrics, "learned": learned_metrics,
    })

if len(quality_records) != 400:
    raise ValueError("Expected 400 evaluable query–C pairs")

# A requested older snapshot must drive every measure for its query–C pair,
# including the identity baseline, final ranking, and final feedback metrics.
for key, (account, matrix) in SNAPSHOT_OVERRIDES.items():
    selected = canonical_by_query_c[key]
    matched_quality = [
        record for record in quality_records
        if (record["query"].strip().casefold(), record["C"]) == key
    ]
    if (
        (selected["account"], selected["matrix"]) != (account, matrix)
        or len(matched_quality) != 1
        or (matched_quality[0]["account"], matched_quality[0]["matrix"], matched_quality[0]["baseline_matrix"])
        != (account, matrix, matrix)
    ):
        raise ValueError(f"Snapshot override was not used throughout for {key}: {account}/{matrix}")

quality_by_query = defaultdict(list)
for record in quality_records:
    quality_by_query[record["query_id"]].append(record)
if len(quality_by_query) != 80 or any(len(group) != 5 for group in quality_by_query.values()):
    raise ValueError("Retrieval-quality observations must cover 80 queries at all five C values")

def same_first20_with_distances(first, other):
    return all(
        first_name == other_name
        and math.isclose(first_distance, other_distance, rel_tol=0, abs_tol=1e-10)
        for (first_name, first_distance), (other_name, other_distance) in zip(first, other)
    )


baseline_unchanged_query_count = sum(
    all(same_first20_with_distances(rankings[0], ranking) for ranking in rankings[1:])
    for rankings in baseline_first20_by_query.values()
)
baseline_ndcg_varied_query_count = sum(
    max(record["baseline"]["ndcg_at_20"] for record in group)
    - min(record["baseline"]["ndcg_at_20"] for record in group) > 1e-12
    for group in quality_by_query.values()
)

quality_aggregates = []
for field, label in QUALITY_FIELDS:
    for scope in (None, *expected_cs):
        selected = [record for record in quality_records if scope is None or record["C"] == scope]
        baseline_values = [record["baseline"][field] for record in selected]
        learned_values = [record["learned"][field] for record in selected]
        deltas = [learned - baseline for baseline, learned in zip(baseline_values, learned_values)]
        quality_aggregates.append({
            "field": field, "label": label, "C": scope, "n": len(selected),
            "baseline_mean": mean(baseline_values),
            "learned_mean": mean(learned_values),
            "delta_mean": mean(deltas), "delta_median": median(deltas),
            "delta_p25": percentile(deltas, 25), "delta_p75": percentile(deltas, 75),
            "improved": sum(delta > 1e-12 for delta in deltas),
            "tied": sum(abs(delta) <= 1e-12 for delta in deltas),
            "worsened": sum(delta < -1e-12 for delta in deltas),
        })

print(
    f"Retrieval quality: {len(quality_records)} logged baseline/rerank pairs; "
    f"{sum(record['baseline_matrix'] != record['matrix'] for record in quality_records)} inherited baseline; "
    f"{sum(record['baseline_logged_C'] != record['C'] for record in quality_records)} baseline C mismatches; "
    f"{quality_conflicts} same-round label conflicts in the 400-pair source audit"
)


def metric_unit(name):
    if name.endswith("_ms"):
        return "ms"
    if name.startswith("num_"):
        return "count"
    if name.startswith("range_"):
        return "embedding distance"
    return "as logged"


SOURCE_COMMIT = "e3e5bf42d47d8b0256190e72ecf3d375e7d798e7"
SOURCE_BASE = f"https://github.com/msikyna/Interactive-Personalised-Image-Search/blob/{SOURCE_COMMIT}"
FIELD_DEFINITIONS = {
    "feedback_processing_matrix_save_ms": (
        "Sum of feedback lookup/preparation, example-vector fetch, scaling-factor calculation, and matrix database/cache save. Excludes model-learning calls and the later disk snapshot.",
        "base/feedback/matrix_manager.py", 296,
    ),
    "model_learning_ms": (
        "Time inside metric-learner update calls, summed across the feedback groups. Pair/triplet preparation and vector fetches are outside this timer.",
        "base/feedback/triplet_generator.py", 200,
    ),
    "feedback_processing.feedback_db_ms": (
        "Time from starting the matrix update through feedback lookup/grouping, current-matrix retrieval, and parameter setup. Despite its name, it covers more than database I/O.",
        "base/feedback/matrix_manager.py", 140,
    ),
    "feedback_processing.feedback_vector_fetch_ms": (
        "Sum of timed dataset-vector lookups for positive and negative examples used to make training pairs or triplets.",
        "base/feedback/triplet_generator.py", 17,
    ),
    "feedback_processing.scaling_factor_ms": (
        "Time to calculate the scaling factor from the updated metric matrix.",
        "base/feedback/matrix_manager.py", 270,
    ),
    "feedback_processing.matrix_db_save_ms": (
        "Time to set and save the updated matrix and scaling factor in Django, then refresh the in-process matrix cache. The subsequent disk snapshot is outside this timer.",
        "base/feedback/matrix_manager.py", 283,
    ),
    "total_flow_time_ms": (
        "Sum of measured feedback/save, model learning, CLIP encoding, FAISS kNN, FAISS range, vector reconstruction, and refinement stages. This is not a browser-to-result wall-clock measurement.",
        "base/views.py", 222,
    ),
    "num_results_requested": (
        "Requested number of final search results (k).",
        "base/views.py", 1070,
    ),
    "num_results_candidate_set": (
        "Candidate-set size after the base-distance range search, or its kNN fallback when the range is empty; measured before Mahalanobis refinement.",
        "base/services.py", 1430,
    ),
    "num_results_candidate_set_progressive_filter": (
        "Candidate-set size from the quick/progressive range stage; null when that stage was not used.",
        "base/services.py", 1614,
    ),
    "num_results_candidate_set_full_mahalanobis_filter": (
        "Candidate-set size from the full range stage, before Mahalanobis refinement. Despite the field name, it is not the count passing the Mahalanobis cutoff; null in the quick stage.",
        "base/services.py", 1619,
    ),
    "num_results_refined_set": (
        "Number of final returned results after Mahalanobis scoring, cutoff or fallback, sorting, and top-k truncation.",
        "base/services.py", 1431,
    ),
    "range_r_e": (
        "Expanded candidate-search radius rE = scaling factor × base radius rM × growth factor.",
        "base/services.py", 1259,
    ),
    "range_progressive": (
        "Quick-stage search radius interpolated between rM and rE using quick_radius_ratio; null for the full stage.",
        "base/services.py", 1245,
    ),
    "range_r_m_full": (
        "Base radius rM from the k-th nearest neighbour's Euclidean distance, or the Euclidean equivalent of dot-product similarity. It also serves as the Mahalanobis acceptance cutoff.",
        "base/services.py", 1258,
    ),
    "clip_encode_ms": (
        "Time to encode or re-encode a text query into a CLIP vector for the following search; absent when no text encoding is performed.",
        "base/views.py", 825,
    ),
    "faiss_knn_ms": (
        "Elapsed time for the initial FAISS k-nearest-neighbour search used to establish rM.",
        "base/services.py", 1305,
    ),
    "faiss_range_ms": (
        "Elapsed time for the FAISS range search that retrieves candidates within the selected search radius.",
        "base/services.py", 1328,
    ),
    "reconstruct_ms": (
        "Elapsed time to fetch or reconstruct candidate embedding vectors for the refinement step.",
        "base/services.py", 1393,
    ),
    "refine_ms": (
        "Elapsed time to compute Mahalanobis distances, apply the rM cutoff or fallback, sort, and choose final results.",
        "base/services.py", 1397,
    ),
}


def fmt_stat(value):
    return "—" if value is None else f"{value:,.3f}"


model_cs = sorted({row["C"] for row in canonical_rows})
groups = defaultdict(list)
for row in canonical_rows:
    groups[(row["query"], row["account"])].append(row)

def load_query_guide(path):
    """Read A–E group names and query membership from the experiment guide."""
    if not path.is_file():
        raise FileNotFoundError(f"Query guide is required for group labels: {path}")
    group_names = {}
    query_groups = {}
    current_group = None
    for line in path.read_text(encoding="utf-8").splitlines():
        heading = re.fullmatch(r"## ([A-E])\. (.+)", line)
        if heading:
            current_group = heading.group(1)
            group_names[current_group] = heading.group(2)
            continue
        entry = re.match(r"- Q\d+ `([^`]+)`", line)
        if entry and current_group:
            query_name = entry.group(1).casefold()
            if query_name in query_groups:
                raise ValueError(f"Duplicate query in {path}: {query_name}")
            query_groups[query_name] = current_group
    if set(group_names) != set("ABCDE"):
        raise ValueError(f"Expected groups A–E in {path}; found {sorted(group_names)}")
    return group_names, query_groups


query_group_names, query_groups = load_query_guide(QUERY_GUIDE_PATH)
query_group_key_html = "".join(
    f'<li><strong>{code}:</strong> {e(name)}</li>' for code, name in query_group_names.items()
)


overview_body = []
for (text, account), group in sorted(groups.items(), key=lambda item: (item[0][0].casefold(), item[0][1])):
    by_model_c = {row["C"]: row for row in group}
    intent_record = final_intents[text.casefold()]
    if account != intent_record["account"]:
        raise ValueError(f"Saved matrix account differs from collection record for {text}: {account}")
    group_code = query_groups.get(text.casefold())
    group_description = query_group_names.get(group_code, "Not listed in the query guide")
    cells = []
    for c_value in model_cs:
        row = by_model_c.get(c_value)
        if row is None:
            cells.append('<td class="empty">—</td>')
        elif row["scaling_factor"] is None:
            cells.append('<td class="missing" title="Metadata scaling factor unavailable">Unavailable</td>')
        else:
            cells.append(
                f'<td title="Exact scaling factor: {e(repr(row["scaling_factor"]))}; '
                f'folder: {e(row["account"] + "/" + row["matrix"])}; '
                f'C: {e(row["C"])}">{e(fmt_sf(row["scaling_factor"], 4))}</td>'
            )
    overview_body.append(
        f'<tr data-search-text="{e(" ".join((text, account, intent_record["id"], intent_record["intent"])).casefold())}" data-query-name="{e(text.casefold())}" '
        f'data-query-group="{e(group_code or "Z")}" data-account="{e(account.casefold())}">'
        f'<th scope="row"><span class="query-id">{e(intent_record["id"])}</span> {e(text)}</th>'
        f'<td><span class="query-group" title="{e(group_description)}">{e(group_code or "—")}</span></td>'
        f'<td class="account">{e(account)}</td>'
        f'<td class="intent">{e(intent_record["intent"])}</td>'
        + "".join(cells)
        + f'<td>{len(group)}</td></tr>'
    )

def scaling_stats_row(label, values):
    return (
        f"<tr><th scope='row'>{e(label)}</th><td>{len(values)}</td>"
        f"<td>{mean(values):.4f}</td><td>{median(values):.4f}</td><td>{pstdev(values):.4f}</td>"
        + "".join(f"<td>{percentile(values, p):.4f}</td>" for p in (25, 75, 90, 95))
        + f"<td>{min(values):.4f}</td><td>{max(values):.4f}</td>"
        + f"<td>{sum(value > 2 for value in values)}</td></tr>"
    )


c_rows = [scaling_stats_row("Overall", sf_values)]
c_rows.extend(scaling_stats_row(c_value, values) for c_value, values in sorted(by_c.items()))

ordered_feedback_groups = sorted(
    feedback_by_c.items(), key=lambda item: (item[0] is None, item[0] if item[0] is not None else 0)
)


def numeric_metric_events(events, name):
    """Return selected-matrix final rounds with a finite numeric value."""
    return [
        event for event in events
        if name in event["metrics"]
        and isinstance(event["metrics"][name], (int, float))
        and not isinstance(event["metrics"][name], bool)
        and math.isfinite(event["metrics"][name])
    ]


def distribution_chart(name):
    """Show selected-matrix final values by C, with a box and whiskers."""
    grouped = [(c, numeric_metric_events(events, name)) for c, events in ordered_feedback_groups]
    values = [event["metrics"][name] for _, events in grouped for event in events]
    if not values:
        return '<p class="note">No numeric values were recorded in the feedback logs.</p>'

    minimum, maximum = min(values), max(values)
    logarithmic = minimum > 0 and maximum / minimum >= 30
    transform = math.log10 if logarithmic else float
    low, high = transform(minimum), transform(maximum)
    left, right = 160, 880
    def x_position(value):
        return (left + right) / 2 if low == high else left + (transform(value) - low) * (right - left) / (high - low)

    colors = ["#14677b", "#ad5a35", "#6659a4", "#2c806a", "#95662b", "#697985"]
    svg = []
    row_gap, first_y = 42, 48
    axis_y = first_y + row_gap * len(grouped) + 2
    height = axis_y + 40
    for index, (c_value, events) in enumerate(grouped):
        row_y = first_y + row_gap * index
        group_values = sorted(event["metrics"][name] for event in events)
        label = f"C = {c_value}" if c_value is not None else "C unavailable"
        color = colors[index % len(colors)]
        svg.append(f'<text x="0" y="{row_y + 4}" class="dist-row-label">{e(label)} <tspan class="dist-count">n={len(events)}</tspan></text>')
        svg.append(f'<line x1="{left}" x2="{right}" y1="{row_y}" y2="{row_y}" class="dist-guide"/>')
        if not group_values:
            continue
        first, q25, q50, q75, last = (
            group_values[0], percentile(group_values, 25), percentile(group_values, 50),
            percentile(group_values, 75), group_values[-1]
        )
        svg.extend([
            f'<line x1="{x_position(first):.2f}" x2="{x_position(last):.2f}" y1="{row_y}" y2="{row_y}" stroke="{color}" stroke-width="1.5"/>',
            f'<line x1="{x_position(first):.2f}" x2="{x_position(first):.2f}" y1="{row_y-7}" y2="{row_y+7}" stroke="{color}" stroke-width="1.5"/>',
            f'<line x1="{x_position(last):.2f}" x2="{x_position(last):.2f}" y1="{row_y-7}" y2="{row_y+7}" stroke="{color}" stroke-width="1.5"/>',
            f'<rect x="{x_position(q25):.2f}" y="{row_y-8}" width="{max(1, x_position(q75)-x_position(q25)):.2f}" height="16" fill="{color}" fill-opacity=".18" stroke="{color}"/>',
        ])
        # Small deterministic vertical offsets keep overlapping observations visible.
        for dot_index, event in enumerate(events):
            value = event["metrics"][name]
            offset = ((dot_index * 7) % 13 - 6) * 1.4
            tooltip = f'{event["account"]}/{event["matrix"]} · round {event["event_number"]} · C={c_value} · {name}={value:g}'
            svg.append(
                f'<circle class="dist-dot" cx="{x_position(value):.2f}" cy="{row_y+offset:.2f}" r="2.6" '
                f'fill="{color}" fill-opacity=".55"><title>{e(tooltip)}</title></circle>'
            )
        svg.append(f'<line x1="{x_position(q50):.2f}" x2="{x_position(q50):.2f}" y1="{row_y-10}" y2="{row_y+10}" stroke="{color}" stroke-width="2.4"/>')

    tick_positions = [minimum] if low == high else [10 ** (low + (high-low)*i/4) if logarithmic else low + (high-low)*i/4 for i in range(5)]
    svg.append(f'<line x1="{left}" x2="{right}" y1="{axis_y}" y2="{axis_y}" class="dist-axis"/>')
    for tick in tick_positions:
        tick_x = x_position(tick)
        svg.append(f'<line x1="{tick_x:.2f}" x2="{tick_x:.2f}" y1="{axis_y}" y2="{axis_y+5}" class="dist-axis"/>')
        svg.append(f'<text x="{tick_x:.2f}" y="{axis_y+21}" text-anchor="middle" class="dist-tick">{e(f"{tick:.3g}")}</text>')
    svg.append(f'<text x="{right}" y="{height-2}" text-anchor="end" class="dist-unit">{e(metric_unit(name))} · {"logarithmic" if logarithmic else "linear"} axis</text>')
    chart = (
        f'<svg class="dist-chart" viewBox="0 0 920 {height}" role="img" '
        f'aria-label="Distribution of {e(name)} by C, {len(values)} values, {"logarithmic" if logarithmic else "linear"} axis">'
        + "".join(svg) + '</svg>'
    )
    if minimum == maximum:
        chart += f'<p class="caption">All {len(values)} values equal {e(f"{minimum:g}")} {e(metric_unit(name))}.</p>'
    return chart


distribution_sections = []
for name in metric_names:
    numeric_count = sum(len(numeric_metric_events(events, name)) for _, events in ordered_feedback_groups)
    distribution_sections.append(
        f'<details class="distribution-field" data-field="{e(name)}">'
        f'<summary><code>{e(name)}</code><span class="dist-summary-count">{numeric_count} values</span></summary>'
        + '<div class="distribution-chart-wrap">' + distribution_chart(name) + '</div>'
        + '</details>'
    )

statistic_options = [
    ("mean", "Mean"),
    ("median", "Median (P50)"),
    ("p25", "P25"),
    ("p75", "P75"),
    ("p90", "P90"),
    ("p95", "P95"),
    ("p99", "P99"),
    ("min", "Minimum"),
    ("max", "Maximum"),
]
metric_pivot_rows = []
for name in metric_names:
    group_statistics = []
    for c_value, c_events in ordered_feedback_groups:
        numeric = [event["metrics"][name] for event in numeric_metric_events(c_events, name)]
        group_statistics.append({
            "count": len(numeric),
            "events": len(c_events),
            "mean": mean(numeric) if numeric else None,
            "median": percentile(numeric, 50),
            "p25": percentile(numeric, 25),
            "p75": percentile(numeric, 75),
            "p90": percentile(numeric, 90),
            "p95": percentile(numeric, 95),
            "p99": percentile(numeric, 99),
            "min": min(numeric) if numeric else None,
            "max": max(numeric) if numeric else None,
        })
    cell_html = []
    for stats in group_statistics:
        attributes = []
        bar_widths = {}
        for statistic, _ in statistic_options:
            value = stats[statistic]
            available = [group[statistic] for group in group_statistics if group[statistic] is not None]
            lower, upper = (min(available), max(available)) if available else (None, None)
            bar_width = 100 * (value - lower) / (upper - lower) if value is not None and upper > lower else 0
            bar_widths[statistic] = bar_width
            attributes.append(f'data-{statistic}="{e(fmt_stat(value))}" data-{statistic}-bar="{bar_width:.1f}"')
        cell_html.append(
            f'<td class="numeric stat-cell" title="{stats["count"]} numeric values from {stats["events"]} feedback rounds" '
            f'style="--bar-width:{bar_widths["mean"]:.1f}%" '
            + " ".join(attributes) + f'><span>{e(fmt_stat(stats["mean"]))}</span></td>'
        )
    definition = FIELD_DEFINITIONS.get(name)
    if definition:
        meaning, source_path, source_line = definition
        field_name_html = (
            f'<a href="{e(f"{SOURCE_BASE}/{source_path}#L{source_line}")}" '
            f'target="_blank" rel="noopener noreferrer"><code>{e(name)}</code></a>'
        )
    else:
        meaning = "New field; its meaning has not yet been checked against the source code."
        field_name_html = f'<code>{e(name)}</code>'
    metric_pivot_rows.append(
        f'<tr><th scope="row">{field_name_html}</th><td class="meaning">{e(meaning)}</td>'
        f'<td>{e(metric_unit(name))}</td>'
        + "".join(cell_html) + "</tr>"
    )

def scaling_distribution_chart():
    """Show one final scaling factor per selected matrix by C."""
    observations_by_c = defaultdict(list)
    for event in scaling_feedback_rows:
        observations_by_c[event["C"]].append((event["sf_after"], event))
    if not observations_by_c:
        return '<p class="note">No numeric scaling factors were recorded in the feedback logs.</p>'

    display_rows = []
    trimmed_c09 = None
    for c_value, observations in sorted(observations_by_c.items()):
        observations.sort(key=lambda item: item[0])
        display_rows.append((c_value, observations, False))
        if c_value == 0.9:
            full_values = [value for value, _ in observations]
            q25, q75 = (percentile(full_values, p) for p in (25, 75))
            iqr = q75 - q25
            lower, upper = q25 - 1.5 * iqr, q75 + 1.5 * iqr
            kept = [(value, event) for value, event in observations if lower <= value <= upper]
            if not kept:
                raise ValueError("C = 0.9 outlier filter removed every matrix")
            trimmed_c09 = {"lower": lower, "upper": upper,
                           "kept": len(kept), "removed": len(observations) - len(kept)}
            display_rows.append((c_value, kept, True))

    # Each C gets its own linear range so tight distributions stay legible.
    left, right = 155, 1165
    top = 8
    svg = []
    total = sum(len(observations) for observations in observations_by_c.values())
    for index, (c_value, observations, is_trimmed) in enumerate(display_rows):
        values = [value for value, _ in observations]
        minimum, maximum = values[0], values[-1]
        span = maximum - minimum
        padding = span * .035 or max(abs(minimum) * .001, .001)
        axis_min, axis_max = minimum - padding, maximum + padding

        def x_position(value):
            return left + (value - axis_min) * (right - left) / (axis_max - axis_min)

        # Stack nearby dots above and below the centre line without hiding any query.
        placed = []
        for value, event in observations:
            x = x_position(value)
            for level in range(len(observations) * 2):
                offset = 0 if level == 0 else ((level + 1) // 2) * 8 * (-1 if level % 2 else 1)
                if all((x - other_x) ** 2 + (offset - other_y) ** 2 >= 8.5 ** 2
                       for other_x, other_y, _, _ in placed):
                    placed.append((x, offset, value, event))
                    break
            else:
                raise RuntimeError(f"Could not place scaling factor dots for C={c_value}")

        max_offset = max(abs(offset) for _, offset, _, _ in placed)
        row_height = max(112, 2 * max_offset + 68)
        centre = top + row_height / 2 - 5
        q25, q50, q75 = (percentile(values, quantile) for quantile in (25, 50, 75))
        svg.append(f'<g class="sf-c-group" data-c="{e(f"{c_value:g}")}" data-view="{"trimmed" if is_trimmed else "full"}">')
        bg_class = "sf-trimmed-bg" if is_trimmed else f"sf-group-bg sf-group-bg-{index % 2}"
        svg.append(f'<rect class="{bg_class}" x="0" y="{top:.2f}" width="1192" height="{row_height:.2f}" rx="5"/>')
        if is_trimmed:
            svg.append(f'<text class="sf-group-label" x="14" y="{centre-30:.2f}">C = {c_value:g}</text>')
            svg.append(f'<text class="sf-group-detail" x="14" y="{centre-12:.2f}">without outliers</text>')
            svg.append(f'<text class="sf-group-detail" x="14" y="{centre+6:.2f}">n = {len(values)} · {trimmed_c09["removed"]} removed</text>')
            svg.append(f'<text class="sf-group-detail" x="14" y="{centre+24:.2f}">median {q50:.4f}</text>')
        else:
            svg.append(f'<text class="sf-group-label" x="14" y="{centre-15:.2f}">C = {e(f"{c_value:g}")}</text>')
            svg.append(f'<text class="sf-group-detail" x="14" y="{centre+3:.2f}">n = {len(values)} matrices</text>')
            svg.append(f'<text class="sf-group-detail" x="14" y="{centre+21:.2f}">median {q50:.4f}</text>')
        svg.append(
            f'<rect class="sf-iqr-band" x="{x_position(q25):.2f}" y="{centre-29:.2f}" '
            f'width="{max(1, x_position(q75)-x_position(q25)):.2f}" height="58" rx="4"/>'
        )
        svg.append(f'<line class="sf-range" x1="{x_position(minimum):.2f}" x2="{x_position(maximum):.2f}" y1="{centre:.2f}" y2="{centre:.2f}"/>')
        svg.append(f'<line class="sf-median" x1="{x_position(q50):.2f}" x2="{x_position(q50):.2f}" y1="{centre-29:.2f}" y2="{centre+29:.2f}"/>')
        for x, offset, value, event in placed:
            svg.append(
                f'<circle class="sf-query-dot" cx="{x:.2f}" cy="{centre+offset:.2f}" r="3.8">'
                f'<title>{e(event["query"])} · {e(event["account"] + "/" + event["matrix"])} · round {event["event_number"]} · C = {c_value:g}{" · without outliers" if is_trimmed else ""} · scaling factor = {value:.6f}</title></circle>'
            )
        svg.append(f'<text class="sf-endpoint" x="{left}" y="{top+row_height-9:.2f}">min {minimum:.4f}</text>')
        svg.append(f'<text class="sf-endpoint" x="{right}" y="{top+row_height-9:.2f}" text-anchor="end">max {maximum:.4f}</text>')
        svg.append('</g>')
        top += row_height + 6

    height = top + 2
    chart = (
        f'<svg class="sf-chart" viewBox="0 0 1192 {height:.2f}" role="img" '
        f'aria-label="Final scaling factors from {total} selected matrices across {len(observations_by_c)} C values">'
        + "".join(svg) + '</svg>'
    )
    return (
        '<div class="sf-chart-wrap">'
        f'<div class="sf-chart-heading"><strong>{total} selected matrices</strong>'
        f'<span>{len(observations_by_c)} C values · C = 0.9 also shown without outliers · each row has its own scale</span></div>'
        + chart + '</div>'
        '<div class="sf-chart-legend">'
        '<span class="sf-legend-item"><i class="sf-dot-key"></i>One selected matrix</span>'
        '<span class="sf-legend-item"><i class="sf-band-key"></i>P25–P75</span>'
        '<span class="sf-legend-item"><i class="sf-median-key"></i>Median</span>'
        '</div>'
        f'<p class="caption">C = 0.9 without outliers: {trimmed_c09["kept"]} of 80 matrices remain after excluding {trimmed_c09["removed"]} values outside the 1.5 × IQR fences [{trimmed_c09["lower"]:.4f}, {trimmed_c09["upper"]:.4f}]. This additional row has its own linear scale; the full C = 0.9 row and summary statistics use all 80 matrices.</p>'
    )


scaling_distribution_html = scaling_distribution_chart()

c_mismatch_note = (
    f"{len(c_mismatches)} selected final rounds have a C value different from matrix metadata."
    if c_mismatches else "Each selected final round C matches its matrix metadata C."
)

def quality_value(value):
    return f"{value:.4f}"


def quality_delta(value):
    return f"{value:+.4f}"


baseline_c_mismatch_count = sum(
    record["baseline_logged_C"] != record["C"] for record in quality_records
)
baseline_c_mismatch_details = "; ".join(
    f'{record["query"]}: first search C = {record["baseline_logged_C"]:g}, final matrix C = {record["C"]:g}'
    for record in quality_records if record["baseline_logged_C"] != record["C"]
)
baseline_c_mismatch_feedback_details = "; ".join(
    f'{record["query"]}: feedback C = '
    + " → ".join(f"{c_value:g}" for c_value in record["feedback_C_sequence"])
    for record in quality_records if record["baseline_logged_C"] != record["C"]
)
cross_folder_baseline_details = " ".join(
    f'For {record["query"]} at C = {record["C"]:g}, the first search is in '
    f'{record["baseline_matrix"]} and the final ranking is in {record["matrix"]}.'
    for record in quality_records if record["baseline_matrix"] != record["matrix"]
)
quality_aggregate_lookup = {
    (aggregate["field"], aggregate["C"]): aggregate for aggregate in quality_aggregates
}
quality_detail_data = {}
for field, _ in QUALITY_FIELDS:
    quality_detail_data[field] = {}
    for c_value in (None, *expected_cs):
        aggregate = quality_aggregate_lookup[(field, c_value)]
        scope_key = "all" if c_value is None else f"{c_value:g}"
        quality_detail_data[field][scope_key] = {
            "baseline": quality_value(aggregate["baseline_mean"]),
            "learned": quality_value(aggregate["learned_mean"]),
            "mean": quality_delta(aggregate["delta_mean"]),
            "median": quality_delta(aggregate["delta_median"]),
            "quartiles": f'P25 {quality_delta(aggregate["delta_p25"])} · P75 {quality_delta(aggregate["delta_p75"])}',
            "counts": f'{aggregate["improved"]} / {aggregate["tied"]} / {aggregate["worsened"]}',
        }
quality_detail_json = json.dumps(quality_detail_data, separators=(",", ":"))
quality_rows_html = []
for c_value in (None, *expected_cs):
    aggregate = quality_aggregate_lookup[("ndcg_at_20", c_value)]
    scope_key = "all" if c_value is None else f"{c_value:g}"
    scope = "All C values" if c_value is None else f"C = {c_value:g}"
    stats = quality_detail_data["ndcg_at_20"][scope_key]
    quality_rows_html.append(
        f'<tr data-quality-scope="{scope_key}"><th scope="row">{e(scope)}</th>'
        f'<td class="numeric">{aggregate["n"]}</td>'
        f'<td class="numeric" data-quality-value="baseline">{stats["baseline"]}</td>'
        f'<td class="numeric" data-quality-value="learned">{stats["learned"]}</td>'
        f'<td class="numeric"><strong data-quality-value="mean">{stats["mean"]}</strong></td>'
        f'<td class="numeric"><span data-quality-value="median">{stats["median"]}</span><br>'
        f'<small data-quality-value="quartiles">{stats["quartiles"]}</small></td>'
        f'<td class="numeric" data-quality-value="counts">{stats["counts"]}</td></tr>'
    )

quality_cutoff_views_html = []
for cutoff in QUALITY_CUTOFFS:
    rows_html = []
    for c_value in (None, *expected_cs):
        scope = "All C values" if c_value is None else f"C = {c_value:g}"
        cells = []
        for family in QUALITY_FAMILIES:
            aggregate = quality_aggregate_lookup[(f"{family}_at_{cutoff}", c_value)]
            delta = aggregate["delta_mean"]
            delta_class = (
                "quality-delta-positive" if delta > 0 else
                "quality-delta-negative" if delta < 0 else "quality-delta-zero"
            )
            cells.append(
                f'<td class="numeric"><span>{quality_value(aggregate["baseline_mean"])} → '
                f'{quality_value(aggregate["learned_mean"])}</span><br>'
                f'<small class="quality-delta {delta_class}">Δ {quality_delta(delta)}</small></td>'
            )
        rows_html.append(
            f'<tr><th scope="row">{e(scope)}</th>'
            f'<td class="numeric">{400 if c_value is None else 80}</td>'
            + "".join(cells) + '</tr>'
        )
    quality_cutoff_views_html.append(
        f'<div class="quality-cutoff-view" id="quality-view-{cutoff}">'
        f'<div class="table-wrap"><table aria-label="Retrieval quality by C at k = {cutoff}">'
        '<thead><tr><th>Matrix C</th><th>Pairs</th>'
        + ''.join(f'<th>{e(label)}</th>' for label in QUALITY_FAMILIES.values())
        + '</tr></thead><tbody>' + ''.join(rows_html) + '</tbody></table></div></div>'
    )


def quality_distribution_chart(family, cutoff):
    """Compare first and last score distributions for every C on a shared 0–1 axis."""
    field = f"{family}_at_{cutoff}"
    left, right = 180, 880
    first_y, row_gap = 48, 79
    axis_y = first_y + row_gap * len(expected_cs) + 1
    height = axis_y + 35
    colors = {"baseline": "#697985", "learned": "#14677b"}
    svg = []

    def x_position(value):
        return left + value * (right - left)

    for c_index, c_value in enumerate(expected_cs):
        group = sorted(
            (record for record in quality_records if record["C"] == c_value),
            key=lambda record: record["query_id"]
        )
        group_y = first_y + row_gap * c_index
        if c_index % 2 == 0:
            svg.append(
                f'<rect x="0" y="{group_y-27}" width="920" height="72" '
                'rx="4" fill="#f5f8fa"/>'
            )
        svg.append(
            f'<text x="0" y="{group_y+4}" class="dist-row-label">'
            f'C = {c_value:g} <tspan class="dist-count">n={len(group)}</tspan></text>'
        )
        for method, stage_label, offset in (
            ("baseline", "First", -11), ("learned", "Last", 17)
        ):
            row_y = group_y + offset
            color = colors[method]
            values = sorted(record[method][field] for record in group)
            minimum, maximum = values[0], values[-1]
            q25, q50, q75 = (percentile(values, p) for p in (25, 50, 75))
            svg.extend([
                f'<text x="108" y="{row_y+4}" class="quality-dist-stage" '
                f'fill="{color}">{stage_label}</text>',
                f'<line x1="{left}" x2="{right}" y1="{row_y}" y2="{row_y}" class="dist-guide"/>',
                f'<line x1="{x_position(minimum):.2f}" x2="{x_position(maximum):.2f}" '
                f'y1="{row_y}" y2="{row_y}" stroke="{color}" stroke-width="1.5"/>',
                f'<line x1="{x_position(minimum):.2f}" x2="{x_position(minimum):.2f}" '
                f'y1="{row_y-6}" y2="{row_y+6}" stroke="{color}" stroke-width="1.5"/>',
                f'<line x1="{x_position(maximum):.2f}" x2="{x_position(maximum):.2f}" '
                f'y1="{row_y-6}" y2="{row_y+6}" stroke="{color}" stroke-width="1.5"/>',
                f'<rect x="{x_position(q25):.2f}" y="{row_y-7}" '
                f'width="{max(1, x_position(q75)-x_position(q25)):.2f}" height="14" '
                f'fill="{color}" fill-opacity=".17" stroke="{color}"/>',
            ])
            for dot_index, record in enumerate(group):
                value = record[method][field]
                jitter = ((dot_index * 7) % 13 - 6) * 1.0
                tooltip = (
                    f'{record["query_id"]} {record["query"]} · C={c_value:g} · '
                    f'{stage_label.lower()} {field}={value:.6f}'
                )
                svg.append(
                    f'<circle class="dist-dot" cx="{x_position(value):.2f}" '
                    f'cy="{row_y+jitter:.2f}" r="2.1" fill="{color}" '
                    f'fill-opacity=".44"><title>{e(tooltip)}</title></circle>'
                )
            svg.append(
                f'<line x1="{x_position(q50):.2f}" x2="{x_position(q50):.2f}" '
                f'y1="{row_y-9}" y2="{row_y+9}" stroke="{color}" stroke-width="2.5"/>'
            )

    svg.append(f'<line x1="{left}" x2="{right}" y1="{axis_y}" y2="{axis_y}" class="dist-axis"/>')
    for tick in (0, .25, .5, .75, 1):
        tick_x = x_position(tick)
        svg.append(f'<line x1="{tick_x:.2f}" x2="{tick_x:.2f}" '
                   f'y1="{axis_y}" y2="{axis_y+5}" class="dist-axis"/>')
        svg.append(f'<text x="{tick_x:.2f}" y="{axis_y+20}" '
                   f'text-anchor="middle" class="dist-tick">{tick:g}</text>')
    return (
        f'<svg class="dist-chart quality-dist-chart" viewBox="0 0 920 {height}" role="img" '
        f'aria-label="First and last {e(QUALITY_FAMILIES[family])} at {cutoff} '
        f'distributions for five C values, 80 query pairs per C, shared 0 to 1 axis">'
        + "".join(svg) + '</svg>'
    )


quality_distribution_views_html = []
for cutoff in QUALITY_CUTOFFS:
    sections = []
    for family, label in QUALITY_FAMILIES.items():
        sections.append(
            f'<details class="distribution-field quality-distribution-field"'
            f'{" open" if family == "precision" else ""}>'
            f'<summary>{e(label)}@{cutoff}'
            '<span class="dist-summary-count">80 query pairs per C</span></summary>'
            '<div class="distribution-chart-wrap">'
            + quality_distribution_chart(family, cutoff) + '</div></details>'
        )
    quality_distribution_views_html.append(
        f'<div class="quality-distribution-cutoff" data-cutoff="{cutoff}"'
        f'{"" if cutoff == 20 else " hidden"}>'
        + ''.join(sections) + '</div>'
    )

report_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Experiment matrix exploratory analysis</title>
  <style>
    :root {{ color-scheme: light; --ink:#172634; --muted:#586b79; --line:#d9e2e8; --wash:#f5f8fa; --accent:#14677b; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; color:var(--ink); background:white; font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
    main {{ width:100%; margin:auto; padding:32px 28px 72px; }}
    h1 {{ font-size:29px; margin:0 0 20px; letter-spacing:-.025em; }}
    h2 {{ font-size:21px; margin:38px 0 10px; }}
    h3 {{ font-size:16px; margin:0 0 12px; }}
    p {{ margin:7px 0; }}
    .note,.caption {{ color:var(--muted); }}
    .sf-chart-wrap {{ overflow-x:auto; padding:11px 12px 5px; border:1px solid var(--line); border-radius:8px; background:#f8fbfc; }}
    .sf-chart-heading {{ display:flex; justify-content:space-between; gap:10px; color:var(--muted); font-size:12px; }}
    .sf-chart-heading strong {{ color:var(--ink); font-size:14px; }}
    .sf-chart {{ display:block; width:100%; min-width:1000px; height:auto; margin-top:8px; }}
    .sf-group-bg-0 {{ fill:#f3f8fa; }}
    .sf-group-bg-1 {{ fill:#eaf2f5; }}
    .sf-trimmed-bg {{ fill:#fff8eb; stroke:#ebd7b4; stroke-width:1; }}
    .sf-group-label {{ fill:var(--ink); font-size:15px; font-weight:700; }}
    .sf-group-detail,.sf-endpoint {{ fill:var(--muted); font-size:11px; }}
    .sf-iqr-band {{ fill:#cde3eb; }}
    .sf-range {{ stroke:#8ba6b3; stroke-width:2; }}
    .sf-median {{ stroke:#ac603d; stroke-width:2; stroke-dasharray:5 4; }}
    .sf-query-dot {{ fill:var(--accent); fill-opacity:.78; stroke:white; stroke-width:1.3; }}
    .sf-query-dot:hover {{ fill:#0c5365; fill-opacity:1; stroke:#0c5365; stroke-width:2; }}
    .sf-chart-legend {{ display:flex; flex-wrap:wrap; gap:12px 18px; margin:9px 0 2px; color:var(--muted); font-size:12px; }}
    .sf-legend-item {{ display:inline-flex; align-items:center; gap:6px; }}
    .sf-legend-item i {{ display:inline-block; flex:none; }}
    .sf-dot-key {{ width:10px; height:10px; border-radius:50%; background:var(--accent); }}
    .sf-band-key {{ width:17px; height:11px; border-radius:2px; background:#dcebef; border:1px solid #bdd4dd; }}
    .sf-median-key {{ height:14px; border-left:2px dashed #ac603d; }}
    .caption {{ font-size:12px; margin-top:12px; }}
    .quality-control {{ display:block; margin:13px 0 9px; font-weight:600; }}
    .quality-control select {{ margin-left:8px; padding:6px 9px; border:1px solid #aebfc9; border-radius:5px; background:white; font:inherit; }}
    .quality-cutoff-picker {{ display:flex; flex-wrap:wrap; align-items:center; gap:4px; margin:13px 0 9px; }}
    .quality-cutoff-picker > .quality-cutoff-title {{ margin-right:8px; font-weight:600; }}
    .quality-cutoff-picker > input[type=radio] {{ width:18px; height:18px; margin:0 2px 0 8px; accent-color:var(--accent); cursor:pointer; }}
    .quality-cutoff-picker > label {{ display:inline-flex; align-items:center; min-height:44px; margin-right:7px; cursor:pointer; touch-action:manipulation; }}
    .quality-cutoff-view {{ display:none; width:100%; min-width:0; margin-top:8px; }}
    #quality-k-1:checked ~ #quality-view-1,
    #quality-k-5:checked ~ #quality-view-5,
    #quality-k-10:checked ~ #quality-view-10,
    #quality-k-20:checked ~ #quality-view-20 {{ display:block; }}
    #quality-table small {{ color:var(--muted); }}
    .quality-cutoff-view small {{ color:var(--muted); }}
    .quality-cutoff-view .quality-delta {{ display:inline-block; margin-top:3px; padding:2px 5px; border-radius:4px; font-weight:700; }}
    .quality-cutoff-view .quality-delta-positive {{ color:#166534; background:#e9f5ed; }}
    .quality-cutoff-view .quality-delta-negative {{ color:#b42318; background:#fcebea; }}
    input[type=search] {{ width:min(100%,380px); margin:7px 0 13px; padding:9px 12px; border:1px solid #aebfc9; border-radius:5px; font:inherit; }}
    .table-wrap {{ overflow:auto; border:1px solid var(--line); border-radius:7px; }}
    table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
    th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
    thead th {{ position:sticky; top:0; background:#eaf1f4; color:#294456; font-size:12px; z-index:1; }}
    tbody tr:last-child th,tbody tr:last-child td {{ border-bottom:0; }}
    tbody tr:nth-child(even) {{ background:#fafcfd; }}
    #scaling-by-c tbody tr:first-child {{ background:#e6f2ee; font-weight:700; }}
    tbody th {{ font-weight:600; }}
    .account {{ color:var(--muted); font-size:12px; }}
    .query-id {{ color:var(--muted); font-size:12px; margin-right:5px; }}
    #query-table .intent {{ min-width:360px; max-width:560px; white-space:normal; line-height:1.35; }}
    .numeric {{ text-align:right; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }}
    .empty {{ color:#a0aeb8; }}
    .missing {{ color:#a34834; font-weight:600; }}
    a {{ color:var(--accent); }}
    details {{ margin-top:22px; }}
    summary {{ cursor:pointer; color:var(--accent); font-weight:600; margin-bottom:10px; }}
    .pivot-table thead small {{ color:var(--muted); font-weight:400; }}
    .pivot-table .meaning {{ min-width:285px; max-width:390px; white-space:normal; color:var(--muted); font-size:13px; line-height:1.35; }}
    .pivot-table tbody th {{ max-width:260px; white-space:normal; overflow-wrap:anywhere; }}
    .pivot-table tbody th a {{ text-decoration:none; }}
    .pivot-table tbody th a:hover {{ text-decoration:underline; }}
    .pivot-table thead th:nth-child(n+2),.pivot-table tbody td:nth-child(n+2) {{ border-left:1px solid #d0dce2; }}
    .pivot-table thead th:nth-child(n+4),.pivot-table tbody td:nth-child(n+4) {{ min-width:145px; border-left-color:#afc3cd; }}
    .pivot-table thead th:nth-child(n+4) {{ text-align:center; }}
    .pivot-table thead th:nth-child(4),.pivot-table tbody td:nth-child(4) {{ border-left:2px solid #88a6b5; }}
    .stat-control {{ display:flex; align-items:center; gap:12px; margin:16px 0 9px; font-weight:600; }}
    .stat-control select {{ padding:7px 10px; border:1px solid #aebfc9; border-radius:5px; background:white; color:var(--ink); font:inherit; }}
    .stat-cell {{ position:relative; overflow:hidden; padding-inline:12px; }}
    .stat-cell::before {{ content:""; position:absolute; left:3px; top:3px; bottom:3px; width:var(--bar-width); max-width:calc(100% - 6px); background:#dcebef; pointer-events:none; }}
    .stat-cell span {{ position:relative; }}
    .distribution-controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:12px 0; }}
    .distribution-controls input {{ margin:0; }}
    .distribution-controls button {{ padding:8px 11px; border:1px solid #aebfc9; border-radius:5px; background:white; color:var(--accent); font:inherit; cursor:pointer; }}
    .distribution-field {{ margin:8px 0; padding:9px 14px 3px; border:1px solid var(--line); border-radius:7px; }}
    .distribution-field summary {{ margin-bottom:6px; }}
    .distribution-field summary code {{ overflow-wrap:anywhere; }}
    .distribution-field[hidden] {{ display:none; }}
    .dist-summary-count {{ margin-left:12px; color:var(--muted); font-size:12px; font-weight:400; white-space:nowrap; }}
    .distribution-chart-wrap {{ overflow-x:auto; }}
    .dist-chart {{ display:block; width:100%; min-width:700px; max-width:1100px; height:auto; font-family:inherit; }}
    .quality-dist-chart {{ min-width:680px; }}
    .quality-dist-stage {{ font-size:12px; font-weight:600; }}
    .quality-distribution-cutoff[hidden] {{ display:none; }}
    .quality-dist-legend {{ display:flex; flex-wrap:wrap; gap:8px 18px; margin:10px 0; color:var(--muted); font-size:12px; }}
    .quality-dist-legend span {{ display:inline-flex; align-items:center; gap:6px; }}
    .quality-dist-legend i {{ display:inline-block; width:11px; height:11px; border-radius:50%; }}
    .quality-dist-legend .first {{ background:#697985; }}
    .quality-dist-legend .last {{ background:#14677b; }}
    .dist-row-label {{ fill:var(--ink); font-size:13px; font-weight:600; }}
    .dist-count,.dist-tick,.dist-unit {{ fill:var(--muted); font-size:11px; font-weight:400; }}
    .dist-guide {{ stroke:#e8eef1; }}
    .dist-axis {{ stroke:#8297a2; }}
    .dist-dot:hover {{ fill-opacity:1; stroke:var(--ink); stroke-width:1; }}
    .query-group-key {{ display:flex; flex-wrap:wrap; gap:5px 18px; margin:6px 0 13px; padding:0; color:var(--muted); font-size:13px; list-style:none; }}
    .query-group {{ display:inline-block; min-width:25px; padding:2px 7px; border-radius:4px; background:#e6f2ee; color:#226a58; text-align:center; font-size:12px; font-weight:700; }}
    .query-sort-button {{ padding:0; border:0; background:none; color:inherit; font:inherit; font-weight:inherit; cursor:pointer; }}
    .query-sort-button::after {{ content:" ↕"; color:var(--accent); }}
    th[aria-sort=ascending] .query-sort-button::after {{ content:" ↑"; }}
    th[aria-sort=descending] .query-sort-button::after {{ content:" ↓"; }}
    .query-pagination {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin:12px 0 0; }}
    .query-page-controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; }}
    .query-page-controls button {{ min-width:34px; padding:6px 10px; border:1px solid #aebfc9; border-radius:5px; background:white; color:var(--accent); font:inherit; cursor:pointer; }}
    .query-page-controls button[aria-current=page] {{ background:var(--accent); border-color:var(--accent); color:white; }}
    .query-page-controls button:disabled {{ color:#899aa4; cursor:default; }}
    @media(max-width:850px) {{ main {{ padding:20px 14px 55px; }} }}
  </style>
</head>
<body><main>
  <h1>Experiment matrix exploratory analysis</h1>
  <p class="note">This report analyzes all 80 experiment queries and their 400 learned query–C matrices.</p>
  <section>
    <h2>Scaling factor distribution</h2>
    {scaling_distribution_html}
    <p class="caption">Coverage verified: 80 queries × 5 C values = {summary['canonical_matrices']} unique saved matrices. Each <code>matrix.npy</code> header, shape, dtype, and payload size matches its metadata. Each dot is the final <code>scaling_factor_after</code> value of one selected matrix. The same selected matrices supply the feedback performance and retrieval quality calculations. Each row has its own linear scale. Hover over a dot for the query, folder, and exact value{f'. No matrix for {", ".join(queries_without_feedback_sf)}' if queries_without_feedback_sf else ''}.</p>
  </section>
  <section>
    <h2>Scaling factor by model C</h2>
    <div class="table-wrap"><table id="scaling-by-c"><thead><tr><th>C</th><th>Matrices</th><th>Mean SF</th><th>Median (P50)</th><th>Std</th><th>P25</th><th>P75</th><th>P90</th><th>P95</th><th>Min SF</th><th>Max SF</th><th>SF &gt; 2</th></tr></thead><tbody>{''.join(c_rows)}</tbody></table></div>
    <p class="caption">Overall summarizes the same {summary['canonical_matrices']} selected matrix snapshots plotted above; each C row summarizes 80 matrices. Std is the population standard deviation across the matrices in that row. Percentiles use linear interpolation between sorted observations. SF &gt; 2 counts scaling factors strictly greater than 2.</p>
  </section>
  <h2>Performance metrics from feedback events</h2>
  <p class="note">Uses the final feedback event from each of the same {summary['canonical_matrices']} selected matrices as the scaling factor distribution. Choose a statistic while keeping metric fields in rows and C values in columns. The “What it measures” column is based on the <a href="{e(f'https://github.com/msikyna/Interactive-Personalised-Image-Search/tree/{SOURCE_COMMIT}')}" target="_blank" rel="noopener noreferrer">repository source at {e(SOURCE_COMMIT[:7])}</a>; click a field name for its source lines. Column headers show the number of matrices; hover over a cell for its numeric sample count. An em dash means no numeric values were logged. Grouping uses each selected matrix’s <code>model_params.C</code>. {e(c_mismatch_note)}</p>
  <label class="stat-control" for="performance-stat">Statistic
    <select id="performance-stat">{''.join(f'<option value="{key}">{e(label)}</option>' for key, label in statistic_options)}</select>
  </label>
  <div class="table-wrap"><table id="performance-pivot" class="pivot-table"><thead><tr><th>Performance metric field</th><th>What it measures</th><th>Unit</th>{''.join(f'<th>{e("C = " + str(c_value) if c_value is not None else "C unavailable")}<br><small>n = {len(c_events)} matrices</small></th>' for c_value, c_events in ordered_feedback_groups)}</tr></thead><tbody>{''.join(metric_pivot_rows)}</tbody></table></div>
  <p class="caption">Showing <strong id="selected-stat-label">Mean</strong>. Percentiles use linear interpolation between sorted numeric observations. Bars compare C values within each metric row for the selected statistic; bar lengths are not comparable between rows.</p>
  <h3>Value distributions by field and C</h3>
  <p class="note">Each dot is one selected matrix’s final feedback value. The shaded box spans P25–P75; the dark line is the median, and the whiskers mark minimum and maximum. The axis switches to logarithmic when positive values span at least 30 times; its scale is labeled in each plot. Hover over a dot for its folder and exact value.</p>
  <div class="distribution-controls">
    <input id="distribution-search" type="search" placeholder="Filter performance fields" aria-label="Filter performance fields">
    <button id="distribution-expand" type="button">Expand all visible</button>
    <button id="distribution-collapse" type="button">Collapse all</button>
  </div>
  {''.join(distribution_sections)}
  <h2>Feedback-grounded retrieval quality versus the inner-product baseline</h2>
  <p class="note">For each query and C, we compare two saved result lists: the <strong>first inner-product search before learning</strong> and the <strong>last search after feedback</strong>. Each row is grouped by the C value of that final learned matrix. The “All C values” row combines the five groups.</p>
  <p class="note"><strong>Why does the baseline number vary by C?</strong> The numbers below are relevance metrics such as nDCG, not the search engine’s raw distances. For {baseline_unchanged_query_count} of 80 queries, the first 20 images and their logged distances are identical across all five C runs. Each run is scored against the explicit positives collected during that run, which can differ by C. Baseline nDCG@20 varies across C for {baseline_ndcg_varied_query_count} queries for this reason. Compare the first and last scores within each C row; a different baseline metric mean does not imply that the initial inner-product search changed.</p>
  <p class="note">Relevant images are the latest unambiguous explicit positives across the matched feedback rounds; unjudged images count as nonrelevant. These are sparse, training-feedback-based fit measures, not held-out relevance or full-corpus recall. All 400 report pairs have at least 20 logged results in each ranking and at least one positive. The earlier <code>prior_work/shared_matrix_evaluation.py</code> group-matrix implementation supplies the six binary metric definitions at k = 1, 5, 10, 20.</p>
  <details><summary>How saved searches were paired</summary><p class="note">The app labels the initial inner-product search “cosine” and “dot_product” in its logs. That search is the baseline in every comparison. The final search is checked against the selected matrix’s C and scaling factor. In {baseline_c_mismatch_count} pairs, the initial search recorded a different C setting: {e(baseline_c_mismatch_details)}. Their feedback C sequences are {e(baseline_c_mismatch_feedback_details)}. These pairs remain in the final-C and all-C summaries, but are not clean single-C interval comparisons. {e(cross_folder_baseline_details)}</p></details>
  <h3>All six retrieval measures grouped by C</h3>
  <div class="quality-cutoff-picker" role="group" aria-labelledby="quality-cutoff-title">
    <span class="quality-cutoff-title" id="quality-cutoff-title">Results cutoff k</span>
    {''.join(f'<input type="radio" id="quality-k-{cutoff}" name="quality-cutoff" value="{cutoff}"{" checked" if cutoff == 20 else ""}><label for="quality-k-{cutoff}">{cutoff}</label>' for cutoff in QUALITY_CUTOFFS)}
    {''.join(quality_cutoff_views_html)}
  </div>
  <p class="caption">Each cell shows the mean relevance-metric score for the first search → last search, with the paired mean change below. These values are not raw image distances. The cutoff k is the number of top results scored; choose 1, 5, 10, or 20 above. “All C values” averages the 400 query–C pair scores directly: each of 80 queries contributes one pair at each of five C values. Because each C group has 80 pairs, this mean also equals the average of the five C-row means. The paired change is calculated within each query–C pair before aggregation.</p>
  <details class="quality-details"><summary>More statistics for one measure</summary>
    <label class="quality-control" for="quality-field">Retrieval measure
      <select id="quality-field">{''.join(f'<option value="{e(field)}"{" selected" if field == "ndcg_at_20" else ""}>{e(label)}</option>' for field, label in QUALITY_FIELDS)}</select>
    </label>
    <div class="table-wrap"><table id="quality-table"><thead><tr><th>Matrix C</th><th>Pairs</th><th>Baseline metric mean</th><th>Last ranking metric mean</th><th>Mean paired difference</th><th>Median paired difference</th><th>Improved / tied / worsened</th></tr></thead><tbody>{''.join(quality_rows_html)}</tbody></table></div>
    <p class="caption">The median and P25/P75 describe the 400 or 80 paired changes. Improved/tied/worsened uses a 10<sup>−12</sup> tolerance.</p>
  </details>
  <h3 id="quality-score-distributions">Retrieval score distributions by measure and C</h3>
  <p class="note">For the selected cutoff above, each plot has five C groups. Each C group shows the 80 first-search scores and the same 80 pairs’ last-ranking scores. Dots are individual query–C scores; overlapping values may share a position. Whiskers span minimum to maximum, boxes span P25–P75, and dark lines mark medians. All plots use the same 0–1 score axis. Hover over a dot for its query and exact score.</p>
  <div class="quality-dist-legend"><span><i class="first"></i>First search</span><span><i class="last"></i>Last ranking</span></div>
  <div class="distribution-controls">
    <button id="quality-distribution-expand" type="button">Expand all six measures</button>
    <button id="quality-distribution-collapse" type="button">Collapse all six measures</button>
  </div>
  {''.join(quality_distribution_views_html)}
  <p class="caption"><a href="{e(QUALITY_CSV_PATH.name)}" download>Download the 400 report pairs as CSV</a>.</p>
  <details><summary>Metric definitions</summary><p class="note">At cutoff k, a hit is an explicitly positive image in the first k results. Precision = hits/k. Recall = hits/number of final explicit positives. F1 is their harmonic mean. nDCG discounts binary hits by 1/log₂(rank + 1) and divides by the ideal DCG for the same positive set. AP sums precision at each hit through k and divides by the full positive-set size. RR is the reciprocal rank of the first hit through k, or zero if there is none.</p></details>
  <h2>Queries and their matrices</h2>
  <p class="note">One row per query and its five selected C matrices, with 20 rows per page. The final learning intent comes from the collection record. Scaling factors are rounded to four decimals; hover for the exact value and source folder. Click Query used or Query specificity to sort.</p>
  <ul class="query-group-key">{query_group_key_html}</ul>
  <input id="query-search" type="search" placeholder="Filter queries, intents, or accounts" aria-label="Filter query overview">
  <div class="table-wrap"><table id="query-table"><thead><tr><th id="query-name-header" aria-sort="ascending"><button id="query-sort-name" class="query-sort-button" type="button">Query used</button></th><th id="query-group-header" aria-sort="none"><button id="query-sort-group" class="query-sort-button" type="button">Query specificity</button></th><th>User folder</th><th>Final learning intent</th>{''.join(f'<th>C = {c:g}</th>' for c in model_cs)}<th>Count</th></tr></thead><tbody>{''.join(overview_body)}</tbody></table></div>
  <div class="query-pagination">
    <span id="query-page-status" class="note" aria-live="polite"></span>
    <nav class="query-page-controls" aria-label="Query table pages">
      <button id="query-page-previous" type="button">Previous</button>
      <span id="query-page-numbers" class="query-page-controls"></span>
      <button id="query-page-next" type="button">Next</button>
    </nav>
  </div>
</main>
<script>
  const qualitySelect = document.getElementById('quality-field');
  const qualityDetailStats = {quality_detail_json};
  function showQualityField() {{
    for (const row of document.querySelectorAll('#quality-table tbody tr')) {{
      const stats = qualityDetailStats[qualitySelect.value][row.dataset.qualityScope];
      for (const [name, value] of Object.entries(stats))
        row.querySelector(`[data-quality-value="${{name}}"]`).textContent = value;
    }}
  }}
  qualitySelect.addEventListener('change', showQualityField);
  showQualityField();
  const qualityCutoffInputs = [...document.querySelectorAll('input[name="quality-cutoff"]')];
  const qualityDistributionViews = [...document.querySelectorAll('.quality-distribution-cutoff')];
  function showQualityDistributions() {{
    const cutoff = qualityCutoffInputs.find(input => input.checked).value;
    for (const view of qualityDistributionViews) view.hidden = view.dataset.cutoff !== cutoff;
  }}
  for (const input of qualityCutoffInputs) input.addEventListener('change', showQualityDistributions);
  showQualityDistributions();
  document.getElementById('quality-distribution-expand').addEventListener('click', () => {{
    for (const field of document.querySelectorAll('.quality-distribution-cutoff:not([hidden]) .quality-distribution-field')) field.open = true;
  }});
  document.getElementById('quality-distribution-collapse').addEventListener('click', () => {{
    for (const field of document.querySelectorAll('.quality-distribution-cutoff:not([hidden]) .quality-distribution-field')) field.open = false;
  }});
  const statisticSelect = document.getElementById('performance-stat');
  function showStatistic() {{
    const statistic = statisticSelect.value;
    document.getElementById('selected-stat-label').textContent = statisticSelect.selectedOptions[0].textContent;
    for (const cell of document.querySelectorAll('#performance-pivot .stat-cell')) {{
      cell.querySelector('span').textContent = cell.getAttribute(`data-${{statistic}}`);
      cell.style.setProperty('--bar-width', `${{cell.getAttribute(`data-${{statistic}}-bar`)}}%`);
    }}
  }}
  statisticSelect.addEventListener('change', showStatistic);
  const distributionFields = [...document.querySelectorAll('.distribution-field')];
  document.getElementById('distribution-search').addEventListener('input', event => {{
    const term = event.target.value.toLocaleLowerCase();
    for (const field of distributionFields) field.hidden = !field.dataset.field.toLocaleLowerCase().includes(term);
  }});
  document.getElementById('distribution-expand').addEventListener('click', () => {{
    for (const field of distributionFields) if (!field.hidden) field.open = true;
  }});
  document.getElementById('distribution-collapse').addEventListener('click', () => {{
    for (const field of distributionFields) field.open = false;
  }});
  const querySearch = document.getElementById('query-search');
  const queryTableBody = document.querySelector('#query-table tbody');
  const queryRows = [...document.querySelectorAll('#query-table tbody tr')];
  const queryPageSize = 20;
  let queryPage = 1;
  let querySortKey = 'name';
  let querySortDirection = 1;
  const queryNameHeader = document.getElementById('query-name-header');
  const queryGroupHeader = document.getElementById('query-group-header');
  const queryPrevious = document.getElementById('query-page-previous');
  const queryNext = document.getElementById('query-page-next');
  const queryPageNumbers = document.getElementById('query-page-numbers');
  const queryPageStatus = document.getElementById('query-page-status');
  function showQueryPage() {{
    const term = querySearch.value.toLocaleLowerCase();
    const matchingRows = queryRows.filter(row => row.dataset.searchText.toLocaleLowerCase().includes(term));
    const pageCount = Math.ceil(matchingRows.length / queryPageSize);
    queryPage = Math.min(queryPage, Math.max(pageCount, 1));
    const firstIndex = (queryPage - 1) * queryPageSize;
    for (const row of queryRows) row.hidden = true;
    for (const row of matchingRows.slice(firstIndex, firstIndex + queryPageSize)) row.hidden = false;
    queryPageStatus.textContent = matchingRows.length
      ? `Showing ${{firstIndex + 1}}–${{Math.min(firstIndex + queryPageSize, matchingRows.length)}} of ${{matchingRows.length}} rows`
      : 'No matching rows';
    queryPrevious.disabled = queryPage <= 1;
    queryNext.disabled = queryPage >= pageCount;
    queryPageNumbers.replaceChildren();
    for (let page = 1; page <= pageCount; page++) {{
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = page;
      button.setAttribute('aria-label', `Page ${{page}}`);
      if (page === queryPage) button.setAttribute('aria-current', 'page');
      button.addEventListener('click', () => {{ queryPage = page; showQueryPage(); }});
      queryPageNumbers.appendChild(button);
    }}
  }}
  function sortQueryRows() {{
    queryRows.sort((a, b) => {{
      const byName = a.dataset.queryName.localeCompare(b.dataset.queryName);
      const byAccount = a.dataset.account.localeCompare(b.dataset.account);
      if (querySortKey === 'group') {{
        return querySortDirection * a.dataset.queryGroup.localeCompare(b.dataset.queryGroup) || byName || byAccount;
      }}
      return querySortDirection * byName || byAccount;
    }});
    for (const row of queryRows) queryTableBody.appendChild(row);
    queryNameHeader.setAttribute('aria-sort', querySortKey === 'name' ? (querySortDirection === 1 ? 'ascending' : 'descending') : 'none');
    queryGroupHeader.setAttribute('aria-sort', querySortKey === 'group' ? (querySortDirection === 1 ? 'ascending' : 'descending') : 'none');
    showQueryPage();
  }}
  function changeQuerySort(key) {{
    if (querySortKey === key) querySortDirection *= -1;
    else {{ querySortKey = key; querySortDirection = 1; }}
    queryPage = 1;
    sortQueryRows();
  }}
  document.getElementById('query-sort-name').addEventListener('click', () => changeQuerySort('name'));
  document.getElementById('query-sort-group').addEventListener('click', () => changeQuerySort('group'));
  querySearch.addEventListener('input', () => {{ queryPage = 1; showQueryPage(); }});
  queryPrevious.addEventListener('click', () => {{ queryPage--; showQueryPage(); }});
  queryNext.addEventListener('click', () => {{ queryPage++; showQueryPage(); }});
  sortQueryRows();
</script>
</body></html>"""


# %% Save report
REPORT_PATH.write_text(report_html, encoding="utf-8")
quality_columns = [
    "query_id", "query", "account", "C", "matrix", "baseline_matrix",
    "baseline_logged_C", "baseline_timestamp", "learned_timestamp", "positive_count", "feedback_rounds",
    "baseline_result_count", "learned_result_count",
]
quality_columns += [
    f"{method}_{field}"
    for field, _ in QUALITY_FIELDS for method in ("baseline", "learned", "delta")
]
for output_path, records in ((QUALITY_CSV_PATH, quality_records),):
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=quality_columns, lineterminator="\n")
        writer.writeheader()
        for record in sorted(records, key=lambda item: (item["query_id"], item["C"])):
            flat = {key: record[key] for key in quality_columns[:13]}
            for field, _ in QUALITY_FIELDS:
                flat[f"baseline_{field}"] = record["baseline"][field]
                flat[f"learned_{field}"] = record["learned"][field]
                flat[f"delta_{field}"] = record["learned"][field] - record["baseline"][field]
            writer.writerow(flat)
quality_by_pair = {(record["query"].casefold(), record["C"]): record for record in quality_records}
manifest_entries = []
for row in sorted(canonical_rows, key=lambda item: (final_intents[item["query"].casefold()]["id"], item["C"])):
    quality = quality_by_pair[(row["query"].casefold(), row["C"])]
    matrix_file = row["matrix_path"]
    metadata_file = matrix_file.parent / "matrix_metadata.json"
    manifest_entries.append({
        "query_id": final_intents[row["query"].casefold()]["id"],
        "query": row["query"],
        "C": row["C"],
        "matrix_file": matrix_file.relative_to(MATRIX_MANIFEST_PATH.parent).as_posix(),
        "metadata_file": metadata_file.relative_to(MATRIX_MANIFEST_PATH.parent).as_posix(),
        "baseline_logged_C": quality["baseline_logged_C"],
        "feedback_C_sequence": list(quality["feedback_C_sequence"]),
        "logged_C_consistent": (
            quality["baseline_logged_C"] == row["C"]
            and all(value == row["C"] for value in quality["feedback_C_sequence"])
        ),
    })
if len(manifest_entries) != 400 or len({entry["matrix_file"] for entry in manifest_entries}) != 400:
    raise ValueError("Matrix manifest must contain 400 distinct selected matrix files")
MATRIX_MANIFEST_PATH.write_text(
    json.dumps({
        "schema_version": 1,
        "paths_relative_to": "directory containing this manifest",
        "matrix_count": len(manifest_entries),
        "matrices": manifest_entries,
    }, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
matrix_link_lines = [
    "# Selected matrix files",
    "",
    "These are the 400 selected matrix files for the 80 experiment queries. Links are relative to this file.",
    "The two entries marked `mixed logged C` contain feedback at more than one C setting.",
    "",
]
for entry in manifest_entries:
    warning = " · mixed logged C" if not entry["logged_C_consistent"] else ""
    matrix_link_lines.append(
        f'- {entry["query_id"]} {entry["query"]} · C = {entry["C"]:g} · '
        f'[matrix.npy]({entry["matrix_file"]}) · '
        f'[metadata]({entry["metadata_file"]}){warning}'
    )
MATRIX_LINKS_PATH.write_text("\n".join(matrix_link_lines) + "\n", encoding="utf-8")
print(f"HTML report: {REPORT_PATH}")
print(f"Paired retrieval-quality scores: {QUALITY_CSV_PATH}")
print(f"Selected matrix manifest: {MATRIX_MANIFEST_PATH}")
print(f"Selected matrix links: {MATRIX_LINKS_PATH}")
