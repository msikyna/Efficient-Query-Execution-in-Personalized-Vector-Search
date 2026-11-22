"""Write a read-only plan for one saved matrix snapshot per query and C.

No input folders are moved or deleted. Run from any directory with:
    python3 implementation/code/matrix_analysis/matrix_cleanup_audit.py
"""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent / "shared/matrices/user_matrices"
OUTPUT = Path(__file__).resolve().parents[3] / "results/matrix_analysis/matrix_cleanup_plan.csv"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_updated_at(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


records = []
query_names = {}
c_values = set()
feedback_evidence = defaultdict(list)
for folder in sorted(ROOT.glob("*/matrix_*")):
    if not folder.is_dir() or not re.fullmatch(r"matrix_\d+", folder.name):
        continue
    metadata = read_json(folder / "matrix_metadata.json", {})
    queries = read_json(folder / "queries.json", [])
    feedback = read_json(folder / "feedback_log.json", [])
    for item in queries:
        if isinstance(item, dict) and isinstance(item.get("query_text"), str) and item["query_text"].strip():
            name = item["query_text"].strip()
            query_names.setdefault(name.casefold(), name)
    for round_number, event in enumerate(feedback, 1):
        name = event.get("query_text")
        c = (event.get("model_params") or {}).get("C")
        if isinstance(name, str) and name.strip() and finite_number(c):
            name = name.strip()
            query_names.setdefault(name.casefold(), name)
            c_values.add(c)
            feedback_evidence[name.casefold(), c].append(
                (event.get("timestamp") or "", f"{folder.relative_to(ROOT)}#round-{round_number}")
            )

    last = feedback[-1] if feedback else {}
    recorded_queries = {
        item["query_text"].strip()
        for item in queries
        if isinstance(item, dict) and isinstance(item.get("query_text"), str) and item["query_text"].strip()
    }
    query = last.get("query_text") or (next(iter(recorded_queries)) if len(recorded_queries) == 1 else "")
    if not query:
        account_query = folder.parent.name.removeprefix("performance_experiment_").replace("_", " ")
        query = query_names.get(account_query.casefold(), "")
    c = (metadata.get("model_params") or {}).get("C")
    sf = metadata.get("scaling_factor")
    updated_at = metadata.get("updated_at")
    updated_time = parse_updated_at(updated_at)
    reasons = []
    if not query:
        reasons.append("query unavailable")
    if not finite_number(c):
        reasons.append("metadata C unavailable")
    if not finite_number(sf):
        reasons.append("metadata scaling factor unavailable")
    if not updated_time:
        reasons.append("metadata updated_at unavailable")
    if not (folder / "matrix.npy").is_file():
        reasons.append("matrix.npy unavailable")
    if not feedback:
        reasons.append("no feedback rounds")
    elif c != (last.get("model_params") or {}).get("C") or sf != last.get("scaling_factor_after"):
        reasons.append("final feedback differs from matrix metadata")
    records.append({
        "query": query,
        "C": c if finite_number(c) else "",
        "status": "incomplete" if reasons else "",
        "folder": str(folder.relative_to(ROOT)),
        "updated_at_utc": updated_at or "",
        "scaling_factor": sf if finite_number(sf) else "",
        "feedback_rounds": len(feedback),
        "reason": "; ".join(reasons),
        "review_flag": "",
        "feedback_evidence": "",
        "_updated_time": updated_time,
    })

by_pair = defaultdict(list)
for record in records:
    if not record["status"]:
        by_pair[record["query"].casefold(), record["C"]].append(record)
for pair_records in by_pair.values():
    latest = max(pair_records, key=lambda record: (record["_updated_time"], record["folder"]))
    for record in pair_records:
        record["status"] = "retain" if record is latest else "superseded"
        record["reason"] = "latest saved snapshot for query and C" if record is latest else "older saved snapshot at the same query and C"
    if latest["scaling_factor"] == 1.0 and any(
        record["scaling_factor"] != 1.0 for record in pair_records if record is not latest
    ):
        latest["review_flag"] = "latest scaling factor is 1.0 although an older snapshot was nondefault"

for query_key, query_name in query_names.items():
    for c in sorted(c_values):
        if (query_key, c) in by_pair:
            continue
        evidence = feedback_evidence.get((query_key, c), [])
        records.append({
            "query": query_name,
            "C": c,
            "status": "missing_snapshot",
            "folder": "",
            "updated_at_utc": "",
            "scaling_factor": "",
            "feedback_rounds": "",
            "reason": "feedback exists but no saved matrix.npy with this final metadata C" if evidence else "no feedback or saved matrix at this C",
            "review_flag": "",
            "feedback_evidence": max(evidence)[1] if evidence else "",
            "_updated_time": None,
        })

fields = ["query", "C", "status", "folder", "updated_at_utc", "scaling_factor", "feedback_rounds", "reason", "review_flag", "feedback_evidence"]
status_order = {"retain": 0, "superseded": 1, "missing_snapshot": 2, "incomplete": 3}
records.sort(key=lambda record: (record["query"].casefold(), record["C"] if record["C"] != "" else float("inf"), status_order[record["status"]], record["folder"]))
with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({field: record[field] for field in fields} for record in records)

print(f"Wrote {OUTPUT}")
print(dict(sorted(Counter(record["status"] for record in records).items())))
