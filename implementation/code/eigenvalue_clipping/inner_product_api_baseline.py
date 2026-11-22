"""Save the demo's unpersonalized IP rankings and score them on matrix feedback."""

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[3]
MATRICES = ROOT / "implementation/code/shared/matrices/user_matrices"
REFERENCE = ROOT / "results/matrix_analysis/matrix_retrieval_quality.csv"
OUTPUT = ROOT / "results/eigenvalue_clipping/analysis/inner_product_api"
API = "https://disa.fi.muni.cz/demos/personalized-similarity-search/api/text-search/"
CUTOFFS = (1, 5, 10, 20)
MEASURES = ("precision", "recall", "f1", "ndcg", "ap", "rr")


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)


def positive_names(events):
    """Latest explicit feedback sign wins, exactly as in the A/B runner."""
    signs = {}
    for event in events:
        feedback = event.get("user_feedback") or {}
        positive = {item["image_name"] for item in feedback.get("selected_positives", [])}
        negative = {item["image_name"] for item in feedback.get("selected_negatives", [])}
        both = positive & negative
        for name in both:
            signs.pop(name, None)
        signs.update({name: 1 for name in positive - both})
        signs.update({name: -1 for name in negative - both})
    return {name for name, sign in signs.items() if sign == 1}


def feedback_positives(row, account_events):
    folder = MATRICES / row["account"] / row["matrix"]
    feedback = json.loads((folder / "feedback_log.json").read_text())
    baseline_time = timestamp(row["baseline_timestamp"])
    first_time = timestamp(feedback[0]["timestamp"])
    query = row["query"].strip().casefold()
    inherited = sorted(
        (event for source, event in account_events[row["account"]]
         if source != folder
         and event.get("session_id") == feedback[0].get("session_id")
         and event.get("query_text", "").strip().casefold() == query
         and (event.get("model_params") or {}).get("C") == float(row["C"])
         and baseline_time < timestamp(event["timestamp"]) < first_time),
        key=lambda event: timestamp(event["timestamp"]),
    )
    events = inherited + feedback
    relevant = positive_names(events)
    if len(events) != int(row["feedback_rounds"]) or len(relevant) != int(row["positive_count"]):
        raise ValueError(f"Feedback labels differ from the A/B experiment: {query}, C={row['C']}")
    return relevant


def quality(ranking, relevant):
    """Use the same six binary-feedback measures as matrix A and clipped B."""
    scores = {}
    for cutoff in CUTOFFS:
        if len(ranking) < cutoff:
            scores.update({f"{name}_at_{cutoff}": "" for name in MEASURES})
            continue
        hits = [int(name in relevant) for name in ranking[:cutoff]]
        count = sum(hits)
        precision = count / cutoff
        recall = count / len(relevant)
        discounts = [1 / math.log2(rank + 1) for rank in range(1, cutoff + 1)]
        dcg = sum(hit * discount for hit, discount in zip(hits, discounts))
        idcg = sum(discounts[:min(len(relevant), cutoff)])
        seen = 0
        ap = 0.0
        for rank, hit in enumerate(hits, 1):
            seen += hit
            if hit:
                ap += seen / rank
        scores.update({
            f"precision_at_{cutoff}": precision,
            f"recall_at_{cutoff}": recall,
            f"f1_at_{cutoff}": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            f"ndcg_at_{cutoff}": min(1.0, max(0.0, dcg / idcg)),
            f"ap_at_{cutoff}": ap / len(relevant),
            f"rr_at_{cutoff}": next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0),
        })
    return scores


def api_ranking(query):
    url = API + "?" + urlencode({"text": query, "metric": "cosine", "num_results": 100})
    requested_at = datetime.now(timezone.utc).isoformat()
    with urlopen(url, timeout=90) as response:
        payload = json.load(response)
    if payload.get("distance_metric") != "cosine" or payload.get("query_text") != query:
        raise ValueError(f"API returned another query or metric for {query!r}")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 100:
        raise ValueError(f"Expected 100 API results for {query!r}, got {len(results) if isinstance(results, list) else type(results)}")
    ids = [int(result["index"]) for result in results]
    names = [str(result["image_name"]) for result in results]
    distances = [float(result["distance"]) for result in results]
    if (len(set(ids)) != 100 or len(set(names)) != 100 or
            not all(math.isfinite(value) for value in distances)):
        raise ValueError(f"Invalid API result list for {query!r}")
    return {"query": query, "requested_at_utc": requested_at,
            "received_at_utc": datetime.now(timezone.utc).isoformat(),
            "url": url, "payload": payload}


def compare_logged(query, captured, reference_row):
    folder = MATRICES / reference_row["account"] / reference_row["baseline_matrix"]
    events = json.loads((folder / "queries.json").read_text())
    logged = next(event for event in events if event.get("timestamp") == reference_row["baseline_timestamp"])
    if (logged.get("distance_metric") != "cosine" or
            logged.get("distance_mode") != "dot_product" or
            logged.get("scaling_factor") != 1.0):
        raise ValueError(f"The historical reference is not an identity IP search: {query!r}")
    actual = captured["payload"]["results"]
    expected = logged["results"][:100]
    old = {int(result["index"]): result for result in expected}
    new = {int(result["index"]): result for result in actual}
    overlap = old.keys() & new.keys()
    max_difference = (max(abs(float(old[i]["distance"]) - float(new[i]["distance"]))
                          for i in overlap) if overlap else "")
    return {"query": query, "logged_count": len(expected), "api_count": len(actual),
            "same_id_set": old.keys() == new.keys(),
            "same_order": list(old) == list(new),
            "same_names_by_id": all(old[i]["image_name"] == new[i]["image_name"] for i in overlap),
            "max_distance_difference": max_difference,
            "same_results": (old.keys() == new.keys() and
                             all(old[i]["image_name"] == new[i]["image_name"] for i in overlap) and
                             max_difference != "" and max_difference <= 1e-6)}


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    with REFERENCE.open(newline="") as file:
        reference = list(csv.DictReader(file))
    if len(reference) != 400 or len({(row["query"], row["C"]) for row in reference}) != 400:
        raise ValueError("Expected the 400 selected query–C matrices")
    queries = list(dict.fromkeys(row["query"] for row in reference))
    if len(queries) != 80:
        raise ValueError("Expected 80 distinct queries")

    account_events = {}
    for account in {row["account"] for row in reference}:
        account_events[account] = [
            (path.parent, event)
            for path in (MATRICES / account).glob("matrix_*/feedback_log.json")
            for event in json.loads(path.read_text())
        ]
    labels = {(row["query"], row["C"]): feedback_positives(row, account_events)
              for row in reference}

    captured = {}
    for number, query in enumerate(queries, 1):
        captured[query] = api_ranking(query)
        if number % 10 == 0:
            print(f"Fetched {number}/80 unpersonalized API rankings", flush=True)

    first_by_query = {row["query"]: row for row in reversed(reference)}
    audit = [compare_logged(query, captured[query], first_by_query[query]) for query in queries]
    quality_rows = []
    for row in reference:
        query, C = row["query"], row["C"]
        result = captured[query]
        ranking = [item["image_name"] for item in result["payload"]["results"]]
        scores = quality(ranking, labels[(query, C)])
        quality_rows.append({"query": query, "C": C, "account": row["account"],
                             "matrix": row["matrix"], "positive_count": len(labels[(query, C)]),
                             "api_result_count": len(ranking),
                             "api_received_at_utc": result["received_at_utc"],
                             **{f"ip_{name}": value for name, value in scores.items()}})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = {"api": API, "metric": "cosine", "num_results": 100,
           "captured_at_utc": datetime.now(timezone.utc).isoformat(),
           "rankings": [captured[query] for query in queries]}
    path = OUTPUT / "profimedia_api_rankings.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)
    write_csv(OUTPUT / "profimedia_api_vs_logged_identity.csv", audit)
    write_csv(OUTPUT / "profimedia_api_feedback_quality.csv", quality_rows)
    print(f"Saved {len(queries)} API rankings and {len(quality_rows)} query–C scores; "
          f"{sum(row['same_results'] for row in audit)}/80 match logged identity results", flush=True)


if __name__ == "__main__":
    main()
