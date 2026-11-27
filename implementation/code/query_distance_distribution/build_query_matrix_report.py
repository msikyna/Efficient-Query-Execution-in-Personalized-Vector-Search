#!/usr/bin/env python3
"""Join saved exhaustive distributions and FlatIP searches into an offline report.

This reads existing results only: it never loads the 60 GB index or reruns a search.
The standard library is sufficient. All displayed statistics are calculated here;
the HTML template only selects records, formats values, and draws their charts.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import struct
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_DISTRIBUTION = (REPO / "results/query_distance_distribution/HPC_Profimedia_Flat/"
                        "run_034_full_8cpu")
DEFAULT_FLAT_RESULTS = (REPO / "results/query_adjusted_top_k/HPC_Profimedia_Flat/"
                       "run_032_full_8cpu")
DEFAULT_OUTPUT = REPO / "results/query_distance_distribution/analysis/query_matrix_distribution.html"
DEFAULT_MANIFEST = HERE.parent / "shared/matrices/matrix_manifest.json"
DEFAULT_QUERY_CACHE = HERE.parent / "shared/query_embeddings/clip_query_vectors_vit_l14_single.npz"
EXPECTED_C = (0.008, 0.04, 0.12, 0.4, 0.9)
EXPECTED_K = (10, 20, 50, 100)
METRICS = ("inner_product", "euclidean_distance")



def provenance_path(path):
    """Name repository inputs without recording the local checkout location."""
    resolved = Path(path).resolve()
    try:
        return str(Path('/path/to/anonymous_vector_search') / resolved.relative_to(REPO))
    except ValueError:
        return str(Path('/path/to/experiment_data') / resolved.name)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_float32(value):
    """Round the radius exactly as FAISS's float range-search argument does."""
    return struct.unpack("f", struct.pack("f", value))[0]


def numeric_record(row, text_fields=()):
    result = {}
    for key, value in row.items():
        if key in text_fields:
            result[key] = value
        elif value == "":
            result[key] = None
        elif value in ("True", "False"):
            result[key] = value == "True"
        else:
            try:
                result[key] = int(value)
            except ValueError:
                result[key] = float(value)
            require(math.isfinite(result[key]), f"Nonfinite {key}: {value}")
    return result


class DistributionSource:
    """Read a single result directory or its ZIP without extracting files."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.archive = None
        self.prefix = ""
        if self.path.is_file() and zipfile.is_zipfile(self.path):
            self.archive = zipfile.ZipFile(self.path)
            matches = [name for name in self.archive.namelist()
                       if not name.startswith("__MACOSX/")
                       and Path(name).name == "run_metadata.json"]
            require(len(matches) == 1, "ZIP must contain one distribution run_metadata.json")
            self.prefix = matches[0][:-len("run_metadata.json")]
        else:
            require((self.path / "run_metadata.json").is_file(),
                    f"No run_metadata.json in {self.path}")

    def close(self):
        if self.archive:
            self.archive.close()

    @contextmanager
    def binary(self, name):
        stream = (self.archive.open(self.prefix + name) if self.archive
                  else (self.path / name).open("rb"))
        try:
            yield stream
        finally:
            stream.close()

    def read_json(self, name):
        with self.binary(name) as stream:
            return json.load(stream)

    def rows(self, name):
        with self.binary(name) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
                yield from csv.DictReader(text)

    def digest(self, name):
        digest = hashlib.sha256()
        with self.binary(name) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


def histogram_prediction(bins, summary, threshold, direction, measured=None):
    """Bound a count from exact histogram counts and observed extrema.

    NumPy histogram bins are [lower, upper), with the final right edge included.
    ``gt`` means strict x > threshold; ``le`` means x <= threshold. A threshold
    on a lower edge is consequently not assumed to include a strict-IP bin.
    At least one observation occurs at each distinct observed extremum; those
    facts tighten the otherwise unknown count within the intersected bin.

    Bounds concern the saved float64 population, not numerical errors in FAISS.
    The point estimate assumes uniform values within the occupied portion of
    a boundary bin and is clipped to the rigorous histogram count bounds.
    """
    require(direction in ("gt", "le"), f"Unsupported direction: {direction}")
    population = int(summary["count"])
    minimum, maximum = summary["minimum"], summary["maximum"]
    qualifies = (lambda value: value > threshold) if direction == "gt" else (lambda value: value <= threshold)
    lower = upper = 0
    estimate = 0.0
    for index, item in enumerate(bins):
        left, right, count = item[:3]
        count = int(count)
        if not count:
            continue
        lo, hi = max(left, minimum), min(right, maximum)
        require(lo <= hi, "Occupied histogram bin outside measured extrema")
        final_bin = index == len(bins) - 1
        # An excluded upper endpoint can make a <= test exact at the right edge.
        all_qualify = lo > threshold if direction == "gt" else hi <= threshold
        none_qualify = hi <= threshold if direction == "gt" else lo > threshold
        if all_qualify:
            lower += count
            upper += count
            estimate += count
            continue
        if none_qualify:
            continue
        required = [value for value in sorted({minimum, maximum})
                    if left <= value and (value < right or (final_bin and value <= right))]
        forced_in = sum(qualifies(value) for value in required)
        forced_out = len(required) - forced_in
        require(len(required) <= count, "Histogram/extrema are inconsistent")
        bin_lower, bin_upper = forced_in, count - forced_out
        lower += bin_lower
        upper += bin_upper
        if hi == lo:
            predicted = count * int(qualifies(lo))
        else:
            fraction = ((hi - threshold) / (hi - lo) if direction == "gt"
                        else (threshold - lo) / (hi - lo))
            predicted = count * max(0.0, min(1.0, fraction))
        estimate += max(bin_lower, min(bin_upper, predicted))
    require(0 <= lower <= estimate <= upper <= population,
            f"Invalid histogram bounds {lower}, {estimate}, {upper} / {population}")
    return dict(lower=lower, estimate=estimate, upper=upper,
                fraction_lower=lower / population,
                fraction_estimate=estimate / population,
                fraction_upper=upper / population,
                contains_measured=None if measured is None else lower <= measured <= upper)


def load_distributions(source):
    metadata = source.read_json("run_metadata.json")
    require(metadata.get("status") == "complete", "Distribution run is incomplete")
    require(metadata.get("query_count") == 80, "Expected all 80 queries")
    population = metadata["dataset_size"]
    require(population == 19569280, "Expected the complete 19,569,280-vector corpus")
    queries = {}
    for raw in source.rows("query_distribution_summary.csv"):
        row = numeric_record(raw, ("dataset", "query_id", "query", "metric"))
        require(row["dataset_size"] == population and row["count"] == population,
                "Distribution summary population mismatch")
        require(row["metric"] in METRICS, "Unexpected distribution metric")
        query = queries.setdefault(row["query"], dict(query_id=row["query_id"], query=row["query"],
                                                    query_norm=row["query_norm"], metrics={}))
        require(query["query_id"] == row["query_id"], "Query ID mismatch")
        require(row["metric"] not in query["metrics"], "Duplicate distribution summary")
        summary = {key: value for key, value in row.items()
                   if key not in ("dataset", "dataset_size", "query_id", "query", "query_norm", "metric")}
        require(summary["minimum"] <= summary["mean"] <= summary["maximum"],
                "Summary mean outside observed support")
        query["metrics"][row["metric"]] = dict(summary=summary, bins=[])
    require(len(queries) == 80, "Expected 80 distinct distribution queries")
    require(len({query["query_id"] for query in queries.values()}) == 80, "Duplicate query IDs")
    require(all(set(q["metrics"]) == set(METRICS) for q in queries.values()),
            "Each query must have both IP and L2 distributions")
    cumulative_counts = defaultdict(int)
    for row in source.rows("query_distribution_histograms.csv"):
        require(row["query"] in queries and row["metric"] in METRICS, "Unknown histogram query/metric")
        query = queries[row["query"]]
        require(row["query_id"] == query["query_id"], "Histogram query ID mismatch")
        require(int(row["dataset_size"]) == population, "Histogram population mismatch")
        bins = query["metrics"][row["metric"]]["bins"]
        require(int(row["bin"]) == len(bins), "Histogram bins must be complete and ordered")
        left, right, count = float(row["lower"]), float(row["upper"]), int(row["count"])
        require(math.isfinite(left) and math.isfinite(right) and left < right and count >= 0,
                "Invalid histogram bin")
        require(not bins or bins[-1][1] == left, "Histogram bins are not contiguous")
        key = (row["query"], row["metric"])
        cumulative_counts[key] += count
        cumulative = cumulative_counts[key]
        require(int(row["cumulative_count"]) == cumulative, "Histogram cumulative count mismatch")
        require(math.isclose(float(row["fraction"]), count / population, abs_tol=1e-14),
                "Histogram fraction mismatch")
        require(math.isclose(float(row["cumulative_fraction"]), cumulative / population, abs_tol=1e-14),
                "Histogram cumulative fraction mismatch")
        bins.append([left, right, count, count / population, cumulative / population,
                     (population - cumulative) / population])
    for query in queries.values():
        for distribution in query["metrics"].values():
            bins, summary = distribution["bins"], distribution["summary"]
            require(len(bins) == metadata["histogram_bins"], "Incomplete histogram")
            require(sum(b[2] for b in bins) == population, "Histogram does not cover all vectors")
            require(bins[0][0] <= summary["minimum"] <= summary["maximum"] <= bins[-1][1],
                    "Measured extrema are outside histogram range")
    norm_rows = list(source.rows("vector_norm_summary.csv"))
    require(len(norm_rows) == 1, "Expected one vector norm summary")
    norm_summary = numeric_record(norm_rows[0], ("dataset",))
    require(norm_summary["count"] == population, "Vector norm population mismatch")
    return metadata, queries, norm_summary


def load_flat_results(directory, queries):
    paths = sorted(Path(directory).glob("*_query_adjusted.csv"))
    require(len(paths) == 4, "Expected four k-specific FlatIP CSVs")
    rows_by_key = defaultdict(dict)
    files = []
    text_fields = ("query", "dataset", "cache_dtype", "cache_state")
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            for raw in csv.DictReader(stream):
                # Empty diagnostics are ignored; populated detail strings are retained.
                row = numeric_record(raw, text_fields + tuple(key for key in raw if key.endswith("_details")))
                require(row["query"] in queries, f"Unknown FlatIP query: {row['query']}")
                require(row["C"] in EXPECTED_C and row["k"] in EXPECTED_K, "Unexpected C or k")
                require(row["dataset"] == "Profimedia" and row["dataset_size"] == 20000000,
                        "Unexpected FlatIP dataset label")
                require(row["cache_dtype"] in ("float32", "float64"), "Unexpected cache dtype")
                key = (row["query"], row["C"], row["k"])
                require(row["cache_dtype"] not in rows_by_key[key], f"Duplicate FlatIP row: {key}")
                rows_by_key[key][row["cache_dtype"]] = row
        files.append(dict(path=provenance_path(path), sha256=sha256_file(path)))
    require(len(rows_by_key) == 1600, "Expected 80 × 5 × 4 distinct FlatIP searches")
    result = []
    for query in queries:
        for c in EXPECTED_C:
            for k in EXPECTED_K:
                pair = rows_by_key[(query, c, k)]
                require(set(pair) == {"float32", "float64"}, f"Missing cache dtype for {(query, c, k)}")
                for field in ("cached_candidates", "adjusted_candidates"):
                    require(pair["float32"][field] == pair["float64"][field],
                            f"Candidate counts depend on cache dtype: {(query, c, k, field)}")
                result.append(pair["float64"])
    return result, files


SUMMARY_MEASURES = ("cached_candidates", "adjusted_candidates", "cached_refined", "adjusted_refined",
                    "cached_fraction", "adjusted_fraction", "refined_fraction", "adjusted_refined_fraction",
                    "scaling_factor", "rM", "rE", "candidate_reduction_fraction")


def summarize(searches, **tags):
    count = len(searches)
    full = sum(s["full_corpus_observed"] for s in searches)
    result = dict(**tags, searches=count, full_corpus_count=full,
                  full_corpus_fraction=full / count, full_corpus_percent=100 * full / count,
                  adjusted_full_corpus_count=sum(s["adjusted_full_corpus_observed"] for s in searches),
                  rE_ge_2_count=sum(s["rE"] >= 2 for s in searches),
                  full_corpus_below_2_count=sum(s["full_corpus_observed"] and s["rE"] < 2 for s in searches),
                  ip_prediction_contains_measured_count=sum(s["ip_prediction"]["contains_measured"] for s in searches),
                  l2_prediction_contains_measured_count=sum(s["l2_prediction"]["contains_measured"] for s in searches),
                  same_refined_set_count=sum(s["same_cached_adjusted_refined_set"] for s in searches),
                  same_top_k_count=sum(s["same_cached_adjusted_top_k"] for s in searches))
    for field in SUMMARY_MEASURES:
        values = [s[field] for s in searches]
        result["mean_" + field] = statistics.fmean(values)
        result["median_" + field] = statistics.median(values)
    return result


def build_payload(distribution=DEFAULT_DISTRIBUTION, flat_results=DEFAULT_FLAT_RESULTS,
                  manifest=DEFAULT_MANIFEST, query_cache=DEFAULT_QUERY_CACHE):
    """Return a validated, JSON-safe report payload and flat joined export rows."""
    source = DistributionSource(distribution)
    try:
        metadata, queries, norm_summary = load_distributions(source)
        source_hashes = {name: source.digest(name) for name in (
            "run_metadata.json", "query_distribution_summary.csv",
            "query_distribution_histograms.csv", "vector_norm_summary.csv")}
        source_member = source.prefix
    finally:
        source.close()
    population = metadata["dataset_size"]
    manifest, query_cache = Path(manifest), Path(query_cache)
    manifest_hash, cache_hash = sha256_file(manifest), sha256_file(query_cache)
    require(manifest_hash == metadata["manifest_sha256"], "Matrix manifest SHA256 differs from distribution run")
    require(cache_hash == metadata["query_cache_sha256"], "Query cache SHA256 differs from distribution run")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    matrices = {}
    for record in manifest_data["matrices"]:
        key = (record["query"], record["C"])
        require(key not in matrices, "Duplicate manifest query/C matrix")
        require(record["query"] in queries and record["query_id"] == queries[record["query"]]["query_id"],
                "Manifest query identity differs from distribution run")
        require(record["C"] in EXPECTED_C, "Unexpected manifest C")
        matrices[key] = record
    require(len(matrices) == 400, "Expected all 400 query/C matrices")
    flat_rows, flat_files = load_flat_results(flat_results, queries)
    searches = []
    exports = []
    by_query = defaultdict(list)
    by_matrix = defaultdict(list)
    for row in flat_rows:
        query = queries[row["query"]]
        ip, l2 = (query["metrics"][metric] for metric in METRICS)
        cutoff = max(-1.0, min(1.0, 1 - row["rE"] ** 2 / 2))
        faiss_cutoff = as_float32(cutoff)
        require(math.isclose(row["rE"], row["scaling_factor"] * row["rM"], rel_tol=1e-14),
                "Saved Euclidean radius does not equal scaling factor × rM")
        for field in ("cached_candidates", "adjusted_candidates", "cached_refined", "adjusted_refined"):
            require(isinstance(row[field], int) and 0 <= row[field] <= population, f"Invalid {field}")
        require(row["cached_refined"] <= row["cached_candidates"] and
                row["adjusted_refined"] <= row["adjusted_candidates"], "Refined count exceeds candidates")
        require(row["rM"] > 0 and row["scaling_factor"] > 0, "Nonpositive radius/scaling factor")
        search = {field: row[field] for field in (
            "k", "scaling_factor", "rM", "rE", "cached_candidates", "cached_refined",
            "adjusted_candidates", "adjusted_refined", "adjusted_radius", "adjusted_radius_squared",
            "adjusted_ip_cutoff", "a_min", "min_vector_norm_squared", "cached_top_k_returned",
            "adjusted_top_k_returned", "same_cached_adjusted_refined_set", "same_cached_adjusted_top_k")}
        search.update({field: value for field, value in row.items()
                       if value is not None and (field.endswith("_time") or field.endswith("_saving_ms"))})
        search.update(threshold=row["rM"] ** 2, ip_cutoff=cutoff, faiss_ip_cutoff=faiss_cutoff,
                      adjusted_faiss_ip_cutoff=as_float32(row["adjusted_ip_cutoff"]),
                      cached_fraction=row["cached_candidates"] / population,
                      adjusted_fraction=row["adjusted_candidates"] / population,
                      refined_fraction=row["cached_refined"] / population,
                      adjusted_refined_fraction=row["adjusted_refined"] / population,
                      candidate_reduction_fraction=(1 - row["adjusted_candidates"] / row["cached_candidates"]
                                                    if row["cached_candidates"] else 0.0),
                      full_corpus_observed=row["cached_candidates"] == population,
                      adjusted_full_corpus_observed=row["adjusted_candidates"] == population,
                      full_corpus_ip_predicted=faiss_cutoff < ip["summary"]["minimum"],
                      full_corpus_l2_predicted=row["rE"] >= l2["summary"]["maximum"],
                      full_corpus_radius_ip=math.sqrt(max(0.0, 2 - 2 * ip["summary"]["minimum"])),
                      ip_prediction=histogram_prediction(ip["bins"], ip["summary"], faiss_cutoff,
                                                         "gt", row["cached_candidates"]),
                      l2_prediction=histogram_prediction(l2["bins"], l2["summary"], row["rE"],
                                                         "le", row["cached_candidates"]))
        search["full_corpus_scaling_ip"] = search["full_corpus_radius_ip"] / row["rM"]
        search["full_corpus_scaling_l2"] = l2["summary"]["maximum"] / row["rM"]
        for field, count in (("cached_candidate_fraction", "cached_candidates"),
                             ("adjusted_candidate_fraction", "adjusted_candidates")):
            require(math.isclose(row[field], row[count] / population, abs_tol=1e-14),
                    "Saved candidate fraction differs from actual corpus size")
        searches.append(search)
        by_query[row["query"]].append(search)
        by_matrix[(row["query"], row["C"])].append(search)
        export = dict(query_id=query["query_id"], query=query["query"], C=row["C"],
                      matrix_path=matrices[(query["query"], row["C"])]["matrix_file"],
                      dataset_size=population, nominal_dataset_size=row["dataset_size"], cache_dtype="float64")
        for field, value in search.items():
            if isinstance(value, dict):
                export.update({field + "_" + key: item for key, item in value.items()})
            else:
                export[field] = value
        export.update(minimum_ip=ip["summary"]["minimum"], maximum_l2=l2["summary"]["maximum"])
        exports.append(export)
    summaries = dict(by_C=[], by_k=[], by_C_k=[], by_query=[])
    for c in EXPECTED_C:
        selected = [s for (name, value), group in by_matrix.items() if value == c for s in group]
        summaries["by_C"].append(summarize(selected, C=c))
        for k in EXPECTED_K:
            summaries["by_C_k"].append(summarize([s for s in selected if s["k"] == k], C=c, k=k))
    for k in EXPECTED_K:
        summaries["by_k"].append(summarize([s for s in searches if s["k"] == k], k=k))
    for query in queries.values():
        query["summary"] = summarize(by_query[query["query"]], query_id=query["query_id"], query=query["query"])
        summaries["by_query"].append(query["summary"])
        query["matrices"] = []
        for c in EXPECTED_C:
            record = matrices[(query["query"], c)]
            group = by_matrix[(query["query"], c)]
            factor = group[0]["scaling_factor"]
            require(all(s["scaling_factor"] == factor for s in group), "Scaling factor changes across k")
            matrix_metadata = manifest.parent / record["metadata_file"]
            require(matrix_metadata.is_file(), f"Missing matrix metadata: {matrix_metadata}")
            require((manifest.parent / record["matrix_file"]).is_file(),
                    f"Missing learned matrix: {record['matrix_file']}")
            saved_factor = json.loads(matrix_metadata.read_text())["scaling_factor"]
            require(math.isclose(factor, saved_factor, rel_tol=1e-12),
                    f"Matrix metadata scaling differs from FlatIP: {record['matrix_file']}")
            query["matrices"].append(dict(C=c, matrix_path=record["matrix_file"], scaling_factor=factor,
                                          searches=sorted(group, key=lambda s: s["k"])))
        # Retain every nonzero bin and the contiguous range between them, plus
        # one adjacent empty bin on each side for chart context.
        for metric_data in query["metrics"].values():
            bins = metric_data["bins"]
            occupied = [i for i, item in enumerate(bins) if item[2]]
            metric_data["bins"] = bins[max(0, occupied[0] - 1):occupied[-1] + 2]
    overall = summarize(searches)
    for metric, short in (("inner_product", "ip"), ("euclidean_distance", "l2")):
        distributions = [q["metrics"][metric]["summary"] for q in queries.values()]
        mean = statistics.fmean(d["mean"] for d in distributions)
        variance = statistics.fmean(d["std_population"] ** 2 + (d["mean"] - mean) ** 2
                                    for d in distributions)
        overall.update({f"global_{short}_minimum": min(d["minimum"] for d in distributions),
                        f"global_{short}_maximum": max(d["maximum"] for d in distributions),
                        f"pooled_{short}_mean": mean, f"pooled_{short}_std_population": math.sqrt(variance)})
    validation = dict(manifest_sha256_matches=True, query_cache_sha256_matches=True,
                      all_query_matrix_k_combinations_present=True, all_histograms_cover_corpus=True,
                      float32_candidate_counts_identical=True, source_flat_rows=3200,
                      unique_flat_searches=len(searches),
                      ip_count_interval_matches=sum(s["ip_prediction"]["contains_measured"] for s in searches),
                      l2_count_interval_matches=sum(s["l2_prediction"]["contains_measured"] for s in searches),
                      full_corpus_ip_prediction_matches=sum(s["full_corpus_ip_predicted"] == s["full_corpus_observed"]
                                                           for s in searches))
    metadata = dict(metadata, nominal_dataset_size=20000000, matrix_count=400, search_count=1600,
                    C_values=list(EXPECTED_C), k_values=list(EXPECTED_K), cache_dtype="float64",
                    norm_summary=norm_summary, validation=validation,
                    histogram_bin_columns=["lower", "upper", "count", "fraction", "cumulative_fraction", "above_fraction"],
                    timing_unit="milliseconds",
                    notes=[
                        "Candidate and refined counts are exact saved float64-cache FlatIP results. Float32-cache candidate counts agree for all 1,600 searches.",
                        "The FlatIP CSV dataset_size label is nominally 20,000,000. All fractions here use the actual 19,569,280 indexed vectors.",
                        "Histogram count bounds apply to the exhaustive float64 scan. The interpolated estimate assumes uniform values within the occupied portion of the threshold bin; it is not an exact count.",
                        "FAISS uses strict IP > cutoff with a float32 cutoff and float32 inner products. Scan values use float64 arithmetic on stored float32 vectors, so histogram bounds are not formal guarantees for numerically different FAISS scores.",
                        "True L2 distances retain the measured vector norms. The search conversion IP = 1 − rE²/2 assumes unit norms, so L2 coverage and saved FlatIP candidate counts can differ.",
                        "Full-corpus IP prediction compares the float32 cutoff with the measured minimum IP. full_corpus_radius_ip and full_corpus_scaling_ip are unit-norm critical values; strict IP requires a cutoff below the minimum, not equality.",
                        "The exhaustive histograms are centered at q. The adjusted search is centered at A q; its saved counts cannot be predicted from these original-query histograms.",
                        "The refined set uses the matrix quadratic-form test ≤ rM². Refined counts are saved search results, not inferred from IP or L2 histograms.",
                        "Pooled distribution statistics weight every query-image pair equally. Timings are the existing single-run measurements in milliseconds."])
    provenance = dict(distribution_source=provenance_path(distribution), distribution_zip_prefix=source_member,
                      distribution_files_sha256=source_hashes, flat_results=provenance_path(flat_results),
                      flat_files=flat_files, manifest_path=provenance_path(manifest), manifest_sha256=manifest_hash,
                      query_cache_path=provenance_path(query_cache), query_cache_sha256=cache_hash)
    payload = dict(metadata=metadata, provenance=provenance, summary=overall, summaries=summaries,
                   queries=sorted(queries.values(), key=lambda q: q["query_id"]))
    return payload, exports


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(payload, exports, output=DEFAULT_OUTPUT, template=None):
    output = Path(output)
    template = Path(template) if template else HERE / "query_matrix_report_template.html"
    text = template.read_text(encoding="utf-8")
    require(text.count("__REPORT_DATA__") == 1, "Template must have exactly one __REPORT_DATA__ placeholder")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace("&", "\\u0026")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text.replace("__REPORT_DATA__", encoded), encoding="utf-8")
    write_csv(output.parent / "query_matrix_searches.csv", exports)
    write_csv(output.parent / "query_matrix_summary_overall.csv", [payload["summary"]])
    for name, rows in payload["summaries"].items():
        write_csv(output.parent / f"query_matrix_summary_{name}.csv", rows)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", type=Path, default=DEFAULT_DISTRIBUTION,
                        help="Saved exhaustive distribution directory or ZIP")
    parser.add_argument("--flat-results", type=Path, default=DEFAULT_FLAT_RESULTS,
                        help="Directory containing the four saved FlatIP query-adjusted CSVs")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Offline HTML output path")
    args = parser.parse_args()
    payload, exports = build_payload(args.distribution, args.flat_results)
    output = write_report(payload, exports, args.output)
    validation = payload["metadata"]["validation"]
    print(f"Wrote {output}: 80 queries, 400 matrices, 1600 searches")
    print(f"Histogram IP intervals contain saved counts: {validation['ip_count_interval_matches']}/1600")
    print(f"Full corpus: {payload['summary']['full_corpus_count']}/1600; "
          f"with rE < 2: {payload['summary']['full_corpus_below_2_count']}")


if __name__ == "__main__":
    main()
