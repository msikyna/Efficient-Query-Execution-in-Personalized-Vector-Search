"""Full-population query distributions with bounded working memory."""

import csv
import json
from pathlib import Path

import numpy as np

PERCENTILES = (1, 5, 25, 50, 75, 90, 95, 99, 99.9, 99.99)


def select_extremes(values, ids, count, largest=False):
    """Select by value, breaking ties by the smallest FAISS row ID."""
    key = -values if largest else values
    if len(key) > count:
        boundary = np.partition(key, count - 1)[count - 1]
        eligible = np.flatnonzero(key <= boundary)
    else:
        eligible = np.arange(len(key))
    order = np.lexsort((ids[eligible], key[eligible]))[:count]
    selected = eligible[order]
    return values[selected], ids[selected]


class Distribution:
    """One histogram and stable population moments per row (query)."""

    def __init__(self, rows, edges, extremes=0):
        self.edges = np.asarray(edges, dtype=np.float64)
        if rows < 1 or len(self.edges) < 2 or not np.all(np.diff(self.edges) > 0):
            raise ValueError("Need rows and strictly increasing histogram edges")
        self.count = 0
        self.mean = np.zeros(rows)
        self.m2 = np.zeros(rows)
        self.minimum = np.full(rows, np.inf)
        self.maximum = np.full(rows, -np.inf)
        self.histogram = np.zeros((rows, len(edges) - 1), dtype=np.int64)
        self.extremes = extremes
        self.low = [(np.empty(0), np.empty(0, dtype=np.int64)) for _ in range(rows)]
        self.high = [(np.empty(0), np.empty(0, dtype=np.int64)) for _ in range(rows)]

    def add(self, values, first_id):
        """Merge a contiguous block; never drop underflow, overflow, or nonfinite values."""
        values = np.asarray(values, dtype=np.float64)
        if (values.ndim != 2 or values.shape[0] != len(self.mean) or
                not values.shape[1] or first_id != self.count):
            raise ValueError("Blocks must be nonempty and contiguous in FAISS-ID order")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite distribution value")
        if values.min() < self.edges[0] or values.max() > self.edges[-1]:
            raise ValueError("Value outside histogram range; refusing to discard it")
        size = values.shape[1]
        total = self.count + size
        block_mean = values.mean(axis=1)
        difference = block_mean - self.mean
        centered = values - block_mean[:, None]
        self.m2 += np.einsum("ij,ij->i", centered, centered)
        self.m2 += difference ** 2 * (self.count * size / total)
        self.mean += difference * (size / total)
        self.minimum = np.minimum(self.minimum, values.min(axis=1))
        self.maximum = np.maximum(self.maximum, values.max(axis=1))
        ids = np.arange(first_id, first_id + size, dtype=np.int64)
        for row, scores in enumerate(values):
            self.histogram[row] += np.histogram(scores, self.edges)[0]
            if self.extremes:
                for endpoints, largest in ((self.low, False), (self.high, True)):
                    block_values, block_ids = select_extremes(scores, ids, self.extremes, largest)
                    old_values, old_ids = endpoints[row]
                    endpoints[row] = select_extremes(
                        np.concatenate((old_values, block_values)),
                        np.concatenate((old_ids, block_ids)), self.extremes, largest)
        self.count = total

    def summary(self, row):
        """Exact moments; percentile estimates replace order statistics by bin midpoints."""
        if not self.count or int(self.histogram[row].sum()) != self.count:
            raise ValueError("Histogram does not account for every vector")
        result = dict(count=self.count, minimum=float(self.minimum[row]),
                      maximum=float(self.maximum[row]), mean=float(self.mean[row]),
                      std_population=float(np.sqrt(max(self.m2[row], 0.0) / self.count)))
        cumulative = np.cumsum(self.histogram[row])
        for percentile in PERCENTILES:
            # The same rank convention as numpy.quantile(method="linear").
            position = (self.count - 1) * percentile / 100
            ranks = np.array([np.floor(position), np.ceil(position)], dtype=np.int64)
            bins = np.searchsorted(cumulative, ranks + 1)
            lower = np.maximum(self.edges[bins], self.minimum[row])
            upper = np.minimum(self.edges[bins + 1], self.maximum[row])
            midpoints = (lower + upper) / 2
            fraction = position - ranks[0]
            estimate = (1 - fraction) * midpoints[0] + fraction * midpoints[1]
            result[f"p{percentile:g}_estimate"] = float(estimate)
        # Each order-statistic estimate is within half a bin width; interpolation preserves this.
        result["percentile_absolute_error_bound"] = float(np.max(np.diff(self.edges)) / 2)
        return result

    def histogram_rows(self, row):
        cumulative = 0
        for i, count in enumerate(self.histogram[row]):
            cumulative += int(count)
            yield dict(bin=i, lower=float(self.edges[i]), upper=float(self.edges[i + 1]),
                       count=int(count), fraction=float(count / self.count),
                       cumulative_count=cumulative, cumulative_fraction=cumulative / self.count)


def scan_index(index, queries, block_size=4096, bins=1000, extremes=10, progress=None,
               norm_progress=None):
    """Validate norms first, then score every FlatIP row against all queries once."""
    queries = np.asarray(queries, dtype=np.float64)
    if (queries.ndim != 2 or not len(queries) or queries.shape[1] != index.d or
            not np.isfinite(queries).all() or index.ntotal < 1 or
            block_size < 1 or bins < 2 or extremes < 1):
        raise ValueError("Invalid query dimensions or scan configuration")
    query_norms_squared = np.einsum("ij,ij->i", queries, queries)
    if np.any(np.abs(np.sqrt(query_norms_squared) - 1) > 1e-5):
        raise ValueError("Expected normalized CLIP query vectors")
    # A cheap norm pass catches corrupt vectors before the expensive query scan and
    # sets ranges that include outliers. One scalar per image adds about 157 MB.
    squared_norms = np.empty(index.ntotal, dtype=np.float64)
    for first in range(0, index.ntotal, block_size):
        count = min(block_size, index.ntotal - first)
        vectors = np.asarray(index.reconstruct_n(first, count), dtype=np.float64)
        if vectors.shape != (count, index.d) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid index vectors at row {first}")
        squared_norms[first:first + count] = np.einsum("ij,ij->i", vectors, vectors)
        if norm_progress:
            norm_progress(first + count, index.ntotal)
    norm_min, norm_max = np.sqrt([squared_norms.min(), squared_norms.max()])
    query_max = np.sqrt(query_norms_squared.max())
    ip_limit = max(1.01, norm_max * query_max + 1e-12)
    distance_limit = max(2.01, norm_max + query_max + 1e-12)
    distributions = {
        "inner_product": Distribution(len(queries), np.linspace(-ip_limit, ip_limit, bins + 1), extremes),
        "euclidean_distance": Distribution(len(queries), np.linspace(0, distance_limit, bins + 1), extremes),
    }
    norms = Distribution(1, np.linspace(min(0.999, norm_min), max(1.001, norm_max), bins + 1))
    norms.outside_unit_tolerance_count = 0
    for first in range(0, index.ntotal, block_size):
        count = min(block_size, index.ntotal - first)
        # FlatIP reconstruction returns the stored float32 values without PQ approximation.
        vectors = np.asarray(index.reconstruct_n(first, count), dtype=np.float64)
        if vectors.shape != (count, index.d) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid index vectors at row {first}")
        block_norms_squared = squared_norms[first:first + count]
        block_norms = np.sqrt(block_norms_squared)
        norms.add(block_norms[None, :], first)
        norms.outside_unit_tolerance_count += int(np.count_nonzero(np.abs(block_norms - 1) > 0.001))
        scores = queries @ vectors.T
        distributions["inner_product"].add(scores, first)
        distance_squared = query_norms_squared[:, None] + block_norms_squared[None, :] - 2 * scores
        if distance_squared.min() < -1e-10:
            raise ValueError("Unexpected negative squared distance")
        # Only roundoff at zero is clipped. The actual vector norms are retained.
        distances = np.sqrt(np.maximum(distance_squared, 0))
        distributions["euclidean_distance"].add(distances, first)
        if progress:
            progress(first + count, index.ntotal)
    for distribution in (*distributions.values(), norms):
        if not np.all(distribution.histogram.sum(axis=1) == index.ntotal):
            raise ValueError("Incomplete distribution scan")
    return distributions, norms


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def plot_data(distribution, row):
    bins = list(distribution.histogram_rows(row))
    occupied = np.flatnonzero(distribution.histogram[row])
    selected = bins[max(int(occupied[0]) - 1, 0):int(occupied[-1]) + 2]
    return dict(summary=distribution.summary(row), bins=[
        [b["lower"], b["upper"], b["count"], 100 * b["fraction"], 100 * b["cumulative_fraction"]]
        for b in selected])


def write_results(directory, records, names, distributions, norms, metadata):
    """Write CSVs and an offline HTML viewer from the same computed statistics."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tag = dict(dataset="Profimedia", dataset_size=norms.count)
    def query_tag(record):
        return dict(**tag, query_id=record["query_id"], query=record["query"],
                    query_norm=record["query_norm"])
    write_csv(directory / "query_distribution_summary.csv", (
        dict(**query_tag(record), metric=metric, **distribution.summary(i))
        for i, record in enumerate(records) for metric, distribution in distributions.items()))
    write_csv(directory / "query_distribution_histograms.csv", (
        dict(**query_tag(record), metric=metric, **row)
        for i, record in enumerate(records) for metric, distribution in distributions.items()
        for row in distribution.histogram_rows(i)))
    extreme_rows = []
    for i, record in enumerate(records):
        for metric, distribution in distributions.items():
            for end, endpoints in (("lowest", distribution.low), ("highest", distribution.high)):
                values, ids = endpoints[i]
                for rank, (value, image_id) in enumerate(zip(values, ids), 1):
                    extreme_rows.append(dict(**query_tag(record), metric=metric, end=end, rank=rank,
                                             faiss_id=int(image_id), image_name=str(names[image_id]),
                                             value=float(value)))
    write_csv(directory / "nearest_farthest_images.csv", extreme_rows)
    write_csv(directory / "vector_norm_summary.csv", [dict(
        **tag, **norms.summary(0), unit_norm_tolerance=0.001,
        outside_unit_tolerance_count=norms.outside_unit_tolerance_count)])
    write_csv(directory / "vector_norm_histogram.csv", (
        dict(**tag, **row) for row in norms.histogram_rows(0)))
    payload = dict(metadata=metadata, queries=[dict(
        **record, metrics={metric: plot_data(distribution, i)
                          for metric, distribution in distributions.items()},
        extremes=[r for r in extreme_rows if r["query_id"] == record["query_id"]])
        for i, record in enumerate(records)], norms=dict(
            **plot_data(norms, 0), outside_unit_tolerance_count=norms.outside_unit_tolerance_count))
    template = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace("&", "\\u0026")
    (directory / "query_distance_distribution.html").write_text(
        template.replace("__REPORT_DATA__", encoded), encoding="utf-8")
