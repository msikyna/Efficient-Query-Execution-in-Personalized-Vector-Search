"""Boundary-count and saved-data reconciliation checks for the offline explorer."""

import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

from build_query_matrix_report import (
    DEFAULT_DISTRIBUTION, DistributionSource, as_float32, build_payload,
    histogram_prediction, write_report,
)


def distribution(values, edges):
    """Independent tiny histogram fixture, including NumPy's final closed edge."""
    counts = [0] * (len(edges) - 1)
    for value in values:
        for i, (left, right) in enumerate(zip(edges, edges[1:])):
            if left <= value < right or (i == len(counts) - 1 and value == right):
                counts[i] += 1
                break
        else:
            raise ValueError("Fixture value outside edges")
    return [[left, right, count] for left, right, count in zip(edges, edges[1:], counts)], dict(
        count=len(values), minimum=min(values), maximum=max(values))


class HistogramPredictionTests(unittest.TestCase):
    def test_strict_ip_and_inclusive_l2_at_edges_and_extrema(self):
        values = [0, 0, 1, 1, 1.5, 2]
        bins, summary = distribution(values, [0, 1, 2])
        for threshold in (-1, 0, math.nextafter(0, 1), 0.5, 1, 1.5, 2, 3):
            for direction in ("gt", "le"):
                with self.subTest(threshold=threshold, direction=direction):
                    actual = sum(v > threshold if direction == "gt" else v <= threshold for v in values)
                    result = histogram_prediction(bins, summary, threshold, direction, actual)
                    self.assertTrue(result["contains_measured"])
                    self.assertLessEqual(result["lower"], result["estimate"])
                    self.assertLessEqual(result["estimate"], result["upper"])
                    self.assertEqual(result["fraction_lower"], result["lower"] / len(values))
        # A whole bin beginning exactly at a strict cutoff is not guaranteed in.
        strict = histogram_prediction(bins, summary, 1, "gt")
        self.assertEqual((strict["lower"], strict["upper"]), (1, 4))
        # The exact maximum forces at least one observation to remain outside.
        inclusive = histogram_prediction(bins, summary, 1, "le")
        self.assertEqual((inclusive["lower"], inclusive["upper"]), (2, 5))

    def test_extrema_inside_bins_yield_exact_empty_and_full_counts(self):
        values = [0.2, 0.2, 0.6, 1.4, 1.8]
        bins, summary = distribution(values, [0, 1, 2])
        for direction, threshold, expected in (
                ("gt", 0.1, 5), ("gt", 1.8, 0), ("gt", 2, 0),
                ("le", 0.1, 0), ("le", 1.8, 5), ("le", 2, 5)):
            with self.subTest(direction=direction, threshold=threshold):
                result = histogram_prediction(bins, summary, threshold, direction)
                self.assertEqual((result["lower"], result["estimate"], result["upper"]),
                                 (expected, expected, expected))
        # At the measured minimum, strict IP excludes at least one observation.
        at_min = histogram_prediction(bins, summary, 0.2, "gt")
        self.assertLess(at_min["upper"], len(values))
        at_min_l2 = histogram_prediction(bins, summary, 0.2, "le")
        self.assertGreaterEqual(at_min_l2["lower"], 1)

    def test_constant_population_and_single_bin_extrema(self):
        for values in ([0.5] * 7, [0, 0.5, 1]):
            bins, summary = distribution(values, [0, 1])
            for threshold in (0, 0.25, 0.5, 0.75, 1):
                for direction in ("gt", "le"):
                    actual = sum(v > threshold if direction == "gt" else v <= threshold for v in values)
                    result = histogram_prediction(bins, summary, threshold, direction, actual)
                    self.assertTrue(result["contains_measured"])
                    if len(set(values)) == 1:
                        self.assertEqual(result["lower"], actual)
                        self.assertEqual(result["upper"], actual)

    def test_interpolated_estimate_and_float32_cutoff(self):
        bins, summary = distribution([0, 0.1, 0.3, 0.7, 1], [0, 1])
        result = histogram_prediction(bins, summary, 0.4, "le")
        self.assertEqual(result["estimate"], 2)
        # A float64 threshold immediately above a float32 value rounds back to it.
        value = 0.25
        cutoff = math.nextafter(value, 1)
        self.assertGreater(cutoff, value)
        self.assertEqual(as_float32(cutoff), value)


class SourceAndReportTests(unittest.TestCase):
    def test_zip_ignores_macos_metadata_and_reads_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("__MACOSX/run/run_metadata.json", "{}")
                archive.writestr("run/run_metadata.json", '{"status":"complete"}')
                archive.writestr("run/example.csv", "value\n123\n")
            source = DistributionSource(path)
            self.addCleanup(source.close)
            self.assertEqual(source.read_json("run_metadata.json")["status"], "complete")
            self.assertEqual(list(source.rows("example.csv")), [{"value": "123"}])

    def test_html_payload_escapes_script_text_and_exports_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            template = directory / "template.html"
            template.write_text('<script type="application/json">__REPORT_DATA__</script>')
            payload = dict(query="</script>&", summary={"searches": 1}, summaries={"by_k": [{"k": 10}]})
            output = write_report(payload, [{"query": "car", "k": 10}], directory / "report.html", template)
            text = output.read_text()
            encoded = text.split('type="application/json">')[1].split("</script>")[0]
            self.assertNotIn("<", encoded)
            self.assertEqual(json.loads(encoded), payload)
            self.assertTrue((directory / "query_matrix_searches.csv").is_file())
            self.assertTrue((directory / "query_matrix_summary_by_k.csv").is_file())


@unittest.skipUnless(DEFAULT_DISTRIBUTION.is_dir(), "Saved production distributions unavailable")
class SavedResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload, cls.rows = build_payload()

    def test_all_saved_searches_reconcile(self):
        payload = self.payload
        self.assertEqual(len(payload["queries"]), 80)
        self.assertEqual(len(self.rows), 1600)
        self.assertEqual(len({(r["query_id"], r["C"], r["k"]) for r in self.rows}), 1600)
        validation = payload["metadata"]["validation"]
        self.assertEqual(validation["ip_count_interval_matches"], 1600)
        self.assertEqual(validation["full_corpus_ip_prediction_matches"], 1600)
        self.assertTrue(validation["float32_candidate_counts_identical"])
        self.assertEqual(payload["summary"]["full_corpus_count"], 810)
        self.assertEqual(payload["summary"]["full_corpus_below_2_count"], 628)
        self.assertEqual(payload["summary"]["same_refined_set_count"], 1600)
        # The actual-norm L2 scan is not the same numerical predicate as FlatIP.
        self.assertEqual(validation["l2_count_interval_matches"], 1589)

    def test_chart_histograms_preserve_all_population_mass(self):
        population = self.payload["metadata"]["dataset_size"]
        for query in self.payload["queries"]:
            self.assertEqual(len(query["matrices"]), 5)
            for matrix in query["matrices"]:
                self.assertEqual([s["k"] for s in matrix["searches"]], [10, 20, 50, 100])
            for metric in query["metrics"].values():
                bins = metric["bins"]
                self.assertEqual(sum(b[2] for b in bins), population)
                self.assertAlmostEqual(sum(b[3] for b in bins), 1)
                self.assertEqual(bins[-1][4], 1)
                self.assertEqual(bins[-1][5], 0)


if __name__ == "__main__":
    unittest.main()
