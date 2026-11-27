"""Numerical checks on real small FlatIP indexes; no production data required."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import faiss
import numpy as np

from distribution import Distribution, PERCENTILES, scan_index, write_results
from preflight import inspect_flat_index, inspect_id_map


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(20261124)
        vectors = rng.normal(size=(257, 16)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        # Retain non-unit source norms to detect an incorrect sqrt(2 - 2*IP) shortcut.
        vectors *= np.linspace(0.9996, 1.0004, len(vectors), dtype=np.float32)[:, None]
        vectors[:4] = np.eye(16, dtype=np.float32)[[0, 0, 1, 1]]
        vectors[4] = -vectors[0]
        cls.vectors = vectors.astype(np.float64)
        cls.index = faiss.IndexFlatIP(16)
        cls.index.add(vectors)
        cls.queries = np.eye(16, dtype=np.float64)[:3]
        cls.expected = {
            "inner_product": cls.queries @ cls.vectors.T,
            "euclidean_distance": np.linalg.norm(
                cls.vectors[None, :, :] - cls.queries[:, None, :], axis=2),
        }

    def test_full_scan_matches_brute_force_at_different_block_sizes(self):
        for block in (1, 17, 128, 1000):
            with self.subTest(block=block):
                distributions, norms = scan_index(self.index, self.queries, block, 100, 10)
                for metric, result in distributions.items():
                    expected = self.expected[metric]
                    for row in range(len(self.queries)):
                        summary = result.summary(row)
                        self.assertEqual(summary["count"], len(self.vectors))
                        self.assertAlmostEqual(summary["mean"], expected[row].mean(), places=13)
                        self.assertAlmostEqual(summary["std_population"], expected[row].std(), places=13)
                        self.assertAlmostEqual(summary["minimum"], expected[row].min(), places=13)
                        self.assertAlmostEqual(summary["maximum"], expected[row].max(), places=13)
                        np.testing.assert_array_equal(
                            result.histogram[row], np.histogram(expected[row], result.edges)[0])
                        for p in PERCENTILES:
                            error = abs(summary[f"p{p:g}_estimate"] - np.percentile(expected[row], p))
                            self.assertLessEqual(error, summary["percentile_absolute_error_bound"] + 1e-14)
                        ids = np.arange(len(self.vectors))
                        for endpoints, sign in ((result.low, 1), (result.high, -1)):
                            order = np.lexsort((ids, sign * expected[row]))[:10]
                            actual_values, actual_ids = endpoints[row]
                            np.testing.assert_array_equal(actual_ids, order)
                            np.testing.assert_allclose(actual_values, expected[row, order], atol=1e-14)
                self.assertAlmostEqual(norms.summary(0)["mean"],
                                       np.linalg.norm(self.vectors, axis=1).mean(), places=13)

    def test_identical_values_and_linear_median_across_empty_bins(self):
        constant = Distribution(1, np.linspace(-1, 1, 11), extremes=2)
        constant.add(np.full((1, 5), 0.123), 0)
        self.assertEqual(constant.summary(0)["p50_estimate"], 0.123)
        self.assertEqual(constant.summary(0)["std_population"], 0)
        split = Distribution(1, np.linspace(0, 1, 11))
        split.add(np.array([[0.1, 0.9]]), 0)
        self.assertLessEqual(abs(split.summary(0)["p50_estimate"] - 0.5),
                             split.summary(0)["percentile_absolute_error_bound"])

    def test_histogram_edges_and_validation(self):
        distribution = Distribution(1, [0, 1, 2])
        distribution.add(np.array([[0, 1, 2]]), 0)
        np.testing.assert_array_equal(distribution.histogram, [[1, 2]])
        for value in (-0.1, 2.1, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Distribution(1, [0, 1, 2]).add(np.array([[value]]), 0)
        with self.assertRaises(ValueError):
            distribution.add(np.array([[1.0]]), 4)
        # Unexpected norms are part of the measured distribution, not a reason to lose the job.
        outlier = faiss.IndexFlatIP(16)
        outlier.add(np.ones((1, 16), dtype=np.float32))
        distributions, norms = scan_index(outlier, self.queries)
        self.assertEqual(norms.outside_unit_tolerance_count, 1)
        self.assertEqual(norms.summary(0)["mean"], 4)
        self.assertEqual(distributions["euclidean_distance"].summary(0)["count"], 1)
        bad = faiss.IndexFlatIP(16)
        bad.add(np.full((1, 16), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            scan_index(bad, self.queries)

    def test_outputs_reconcile_and_escape_query_text(self):
        distributions, norms = scan_index(self.index, self.queries, 17, 100, 4)
        records = [dict(query_id=f"Q{i+1:03d}", query=("</script>&\"" if i == 0 else f"Query {i}"),
                        query_norm=float(np.linalg.norm(q))) for i, q in enumerate(self.queries)]
        names = np.array([f"001/image_{i}.jpg" for i in range(len(self.vectors))])
        metadata = dict(dataset_size=len(self.vectors), completed_utc="synthetic-test")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_results(output, records, names, distributions, norms, metadata)
            def read(name):
                with (output / name).open(newline="") as source:
                    return list(csv.DictReader(source))
            summary = read("query_distribution_summary.csv")
            histograms = read("query_distribution_histograms.csv")
            extremes = read("nearest_farthest_images.csv")
            self.assertEqual(len(summary), 6)
            self.assertEqual(len(histograms), 600)
            self.assertEqual(len(extremes), 48)
            for row in summary:
                group = [b for b in histograms if b["query_id"] == row["query_id"] and b["metric"] == row["metric"]]
                self.assertEqual(sum(int(b["count"]) for b in group), 257)
                self.assertEqual(float(group[-1]["cumulative_fraction"]), 1)
            for row in extremes:
                self.assertEqual(row["image_name"], names[int(row["faiss_id"])])
            html = (output / "query_distance_distribution.html").read_text()
            payload = html.split('<script id="report-data" type="application/json">')[1].split('</script>')[0]
            self.assertNotIn("</script>", payload)
            report = json.loads(payload)
            self.assertEqual(report["queries"][0]["query"], records[0]["query"])
            self.assertEqual(report["queries"][0]["metrics"]["inner_product"]["summary"],
                             distributions["inner_product"].summary(0))

    def test_selected_production_queries_are_loaded_once(self):
        here = Path(__file__).parent
        spec = importlib.util.spec_from_file_location(
            "runner", here / "HPC_Profimedia_Flat/query_distance_distribution.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        shared = here.parent / "shared"
        records, queries = runner.load_queries(
            shared / "matrices/matrix_manifest.json",
            shared / "query_embeddings/clip_query_vectors_vit_l14_single.npz")
        self.assertEqual(len(records), 80)
        self.assertEqual(len({r["query"] for r in records}), 80)
        self.assertEqual(queries.shape, (80, 768))


class RunnerTests(unittest.TestCase):
    """Execute the production main() in a separate process with a small on-disk FlatIP."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.here = Path(__file__).resolve().parent
        self.runner = self.here / "HPC_Profimedia_Flat/query_distance_distribution.py"
        rng = np.random.default_rng(19)
        self.vectors = rng.normal(size=(41, 768)).astype(np.float32)
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors[0] *= 1.01  # Outlier is included, without aborting or normalization.
        index = faiss.IndexFlatIP(768)
        index.add(self.vectors)
        self.index_path = self.root / "index.faiss"
        faiss.write_index(index, str(self.index_path))
        self.ids_path = self.root / "ids.npy"
        np.save(self.ids_path, np.array([f"image_{i}" for i in range(41)], dtype=object))
        self.output = self.root / "results"
        self.env = dict(os.environ, ANON_PROFIMEDIA_FLAT_INDEX=str(self.index_path),
            ANON_PROFIMEDIA_IDS=str(self.ids_path), ANON_RESULTS_DIR=str(self.output),
            ANON_CLIP_CACHE=str(self.here.parent / "shared/query_embeddings/clip_query_vectors_vit_l14_single.npz"),
            ANON_MATRIX_MANIFEST=str(self.here.parent / "shared/matrices/matrix_manifest.json"),
            ANON_DISTRIBUTION_BLOCK_SIZE="17", ANON_DISTRIBUTION_BINS="100",
            ANON_DISTRIBUTION_EXTREMES="3", FAISS_THREADS="1", OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.env.pop("ANON_LOG_REDIRECTED", None)

    def run_entry(self, preflight=False):
        # Only the expected population differs from production; all input checks and I/O run.
        code = "import runpy,sys; runpy.run_path(sys.argv[1])['main'](preflight_only=sys.argv[2]=='1',expected_count=41)"
        return subprocess.run([sys.executable, "-c", code, str(self.runner), str(int(preflight))],
                              env=self.env, capture_output=True, text=True, timeout=60)

    def test_complete_production_entry_point(self):
        preflight = self.run_entry(preflight=True)
        self.assertEqual(preflight.returncode, 0, preflight.stderr)
        self.assertIn("PREFLIGHT PASSED", preflight.stdout)
        self.assertFalse((self.output / "run_metadata.json").exists())
        run = self.run_entry()
        log = (self.output / "output_log.txt").read_text()
        self.assertEqual(run.returncode, 0, log + run.stderr)
        self.assertIn("COMPLETE:", log)
        metadata = json.loads((self.output / "run_metadata.json").read_text())
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["query_image_pairs"], 80 * 41)
        self.assertEqual(metadata["images_outside_unit_norm_tolerance"], 1)
        with (self.output / "query_distribution_summary.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 160)
        self.assertTrue(all(int(r["count"]) == 41 for r in rows))
        # Check actual persisted summary values independently of the streaming implementation.
        spec = importlib.util.spec_from_file_location("entry", self.runner)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        records, queries = entry.load_queries(Path(self.env["ANON_MATRIX_MANIFEST"]),
                                              Path(self.env["ANON_CLIP_CACHE"]))
        for i, query in enumerate(queries):
            ip = self.vectors.astype(np.float64) @ query
            distances = np.linalg.norm(self.vectors.astype(np.float64) - query, axis=1)
            for metric, values in (("inner_product", ip), ("euclidean_distance", distances)):
                row = next(r for r in rows if r["query_id"] == records[i]["query_id"] and r["metric"] == metric)
                self.assertAlmostEqual(float(row["mean"]), values.mean(), places=13)
                self.assertAlmostEqual(float(row["std_population"]), values.std(), places=13)
        for name in ("query_distance_distribution.html", "readme.md", "nearest_farthest_images.csv",
                     "vector_norm_histogram.csv", "vector_norm_summary.csv", "query_distribution_histograms.csv"):
            self.assertTrue((self.output / name).is_file(), name)
        again = self.run_entry()
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("Use a new result directory", again.stderr)
        self.assertNotEqual(self.run_entry(preflight=True).returncode, 0)

    def test_preflight_rejects_truncated_wrong_index_and_mapping(self):
        info = inspect_flat_index(self.index_path, 41, 768)
        self.assertEqual(info["index_sample_rows"], 9)
        with self.assertRaises(ValueError):
            inspect_flat_index(self.index_path, 42, 768)
        with self.index_path.open("r+b") as source:
            source.truncate(self.index_path.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, "file length"):
            inspect_flat_index(self.index_path, 41, 768)
        np.save(self.ids_path, np.array(["wrong_count"]))
        with self.assertRaises(ValueError):
            inspect_id_map(self.ids_path, 41)

    def test_failure_is_logged_and_marked_failed(self):
        self.env["ANON_DISTRIBUTION_BLOCK_SIZE"] = "999999999"
        run = self.run_entry()
        self.assertNotEqual(run.returncode, 0)
        metadata = json.loads((self.output / "run_metadata.json").read_text())
        self.assertEqual(metadata["status"], "failed")
        self.assertIn("Require block", metadata["error"])
        self.assertIn("Traceback", (self.output / "output_log.txt").read_text())

    def test_wrong_index_blocks_submission_before_qsub(self):
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        marker = self.root / "qsub_was_called"
        qsub = fake_bin / "qsub"
        qsub.write_text(f"#!/bin/bash\ntouch '{marker}'\n")
        qsub.chmod(0o755)
        env = dict(self.env, PATH=f"{fake_bin}:{os.environ['PATH']}", ANON_PYTHON=sys.executable)
        # Files are readable, so this reaches the Python preflight; wrong population must block qsub.
        run = subprocess.run(["bash", str(self.runner.parent / "submit_experiment.sh")],
                             env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("incompatible header", run.stderr)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
