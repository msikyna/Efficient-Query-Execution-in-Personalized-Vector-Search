"""Measure steps 1–2: all-image distributions for the 80 selected CLIP queries."""

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from distribution import scan_index, write_results
from preflight import check_output, inspect_flat_index, inspect_id_map, smoke_test

SHARED = HERE.parents[1] / "shared"
INDEX_PATH = "/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss"


def input_path(variable, default):
    path = Path(os.environ.get(variable, str(default))).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{variable}: {path}")
    return path


def load_queries(manifest_path, cache_path):
    """Select once per query from the same matrix manifest; do not load any matrices."""
    manifest = json.loads(manifest_path.read_text())["matrices"]
    by_id = {}
    for row in manifest:
        query_id, query = row["query_id"], row["query"]
        entry = by_id.setdefault(query_id, dict(query_id=query_id, query=query, Cs=[]))
        if entry["query"] != query:
            raise ValueError(f"Conflicting query text for {query_id}")
        entry["Cs"].append(float(row["C"]))
    expected = [0.008, 0.04, 0.12, 0.4, 0.9]
    if (len(by_id) != 80 or len({r["query"] for r in by_id.values()}) != 80 or
            any(sorted(r["Cs"]) != expected for r in by_id.values())):
        raise ValueError("Manifest must contain the 80 queries, each at all five C values")
    records = [dict(query_id=r["query_id"], query=r["query"])
               for _, r in sorted(by_id.items())]
    with np.load(cache_path, allow_pickle=False) as saved:
        texts, vectors = saved["queries"].tolist(), saved["vectors"]
        if (saved["model"].item() != "ViT-L/14" or
                saved["extractor"].item() != "CLIPService.text_to_vector" or
                vectors.shape != (80, 768) or vectors.dtype != np.float32 or
                len(set(texts)) != 80 or set(texts) != {r["query"] for r in records}):
            raise ValueError("CLIP cache does not match the selected query catalog")
        vectors = np.stack([vectors[texts.index(r["query"])] for r in records])
    if (not np.isfinite(vectors).all() or
            np.any(np.abs(np.linalg.norm(vectors, axis=1) - 1) > 1e-5)):
        raise ValueError("Invalid CLIP query norms")
    # Match the original runner's single-query float32 normalization, then score in float64.
    queries = np.stack([np.asarray(q / np.linalg.norm(q), dtype=np.float64) for q in vectors])
    for record, query in zip(records, queries):
        record["query_norm"] = float(np.linalg.norm(query))
    return records, queries


def checked_inputs(expected_count, output):
    """Use the same lightweight validation before submission and on the compute node."""
    import faiss
    index_path = input_path("ANON_PROFIMEDIA_FLAT_INDEX", INDEX_PATH)
    default_ids = SHARED / "index/21000000_ids.npy"
    if not default_ids.is_file():
        default_ids = Path("/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy")
    ids_path = input_path("ANON_PROFIMEDIA_IDS", default_ids)
    manifest_path = input_path("ANON_MATRIX_MANIFEST", SHARED / "matrices/matrix_manifest.json")
    cache_path = input_path("ANON_CLIP_CACHE", SHARED / "query_embeddings/clip_query_vectors_vit_l14_single.npz")
    block = int(os.environ.get("ANON_DISTRIBUTION_BLOCK_SIZE", "4096"))
    bins = int(os.environ.get("ANON_DISTRIBUTION_BINS", "1000"))
    extremes = int(os.environ.get("ANON_DISTRIBUTION_EXTREMES", "10"))
    threads = int(os.environ.get("FAISS_THREADS", "8"))
    # Bound user configuration to prevent accidental multi-GB reports or huge working blocks.
    if not (1 <= block <= 65536 and 2 <= bins <= 10000 and 1 <= extremes <= 1000 and 1 <= threads <= 8):
        raise ValueError("Require block 1..65536, bins 2..10000, extremes 1..1000, threads 1..8")
    faiss.omp_set_num_threads(threads)
    records, queries = load_queries(manifest_path, cache_path)
    header = inspect_flat_index(index_path, expected_count, 768)
    mapping = inspect_id_map(ids_path, expected_count)
    check_output(output, bins, extremes)
    # Read documentation before allocating the index, not after finishing the scan.
    readme = (HERE.parent / "result_readme.md").read_text(encoding="utf-8")
    smoke_test(queries)
    metadata = dict(dataset="Profimedia", dataset_size=expected_count,
                    dimension=768, query_count=len(records),
                    index_path=str(index_path), index_bytes=index_path.stat().st_size,
                    index_mtime_ns=index_path.stat().st_mtime_ns, ids_path=str(ids_path),
                    query_cache=str(cache_path), manifest_path=str(manifest_path),
                    query_cache_sha256=hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                    manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    block_size=block, histogram_bins=bins, extremes_per_end=extremes,
                    faiss_threads=threads, numpy_version=np.__version__, faiss_version=faiss.__version__,
                    source_values="stored IndexFlatIP float32 vectors, reconstructed without renormalization",
                    calculation_dtype="float64", percentile_method="linear ranks estimated by histogram bin midpoints",
                    **header, **mapping)
    print(f"PREFLIGHT PASSED: {expected_count:,} FlatIP rows, {len(records)} queries, "
          f"NumPy {np.__version__}, FAISS {faiss.__version__}, writable output {output}", flush=True)
    return metadata, records, queries, readme


def main(preflight_only=False, expected_count=19_569_280):
    """Production fixes the corpus size; tests inject a small count into this same entry point."""
    import faiss
    started = datetime.now(timezone.utc)
    base = HERE.parents[3] / "results/query_distance_distribution/HPC_Profimedia_Flat"
    if preflight_only:
        output = Path(os.environ.get("ANON_RESULTS_DIR", str(base))).expanduser().resolve()
        if (output / "run_metadata.json").exists():
            raise FileExistsError(f"Use a new result directory: {output}")
        checked_inputs(expected_count, output)
        return
    output = Path(os.environ.get("ANON_RESULTS_DIR", str(
        base / (started.strftime("%Y%m%dT%H%M%SZ") + "_manual_full_8cpu")))).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "run_metadata.json"
    if metadata_path.exists():
        raise FileExistsError(f"Use a new result directory: {output}")
    if os.environ.get("ANON_LOG_REDIRECTED") != "1":
        sys.stdout.flush()
        with (output / "output_log.txt").open("a", buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
    metadata = dict(status="running", started_utc=started.isoformat())
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        inputs, records, queries, readme = checked_inputs(expected_count, output)
        metadata.update(inputs)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        (output / "readme.md").write_text(readme, encoding="utf-8")
        index_path, ids_path = Path(metadata["index_path"]), Path(metadata["ids_path"])
        block, bins, extremes = (metadata[k] for k in ("block_size", "histogram_bins", "extremes_per_end"))
        print(f"Distribution run: {len(records)} queries; index {index_path}", flush=True)
        start = time.perf_counter()
        # Fail on a corrupt/misaligned mapping before allocating the 60 GB index.
        names = np.load(ids_path, allow_pickle=True)
        if names.shape != (expected_count,) or names.dtype.kind not in "OUS":
            raise ValueError("Image-name mapping does not match the FlatIP row count")
        index = faiss.read_index(str(index_path))
        if (not isinstance(index, faiss.IndexFlatIP) or index.d != 768 or
                index.metric_type != faiss.METRIC_INNER_PRODUCT or index.ntotal != expected_count):
            raise ValueError(f"Expected the existing {expected_count:,} × 768 Profimedia IndexFlatIP")
        metadata["load_seconds"] = time.perf_counter() - start
        print(f"Loaded {index.ntotal:,} indexed vectors and ID mapping in "
              f"{metadata['load_seconds']:.1f} s; block size {block:,}", flush=True)
        start = time.perf_counter()
        def report_progress(label):
            next_progress = 1_000_000
            def progress(done, total):
                nonlocal next_progress
                if done >= next_progress or done == total:
                    print(f"{label}: {done:,}/{total:,} vectors; "
                          f"elapsed {time.perf_counter() - start:.1f} s", flush=True)
                    next_progress = done + 1_000_000
            return progress
        distributions, norms = scan_index(index, queries, block, bins, extremes,
            report_progress(f"Scored against all {len(records)} queries"), report_progress("Norm prepass"))
        metadata["scan_seconds"] = time.perf_counter() - start
        metadata["query_image_pairs"] = index.ntotal * len(records)
        metadata["query_norm_min"] = min(r["query_norm"] for r in records)
        metadata["query_norm_max"] = max(r["query_norm"] for r in records)
        metadata["images_outside_unit_norm_tolerance"] = norms.outside_unit_tolerance_count
        if norms.outside_unit_tolerance_count:
            print(f"NOTE: {norms.outside_unit_tolerance_count:,} indexed vectors differ from unit "
                  "norm by more than 0.001; all are included using actual norms and expanded bins.", flush=True)
        metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
        # The completion marker is written only after all outputs are successfully saved.
        metadata["status"] = "complete"
        write_results(output, records, names, distributions, norms, metadata)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"COMPLETE: {index.ntotal:,} vectors × {len(records)} queries. Results: {output}", flush=True)
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Validate inputs without loading the full index")
    main(preflight_only=parser.parse_args().preflight)
