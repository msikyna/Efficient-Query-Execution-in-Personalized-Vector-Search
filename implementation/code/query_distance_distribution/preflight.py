"""Small-file checks before requesting HPC resources; never load the large index."""

import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np


def inspect_flat_index(path, count, dimension):
    """Validate the serialized IndexFlatIP header, payload length, and sample rows."""
    import faiss
    # FlatIP uses this 45-byte header followed by contiguous float32 coordinates.
    # Check the installed FAISS writer too, so an incompatible format fails early.
    example = faiss.IndexFlatIP(3)
    example.add(np.array([[1, 2, 3]], dtype=np.float32))
    encoded = faiss.serialize_index(example).tobytes()
    layout = struct.Struct("<4siqqq?iq")
    if (len(encoded) != layout.size + 12 or encoded[:4] != b"IxFI" or
            not np.array_equal(np.frombuffer(encoded, dtype="<f4", offset=layout.size), [1, 2, 3])):
        raise ValueError("Installed FAISS uses an unsupported FlatIP file layout")
    with path.open("rb") as source:
        header = source.read(layout.size)
        if len(header) != layout.size:
            raise ValueError("Truncated FAISS header")
        magic, d, n, _, _, trained, metric, elements = layout.unpack(header)
        if (magic != b"IxFI" or d != dimension or n != count or not trained or
                metric != faiss.METRIC_INNER_PRODUCT or elements != count * dimension):
            raise ValueError(f"Expected a {count:,} × {dimension} IndexFlatIP; incompatible header")
        if path.stat().st_size != layout.size + elements * 4:
            raise ValueError("FlatIP file length differs from its header (incomplete or incompatible file)")
        # Read only nine rows, spread across the file; no large allocation on the login node.
        rows = []
        for row in np.unique(np.linspace(0, count - 1, 9, dtype=np.int64)):
            source.seek(layout.size + int(row) * dimension * 4)
            rows.append(np.frombuffer(source.read(dimension * 4), dtype="<f4"))
    sample = np.stack(rows).astype(np.float64)
    if not np.isfinite(sample).all():
        raise ValueError("Non-finite sampled index coordinates")
    return dict(index_header_bytes=layout.size, index_sample_rows=len(rows),
                index_sample_norm_min=float(np.linalg.norm(sample, axis=1).min()),
                index_sample_norm_max=float(np.linalg.norm(sample, axis=1).max()))


def inspect_id_map(path, count):
    """Check the NPY header without unpickling millions of image names."""
    with path.open("rb") as source:
        version = np.lib.format.read_magic(source)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(source)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(source)
        else:
            raise ValueError(f"Unsupported ID-map NPY version: {version}")
        payload_offset = source.tell()
    if shape != (count,) or dtype.kind not in "OUS":
        raise ValueError(f"Expected {count:,} image names in the ID map, got {shape} / {dtype}")
    required = payload_offset + (1 if dtype.hasobject else count * dtype.itemsize)
    if path.stat().st_size < required:
        raise ValueError("Truncated ID-map file")
    return dict(ids_bytes=path.stat().st_size, ids_mtime_ns=path.stat().st_mtime_ns,
                ids_dtype=str(dtype))


def check_output(directory, bins, extremes):
    """Check creation, atomic rename, and available filesystem space before scanning."""
    directory.mkdir(parents=True, exist_ok=True)
    required = max(512 * 1024 ** 2, bins * 160 * 400 + extremes * 320 * 400)
    if shutil.disk_usage(directory).free < required:
        raise OSError(f"Need at least {required / 1024**2:.0f} MiB free in {directory}")
    with tempfile.NamedTemporaryFile(prefix=".distribution_check_", dir=directory, delete=False) as output:
        probe = Path(output.name)
        output.write(b"output access check\n")
    renamed = probe.with_suffix(".checked")
    try:
        os.replace(probe, renamed)
    finally:
        probe.unlink(missing_ok=True)
        renamed.unlink(missing_ok=True)


def smoke_test(queries):
    """Exercise real FAISS reconstruction, all calculations, and CSV/HTML writing."""
    import faiss
    from distribution import scan_index, write_results
    vectors = np.ascontiguousarray(queries[:3], dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    distributions, norms = scan_index(index, queries[:2], block_size=2, bins=16, extremes=2)
    records = [dict(query_id=f"test{i}", query=f"synthetic validation {i}",
                    query_norm=float(np.linalg.norm(q))) for i, q in enumerate(queries[:2])]
    with tempfile.TemporaryDirectory(prefix="distribution_preflight_") as temporary:
        write_results(temporary, records, ["a", "b", "c"], distributions, norms,
                      dict(dataset_size=3, completed_utc="preflight synthetic test"))
        if not (Path(temporary) / "query_distance_distribution.html").is_file():
            raise RuntimeError("HTML smoke test did not produce its output")
