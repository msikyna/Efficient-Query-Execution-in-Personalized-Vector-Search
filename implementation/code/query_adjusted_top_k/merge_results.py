"""Merge selected Profimedia and LAION query-adjustment comparison CSVs."""

import csv
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/query_adjusted_top_k"
OUTPUT = RESULTS / "analysis/query_adjusted_top_k_merged.csv"
MATRIX_MANIFEST = ROOT / "implementation/code/shared/matrices/matrix_manifest.json"
K_VALUES = (10, 20, 50, 100)
DTYPES = ("float64", "float32")


def run_configuration(path):
    parts = path.relative_to(RESULTS).parts
    if parts[0] == "HPC_Profimedia":
        if "full_8cpu" in parts[1]:
            return "Profimedia_8cpu"
        if "full_1cpu" in parts[1]:
            return "Profimedia_1cpu"
    if parts[0] == "HPC_LAION":
        return "LAION_HPC"
    raise ValueError(f"Unexpected comparison source: {path}")


def merge():
    manifest = json.loads(MATRIX_MANIFEST.read_text(encoding="utf-8"))
    pairs = [(entry["query"].casefold(), str(entry["C"]))
             for entry in manifest["matrices"]]
    if len(pairs) != 400 or len(set(pairs)) != 400:
        raise ValueError("The selected matrix manifest must contain 400 unique query–C pairs")
    pair_order = {pair: i for i, pair in enumerate(pairs)}

    rows = {}
    header = None
    files = sorted(
        path
        for folder in ("HPC_Profimedia", "HPC_LAION")
        for path in (RESULTS / folder).rglob("*_query_adjusted.csv")
    )
    for path in files:
        config = run_configuration(path)
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if header is None:
                header = reader.fieldnames
            elif reader.fieldnames != header:
                raise ValueError(f"CSV columns differ in {path}")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV row in {path}")
                pair = (row["query"].casefold(), row["C"])
                if pair not in pair_order:
                    continue
                key = (config, row["dataset"], row["dataset_size"],
                       pair, row["k"], row["cache_dtype"], row["cache_block_size"])
                if key in rows:
                    raise ValueError(f"Duplicate experiment row in {path} and "
                                     f"{rows[key]['source_csv']}: {key}")
                row["run_configuration"] = config
                row["source_csv"] = str(path.relative_to(RESULTS))
                rows[key] = row

    expected = (("Profimedia_1cpu", "Profimedia", "20000000"),
                ("Profimedia_8cpu", "Profimedia", "20000000"),
                ("LAION_HPC", "LAION", "100000000"),
                ("LAION_HPC", "LAION", "200000000"),
                ("LAION_HPC", "LAION", "400000000"))
    for config, dataset, size in expected:
        subset = [key for key in rows if key[:3] == (config, dataset, size)]
        blocks = {key[6] for key in subset}
        if not blocks:
            raise ValueError(f"No rows for {config}, {size}")
        for block in blocks:
            for pair in pairs:
                for k in K_VALUES:
                    for dtype in DTYPES:
                        key = (config, dataset, size, pair, str(k), dtype, block)
                        if key not in rows:
                            raise ValueError(f"Missing experiment row: {key}")
        print(f"{config} {size}: {len(subset):,} rows, "
              f"{len(blocks)} block size(s)")
    if len(rows) != sum(
        len({key[6] for key in rows if key[:3] == group})
        * len(pairs) * len(K_VALUES) * len(DTYPES) for group in expected
    ):
        raise ValueError("Unexpected dataset or run configuration in source CSVs")

    order = {group: i for i, group in enumerate(expected)}
    sorted_rows = sorted(rows.values(), key=lambda row: (
        order[(row["run_configuration"], row["dataset"], row["dataset_size"])],
        pair_order[(row["query"].casefold(), row["C"])],
        int(row["k"]), DTYPES.index(row["cache_dtype"]),
        int(row["cache_block_size"])))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8",
                                     dir=OUTPUT.parent, suffix=".tmp",
                                     delete=False) as temporary:
        temporary_path = Path(temporary.name)
        writer = csv.DictWriter(temporary, fieldnames=header +
                                ["run_configuration", "source_csv"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted_rows)
    os.replace(temporary_path, OUTPUT)
    print(f"Merged {len(sorted_rows):,} rows from {len(files)} source CSVs into {OUTPUT}")


if __name__ == "__main__":
    merge()
