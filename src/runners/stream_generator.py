#!/usr/bin/env python3
"""
MOA Multi-Seed Stream Generator for Fase 3: Data Stream Stochasticity & Generalizability
Generates 5 distinct random stream realizations for each of the 6 benchmark synthetic datasets:
1. Sea (Gradual Drift @ 25k, 50k, 75k, w=2500)
2. RBFBlips (Abrupt Drift @ 25k, 50k, 75k, w=1)
3. LED_abrupt (Single Abrupt Drift @ 50k, w=1)
4. LED_gradual (Gradual Drift @ 25k, 50k, 75k, w=2500)
5. Tree (Abrupt Drift @ 25k, 50k, 75k, w=1)
6. Hyperplane (Incremental Drift mag=0.001, k=2)

Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)
"""

from __future__ import annotations
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TOTAL_SAMPLES = 100_000
CHUNK_SIZE = 500


@dataclass
class DatasetConfig:
    name: str
    drift_type: str
    num_samples: int
    num_features: int
    num_classes: int
    cli_template: str


def get_dataset_configs() -> Dict[str, DatasetConfig]:
    """Returns canonical MOA CLI templates parameterized by instance seeds (i1..i4) and drift seeds (r1..r3)."""
    configs = {
        "Sea": DatasetConfig(
            name="Sea",
            drift_type="Gradual",
            num_samples=TOTAL_SAMPLES,
            num_features=3,
            num_classes=2,
            cli_template=(
                "ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (generators.SEAGenerator -f 1 -i {i1}) "
                "-d (generators.SEAGenerator -f 2 -i {i2}) "
                "-p 25000 -w 2500 -r {r1}) "
                "-d (generators.SEAGenerator -f 3 -i {i3}) "
                "-p 50000 -w 2500 -r {r2}) "
                "-d (generators.SEAGenerator -f 4 -i {i4}) "
                "-p 75000 -w 2500 -r {r3}"
            ),
        ),
        "RBFBlips": DatasetConfig(
            name="RBFBlips",
            drift_type="Abrupt",
            num_samples=TOTAL_SAMPLES,
            num_features=20,
            num_classes=4,
            cli_template=(
                "ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (generators.RandomRBFGenerator -r 1 -i {i1} -c 4 -a 20 -n 10) "
                "-d (generators.RandomRBFGenerator -r 2 -i {i2} -c 4 -a 20 -n 10) "
                "-p 25000 -w 1 -r {r1}) "
                "-d (generators.RandomRBFGenerator -r 3 -i {i3} -c 4 -a 20 -n 10) "
                "-p 50000 -w 1 -r {r2}) "
                "-d (generators.RandomRBFGenerator -r 4 -i {i4} -c 4 -a 20 -n 10) "
                "-p 75000 -w 1 -r {r3}"
            ),
        ),
        "LED_abrupt": DatasetConfig(
            name="LED_abrupt",
            drift_type="Abrupt",
            num_samples=TOTAL_SAMPLES,
            num_features=24,
            num_classes=10,
            cli_template=(
                "ConceptDriftStream "
                "-s (generators.LEDGeneratorDrift -d 0 -i {i1} -n 10) "
                "-d (generators.LEDGeneratorDrift -d 7 -i {i2} -n 10) "
                "-p 50000 -w 1 -r {r1}"
            ),
        ),
        "LED_gradual": DatasetConfig(
            name="LED_gradual",
            drift_type="Gradual",
            num_samples=TOTAL_SAMPLES,
            num_features=24,
            num_classes=10,
            cli_template=(
                "ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (generators.LEDGeneratorDrift -d 0 -i {i1} -n 10) "
                "-d (generators.LEDGeneratorDrift -d 7 -i {i2} -n 10) "
                "-p 25000 -w 2500 -r {r1}) "
                "-d (generators.LEDGeneratorDrift -d 1 -i {i3} -n 10) "
                "-p 50000 -w 2500 -r {r2}) "
                "-d (generators.LEDGeneratorDrift -d 7 -i {i4} -n 10) "
                "-p 75000 -w 2500 -r {r3}"
            ),
        ),
        "Tree": DatasetConfig(
            name="Tree",
            drift_type="Abrupt",
            num_samples=TOTAL_SAMPLES,
            num_features=30,
            num_classes=10,
            cli_template=(
                "ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (ConceptDriftStream "
                "-s (generators.RandomTreeGenerator -r 1 -i {i1} -c 10 -o 0 -u 30) "
                "-d (generators.RandomTreeGenerator -r 2 -i {i2} -c 10 -o 0 -u 30) "
                "-p 25000 -w 1 -r {r1}) "
                "-d (generators.RandomTreeGenerator -r 3 -i {i3} -c 10 -o 0 -u 30) "
                "-p 50000 -w 1 -r {r2}) "
                "-d (generators.RandomTreeGenerator -r 4 -i {i4} -c 10 -o 0 -u 30) "
                "-p 75000 -w 1 -r {r3}"
            ),
        ),
        "Hyperplane": DatasetConfig(
            name="Hyperplane",
            drift_type="Incremental",
            num_samples=TOTAL_SAMPLES,
            num_features=10,
            num_classes=2,
            cli_template=(
                "generators.HyperplaneGenerator -i {i1} -c 2 -a 10 -k 2 -t 0.001"
            ),
        ),
    }
    return configs


def find_moa_classpath() -> str:
    """Finds MOA classpath containing moa.jar and dependencies."""
    base_dirs = [
        Path("moa/lib"),
        Path("lab/moa/lib"),
        Path("../moa/lib"),
        Path("/tmp/moa-bin/moa-release-2024.07.0/lib"),
    ]
    for b in base_dirs:
        if b.exists() and (b / "moa.jar").exists():
            return str((b / "*").resolve())
    raise FileNotFoundError("MOA classpath containing moa.jar not found.")


def build_moa_cli(config: DatasetConfig, stream_seed: int) -> str:
    """
    Instantiates MOA CLI command for a given dataset and stream seed s in {1, 2, 3, 4, 5}.
    For stream_seed = 1: exactly matches canonical baseline seeds (i1=1, i2=2, i3=3, i4=4, r1=1, r2=2, r3=3).
    For stream_seed > 1: systematically shifts instance seeds and drift seeds by (s - 1) * 10.
    """
    offset = (stream_seed - 1) * 10
    kwargs = {
        "i1": 1 + offset,
        "i2": 2 + offset,
        "i3": 3 + offset,
        "i4": 4 + offset,
        "r1": 1 + offset if stream_seed > 1 else 1,
        "r2": 2 + offset if stream_seed > 1 else 2,
        "r3": 3 + offset if stream_seed > 1 else 3,
    }
    return config.cli_template.format(**kwargs)


def parse_arff_to_csv(arff_path: Path, csv_path: Path, config: DatasetConfig) -> int:
    """Parses ARFF output from MOA and writes structured CSV."""
    header_cols = [f"feature_{i}" for i in range(config.num_features)] + ["target"]
    class_mapping: Dict[str, int] = {}
    in_data_section = False
    rows_written = 0

    with arff_path.open("r", encoding="utf-8") as fin, csv_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(header_cols)

        for raw_line in fin:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue

            if not in_data_section:
                lower_line = line.lower()
                if lower_line.startswith("@attribute"):
                    match = re.match(r"^@attribute\s+class\s*\{([^}]+)\}", line, flags=re.IGNORECASE)
                    if match:
                        labels = [lbl.strip() for lbl in match.group(1).split(",") if lbl.strip()]
                        class_mapping = {lbl: idx for idx, lbl in enumerate(labels)}
                elif lower_line.startswith("@data"):
                    in_data_section = True
                continue

            if line.endswith(","):
                line = line[:-1]

            parts = [p.strip() for p in line.split(",")]
            if len(parts) != config.num_features + 1:
                continue

            raw_target = parts[-1]
            if class_mapping and raw_target in class_mapping:
                parts[-1] = str(class_mapping[raw_target])
            else:
                try:
                    parts[-1] = str(int(float(raw_target)))
                except ValueError:
                    pass

            writer.writerow(parts)
            rows_written += 1

    return rows_written


def verify_csv(csv_path: Path, config: DatasetConfig) -> bool:
    """Verifies that generated CSV has exact number of rows and columns."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return False
        if len(header) != config.num_features + 1:
            return False
        count = sum(1 for _ in reader)
        return count == config.num_samples


def generate_stream_dataset(
    dataset_name: str,
    stream_seed: int,
    output_dir: Path,
    moa_cp: Optional[str] = None,
    force_regenerate: bool = False,
) -> Path:
    """
    Generates and returns the path to the CSV file for the given dataset and stream seed.
    If stream_seed == 1 and baseline exists in Dataset/datasets_synthetic/, copies it directly.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target_csv = output_dir / f"{dataset_name}_stream_seed_{stream_seed}.csv"

    configs = get_dataset_configs()
    if dataset_name not in configs:
        raise ValueError(f"Unknown synthetic dataset '{dataset_name}'. Available: {list(configs.keys())}")
    config = configs[dataset_name]

    if not force_regenerate and verify_csv(target_csv, config):
        return target_csv

    # Canonical baseline reuse for stream_seed == 1 if available
    baseline_path = Path("Dataset/datasets_synthetic") / f"{dataset_name}.csv"
    if not baseline_path.exists():
        baseline_path = Path("lab/Dataset/datasets_synthetic") / f"{dataset_name}.csv"

    if stream_seed == 1 and baseline_path.exists() and verify_csv(baseline_path, config):
        shutil.copyfile(baseline_path, target_csv)
        print(f"[CACHE] Copied baseline canonical dataset to: {target_csv.name}")
        return target_csv

    if moa_cp is None:
        moa_cp = find_moa_classpath()

    cli_command = build_moa_cli(config, stream_seed)
    temp_arff = output_dir / f"temp_{dataset_name}_s{stream_seed}_{int(time.time()*1000)}.arff"

    task_str = (
        f"WriteStreamToARFFFile "
        f"-s ({cli_command}) "
        f"-f {temp_arff.as_posix()} "
        f"-m {config.num_samples}"
    )

    java_cmd = [
        "java",
        "-cp",
        moa_cp,
        "moa.DoTask",
        task_str,
    ]

    t0 = time.perf_counter()
    res = subprocess.run(java_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not temp_arff.exists():
        raise RuntimeError(
            f"MOA generation failed for {dataset_name} (seed {stream_seed}).\n"
            f"CMD: {' '.join(java_cmd)}\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}"
        )

    rows = parse_arff_to_csv(temp_arff, target_csv, config)
    if temp_arff.exists():
        temp_arff.unlink()

    if rows != config.num_samples:
        raise ValueError(f"Failed to generate full dataset for {dataset_name}: got {rows} rows, expected {config.num_samples}")

    elapsed = time.perf_counter() - t0
    print(f"[MOA GENERATED] {dataset_name} (Stream Seed {stream_seed}) -> {target_csv.name} ({rows:,} rows) in {elapsed:.2f}s")
    return target_csv


def generate_all_streams(
    datasets: Optional[List[str]] = None,
    stream_seeds: Optional[List[int]] = None,
    output_dir: Path = Path("fase3-stream-robustness/data"),
) -> Dict[str, Dict[int, Path]]:
    """Generates all requested dataset streams across all specified seeds."""
    if datasets is None:
        datasets = ["Sea", "LED_abrupt", "LED_gradual", "RBFBlips", "Hyperplane", "Tree"]
    if stream_seeds is None:
        stream_seeds = [1, 2, 3, 4, 5]

    moa_cp = find_moa_classpath()
    result_map: Dict[str, Dict[int, Path]] = {}

    print(f"\n{'='*75}")
    print(f"MOA MULTI-SEED STREAM GENERATOR: FASE 3")
    print(f"Target Datasets ({len(datasets)}): {datasets}")
    print(f"Stream Seeds ({len(stream_seeds)}): {stream_seeds}")
    print(f"Output Directory: {output_dir.resolve()}")
    print(f"{'='*75}\n")

    for dset in datasets:
        result_map[dset] = {}
        for s in stream_seeds:
            csv_path = generate_stream_dataset(dset, s, output_dir, moa_cp=moa_cp)
            result_map[dset][s] = csv_path

    print(f"\n[SUCCESS] Successfully prepared all {len(datasets) * len(stream_seeds)} stream datasets.\n")
    return result_map


if __name__ == "__main__":
    generate_all_streams()
