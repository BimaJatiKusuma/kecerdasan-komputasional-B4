"""
Decoupled Dynamic Adaptive Benchmark - Unified Stream Data Loader
Supports loading multi-seed streams for all 10 canonical benchmark datasets:
1. 6 Synthetic Benchmark Streams: Sea, LED_abrupt, LED_gradual, RBFBlips, Hyperplane, Tree.
2. 4 Real-World Datasets: Electricity, Weather, Kddcup99, Covertype.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Root project paths (supports running directly from hand-off/src/ with local dataset/)
CURRENT_DIR = Path(__file__).resolve().parent
BENCHMARK_ROOT = CURRENT_DIR.parent          # hand-off/src
HANDOFF_ROOT = BENCHMARK_ROOT.parent         # hand-off
PROJECT_ROOT = HANDOFF_ROOT.parent           # repo root (new/)

# Primary Dataset Directories (hand-off/src/dataset/ takes top priority)
SRC_DATASET_DIR = BENCHMARK_ROOT / "dataset"
SYNTHETIC_SRC_DIR = SRC_DATASET_DIR / "datasets_synthetic"
REALWORLD_SRC_DIR = SRC_DATASET_DIR / "datasets_realworld"
LAB_DATASET_DIR = PROJECT_ROOT / "lab" / "Dataset"
SYNTHETIC_LAB_DIR = LAB_DATASET_DIR / "datasets_synthetic"
REALWORLD_LAB_DIR = LAB_DATASET_DIR / "datasets_realworld"
ROOT_DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_DIR = ROOT_DATASET_DIR
ROOT_SYNTHETIC_DIR = PROJECT_ROOT / "datasets_synthetic"
SYNTHETIC_DIR = ROOT_SYNTHETIC_DIR
FASE3_DATA_DIR = PROJECT_ROOT / "lab" / "fase3-stream-robustness" / "data"

SYNTHETIC_DATASETS = [
    "Sea",
    "LED_abrupt",
    "LED_gradual",
    "RBFBlips",
    "Hyperplane",
    "Tree",
]

REAL_WORLD_DATASETS = [
    "Electricity",
    "Weather",
    "Kddcup99",
    "Covertype",
]

ALL_10_DATASETS = SYNTHETIC_DATASETS + REAL_WORLD_DATASETS


def get_available_datasets() -> List[str]:
    return ALL_10_DATASETS


def load_synthetic_stream(name: str, stream_seed: int = 1) -> Tuple[np.ndarray, np.ndarray, int, List[Any], str]:
    """
    Loads synthetic benchmark stream by name and stream seed (seeds 1..5).
    Searches primary 'lab/Dataset/datasets_synthetic' first, then root dataset fallbacks.
    """
    candidate_seed_files = [
        SYNTHETIC_SRC_DIR / f"{name}_stream_seed_{stream_seed}.csv",
        SYNTHETIC_LAB_DIR / f"{name}_stream_seed_{stream_seed}.csv",
        ROOT_SYNTHETIC_DIR / f"{name}_stream_seed_{stream_seed}.csv",
        ROOT_DATASET_DIR / "Datasets" / f"{name}_stream_seed_{stream_seed}.csv",
        FASE3_DATA_DIR / f"{name}_stream_seed_{stream_seed}.csv",
    ]
    seed_file = next((f for f in candidate_seed_files if f.exists()), None)

    candidate_canonical_files = [
        SYNTHETIC_SRC_DIR / f"{name}.csv",
        SYNTHETIC_LAB_DIR / f"{name}.csv",
        ROOT_SYNTHETIC_DIR / f"{name}.csv",
        ROOT_DATASET_DIR / "Datasets" / f"{name}.csv",
    ]
    canonical_file = next((f for f in candidate_canonical_files if f.exists()), None)

    if seed_file is not None:
        df = pd.read_csv(seed_file)
        desc = f"{name} (MOA Multi-Seed {stream_seed}, {len(df):,} samples)"
    elif canonical_file is not None:
        df = pd.read_csv(canonical_file)
        desc = f"{name} (Canonical Synthetic Stream, {len(df):,} samples)"
    else:
        raise FileNotFoundError(
            f"Synthetic dataset '{name}' (seed {stream_seed}) not found in {[str(p) for p in candidate_seed_files]}"
        )

    target_col = "target" if "target" in df.columns else df.columns[-1]
    y_raw = df[target_col].to_numpy()
    X_raw = df.drop(columns=[target_col]).to_numpy(dtype=np.float32)

    unique_classes = sorted(np.unique(y_raw).tolist())
    num_classes = len(unique_classes)
    return X_raw, y_raw, num_classes, unique_classes, desc


def load_realworld_stream(name: str, max_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, int, List[Any], str]:
    """Loads the 4 canonical real-world streaming datasets."""
    name_lower = name.lower()

    if name_lower in ("electricity", "elec2"):
        candidates = [
            REALWORLD_SRC_DIR / "electricity" / "electricity.csv",
            REALWORLD_LAB_DIR / "electricity" / "electricity.csv",
            DATASET_DIR / "electricity" / "electricity.csv",
            DATASET_DIR / "Datasets" / "electricity.csv",
        ]
        elec_path = next((c for c in candidates if c.exists()), None)
        if not elec_path:
            raise FileNotFoundError("Electricity dataset not found.")

        df = pd.read_csv(elec_path)
        cols_to_drop = [c for c in ["date", "class"] if c in df.columns]
        target_col = "class"
        y_raw = df[target_col].astype(str).to_numpy()
        X_df = df.drop(columns=cols_to_drop)
        for col in X_df.columns:
            X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(0.0)
        X_raw = X_df.to_numpy(dtype=np.float32)
        desc = f"Electricity (45,312 samples, 8 features, 2 classes)"

    elif name_lower in ("weather", "weatherhistory"):
        candidates = [
            REALWORLD_SRC_DIR / "weather" / "weatherHistory.csv",
            REALWORLD_LAB_DIR / "weather" / "weatherHistory.csv",
            DATASET_DIR / "Datasets" / "weatherHistory.csv",
            DATASET_DIR / "Datasets" / "weather.csv",
        ]
        w_path = next((c for c in candidates if c.exists()), None)
        if not w_path:
            raise FileNotFoundError("Weather dataset not found.")

        df = pd.read_csv(w_path)
        if "Precip Type" in df.columns:
            df["Precip Type"] = df["Precip Type"].fillna("none")
            feature_cols = [
                "Summary", "Temperature (C)", "Apparent Temperature (C)", "Humidity",
                "Wind Speed (km/h)", "Wind Bearing (degrees)", "Visibility (km)",
                "Loud Cover", "Pressure (millibars)"
            ]
            feature_cols = [c for c in feature_cols if c in df.columns]
            if "Summary" in df.columns:
                df["Summary"] = df["Summary"].astype("category").cat.codes
            X_raw = df[feature_cols].to_numpy(dtype=np.float32)
            y_raw = df["Precip Type"].astype("category").cat.codes.to_numpy()
        else:
            # Fallback for alternative weather.csv
            target_col = df.columns[-1]
            y_raw = df[target_col].astype(str).to_numpy()
            X_raw = df.drop(columns=[target_col]).to_numpy(dtype=np.float32)
        desc = f"Weather (96,453 samples, multi-class sensor drift)"

    elif name_lower in ("kddcup", "kddcup99"):
        candidates = [
            REALWORLD_SRC_DIR / "kddcup99" / "kdd_df.csv",
            REALWORLD_LAB_DIR / "kddcup99" / "kdd_df.csv",
            DATASET_DIR / "kddcup99" / "kdd_df.csv",
        ]
        kdd_path = next((c for c in candidates if c.exists()), None)
        if not kdd_path:
            raise FileNotFoundError("Kddcup99 dataset not found.")

        df = pd.read_csv(kdd_path)
        for c in ["protocol_type", "service", "flag"]:
            if c in df.columns:
                df[c] = df[c].astype("category").cat.codes
        drop_cols = [c for c in ["target", "attack_type"] if c in df.columns]
        X_raw = df.drop(columns=drop_cols).to_numpy(dtype=np.float32)
        y_raw = df["target"].astype(str).to_numpy()
        desc = f"Kddcup99 Network Intrusion (494,020 samples, 41 features, 23 classes)"

    elif name_lower in ("covertype", "covtype"):
        candidates = [
            REALWORLD_SRC_DIR / "covertype" / "covtype.csv",
            REALWORLD_SRC_DIR / "covertype" / "covtype.data",
            DATASET_DIR / "Datasets" / "covtype.csv",
            REALWORLD_LAB_DIR / "covertype" / "covtype.csv",
            REALWORLD_LAB_DIR / "covertype" / "covtype.data",
            DATASET_DIR / "covertype" / "covtype.data",
        ]
        cov_path = next((c for c in candidates if c.exists()), None)
        if not cov_path:
            raise FileNotFoundError("Covertype dataset not found.")

        if cov_path.suffix.lower() == ".data":
            df = pd.read_csv(cov_path, header=None)
        else:
            df = pd.read_csv(cov_path)

        target_col = next((c for c in ("Cover_Type", "target") if c in df.columns), None)
        if target_col is not None:
            y_raw = df[target_col].astype(str).to_numpy()
            X_raw = df.drop(columns=[target_col]).to_numpy(dtype=np.float32)
        else:
            y_raw = df.iloc[:, -1].astype(str).to_numpy()
            X_raw = df.iloc[:, :-1].to_numpy(dtype=np.float32)
        desc = f"Forest Covertype ({len(y_raw):,} samples, {X_raw.shape[1]} features, 7 classes)"
    else:
        raise ValueError(f"Unknown real-world dataset: {name}. Supported: {REAL_WORLD_DATASETS}")

    unique_classes = sorted(np.unique(y_raw).tolist())
    num_classes = len(unique_classes)

    if max_samples is not None and len(y_raw) > max_samples:
        X_raw = X_raw[:max_samples]
        y_raw = y_raw[:max_samples]
    return X_raw, y_raw, num_classes, unique_classes, desc


def load_benchmark_stream(
    dataset_name: str,
    stream_seed: int = 1,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int, List[Any], str]:
    """Unified entry point to load any of the 10 benchmark datasets."""
    match_synthetic = [s for s in SYNTHETIC_DATASETS if s.lower() == dataset_name.lower()]
    if match_synthetic:
        X, y, num_classes, classes, desc = load_synthetic_stream(match_synthetic[0], stream_seed=stream_seed)
    else:
        X, y, num_classes, classes, desc = load_realworld_stream(dataset_name, max_samples=max_samples)

    if max_samples is not None and len(y) > max_samples:
        X = X[:max_samples]
        y = y[:max_samples]

    return X, y, num_classes, classes, desc
