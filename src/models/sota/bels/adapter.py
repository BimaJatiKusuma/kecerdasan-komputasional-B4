"""
SOTA Adapter: Broad Ensemble Learning System (BELS)
Thin benchmark adapter wrapping the verbatim official author implementation
(`BELS.py` and `Enhanced_BLS.py`) from https://github.com/sepehrbakhshi/BELS.

Reference:
    Bakhshi, S., Ghahramanian, P., Bonab, H., & Can, F. (2023).
    A Broad Ensemble Learning System for Drifting Stream Classification.
    IEEE Access, 11, 89315-89330.
    DOI: https://doi.org/10.1109/ACCESS.2023.3306957
    Official Repository: https://github.com/sepehrbakhshi/BELS

Protocol notes:
    - Evaluates incoming chunks of size S=500 strictly prequentially in
      `test_chunk` (read-only hard majority vote with soft probability
      tie-breaking across active output layers, zero mid-chunk leakage).
      Note that Bakhshi et al. (2023) originally evaluates BELS at mini-chunk
      granularity (Sc in {2, 5, 10, 20, 50}); evaluating at S=500 enforces
      protocol parity with chunk-based models at the expense of mid-chunk
      adaptivity on highly autocorrelated streams (e.g., Electricity).
    - Updates the official `BELS` engine inside `train_chunk` using a fixed
      `BELS2` topology (`N1 = 5, N2 = 5, N3 = 50`, `M_o = 75`, `M_p = 300`,
      `C = 2^-30`, `s = 0.8`) and mini-chunk size `Sc = 50` for runtime
      tractability across 300 benchmark runs (whereas Bakhshi et al., 2023
      Section IV-B performs a 1,000-sample local grid search across
      {BELS1, BELS2, BELS3} x Sc in {2, 5, 10, 20, 50}).
    - When `preprocess=None` (default), automatically selects row-wise
      preprocessing `preprocess in {False, True}` using the first 1,000
      observed samples (following official `BELS_test.py`, without data
      leakage on `test_chunk`).
"""

from __future__ import annotations
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd

from models.base import StreamModelBase

# NumPy 2.x compatibility shim for the original 2023 sepehrbakhshi/BELS code
# (Enhanced_BLS.py uses `np.mat`, which was removed in NumPy 2.0).
if not hasattr(np, "mat"):
    np.mat = np.asmatrix  # type: ignore[attr-defined]

_BELS_DIR = str(Path(__file__).resolve().parent)
if _BELS_DIR not in sys.path:
    sys.path.insert(0, _BELS_DIR)

from BELS import BELS as OfficialBELS  # noqa: E402


class BELSModel(StreamModelBase):
    """Benchmark adapter around the verbatim official `sepehrbakhshi/BELS` engine."""

    name = "BELS"

    def __init__(
        self,
        seed: int = 42,
        mini_chunk_size: int = 50,
        n1: int = 5,
        n2: int = 5,
        n3: int = 50,
        preprocess: Optional[bool] = None,
        classes: Optional[List[Any]] = None,
    ):
        self.seed = int(seed)
        self.mini_chunk_size = int(mini_chunk_size)
        self.n1 = int(n1)
        self.n2 = int(n2)
        self.n3 = int(n3)
        self.preprocess_config = preprocess
        self.active_preprocess: bool = False if preprocess is None else bool(preprocess)
        self.classes = list(classes) if classes is not None else None

        self.class_to_idx: Dict[Any, int] = {}
        self.idx_to_class: Dict[int, Any] = {}
        self.encodings: Dict[str, np.ndarray] = {}
        self.engine: Optional[OfficialBELS] = None
        self.fitted: bool = False

        # Strictly-online warm-up buffer (up to 1,000 already-observed samples)
        # used solely for official BELS_test.py preprocess auto-selection.
        self._warmup_X: List[np.ndarray] = []
        self._warmup_y: List[np.ndarray] = []
        self._preprocess_finalized: bool = preprocess is not None

        if self.classes is not None:
            self._init_label_map(self.classes)

    def _init_label_map(self, classes: List[Any]) -> None:
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for i, c in enumerate(self.classes)}
        k = len(self.classes)
        eye = np.eye(k, dtype=np.float64)
        self.encodings = {str(i): eye[i] for i in range(k)}

    def _encode_labels(self, arr_y: np.ndarray) -> np.ndarray:
        if not self.class_to_idx:
            self._init_label_map(sorted(np.unique(arr_y).tolist()))
        return np.array([self.class_to_idx.get(c, 0) for c in arr_y], dtype=int)

    def _select_preprocess(self, X_obs: np.ndarray, y_obs: np.ndarray) -> bool:
        """Selects preprocess in {False, True} on already-observed samples."""
        n_obs, d = X_obs.shape
        k = len(self.encodings)
        sc = min(self.mini_chunk_size, max(2, n_obs // 4))
        my_range = max(1, min(300, n_obs // 2) // sc)

        scores: Dict[bool, float] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for prep in (False, True):
                np.random.seed(self.seed)
                trial = OfficialBELS(
                    flag=False,
                    initial_chunk=n_obs,
                    my_range=my_range,
                    feature_size=d,
                    label_size=k,
                    chunk_size=sc,
                    N1=self.n1,
                    N2=self.n2,
                    N3=self.n3,
                    preprocess=prep,
                )
                try:
                    _, _, _, acc, _ = trial.test_then_train(X_obs, y_obs, self.encodings)
                    scores[prep] = float(acc) if np.isfinite(acc) else -1.0
                except Exception:
                    scores[prep] = -1.0

        # Prefer preprocess=False unless row-wise scaling yields a clear gain
        # (matching BELS_test.py Step 1/3 behavior on low-dimensional streams).
        return bool(scores[True] > scores[False])

    def _build_engine(self, num_features: int, preprocess: bool) -> OfficialBELS:
        k = len(self.encodings)
        np.random.seed(self.seed)
        return OfficialBELS(
            flag=False,
            initial_chunk=self.mini_chunk_size,
            my_range=1,
            feature_size=num_features,
            label_size=k,
            chunk_size=self.mini_chunk_size,
            N1=self.n1,
            N2=self.n2,
            N3=self.n3,
            preprocess=preprocess,
        )

    def _feed_engine(self, X_arr: np.ndarray, y_enc: np.ndarray) -> None:
        assert self.engine is not None
        self.engine.my_data_len = len(X_arr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.engine.test_then_train(X_arr, y_enc, self.encodings)

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = np.asarray(X, dtype=np.float64)
        arr_y = np.asarray(y)

        if not self.fitted or self.engine is None or not self.engine.initialized:
            fallback = self.classes[0] if self.classes else arr_y[0]
            preds = np.full(len(arr_y), fallback)
            hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
            racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
            return preds, racc, hits

        k = len(self.encodings)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tt3 = self.engine.BLS.test_first_phase(self.engine.preprocess, arr_X)
            tt3 = np.nan_to_num(tt3, nan=0.0, posinf=0.0, neginf=0.0)

            votes = np.zeros((len(arr_X), k), dtype=np.float64)
            prob_sum = np.zeros((len(arr_X), k), dtype=np.float64)
            voted_any = False

            for learner in self.engine.learners:
                if len(learner.beta2) > 0:
                    m_pred = learner.just_test_second_phase(tt3)
                    m_pred = np.nan_to_num(m_pred, nan=0.0, posinf=0.0, neginf=0.0)
                    one_hot = np.zeros_like(m_pred)
                    one_hot[np.arange(len(m_pred)), m_pred.argmax(axis=1)] = 1.0
                    votes += one_hot
                    prob_sum += m_pred
                    voted_any = True

        if not voted_any:
            fallback = self.classes[0] if self.classes else arr_y[0]
            preds = np.full(len(arr_y), fallback)
        else:
            # Hard majority vote with soft-probability tie-break (matching BELS.py)
            max_votes = votes.max(axis=1, keepdims=True)
            tied = (votes == max_votes).sum(axis=1) > 1
            pred_idx = votes.argmax(axis=1)
            if np.any(tied):
                pred_idx[tied] = prob_sum[tied].argmax(axis=1)
            preds = np.array([self.idx_to_class.get(int(idx), arr_y[0]) for idx in pred_idx])

        hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_X = np.asarray(X, dtype=np.float64)
        arr_y = np.asarray(y)
        y_enc = self._encode_labels(arr_y)

        if not self._preprocess_finalized:
            self._warmup_X.append(arr_X)
            self._warmup_y.append(y_enc)
            total_obs = sum(len(b) for b in self._warmup_y)

            if self.engine is None:
                # Preliminary selection on Chunk 1 (500 observed samples)
                self.active_preprocess = self._select_preprocess(arr_X, y_enc)
                self.engine = self._build_engine(arr_X.shape[1], self.active_preprocess)
                self._feed_engine(arr_X, y_enc)
                self.fitted = True
                if total_obs >= 1000:
                    self._preprocess_finalized = True
                    self._warmup_X.clear()
                    self._warmup_y.clear()
                return

            if total_obs >= 1000:
                # Finalize preprocess on the first 1,000 observed samples (BELS_test.py)
                X_init = np.vstack(self._warmup_X)
                y_init = np.concatenate(self._warmup_y)
                chosen_prep = self._select_preprocess(X_init, y_init)
                self._preprocess_finalized = True
                self._warmup_X.clear()
                self._warmup_y.clear()

                if chosen_prep != self.active_preprocess:
                    self.active_preprocess = chosen_prep
                    self.engine = self._build_engine(arr_X.shape[1], self.active_preprocess)
                    self._feed_engine(X_init, y_init)
                else:
                    self._feed_engine(arr_X, y_enc)
                self.fitted = True
                return

        if self.engine is None:
            self.engine = self._build_engine(arr_X.shape[1], self.active_preprocess)

        self._feed_engine(arr_X, y_enc)
        self.fitted = True

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.engine = None
        self.fitted = False
        self._warmup_X = []
        self._warmup_y = []
        self._preprocess_finalized = self.preprocess_config is not None
        self.active_preprocess = False if self.preprocess_config is None else bool(self.preprocess_config)

    def get_model_size_mb(self) -> float:
        if self.engine is None:
            return 0.01
        total_bytes = 0
        for arr in getattr(self.engine.BLS, "beta11", []):
            total_bytes += np.asarray(arr).nbytes
        for arr in getattr(self.engine.BLS, "wh", []):
            total_bytes += np.asarray(arr).nbytes
        for learner in self.engine.learners:
            if len(getattr(learner, "beta2", [])) > 0:
                total_bytes += np.asarray(learner.beta2).nbytes
            if len(getattr(learner, "t2_trans", [])) > 0:
                total_bytes += np.asarray(learner.t2_trans).nbytes
        for learner in self.engine.eleminated:
            if len(getattr(learner, "beta2", [])) > 0:
                total_bytes += np.asarray(learner.beta2).nbytes
        return float(max(total_bytes, 1024) / (1024.0 * 1024.0))
