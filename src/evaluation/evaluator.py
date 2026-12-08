"""
Decoupled Dynamic Adaptive Benchmark - Interleaved Streaming Evaluator
Executes strict prequential (test-then-train) evaluation over data streams,
capturing all Section 1 metrics: Predictive & Agreement, Drift Resilience,
Granular Execution Latency, and Memory Footprint.
"""

from __future__ import annotations
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import psutil

from .metrics import (
    ChunkMetricRecord,
    RunMetricSummary,
    calculate_ci95,
    safe_cohen_kappa,
)
from framework.cusum_detector import MultivariateWindowCUSUM, DriftDetectionResult


class ActiveRecoveryMonitor:
    """Monitors performance recovery duration following a drift or degradation event."""

    def __init__(self, start_chunk: int, baseline_acc: float, threshold: float):
        self.start_chunk = start_chunk
        self.baseline_acc = baseline_acc
        self.threshold = threshold
        self.recovered = False
        self.recovery_chunks = 0

    def step(self, current_chunk: int, racc: float) -> bool:
        if not self.recovered:
            if racc >= self.threshold:
                self.recovered = True
                self.recovery_chunks = current_chunk - self.start_chunk
                return True
        return self.recovered


class StreamingEvaluator:
    """
    Model-Agnostic Interleaved Test-Then-Train Streaming Evaluator.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        historical_window_wh: int = 10,
        degradation_threshold_ratio: float = 0.95,
        cusum_omega: float = 4.5,
        cusum_delta_0: float = 0.3,
    ):
        self.chunk_size = chunk_size
        self.historical_window_wh = historical_window_wh
        self.degradation_threshold_ratio = degradation_threshold_ratio
        self.cusum_omega = cusum_omega
        self.cusum_delta_0 = cusum_delta_0

    def evaluate_stream(
        self,
        model: Any,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        dataset_name: str = "stream",
        stream_seed: int = 42,
        model_seed: int = 42,
        verbose: bool = False,
    ) -> Tuple[RunMetricSummary, pd.DataFrame]:
        """
        Runs comprehensive interleaved test-then-train evaluation.
        """
        raw_X = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        raw_y = np.asarray(y)

        num_samples, num_features = raw_X.shape
        num_chunks = num_samples // self.chunk_size

        _torch = sys.modules.get("torch")
        if _torch is not None and _torch.cuda.is_available():
            _torch.cuda.reset_peak_memory_stats()

        process = psutil.Process()
        t_global_start = time.time()

        # External CUSUM tracker for stream-level ground-truth drift tracking
        stream_cusum = MultivariateWindowCUSUM(
            omega=self.cusum_omega,
            delta_0=self.cusum_delta_0,
            window_size_wh=self.historical_window_wh,
            chunk_size_s=self.chunk_size,
        )

        chunk_records: List[ChunkMetricRecord] = []
        cumulative_hits = 0
        total_evaluated_samples = 0
        fading_acc = 0.0

        # Running confusion counts for O(1) incremental cumulative Cohen's Kappa
        cm_row_sums: Dict[str, int] = {}
        cm_col_sums: Dict[str, int] = {}
        cm_trace = 0
        cm_total = 0

        # Rolling baseline window
        rolling_acc_window: List[float] = []

        # Degradation episode tracking
        in_degradation = False
        current_deg_len = 0
        degradation_durations: List[int] = []
        max_degradation_depth = 0.0

        # Drift recovery monitors
        active_monitors: List[ActiveRecoveryMonitor] = []
        completed_recovery_times: List[int] = []

        peak_ram_mb = 0.0

        for t in range(num_chunks):
            chunk_idx = t + 1
            idx_s = t * self.chunk_size
            idx_e = (t + 1) * self.chunk_size

            X_chunk = raw_X[idx_s:idx_e]
            y_chunk = raw_y[idx_s:idx_e]
            chunk_len = len(y_chunk)

            t_chunk_start = time.perf_counter()

            # --- STEP 1: INTERLEAVED TEST (PREQUENTIAL) ---
            t_infer_start = time.perf_counter()
            preds_chunk, racc_t, hits_t = model.test_chunk(X_chunk, y_chunk)
            infer_latency_ms = (time.perf_counter() - t_infer_start) * 1000.0
            infer_per_sample_us = (infer_latency_ms * 1000.0) / float(max(chunk_len, 1))

            cumulative_hits += hits_t
            total_evaluated_samples += chunk_len
            cacc_t = float(cumulative_hits) / float(total_evaluated_samples)

            # Exponential fading accuracy (decay alpha = 0.99)
            if t == 0:
                fading_acc = float(racc_t)
            else:
                fading_acc = 0.99 * fading_acc + 0.01 * float(racc_t)

            # Cohen's Kappa (Chunk & Cumulative)
            chunk_kappa = safe_cohen_kappa(y_chunk, preds_chunk)
            for yt, yp in zip(y_chunk, preds_chunk):
                st, sp = str(yt), str(yp)
                cm_row_sums[st] = cm_row_sums.get(st, 0) + 1
                cm_col_sums[sp] = cm_col_sums.get(sp, 0) + 1
                if st == sp:
                    cm_trace += 1
                cm_total += 1

            po = float(cm_trace) / float(cm_total)
            all_classes = set(cm_row_sums.keys()).union(set(cm_col_sums.keys()))
            pe = sum(float(cm_row_sums.get(c, 0) * cm_col_sums.get(c, 0)) for c in all_classes) / float(cm_total * cm_total)
            cumulative_kappa = float((po - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else (1.0 if po == 1.0 else 0.0)

            # --- STEP 2: BASELINE & DEGRADATION TRACKING ---
            rolling_acc_window.append(racc_t)
            if len(rolling_acc_window) > self.historical_window_wh:
                rolling_acc_window.pop(0)

            # Baseline is mean of previous chunks
            if t > 0:
                baseline_acc = float(np.mean(rolling_acc_window[:-1]))
            else:
                baseline_acc = float(racc_t)

            threshold_acc = baseline_acc * self.degradation_threshold_ratio
            is_degraded = (racc_t < threshold_acc) and (t > 0)

            # Track recovery from past drift/degradation monitors
            for mon in active_monitors:
                if mon.step(chunk_idx, racc_t):
                    completed_recovery_times.append(mon.recovery_chunks)
            active_monitors = [m for m in active_monitors if not m.recovered]

            # Degradation episode state machine
            if is_degraded:
                drop = baseline_acc - racc_t
                if drop > max_degradation_depth:
                    max_degradation_depth = float(drop)

                if not in_degradation:
                    in_degradation = True
                    current_deg_len = 1
                else:
                    current_deg_len += 1
            else:
                if in_degradation:
                    in_degradation = False
                    degradation_durations.append(current_deg_len)
                    current_deg_len = 0

            # --- STEP 3: DRIFT DETECTION & ADAPTATION ---
            # Stream-level CUSUM detection
            t_det_start = time.perf_counter()
            if t > 0 and len(stream_cusum.history_chunks) > 0:
                det_res = stream_cusum.detect(X_chunk)
            else:
                det_res = DriftDetectionResult(
                    drift_detected=False,
                    drift_type=None,
                    theta=0.0,
                    drift_score_max=0.0,
                    num_drifted_features=0,
                    total_features=num_features,
                    delta=stream_cusum.current_delta,
                    next_delta=stream_cusum.current_delta,
                )
            stream_cusum.update_history(X_chunk)
            detect_latency_ms = (time.perf_counter() - t_det_start) * 1000.0

            # If drift is confirmed, register recovery monitor
            if det_res.drift_detected:
                mon = ActiveRecoveryMonitor(
                    start_chunk=chunk_idx,
                    baseline_acc=baseline_acc,
                    threshold=threshold_acc,
                )
                if racc_t >= threshold_acc:
                    mon.recovered = True
                    mon.recovery_chunks = 0
                    completed_recovery_times.append(0)
                else:
                    active_monitors.append(mon)

            # --- STEP 4: INTERLEAVED TRAIN (ADAPTATION) ---
            t_train_start = time.perf_counter()
            num_augmented = 0

            # Check if model supports returning diagnostics (e.g. DecoupledAdaptiveWrapper)
            try:
                train_out, diag = model.train_chunk(X_chunk, y_chunk, return_diag=True)
                if diag is not None:
                    num_augmented = diag.get("num_augmented", 0)
                    if "detect_latency_ms" in diag and diag["detect_latency_ms"] > 0:
                        detect_latency_ms = diag["detect_latency_ms"]
            except TypeError:
                train_out = model.train_chunk(X_chunk, y_chunk)

            train_latency_ms = (time.perf_counter() - t_train_start) * 1000.0
            chunk_total_latency_ms = (time.perf_counter() - t_chunk_start) * 1000.0

            # Memory profiling
            ram_mb = process.memory_info().rss / (1024.0 * 1024.0)
            if ram_mb > peak_ram_mb:
                peak_ram_mb = ram_mb
            _torch = sys.modules.get("torch")
            gpu_vram_mb = (
                (_torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                if (_torch is not None and _torch.cuda.is_available())
                else 0.0
            )

            model_size_mb = model.get_model_size_mb() if hasattr(model, "get_model_size_mb") else 0.1
            buffer_mb = model.get_buffer_memory_mb() if hasattr(model, "get_buffer_memory_mb") else stream_cusum.get_memory_mb()

            rec = ChunkMetricRecord(
                chunk_idx=chunk_idx,
                sample_start=idx_s,
                sample_end=idx_e,
                num_samples=chunk_len,
                racc=float(racc_t),
                hits=int(hits_t),
                cacc=float(cacc_t),
                fading_acc=float(fading_acc),
                kappa=float(chunk_kappa),
                cumulative_kappa=float(cumulative_kappa),
                baseline_acc=float(baseline_acc),
                degradation_threshold=float(threshold_acc),
                is_degraded=bool(is_degraded),
                drift_detected=bool(det_res.drift_detected),
                drift_type=det_res.drift_type,
                theta=float(det_res.theta),
                is_warning=bool(det_res.is_warning),
                is_severe=bool(det_res.is_severe),
                num_augmented=int(num_augmented),
                infer_latency_ms=float(infer_latency_ms),
                infer_per_sample_us=float(infer_per_sample_us),
                detect_latency_ms=float(detect_latency_ms),
                train_latency_ms=float(train_latency_ms),
                chunk_total_latency_ms=float(chunk_total_latency_ms),
                model_size_mb=float(model_size_mb),
                buffer_memory_mb=float(buffer_mb),
                ram_usage_mb=float(ram_mb),
                gpu_vram_mb=float(gpu_vram_mb),
            )
            chunk_records.append(rec)

            if verbose and (chunk_idx % 25 == 0 or det_res.drift_detected):
                status = f" | [DRIFT: {det_res.drift_type} theta={det_res.theta:.2f}]" if det_res.drift_detected else ""
                print(
                    f"[{model.name}] Chunk {chunk_idx:3d}/{num_chunks} | racc: {racc_t*100:5.2f}% | "
                    f"cacc: {cacc_t*100:5.2f}% | kappa: {chunk_kappa:5.2f} | "
                    f"infer: {infer_latency_ms:4.1f}ms | train: {train_latency_ms:5.1f}ms{status}"
                )

        total_runtime_sec = time.time() - t_global_start

        # Finalize unclosed degradation episode
        if in_degradation:
            degradation_durations.append(current_deg_len)

        # Finalize remaining unrecovered drift monitors
        for mon in active_monitors:
            mon.recovery_chunks = num_chunks - mon.start_chunk
            completed_recovery_times.append(mon.recovery_chunks)

        df_chunks = pd.DataFrame([asdict(r) for r in chunk_records])

        # --- AGGREGATE SUMMARY CALCULATIONS ---
        all_racc = df_chunks["racc"].to_numpy()
        avg_racc_all = float(np.mean(all_racc))
        eval_racc = all_racc[1:] if len(all_racc) > 1 else all_racc
        avg_racc_eval, std_racc_eval, ci95_racc_eval = calculate_ci95(eval_racc)

        fin_cacc = float(df_chunks["cacc"].iloc[-1])
        fading_acc_final = float(df_chunks["fading_acc"].iloc[-1])

        all_kappa = df_chunks["kappa"].to_numpy()
        eval_kappa = all_kappa[1:] if len(all_kappa) > 1 else all_kappa
        avg_kappa_eval = float(np.mean(eval_kappa))
        fin_kappa = float(df_chunks["cumulative_kappa"].iloc[-1])

        # Drift Dynamics
        drifts_df = df_chunks[df_chunks["drift_detected"] == True]
        total_drifts = len(drifts_df)
        abrupt_drifts = int(np.sum(drifts_df["drift_type"] == "Abrupt"))
        gradual_drifts = int(np.sum(drifts_df["drift_type"] == "Gradual"))
        warning_alarms = int(np.sum(df_chunks["is_warning"] == True))
        severe_alarms = int(np.sum(df_chunks["is_severe"] == True))

        mean_rec_chunks = float(np.mean(completed_recovery_times)) if completed_recovery_times else 0.0
        mean_rec_samples = mean_rec_chunks * float(self.chunk_size)
        max_rec_chunks = int(np.max(completed_recovery_times)) if completed_recovery_times else 0

        # Degradation Profiling
        num_deg_episodes = len(degradation_durations)
        pde = float(num_deg_episodes) / float(max(num_chunks - 1, 1))
        ftde = float(np.sum(df_chunks["is_degraded"])) / float(max(num_chunks - 1, 1))
        avg_deg_duration = float(np.mean(degradation_durations)) if num_deg_episodes > 0 else 0.0

        # Latencies
        avg_infer_ms = float(np.mean(df_chunks["infer_latency_ms"]))
        avg_infer_us = float(np.mean(df_chunks["infer_per_sample_us"]))
        avg_detect_ms = float(np.mean(df_chunks["detect_latency_ms"]))
        avg_train_ms = float(np.mean(df_chunks["train_latency_ms"]))
        avg_chunk_ms = float(np.mean(df_chunks["chunk_total_latency_ms"]))
        p95_chunk_ms = float(np.percentile(df_chunks["chunk_total_latency_ms"], 95))

        # Memory
        model_mem_mb = float(df_chunks["model_size_mb"].iloc[-1])
        buf_mem_mb = float(df_chunks["buffer_memory_mb"].iloc[-1])
        _torch = sys.modules.get("torch")
        peak_gpu_mb = (
            (_torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if (_torch is not None and _torch.cuda.is_available())
            else 0.0
        )

        summary = RunMetricSummary(
            model_name=getattr(model, "name", "Model"),
            dataset_name=dataset_name,
            stream_seed=stream_seed,
            model_seed=model_seed,
            total_samples=num_samples,
            chunk_size=self.chunk_size,
            total_chunks=num_chunks,
            avg_racc_all=avg_racc_all,
            avg_racc_eval=avg_racc_eval,
            std_racc_eval=std_racc_eval,
            ci95_racc_eval=ci95_racc_eval,
            fin_cacc=fin_cacc,
            fading_acc_final=fading_acc_final,
            avg_kappa_eval=avg_kappa_eval,
            fin_kappa=fin_kappa,
            total_drift_confirmed=total_drifts,
            abrupt_drifts=abrupt_drifts,
            gradual_drifts=gradual_drifts,
            warning_alarms=warning_alarms,
            severe_alarms=severe_alarms,
            mean_recovery_time_chunks=mean_rec_chunks,
            mean_recovery_time_samples=mean_rec_samples,
            max_recovery_time_chunks=max_rec_chunks,
            pde=pde,
            ftde=ftde,
            num_degradation_episodes=num_deg_episodes,
            avg_degradation_duration_chunks=avg_deg_duration,
            max_degradation_depth=max_degradation_depth,
            avg_infer_latency_ms=avg_infer_ms,
            avg_infer_per_sample_us=avg_infer_us,
            avg_detect_latency_ms=avg_detect_ms,
            avg_train_latency_ms=avg_train_ms,
            avg_chunk_latency_ms=avg_chunk_ms,
            p95_chunk_latency_ms=p95_chunk_ms,
            total_runtime_sec=total_runtime_sec,
            model_memory_mb=model_mem_mb,
            historical_buffer_memory_mb=buf_mem_mb,
            peak_ram_mb=peak_ram_mb,
            peak_gpu_vram_mb=peak_gpu_mb,
        )

        return summary, df_chunks
