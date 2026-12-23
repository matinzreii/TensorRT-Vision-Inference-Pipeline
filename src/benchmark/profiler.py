"""Unified CPU and GPU inference latency and throughput profiler."""

from __future__ import annotations

import gc
import json
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import onnxruntime as ort

from src.utils.config_loader import PROJECT_ROOT, AppConfig, get_config
from src.utils.logger import get_logger

# Guard optional PyTorch/Ultralytics imports so CPU-only serving images without
# PyTorch can still profile ONNX Runtime backends cleanly.
try:
    import torch
    from ultralytics import YOLO

    TORCH_AVAILABLE: bool = True
except ImportError:
    torch = None  # type: ignore[assignment]
    YOLO = None  # type: ignore[assignment, misc]
    TORCH_AVAILABLE = False

DEFAULT_BENCHMARK_SEED: Final[int] = 42
DEFAULT_T4_BENCHMARK_FILENAME: Final[str] = "tensorrt_t4_benchmark.json"

logger = get_logger(__name__)


@dataclass(frozen=True)
class CPUBenchmarkRecord:
    """Latency, throughput, and size metrics for a single CPU backend run."""

    backend: str
    device: str
    precision: str
    model_path: str
    model_size_mb: float
    mean_latency_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_fps: float
    speedup_vs_pytorch_cpu: float | None


def _to_portable_path(path: Path) -> str:
    """Format a path as a relative POSIX string when inside ``PROJECT_ROOT``."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _collect_cpu_metadata() -> dict[str, Any]:
    """Gather local CPU and runtime version metadata for report traceability."""
    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "logical_cpu_cores": os.cpu_count(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "pytorch_version": torch.__version__ if TORCH_AVAILABLE else None,
    }


def _measure_callable_latency(
    fn: Callable[[], object],
    warmup_runs: int,
    benchmark_runs: int,
) -> dict[str, float]:
    """Time a callable across warmup and measured iterations on CPU.

    Args:
        fn: Zero-argument inference callable to execute repeatedly.
        warmup_runs: Number of untimed warmup iterations.
        benchmark_runs: Number of timed benchmark iterations.

    Returns:
        Dictionary containing ``mean_latency_ms``, ``p50_ms``, ``p95_ms``,
        ``p99_ms``, and ``throughput_fps``.
    """
    for _ in range(warmup_runs):
        fn()

    latencies_ms: list[float] = []
    for _ in range(benchmark_runs):
        start = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_latency_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "throughput_fps": round(1000.0 / mean_ms, 2),
    }


def _create_ort_cpu_session(model_path: Path) -> ort.InferenceSession:
    """Create an optimized ONNX Runtime CPU inference session."""
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )


def benchmark_cpu_backends(
    config: AppConfig | None = None,
    *,
    warmup_runs: int | None = None,
    benchmark_runs: int | None = None,
    seed: int = DEFAULT_BENCHMARK_SEED,
) -> list[CPUBenchmarkRecord]:
    """Benchmark available local CPU backends on a deterministic input tensor.

    Profiles ``PyTorch (FP32 - CPU)``, ``ONNX Runtime (FP32 - CPU)``, and
    ``ONNX Runtime (INT8 - CPU)`` when their corresponding model artifacts (and
    optional runtime packages) exist locally.

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        warmup_runs: Optional override for warmup iteration count.
        benchmark_runs: Optional override for measured iteration count.
        seed: Random seed for generating the deterministic ``(1, 3, H, W)``
            ``float32`` input tensor.

    Returns:
        Ordered list of ``CPUBenchmarkRecord`` instances for each run backend.

    Raises:
        ValueError: If warmup or benchmark iteration counts are invalid.
        FileNotFoundError: If no local CPU model artifacts can be benchmarked.
    """
    cfg = config or get_config()
    effective_warmup = (
        warmup_runs if warmup_runs is not None else cfg.runtime.warmup_runs
    )
    effective_runs = (
        benchmark_runs if benchmark_runs is not None else cfg.runtime.benchmark_runs
    )

    if effective_warmup < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {effective_warmup}.")
    if effective_runs <= 0:
        raise ValueError(f"benchmark_runs must be > 0, got {effective_runs}.")

    height, width = cfg.model.input_size
    input_shape = (1, 3, height, width)
    rng = np.random.default_rng(seed)
    dummy_np = rng.random(input_shape, dtype=np.float32)

    raw_results: list[tuple[str, str, Path, float, dict[str, float]]] = []

    # 1. PyTorch (FP32 - CPU)
    pt_path = cfg.paths.pytorch_weights
    if pt_path.exists() and TORCH_AVAILABLE and torch is not None and YOLO is not None:
        logger.info(
            "Benchmarking 'PyTorch (FP32 - CPU)' (warmup=%d, runs=%d, shape=%s).",
            effective_warmup,
            effective_runs,
            input_shape,
        )
        dummy_torch = torch.from_numpy(dummy_np)
        pt_model = YOLO(str(pt_path)).model.to("cpu").float().eval()
        with torch.inference_mode():
            pt_metrics = _measure_callable_latency(
                lambda: pt_model(dummy_torch),
                effective_warmup,
                effective_runs,
            )
        pt_size_mb = round(pt_path.stat().st_size / (1024 * 1024), 2)
        raw_results.append(
            ("PyTorch (FP32 - CPU)", "fp32", pt_path, pt_size_mb, pt_metrics)
        )
        del pt_model, dummy_torch
        gc.collect()
    elif not pt_path.exists():
        logger.warning("Skipping 'PyTorch (FP32 - CPU)': '%s' not found.", pt_path)
    else:
        logger.warning(
            "Skipping 'PyTorch (FP32 - CPU)': torch/ultralytics not installed."
        )

    # 2. ONNX Runtime (FP32 - CPU) & 3. ONNX Runtime (INT8 - CPU)
    onnx_targets: tuple[tuple[str, str, Path], ...] = (
        ("ONNX Runtime (FP32 - CPU)", "fp32", cfg.paths.onnx_fp32_path),
        ("ONNX Runtime (INT8 - CPU)", "int8", cfg.paths.onnx_int8_path),
    )
    for label, precision, model_path in onnx_targets:
        if not model_path.exists():
            logger.warning("Skipping '%s': '%s' not found.", label, model_path)
            continue

        logger.info(
            "Benchmarking '%s' (warmup=%d, runs=%d, shape=%s).",
            label,
            effective_warmup,
            effective_runs,
            input_shape,
        )
        session = _create_ort_cpu_session(model_path)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        metrics = _measure_callable_latency(
            lambda s=session, out=output_name, inp=input_name: s.run(
                [out], {inp: dummy_np}
            ),
            effective_warmup,
            effective_runs,
        )
        size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
        raw_results.append((label, precision, model_path, size_mb, metrics))
        del session
        gc.collect()

    if not raw_results:
        raise FileNotFoundError(
            "No local CPU model artifacts were available to benchmark. "
            "Export models with 'python -m src.export.onnx_exporter' first."
        )

    pytorch_cpu_mean_ms: float | None = next(
        (
            metrics["mean_latency_ms"]
            for label, _, _, _, metrics in raw_results
            if label == "PyTorch (FP32 - CPU)"
        ),
        None,
    )

    records: list[CPUBenchmarkRecord] = []
    for label, precision, model_path, size_mb, metrics in raw_results:
        speedup = (
            round(pytorch_cpu_mean_ms / metrics["mean_latency_ms"], 2)
            if pytorch_cpu_mean_ms is not None
            else None
        )
        record = CPUBenchmarkRecord(
            backend=label,
            device="CPU",
            precision=precision,
            model_path=_to_portable_path(model_path),
            model_size_mb=size_mb,
            mean_latency_ms=metrics["mean_latency_ms"],
            p50_ms=metrics["p50_ms"],
            p95_ms=metrics["p95_ms"],
            p99_ms=metrics["p99_ms"],
            throughput_fps=metrics["throughput_fps"],
            speedup_vs_pytorch_cpu=speedup,
        )
        logger.info(
            "CPU result | %s | size=%.2f MB | mean=%.3f ms | p50=%.3f ms | "
            "p95=%.3f ms | p99=%.3f ms | FPS=%.2f | speedup=%s",
            record.backend,
            record.model_size_mb,
            record.mean_latency_ms,
            record.p50_ms,
            record.p95_ms,
            record.p99_ms,
            record.throughput_fps,
            f"{record.speedup_vs_pytorch_cpu:.2f}x"
            if record.speedup_vs_pytorch_cpu is not None
            else "N/A",
        )
        records.append(record)

    return records


def _load_t4_benchmark_data(
    t4_benchmark_path: Path,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any] | None]:
    """Load verified Tesla T4 GPU benchmark metadata and results if present."""
    if not t4_benchmark_path.exists():
        logger.warning(
            "Tesla T4 benchmark JSON not found at '%s'; proceeding with CPU "
            "benchmark results only.",
            t4_benchmark_path,
        )
        return None, [], None

    raw_payload = json.loads(t4_benchmark_path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, dict):
        raise ValueError(
            f"Expected JSON object in '{t4_benchmark_path}', "
            f"got {type(raw_payload).__name__}."
        )

    gpu_metadata: dict[str, Any] = {
        "gpu_name": raw_payload.get("gpu_name"),
        "gpu_vram_gb": raw_payload.get("gpu_vram_gb"),
        "cuda_version": raw_payload.get("cuda_version"),
        "pytorch_version": raw_payload.get("pytorch_version"),
        "tensorrt_version": raw_payload.get("tensorrt_version"),
        "ultralytics_version": raw_payload.get("ultralytics_version"),
        "generated_at_utc": raw_payload.get("generated_at_utc"),
    }
    gpu_results = list(raw_payload.get("results", []))
    gpu_bench_cfg = raw_payload.get("benchmark_config")
    logger.info(
        "Loaded %d GPU benchmark record(s) from '%s' (%s).",
        len(gpu_results),
        t4_benchmark_path,
        gpu_metadata.get("gpu_name") or "unknown GPU",
    )
    return gpu_metadata, gpu_results, gpu_bench_cfg


def _build_unified_rows(
    cpu_records: list[CPUBenchmarkRecord],
    gpu_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create a flat, schema-consistent list across CPU and GPU backends."""
    rows: list[dict[str, Any]] = []
    for rec in cpu_records:
        rows.append(
            {
                "backend": rec.backend,
                "device": rec.device,
                "precision": rec.precision,
                "size_mb": rec.model_size_mb,
                "mean_latency_ms": rec.mean_latency_ms,
                "p50_ms": rec.p50_ms,
                "p95_ms": rec.p95_ms,
                "p99_ms": rec.p99_ms,
                "throughput_fps": rec.throughput_fps,
                "speedup_vs_baseline": rec.speedup_vs_pytorch_cpu,
                "map50": None,
                "map50_95": None,
            }
        )

    for rec in gpu_records:
        rows.append(
            {
                "backend": rec.get("backend"),
                "device": rec.get("gpu_name") or "GPU",
                "precision": rec.get("precision"),
                "size_mb": rec.get("engine_size_mb"),
                "mean_latency_ms": rec.get("mean_latency_ms"),
                "p50_ms": rec.get("p50_ms"),
                "p95_ms": rec.get("p95_ms"),
                "p99_ms": rec.get("p99_ms"),
                "throughput_fps": rec.get("throughput_fps"),
                "speedup_vs_baseline": rec.get("speedup_vs_pytorch"),
                "map50": rec.get("map50"),
                "map50_95": rec.get("map50_95"),
            }
        )
    return rows


def generate_unified_benchmark_report(
    config: AppConfig | None = None,
    *,
    cpu_results: list[CPUBenchmarkRecord] | None = None,
    t4_benchmark_path: Path | None = None,
    output_path: Path | None = None,
    warmup_runs: int | None = None,
    benchmark_runs: int | None = None,
) -> dict[str, Any]:
    """Run CPU benchmarks, merge Tesla T4 GPU data, and write a unified report.

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        cpu_results: Optional pre-computed CPU benchmark records to reuse.
        t4_benchmark_path: Optional override path to ``tensorrt_t4_benchmark.json``.
        output_path: Optional override path for ``benchmark_results.json``.
        warmup_runs: Optional override for CPU warmup iterations.
        benchmark_runs: Optional override for CPU measured iterations.

    Returns:
        Unified benchmark report dictionary persisted to disk.
    """
    cfg = config or get_config()
    effective_warmup = (
        warmup_runs if warmup_runs is not None else cfg.runtime.warmup_runs
    )
    effective_runs = (
        benchmark_runs if benchmark_runs is not None else cfg.runtime.benchmark_runs
    )

    resolved_cpu_results = (
        cpu_results
        if cpu_results is not None
        else benchmark_cpu_backends(
            cfg,
            warmup_runs=effective_warmup,
            benchmark_runs=effective_runs,
        )
    )

    target_output = (output_path or cfg.paths.benchmark_report_path).resolve()
    resolved_t4_path = (
        t4_benchmark_path or (target_output.parent / DEFAULT_T4_BENCHMARK_FILENAME)
    ).resolve()

    gpu_metadata, gpu_results, gpu_bench_cfg = _load_t4_benchmark_data(resolved_t4_path)
    height, width = cfg.model.input_size

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": cfg.project.name,
            "version": cfg.project.version,
            "model": cfg.model.architecture,
            "input_shape": [1, 3, height, width],
        },
        "hardware": {
            "cpu": _collect_cpu_metadata(),
            "gpu": gpu_metadata,
        },
        "benchmark_config": {
            "cpu_warmup_runs": effective_warmup,
            "cpu_benchmark_runs": effective_runs,
            "gpu_warmup_runs": gpu_bench_cfg.get("warmup_runs")
            if isinstance(gpu_bench_cfg, dict)
            else None,
            "gpu_benchmark_runs": gpu_bench_cfg.get("benchmark_runs")
            if isinstance(gpu_bench_cfg, dict)
            else None,
            "seed": DEFAULT_BENCHMARK_SEED,
        },
        "cpu_benchmarks": [asdict(record) for record in resolved_cpu_results],
        "gpu_benchmarks": gpu_results,
        "all_benchmarks": _build_unified_rows(resolved_cpu_results, gpu_results),
    }

    target_output.parent.mkdir(parents=True, exist_ok=True)
    target_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved unified benchmark report to '%s'.", target_output)
    return report


def format_comparison_table(report: dict[str, Any]) -> str:
    """Format unified CPU + GPU benchmark rows as a Markdown table."""
    lines = [
        "| Backend | Device | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | "
        "p99 (ms) | FPS | Speedup | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("all_benchmarks", []):
        size_mb = row.get("size_mb")
        speedup = row.get("speedup_vs_baseline")
        map50 = row.get("map50")
        map50_95 = row.get("map50_95")
        lines.append(
            f"| {row.get('backend', 'N/A')} | {row.get('device', 'N/A')} | "
            f"{size_mb:.2f} | "
            f"{row.get('mean_latency_ms', 0.0):.3f} | "
            f"{row.get('p50_ms', 0.0):.3f} | "
            f"{row.get('p95_ms', 0.0):.3f} | "
            f"{row.get('p99_ms', 0.0):.3f} | "
            f"{row.get('throughput_fps', 0.0):.2f} | "
            f"{f'{speedup:.2f}x' if speedup is not None else 'N/A'} | "
            f"{f'{map50:.4f}' if map50 is not None else 'N/A'} | "
            f"{f'{map50_95:.4f}' if map50_95 is not None else 'N/A'} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run local CPU benchmarks, merge T4 GPU results, and save report JSON."""
    try:
        config = get_config()
        logger.info(
            "Starting unified benchmark profiler for '%s' (v%s).",
            config.project.name,
            config.project.version,
        )
        report = generate_unified_benchmark_report(config)
        table = format_comparison_table(report)
        logger.info(
            "Unified benchmark report ready at '%s':\n%s",
            config.paths.benchmark_report_path,
            table,
        )
    except Exception:
        logger.exception("Unified benchmark profiling failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
