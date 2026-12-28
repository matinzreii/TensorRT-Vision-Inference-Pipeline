"""Interactive Streamlit executive dashboard for vision inference & benchmarks."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Final

# Ensure repo root is importable when launched via `streamlit run app/dashboard.py`.
REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app.demo_helpers import (
    VISION_API_ENV_VAR,
    SampleScene,
    decode_uploaded_bytes,
    get_cached_detector,
    get_sample_images,
    run_precision_comparison,
    run_single_inference,
)
from src.benchmark.visualizer import (
    build_latency_fps_figure,
    build_tradeoff_figure,
    load_benchmark_report,
)
from src.inference.postprocessor import Detection
from src.inference.vision_detector import OnnxBackendType, VisionDetector
from src.utils.config_loader import get_config

BACKEND_LABELS: Final[dict[OnnxBackendType, str]] = {
    "onnx_fp32": "ONNX Runtime FP32 (12.26 MB)",
    "onnx_int8": "ONNX Runtime INT8 (3.33 MB)",
}

CUSTOM_CSS: Final[str] = """
<style>
div[data-testid="stMetric"] {
    background-color: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 0.65rem;
    padding: 0.75rem 0.9rem;
}
.info-card {
    background-color: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 0.65rem;
    padding: 0.85rem 0.95rem;
    font-size: 0.86rem;
    line-height: 1.55;
}
.info-card strong {
    color: #38BDF8;
}
</style>
"""


@st.cache_resource(show_spinner="Loading ONNX Runtime vision engine...")
def _get_detector_resource() -> VisionDetector:
    """Cache the in-process ``VisionDetector`` across Streamlit reruns."""
    return get_cached_detector(backend="onnx_fp32")


@st.cache_data(show_spinner=False)
def _get_sample_scenes() -> dict[str, SampleScene]:
    """Load and cache built-in sample demo scenes."""
    return get_sample_images()


@st.cache_data(show_spinner=False)
def _get_benchmark_report() -> dict[str, Any] | None:
    """Load and cache the unified CPU + Tesla T4 benchmark report JSON."""
    try:
        return load_benchmark_report()
    except FileNotFoundError:
        return None


def _extract_headline_metrics(report_data: dict[str, Any] | None) -> dict[str, Any]:
    """Extract dynamic executive KPI values from ``benchmark_results.json``."""
    defaults = {
        "trt_fp16_latency_ms": 3.88,
        "trt_fp16_fps": 257.6,
        "trt_speedup": 2.12,
        "int8_size_reduction_pct": 72.85,
        "int8_size_mb": 3.33,
    }
    if not report_data:
        return defaults

    gpu_rows = report_data.get("gpu_benchmarks", [])
    fp16_row = next(
        (r for r in gpu_rows if "tensorrt (fp16)" in str(r.get("backend", "")).lower()),
        None,
    )
    if fp16_row:
        defaults["trt_fp16_latency_ms"] = float(fp16_row.get("mean_latency_ms", 3.88))
        defaults["trt_fp16_fps"] = float(fp16_row.get("throughput_fps", 257.6))
        defaults["trt_speedup"] = float(fp16_row.get("speedup_vs_pytorch", 2.12))

    cpu_rows = report_data.get("cpu_benchmarks", [])
    fp32_cpu = next(
        (r for r in cpu_rows if "onnx" in str(r.get("backend", "")).lower()
         and "fp32" in str(r.get("backend", "")).lower()),
        None,
    )
    int8_cpu = next(
        (r for r in cpu_rows if "onnx" in str(r.get("backend", "")).lower()
         and "int8" in str(r.get("backend", "")).lower()),
        None,
    )
    if fp32_cpu and int8_cpu:
        fp32_mb = float(fp32_cpu.get("model_size_mb", 0.0))
        int8_mb = float(int8_cpu.get("model_size_mb", 0.0))
        if fp32_mb > 0.0 and int8_mb > 0.0:
            defaults["int8_size_mb"] = int8_mb
            defaults["int8_size_reduction_pct"] = (1.0 - (int8_mb / fp32_mb)) * 100.0

    return defaults


def _detections_to_dataframe(detections: list[Detection]) -> pd.DataFrame:
    """Convert decoded ``Detection`` objects into a clean display DataFrame."""
    rows = [
        {
            "Class": det.class_name,
            "Confidence": f"{det.confidence:.1%}",
            "Bounding Box (x1, y1, x2, y2)": (
                f"[{det.bbox_xyxy[0]:.1f}, {det.bbox_xyxy[1]:.1f}, "
                f"{det.bbox_xyxy[2]:.1f}, {det.bbox_xyxy[3]:.1f}]"
            ),
        }
        for det in detections
    ]
    return pd.DataFrame(rows)


def _render_sidebar(
    headlines: dict[str, Any],
) -> tuple[OnnxBackendType, bool, float, float]:
    """Render sidebar controls and hardware/model telemetry card."""
    cfg = get_config()
    with st.sidebar:
        st.markdown("## ⚙️ Inference Controls")

        comparison_mode = st.toggle(
            "Side-by-Side FP32 vs. INT8 Comparison",
            value=False,
            help=(
                "Run both ONNX FP32 and ONNX INT8 on the exact same image to "
                "compare latency, size, and bounding-box agreement."
            ),
        )

        active_backend: OnnxBackendType = st.selectbox(
            "Active Inference Backend",
            options=["onnx_fp32", "onnx_int8"],
            format_func=lambda b: BACKEND_LABELS[b],
            index=0,
            disabled=comparison_mode,
            help="Select the CPU ONNX Runtime precision for single-model mode.",
        )

        st.markdown("---")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(cfg.model.confidence_threshold),
            step=0.05,
        )
        iou_threshold = st.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(cfg.model.iou_threshold),
            step=0.05,
        )

        api_url = os.getenv(VISION_API_ENV_VAR, "").strip()
        runtime_label = (
            f"FastAPI ({api_url})" if api_url else "In-Process ONNX Runtime (CPU)"
        )

        st.markdown("---")
        st.markdown("### 🖥️ Hardware & Model Profile")
        st.markdown(
            f"""
            <div class="info-card">
                <strong>Model:</strong> {cfg.model.architecture.upper()} ·
                {cfg.model.input_size[0]}×{cfg.model.input_size[1]} ·
                {cfg.model.num_classes} COCO Classes<br>
                <strong>Live Runtime:</strong> {runtime_label}<br>
                <strong>Tesla T4 Peak (TRT FP16):</strong>
                {headlines['trt_fp16_fps']:.1f} FPS /
                {headlines['trt_fp16_latency_ms']:.2f} ms
                ({headlines['trt_speedup']:.2f}× vs PyTorch)<br>
                <strong>INT8 Compression:</strong>
                {headlines['int8_size_mb']:.2f} MB
                ({headlines['int8_size_reduction_pct']:.2f}% smaller)
            </div>
            """,
            unsafe_allow_html=True,
        )

    return active_backend, comparison_mode, conf_threshold, iou_threshold


def _select_input_image() -> tuple[np.ndarray, str] | None:
    """Render sample-scene selector or file uploader and return BGR image."""
    scenes = _get_sample_scenes()
    source_choice = st.radio(
        "Image Input Source",
        options=["Built-in Sample Scene", "Upload Image"],
        horizontal=True,
    )

    if source_choice == "Built-in Sample Scene":
        scene_name = st.selectbox(
            "Choose a Sample Scene",
            options=list(scenes.keys()),
        )
        scene = scenes[scene_name]
        st.caption(f"{scene.description} *(source: `{scene.source}`)*")
        return scene.image_bgr, scene.label

    uploaded = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WebP.",
    )
    if uploaded is None:
        st.info("Upload an image above or switch to **Built-in Sample Scene**.")
        return None

    try:
        image_bgr = decode_uploaded_bytes(uploaded.getvalue())
        return image_bgr, uploaded.name
    except ValueError as exc:
        st.error(f"Could not read uploaded image: {exc}")
        return None


def _render_single_mode(
    image_bgr: np.ndarray,
    image_label: str,
    active_backend: OnnxBackendType,
    conf_threshold: float,
    iou_threshold: float,
) -> None:
    """Render single-backend live inference view, latency breakdown, and table."""
    with st.spinner(f"Running {active_backend} inference on '{image_label}'..."):
        output = run_single_inference(
            image_bgr=image_bgr,
            backend=active_backend,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Latency", f"{output.total_ms:.2f} ms")
    c2.metric("Throughput", f"{output.estimated_fps:.1f} FPS")
    c3.metric("Objects Detected", f"{len(output.detections)}")
    c4.metric("Model Size", f"{output.model_size_mb:.2f} MB")

    orig_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_col_left, img_col_right = st.columns(2)
    with img_col_left:
        st.image(
            orig_rgb,
            caption=f"Original — {image_label} ({output.image_shape[1]}×{output.image_shape[0]})",
            use_container_width=True,
        )
    with img_col_right:
        st.image(
            output.annotated_rgb,
            caption=(
                f"Annotated ({output.backend} · {output.execution_mode}) — "
                f"{len(output.detections)} detections"
            ),
            use_container_width=True,
        )

    st.markdown("#### ⏱️ Stage Latency Breakdown")
    total_safe = max(output.total_ms, 1e-6)
    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Preprocess",
        f"{output.preprocess_ms:.2f} ms",
        delta=f"{(output.preprocess_ms / total_safe) * 100:.0f}% of total",
        delta_color="off",
    )
    s2.metric(
        "Inference",
        f"{output.inference_ms:.2f} ms",
        delta=f"{(output.inference_ms / total_safe) * 100:.0f}% of total",
        delta_color="off",
    )
    s3.metric(
        "Postprocess",
        f"{output.postprocess_ms:.2f} ms",
        delta=f"{(output.postprocess_ms / total_safe) * 100:.0f}% of total",
        delta_color="off",
    )

    st.markdown("#### 📋 Detected Objects")
    if output.detections:
        st.dataframe(
            _detections_to_dataframe(output.detections),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "No objects detected above the current confidence threshold "
            f"({conf_threshold:.2f}). Try lowering it in the sidebar."
        )


def _render_comparison_mode(
    image_bgr: np.ndarray,
    image_label: str,
    conf_threshold: float,
    iou_threshold: float,
) -> None:
    """Render side-by-side FP32 vs. INT8 comparison images and agreement stats."""
    with st.spinner(f"Comparing ONNX FP32 vs. INT8 on '{image_label}'..."):
        comp = run_precision_comparison(
            image_bgr=image_bgr,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

    agreement = comp.agreement_summary
    mean_iou = agreement["mean_matched_iou"]
    iou_display = f"{mean_iou:.3f}" if mean_iou is not None else "N/A"
    delta_sign = "+" if comp.latency_delta_ms >= 0 else ""

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "INT8 Compression",
        f"{comp.size_reduction_pct:.2f}% smaller",
        delta=f"{comp.compression_ratio:.2f}× ratio",
        delta_color="off",
    )
    k2.metric(
        "Latency Delta (INT8 vs FP32)",
        f"{delta_sign}{comp.latency_delta_ms:.2f} ms",
        delta=f"{comp.speedup_int8_vs_fp32:.2f}× speed",
        delta_color="off",
    )
    k3.metric(
        "Box Agreement (IoU ≥ 0.50)",
        f"{agreement['agreement_rate_pct']:.1f}%",
        delta=(
            f"{agreement['matched_count']} matched / "
            f"{agreement['fp32_count']} FP32 · {agreement['int8_count']} INT8"
        ),
        delta_color="off",
    )
    k4.metric("Mean Matched IoU", iou_display)

    col_fp32, col_int8 = st.columns(2)
    with col_fp32:
        st.image(
            comp.fp32.annotated_rgb,
            caption=(
                f"ONNX FP32 ({comp.fp32.model_size_mb:.2f} MB) — "
                f"{comp.fp32.total_ms:.2f} ms ({comp.fp32.estimated_fps:.1f} FPS) · "
                f"{len(comp.fp32.detections)} detections"
            ),
            use_container_width=True,
        )
    with col_int8:
        st.image(
            comp.int8.annotated_rgb,
            caption=(
                f"ONNX INT8 ({comp.int8.model_size_mb:.2f} MB) — "
                f"{comp.int8.total_ms:.2f} ms ({comp.int8.estimated_fps:.1f} FPS) · "
                f"{len(comp.int8.detections)} detections"
            ),
            use_container_width=True,
        )

    st.markdown("#### 📊 Precision Comparison Summary")
    summary_df = pd.DataFrame(
        [
            {
                "Backend": "ONNX FP32",
                "Model Size (MB)": f"{comp.fp32.model_size_mb:.2f}",
                "Preprocess (ms)": f"{comp.fp32.preprocess_ms:.2f}",
                "Inference (ms)": f"{comp.fp32.inference_ms:.2f}",
                "Postprocess (ms)": f"{comp.fp32.postprocess_ms:.2f}",
                "Total (ms)": f"{comp.fp32.total_ms:.2f}",
                "Throughput (FPS)": f"{comp.fp32.estimated_fps:.1f}",
                "Detections": len(comp.fp32.detections),
            },
            {
                "Backend": "ONNX INT8",
                "Model Size (MB)": f"{comp.int8.model_size_mb:.2f}",
                "Preprocess (ms)": f"{comp.int8.preprocess_ms:.2f}",
                "Inference (ms)": f"{comp.int8.inference_ms:.2f}",
                "Postprocess (ms)": f"{comp.int8.postprocess_ms:.2f}",
                "Total (ms)": f"{comp.int8.total_ms:.2f}",
                "Throughput (FPS)": f"{comp.int8.estimated_fps:.1f}",
                "Detections": len(comp.int8.detections),
            },
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with st.expander("Inspect Per-Backend Detection Tables"):
        left_tbl, right_tbl = st.columns(2)
        with left_tbl:
            st.markdown("**ONNX FP32 Detections**")
            if comp.fp32.detections:
                st.dataframe(
                    _detections_to_dataframe(comp.fp32.detections),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No FP32 detections.")
        with right_tbl:
            st.markdown("**ONNX INT8 Detections**")
            if comp.int8.detections:
                st.dataframe(
                    _detections_to_dataframe(comp.int8.detections),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No INT8 detections.")


def _render_detection_tab(
    active_backend: OnnxBackendType,
    comparison_mode: bool,
    conf_threshold: float,
    iou_threshold: float,
) -> None:
    """Render Tab 1: live detection and optional FP32 vs. INT8 comparison."""
    selected = _select_input_image()
    if selected is None:
        return
    image_bgr, image_label = selected

    st.markdown("---")
    if comparison_mode:
        _render_comparison_mode(image_bgr, image_label, conf_threshold, iou_threshold)
    else:
        _render_single_mode(
            image_bgr, image_label, active_backend, conf_threshold, iou_threshold
        )


def _format_benchmark_dataframe(report_data: dict[str, Any]) -> pd.DataFrame:
    """Build a cleanly formatted comparison table from unified benchmark rows."""
    rows: list[dict[str, Any]] = []
    for rec in report_data.get("all_benchmarks", []):
        speedup = rec.get("speedup_vs_baseline")
        map50 = rec.get("map50")
        map50_95 = rec.get("map50_95")
        rows.append(
            {
                "Backend": rec.get("backend", "N/A"),
                "Device": rec.get("device", "N/A"),
                "Precision": str(rec.get("precision", "")).upper(),
                "Size (MB)": f"{float(rec.get('size_mb', 0.0)):.2f}",
                "Mean (ms)": f"{float(rec.get('mean_latency_ms', 0.0)):.3f}",
                "p50 (ms)": f"{float(rec.get('p50_ms', 0.0)):.3f}",
                "p95 (ms)": f"{float(rec.get('p95_ms', 0.0)):.3f}",
                "p99 (ms)": f"{float(rec.get('p99_ms', 0.0)):.3f}",
                "FPS": f"{float(rec.get('throughput_fps', 0.0)):.2f}",
                "Speedup": f"{float(speedup):.2f}x" if speedup is not None else "N/A",
                "mAP@0.5": f"{float(map50):.4f}" if map50 is not None else "N/A",
                "mAP@0.5:0.95": (
                    f"{float(map50_95):.4f}" if map50_95 is not None else "N/A"
                ),
            }
        )
    return pd.DataFrame(rows)


def _render_benchmarks_tab(
    report_data: dict[str, Any] | None,
    headlines: dict[str, Any],
) -> None:
    """Render Tab 2: executive KPIs, interactive Plotly charts, and full table."""
    if report_data is None:
        st.warning(
            "Unified benchmark report (`artifacts/benchmarks/benchmark_results.json`) "
            "not found. Run `python -m src.benchmark.profiler` to generate it."
        )
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("TensorRT FP16 Latency", f"{headlines['trt_fp16_latency_ms']:.2f} ms")
    m2.metric("Peak GPU Throughput", f"{headlines['trt_fp16_fps']:.1f} FPS")
    m3.metric("Speedup vs. PyTorch GPU", f"{headlines['trt_speedup']:.2f}x")
    m4.metric(
        "ONNX INT8 Size Reduction", f"{headlines['int8_size_reduction_pct']:.2f}%"
    )

    st.markdown("---")
    st.plotly_chart(
        build_latency_fps_figure(report_data),
        use_container_width=True,
        theme=None,
    )
    st.plotly_chart(
        build_tradeoff_figure(report_data),
        use_container_width=True,
        theme=None,
    )

    st.markdown("#### 📋 Unified CPU & Tesla T4 Benchmark Results")
    st.dataframe(
        _format_benchmark_dataframe(report_data),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Hardware & Environment Metadata"):
        st.json(report_data.get("hardware", {}))


def main() -> None:
    """Configure page, warm detector cache, and render dashboard tabs."""
    st.set_page_config(
        page_title="Real-Time Vision & TensorRT Pipeline",
        page_icon="👁️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Warm the singleton detector resource once per server process when running locally.
    if not os.getenv(VISION_API_ENV_VAR, "").strip():
        _get_detector_resource()

    report_data = _get_benchmark_report()
    headlines = _extract_headline_metrics(report_data)

    active_backend, comparison_mode, conf_threshold, iou_threshold = _render_sidebar(
        headlines
    )

    st.title("👁️ Real-Time Vision Inference & TensorRT Optimization Pipeline")
    st.caption(
        "Dual-backend YOLOv8n architecture: **NVIDIA Tesla T4 TensorRT** GPU "
        "optimization & benchmarking paired with **zero-GPU ONNX Runtime** CPU serving."
    )

    tab_live, tab_bench = st.tabs(
        ["🔍 Live Object Detection", "⚡ TensorRT (Tesla T4) & CPU Benchmarks"]
    )
    with tab_live:
        _render_detection_tab(
            active_backend=active_backend,
            comparison_mode=comparison_mode,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    with tab_bench:
        _render_benchmarks_tab(report_data, headlines)


if __name__ == "__main__":
    main()
