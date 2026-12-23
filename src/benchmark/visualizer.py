"""Interactive Plotly and static high-DPI PNG benchmark report visualizer."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Final

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils.config_loader import AppConfig, get_config
from src.utils.logger import get_logger

LATENCY_FPS_PNG_NAME: Final[str] = "latency_throughput_comparison.png"
TRADEOFF_PNG_NAME: Final[str] = "gpu_speed_accuracy_tradeoff.png"
DEFAULT_CHART_DPI: Final[int] = 300
REALTIME_FPS_THRESHOLD: Final[float] = 30.0

# Cohesive dark executive theme palette
BG_CANVAS: Final[str] = "#0F172A"
BG_PANEL: Final[str] = "#1E293B"
GRID_COLOR: Final[str] = "#334155"
BORDER_COLOR: Final[str] = "#475569"
TEXT_PRIMARY: Final[str] = "#F1F5F9"
TEXT_MUTED: Final[str] = "#94A3B8"
ACCENT_PARETO: Final[str] = "#2DD4BF"
ACCENT_REALTIME: Final[str] = "#F43F5E"

CATEGORY_COLORS: Final[dict[str, str]] = {
    "CPU Baseline": "#94A3B8",
    "CPU ONNX Runtime": "#38BDF8",
    "GPU PyTorch Baseline": "#A78BFA",
    "GPU ONNX Runtime": "#F59E0B",
    "GPU TensorRT": "#10B981",
}

logger = get_logger(__name__)


def _backend_color_and_group(backend: str, device: str) -> tuple[str, str]:
    """Map a benchmark backend and device to a distinct color and legend group."""
    backend_lower = backend.lower()
    is_cpu = device.upper() == "CPU" or "cpu" in backend_lower

    if is_cpu:
        if "onnx" in backend_lower:
            group = "CPU ONNX Runtime"
        else:
            group = "CPU Baseline"
    elif "tensorrt" in backend_lower:
        group = "GPU TensorRT"
    elif "onnx" in backend_lower:
        group = "GPU ONNX Runtime"
    else:
        group = "GPU PyTorch Baseline"

    return CATEGORY_COLORS[group], group


def load_benchmark_report(
    report_path: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Load the unified CPU + GPU benchmark JSON report from disk.

    Args:
        report_path: Optional override path to ``benchmark_results.json``.
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.

    Returns:
        Parsed benchmark report dictionary.

    Raises:
        FileNotFoundError: If the benchmark JSON report does not exist.
        ValueError: If the JSON root is not an object.
    """
    cfg = config or get_config()
    target_path = (report_path or cfg.paths.benchmark_report_path).resolve()
    if not target_path.exists():
        raise FileNotFoundError(
            f"Benchmark report not found at '{target_path}'. "
            "Run 'python -m src.benchmark.profiler' first."
        )

    data = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in '{target_path}', got {type(data).__name__}."
        )
    return data


def _extract_all_rows(report_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract unified CPU + GPU rows from a benchmark report dict."""
    rows = report_data.get("all_benchmarks")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Benchmark report contains no 'all_benchmarks' records.")
    return rows


def _extract_gpu_pareto_rows(report_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract GPU benchmark entries containing valid FPS and mAP@0.5 values."""
    source = report_data.get("gpu_benchmarks") or report_data.get("all_benchmarks", [])
    rows: list[dict[str, Any]] = []
    for rec in source:
        fps = rec.get("throughput_fps")
        map50 = rec.get("map50")
        if isinstance(fps, (int, float)) and isinstance(map50, (int, float)):
            size_val = rec.get("engine_size_mb", rec.get("size_mb", 0.0))
            speedup_val = rec.get(
                "speedup_vs_pytorch", rec.get("speedup_vs_baseline")
            )
            rows.append(
                {
                    "backend": str(rec.get("backend", "Unknown")),
                    "device": str(rec.get("gpu_name") or rec.get("device") or "GPU"),
                    "precision": str(rec.get("precision", "")).upper(),
                    "throughput_fps": float(fps),
                    "mean_latency_ms": float(rec.get("mean_latency_ms", 0.0)),
                    "map50": float(map50),
                    "map50_95": (
                        float(rec["map50_95"])
                        if isinstance(rec.get("map50_95"), (int, float))
                        else None
                    ),
                    "size_mb": float(size_val) if isinstance(size_val, (int, float)) else 0.0,
                    "speedup": (
                        float(speedup_val)
                        if isinstance(speedup_val, (int, float))
                        else None
                    ),
                }
            )
    return rows


def _compute_pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute non-dominated points maximizing both FPS and mAP@0.5."""
    if not rows:
        return []
    sorted_desc = sorted(
        rows,
        key=lambda r: (r["throughput_fps"], r["map50"]),
        reverse=True,
    )
    frontier: list[dict[str, Any]] = []
    best_map = -math.inf
    for row in sorted_desc:
        if row["map50"] > best_map:
            frontier.append(row)
            best_map = row["map50"]
    frontier.reverse()
    return frontier


def _subtitle_from_report(report_data: dict[str, Any]) -> str:
    """Build a concise hardware/model subtitle line for figures."""
    project = report_data.get("project", {})
    model_name = project.get("model", "yolov8n").upper()
    input_shape = project.get("input_shape", [1, 3, 640, 640])
    gpu_meta = report_data.get("hardware", {}).get("gpu") or {}
    gpu_name = gpu_meta.get("gpu_name") or "GPU"
    trt_ver = gpu_meta.get("tensorrt_version")
    trt_suffix = f" | TensorRT {trt_ver}" if trt_ver else ""
    return f"{model_name} {tuple(input_shape)} | Local CPU vs. {gpu_name}{trt_suffix}"


def _scale_bubble_diameter(size_mb: float, min_px: float = 18.0, max_px: float = 48.0) -> float:
    """Scale Plotly marker diameter smoothly using sqrt(model_size_mb)."""
    normalized = math.sqrt(max(size_mb, 1.0)) / math.sqrt(180.0)
    return max(min_px, min(max_px, min_px + normalized * (max_px - min_px)))


def _callout_offsets(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int, str]]:
    """Compute staggered (ax_px, ay_px, align) annotation offsets to avoid overlap."""
    offsets: dict[str, tuple[int, int, str]] = {}
    trt_index = 0
    trt_stagger: tuple[tuple[int, int, str], ...] = (
        (-115, 62, "right"),
        (-10, -56, "center"),
        (-115, 16, "right"),
    )

    for row in rows:
        name = row["backend"]
        lower = name.lower()
        if "tensorrt" in lower:
            offsets[name] = trt_stagger[trt_index % len(trt_stagger)]
            trt_index += 1
        elif "onnx" in lower:
            offsets[name] = (0, -48, "center")
        else:
            offsets[name] = (14, -44, "left")
    return offsets


def build_latency_fps_figure(report_data: dict[str, Any]) -> go.Figure:
    """Build an interactive Plotly comparison of Latency (ms) and Throughput (FPS).

    Args:
        report_data: Unified benchmark dictionary loaded from JSON.

    Returns:
        Configured dark-themed ``plotly.graph_objects.Figure``.
    """
    rows = _extract_all_rows(report_data)
    # Display in reverse so CPU baselines appear at top and TensorRT at bottom.
    ordered_rows = list(reversed(rows))
    max_latency = max(float(r.get("mean_latency_ms", 0.0)) for r in ordered_rows)
    max_fps = max(float(r.get("throughput_fps", 0.0)) for r in ordered_rows)

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=(
            "Mean Latency (ms) — Lower is Better",
            "Throughput (FPS) — Higher is Better",
        ),
    )

    legend_seen: set[str] = set()
    y_order = [str(r["backend"]) for r in ordered_rows]

    for row in ordered_rows:
        backend = str(row["backend"])
        device = str(row.get("device", "N/A"))
        mean_ms = float(row.get("mean_latency_ms", 0.0))
        p50_ms = float(row.get("p50_ms", 0.0))
        p95_ms = float(row.get("p95_ms", 0.0))
        p99_ms = float(row.get("p99_ms", 0.0))
        fps = float(row.get("throughput_fps", 0.0))
        size_mb = float(row.get("size_mb", 0.0))
        speedup = row.get("speedup_vs_baseline")
        speedup_str = f"{speedup:.2f}x" if isinstance(speedup, (int, float)) else "N/A"
        fps_label = (
            f"{fps:.1f} FPS ({speedup:.2f}x)"
            if isinstance(speedup, (int, float))
            else f"{fps:.1f} FPS"
        )

        color, group = _backend_color_and_group(backend, device)
        show_legend = group not in legend_seen
        legend_seen.add(group)

        hover_details = (
            f"<b>{backend}</b><br>"
            f"Device: {device}<br>"
            f"Size: {size_mb:.2f} MB<br>"
            f"Mean: {mean_ms:.3f} ms<br>"
            f"p50 / p95 / p99: {p50_ms:.2f} / {p95_ms:.2f} / {p99_ms:.2f} ms<br>"
            f"Throughput: {fps:.2f} FPS<br>"
            f"Speedup vs baseline: {speedup_str}"
            "<extra></extra>"
        )

        fig.add_trace(
            go.Bar(
                x=[mean_ms],
                y=[backend],
                orientation="h",
                name=group,
                legendgroup=group,
                showlegend=show_legend,
                marker=dict(color=color, line=dict(color=BG_CANVAS, width=1)),
                text=[f"{mean_ms:.2f} ms"],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                cliponaxis=False,
                hovertemplate=hover_details,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Bar(
                x=[fps],
                y=[backend],
                orientation="h",
                name=group,
                legendgroup=group,
                showlegend=False,
                marker=dict(color=color, line=dict(color=BG_CANVAS, width=1)),
                text=[fps_label],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                cliponaxis=False,
                hovertemplate=hover_details,
            ),
            row=1,
            col=2,
        )

    fig.add_vline(
        x=REALTIME_FPS_THRESHOLD,
        line_width=1.5,
        line_dash="dash",
        line_color=ACCENT_REALTIME,
        annotation_text="30 FPS Real-Time",
        annotation_position="top right",
        annotation_font=dict(color=ACCENT_REALTIME, size=10),
        row=1,
        col=2,
    )

    subtitle = _subtitle_from_report(report_data)
    fig.update_layout(
        title=dict(
            text=(
                "<b>Inference Latency & Throughput Across CPU & GPU Backends</b>"
                f"<br><span style='font-size:12px;color:{TEXT_MUTED};'>{subtitle}</span>"
            ),
            x=0.02,
            y=0.96,
            font=dict(color=TEXT_PRIMARY, size=18),
        ),
        barmode="overlay",
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_PANEL,
        font=dict(color=TEXT_PRIMARY, family="Inter, Segoe UI, Arial, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(15, 23, 42, 0.7)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
        margin=dict(l=215, r=50, t=125, b=55),
        height=520,
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=y_order,
        gridcolor=GRID_COLOR,
        tickfont=dict(color=TEXT_PRIMARY, size=11),
    )
    fig.update_xaxes(
        range=[0, max_latency * 1.28],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
        title_text="Milliseconds (ms)",
        title_font=dict(color=TEXT_MUTED, size=11),
        row=1,
        col=1,
    )
    fig.update_xaxes(
        range=[0, max_fps * 1.32],
        gridcolor=GRID_COLOR,
        zerolinecolor=BORDER_COLOR,
        title_text="Frames per Second (FPS)",
        title_font=dict(color=TEXT_MUTED, size=11),
        row=1,
        col=2,
    )
    for annotation in fig.layout.annotations:
        if annotation.text and annotation.text != "30 FPS Real-Time":
            annotation.font = dict(color=TEXT_PRIMARY, size=13)
    return fig


def build_tradeoff_figure(report_data: dict[str, Any]) -> go.Figure:
    """Build a Plotly Pareto trade-off chart of GPU FPS vs. mAP@0.5 vs. size.

    Args:
        report_data: Unified benchmark dictionary loaded from JSON.

    Returns:
        Configured dark-themed ``plotly.graph_objects.Figure``.
    """
    rows = _extract_gpu_pareto_rows(report_data)
    fig = go.Figure()

    if not rows:
        fig.update_layout(
            title=dict(
                text="<b>GPU Speed vs. Accuracy Trade-Off (No GPU Data Available)</b>",
                font=dict(color=TEXT_PRIMARY, size=16),
            ),
            paper_bgcolor=BG_CANVAS,
            plot_bgcolor=BG_PANEL,
            annotations=[
                dict(
                    text="No GPU benchmark records with mAP@0.5 found in report.",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(color=TEXT_MUTED, size=13),
                )
            ],
            height=480,
        )
        return fig

    frontier = _compute_pareto_frontier(rows)
    if len(frontier) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[r["throughput_fps"] for r in frontier],
                y=[r["map50"] for r in frontier],
                mode="lines",
                name="Pareto Frontier",
                line=dict(color=ACCENT_PARETO, width=2, dash="dash"),
                hoverinfo="skip",
            )
        )

    legend_seen: set[str] = set()
    offsets = _callout_offsets(rows)

    for row in rows:
        color, group = _backend_color_and_group(row["backend"], row["device"])
        show_legend = group not in legend_seen
        legend_seen.add(group)
        diameter = _scale_bubble_diameter(row["size_mb"])
        map95_str = f"{row['map50_95']:.4f}" if row["map50_95"] is not None else "N/A"
        speedup_str = (
            f"{row['speedup']:.2f}x" if row["speedup"] is not None else "N/A"
        )

        fig.add_trace(
            go.Scatter(
                x=[row["throughput_fps"]],
                y=[row["map50"]],
                mode="markers",
                name=group,
                legendgroup=group,
                showlegend=show_legend,
                marker=dict(
                    size=diameter,
                    color=color,
                    opacity=0.88,
                    line=dict(color=TEXT_PRIMARY, width=1.4),
                ),
                hovertemplate=(
                    f"<b>{row['backend']}</b><br>"
                    f"Throughput: {row['throughput_fps']:.2f} FPS<br>"
                    f"Mean Latency: {row['mean_latency_ms']:.3f} ms<br>"
                    f"mAP@0.5: {row['map50']:.4f}<br>"
                    f"mAP@0.5:0.95: {map95_str}<br>"
                    f"Artifact Size: {row['size_mb']:.2f} MB<br>"
                    f"Speedup vs PyTorch GPU: {speedup_str}"
                    "<extra></extra>"
                ),
            )
        )

        ax_px, ay_px, xalign = offsets[row["backend"]]
        fig.add_annotation(
            x=row["throughput_fps"],
            y=row["map50"],
            text=(
                f"<b>{row['backend']}</b><br>"
                f"{row['throughput_fps']:.1f} FPS | {row['size_mb']:.1f} MB"
            ),
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.2,
            arrowcolor=BORDER_COLOR,
            ax=ax_px,
            ay=ay_px,
            align=xalign,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
            font=dict(color=TEXT_PRIMARY, size=10),
        )

    min_map = min(r["map50"] for r in rows)
    max_map = max(r["map50"] for r in rows)
    map_pad = max((max_map - min_map) * 0.55, 0.0025)
    min_fps = min(r["throughput_fps"] for r in rows)
    max_fps = max(r["throughput_fps"] for r in rows)

    subtitle = (
        f"{_subtitle_from_report(report_data)} | "
        "Bubble area represents serialized model/engine size (MB)"
    )
    fig.update_layout(
        title=dict(
            text=(
                "<b>GPU Speed vs. Accuracy Pareto Trade-Off (coco128)</b>"
                f"<br><span style='font-size:12px;color:{TEXT_MUTED};'>{subtitle}</span>"
            ),
            x=0.02,
            y=0.95,
            font=dict(color=TEXT_PRIMARY, size=18),
        ),
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_PANEL,
        font=dict(color=TEXT_PRIMARY, family="Inter, Segoe UI, Arial, sans-serif"),
        xaxis=dict(
            title=dict(text="Throughput (FPS) — Higher is Better", font=dict(size=12)),
            range=[max(0.0, min_fps - 45.0), max_fps * 1.15],
            gridcolor=GRID_COLOR,
            zerolinecolor=BORDER_COLOR,
        ),
        yaxis=dict(
            title=dict(
                text="Accuracy (mAP@0.5) — Higher is Better", font=dict(size=12)
            ),
            range=[min_map - map_pad, max_map + map_pad],
            tickformat=".4f",
            gridcolor=GRID_COLOR,
            zerolinecolor=BORDER_COLOR,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(15, 23, 42, 0.7)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
        margin=dict(l=80, r=50, t=118, b=65),
        height=520,
    )
    return fig


def _export_latency_fps_png(
    report_data: dict[str, Any],
    output_path: Path,
    dpi: int,
    plt: Any,
    patch_cls: Any,
) -> None:
    """Render and save the static dark-theme Latency & Throughput PNG chart."""
    rows = list(reversed(_extract_all_rows(report_data)))
    labels = [str(r["backend"]) for r in rows]
    latencies = [float(r.get("mean_latency_ms", 0.0)) for r in rows]
    fps_values = [float(r.get("throughput_fps", 0.0)) for r in rows]
    speedups = [r.get("speedup_vs_baseline") for r in rows]
    colors: list[str] = []
    present_groups: dict[str, str] = {}

    for row in rows:
        color, group = _backend_color_and_group(
            str(row["backend"]), str(row.get("device", "N/A"))
        )
        colors.append(color)
        present_groups.setdefault(group, color)

    y_pos = list(range(len(rows)))
    fig, (ax_lat, ax_fps) = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.2),
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    try:
        fig.patch.set_facecolor(BG_CANVAS)
        for ax in (ax_lat, ax_fps):
            ax.set_facecolor(BG_PANEL)
            ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(BORDER_COLOR)
            ax.tick_params(colors=TEXT_PRIMARY, labelsize=10)

        bars_lat = ax_lat.barh(
            y_pos, latencies, height=0.62, color=colors, edgecolor=BG_CANVAS, lw=0.8
        )
        bars_fps = ax_fps.barh(
            y_pos, fps_values, height=0.62, color=colors, edgecolor=BG_CANVAS, lw=0.8
        )

        max_lat = max(latencies)
        max_fps = max(fps_values)
        ax_lat.set_xlim(0, max_lat * 1.26)
        ax_fps.set_xlim(0, max_fps * 1.32)
        ax_lat.set_yticks(y_pos)
        ax_lat.set_yticklabels(labels)
        ax_lat.set_ylim(-0.6, len(rows) + 0.15)
        ax_lat.set_xlabel("Milliseconds (ms)", color=TEXT_MUTED, fontsize=10, labelpad=8)
        ax_fps.set_xlabel(
            "Frames per Second (FPS)", color=TEXT_MUTED, fontsize=10, labelpad=8
        )
        ax_lat.set_title(
            "Mean Latency (ms) — Lower is Better",
            color=TEXT_PRIMARY,
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax_fps.set_title(
            "Throughput (FPS) — Higher is Better",
            color=TEXT_PRIMARY,
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

        for bar, val in zip(bars_lat, latencies):
            ax_lat.text(
                val + max_lat * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f} ms",
                va="center",
                ha="left",
                color=TEXT_PRIMARY,
                fontsize=9.5,
                fontweight="bold",
            )

        for bar, val, speedup in zip(bars_fps, fps_values, speedups):
            suffix = f" ({speedup:.2f}x)" if isinstance(speedup, (int, float)) else ""
            ax_fps.text(
                val + max_fps * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f} FPS{suffix}",
                va="center",
                ha="left",
                color=TEXT_PRIMARY,
                fontsize=9.5,
                fontweight="bold",
            )

        ax_fps.axvline(
            REALTIME_FPS_THRESHOLD,
            color=ACCENT_REALTIME,
            linestyle="--",
            linewidth=1.5,
            zorder=4,
        )
        ax_fps.text(
            REALTIME_FPS_THRESHOLD + max_fps * 0.015,
            len(rows) - 0.18,
            "30 FPS Real-Time",
            color=ACCENT_REALTIME,
            fontsize=8.5,
            fontweight="bold",
            va="top",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=BG_CANVAS,
                edgecolor=ACCENT_REALTIME,
                alpha=0.85,
                linewidth=0.8,
            ),
        )

        handles = [
            patch_cls(facecolor=col, edgecolor=BG_CANVAS, label=grp)
            for grp, col in present_groups.items()
        ]
        fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(0.975, 0.905),
            ncol=min(len(handles), 5),
            frameon=True,
            facecolor=BG_PANEL,
            edgecolor=GRID_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=9,
        )

        fig.suptitle(
            "Inference Latency & Throughput Across CPU & GPU Backends",
            x=0.03,
            y=0.972,
            ha="left",
            color=TEXT_PRIMARY,
            fontsize=15.5,
            fontweight="bold",
        )
        fig.text(
            0.03,
            0.916,
            _subtitle_from_report(report_data),
            color=TEXT_MUTED,
            fontsize=10,
        )

        fig.subplots_adjust(left=0.205, right=0.975, top=0.80, bottom=0.12)
        fig.savefig(output_path, dpi=dpi, facecolor=BG_CANVAS)
    finally:
        plt.close(fig)


def _export_tradeoff_png(
    report_data: dict[str, Any],
    output_path: Path,
    dpi: int,
    plt: Any,
    line_cls: Any,
) -> None:
    """Render and save the static dark-theme GPU Speed vs. Accuracy PNG chart."""
    rows = _extract_gpu_pareto_rows(report_data)
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    try:
        fig.patch.set_facecolor(BG_CANVAS)
        ax.set_facecolor(BG_PANEL)
        ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(BORDER_COLOR)
        ax.tick_params(colors=TEXT_PRIMARY, labelsize=10)

        if not rows:
            ax.text(
                0.5,
                0.5,
                "No GPU benchmark records with mAP@0.5 available.",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=TEXT_MUTED,
                fontsize=12,
            )
        else:
            frontier = _compute_pareto_frontier(rows)
            if len(frontier) >= 2:
                ax.plot(
                    [r["throughput_fps"] for r in frontier],
                    [r["map50"] for r in frontier],
                    color=ACCENT_PARETO,
                    linestyle="--",
                    linewidth=2.0,
                    alpha=0.9,
                    zorder=2,
                )

            present_groups: dict[str, str] = {}
            callout_positions: dict[str, tuple[float, float, str]] = {}
            trt_idx = 0
            trt_text_offsets: tuple[tuple[float, float, str], ...] = (
                (-48, -72, "right"),
                (-8, 56, "center"),
                (-56, 2, "right"),
            )

            for row in rows:
                color, group = _backend_color_and_group(row["backend"], row["device"])
                present_groups.setdefault(group, color)
                # Area in points^2 scaled cleanly so 6.25 MB and 163.9 MB both read well.
                area_pt2 = 180.0 + (math.sqrt(max(row["size_mb"], 1.0)) / math.sqrt(180.0)) * 1150.0
                ax.scatter(
                    row["throughput_fps"],
                    row["map50"],
                    s=area_pt2,
                    color=color,
                    alpha=0.86,
                    edgecolors=TEXT_PRIMARY,
                    linewidths=1.4,
                    zorder=3,
                )

                lower = row["backend"].lower()
                if "tensorrt" in lower:
                    dx, dy, ha = trt_text_offsets[trt_idx % len(trt_text_offsets)]
                    trt_idx += 1
                elif "onnx" in lower:
                    dx, dy, ha = (0, 44, "center")
                else:
                    dx, dy, ha = (20, -40, "left")
                callout_positions[row["backend"]] = (dx, dy, ha)

                ax.annotate(
                    (
                        f"{row['backend']}\n"
                        f"{row['throughput_fps']:.1f} FPS | "
                        f"mAP@0.5: {row['map50']:.4f} | "
                        f"{row['size_mb']:.1f} MB"
                    ),
                    xy=(row["throughput_fps"], row["map50"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    color=TEXT_PRIMARY,
                    fontsize=8.7,
                    bbox=dict(
                        boxstyle="round,pad=0.35",
                        facecolor=BG_CANVAS,
                        edgecolor=color,
                        alpha=0.92,
                        linewidth=1.0,
                    ),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=BORDER_COLOR,
                        lw=1.1,
                        shrinkA=2,
                        shrinkB=8,
                    ),
                    zorder=5,
                )

            min_map = min(r["map50"] for r in rows)
            max_map = max(r["map50"] for r in rows)
            map_pad = max((max_map - min_map) * 0.65, 0.0028)
            min_fps = min(r["throughput_fps"] for r in rows)
            max_fps = max(r["throughput_fps"] for r in rows)

            ax.set_xlim(max(0.0, min_fps - 42.0), max_fps * 1.15)
            ax.set_ylim(min_map - map_pad, max_map + map_pad)
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))

            legend_handles = [
                line_cls(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=col,
                    markeredgecolor=TEXT_PRIMARY,
                    markersize=9,
                    label=grp,
                )
                for grp, col in present_groups.items()
            ]
            if len(frontier) >= 2:
                legend_handles.append(
                    line_cls(
                        [0],
                        [0],
                        color=ACCENT_PARETO,
                        linestyle="--",
                        linewidth=2.0,
                        label="Pareto Frontier",
                    )
                )
            ax.legend(
                handles=legend_handles,
                loc="lower left",
                frameon=True,
                facecolor=BG_CANVAS,
                edgecolor=GRID_COLOR,
                labelcolor=TEXT_PRIMARY,
                fontsize=9,
            )

        ax.set_xlabel(
            "Throughput (FPS) — Higher is Better",
            color=TEXT_MUTED,
            fontsize=11,
            labelpad=9,
        )
        ax.set_ylabel(
            "Detection Accuracy (mAP@0.5) — Higher is Better",
            color=TEXT_MUTED,
            fontsize=11,
            labelpad=9,
        )

        fig.suptitle(
            "GPU Speed vs. Accuracy Pareto Trade-Off (coco128)",
            x=0.04,
            y=0.968,
            ha="left",
            color=TEXT_PRIMARY,
            fontsize=15.5,
            fontweight="bold",
        )
        fig.text(
            0.04,
            0.908,
            (
                f"{_subtitle_from_report(report_data)} | "
                "Bubble area scales with serialized model/engine size (MB)"
            ),
            color=TEXT_MUTED,
            fontsize=9.8,
        )

        fig.subplots_adjust(left=0.105, right=0.965, top=0.85, bottom=0.125)
        fig.savefig(output_path, dpi=dpi, facecolor=BG_CANVAS)
    finally:
        plt.close(fig)


def export_benchmark_charts(
    report_data: dict[str, Any] | None = None,
    *,
    output_dir: Path | None = None,
    config: AppConfig | None = None,
    dpi: int = DEFAULT_CHART_DPI,
) -> tuple[Path, Path]:
    """Export static high-DPI PNG benchmark charts via Matplotlib (Agg backend).

    Uses ``matplotlib`` with the headless ``Agg`` backend so chart generation
    requires neither a display server nor ``kaleido``.

    Args:
        report_data: Optional pre-loaded report dictionary. Loaded from
            ``config.paths.benchmark_report_path`` if omitted.
        output_dir: Optional directory for PNG outputs. Defaults to the parent
            directory of ``config.paths.benchmark_report_path``.
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        dpi: Output resolution in dots per inch (default ``300``).

    Returns:
        Tuple of ``(latency_throughput_png_path, gpu_tradeoff_png_path)``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cfg = config or get_config()
    data = report_data if report_data is not None else load_benchmark_report(config=cfg)
    target_dir = (output_dir or cfg.paths.benchmark_report_path.parent).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    latency_fps_path = target_dir / LATENCY_FPS_PNG_NAME
    tradeoff_path = target_dir / TRADEOFF_PNG_NAME

    _export_latency_fps_png(data, latency_fps_path, dpi, plt, Patch)
    _export_tradeoff_png(data, tradeoff_path, dpi, plt, Line2D)

    logger.info(
        "Exported static PNG chart: '%s' (%.1f KB).",
        latency_fps_path,
        latency_fps_path.stat().st_size / 1024.0,
    )
    logger.info(
        "Exported static PNG chart: '%s' (%.1f KB).",
        tradeoff_path,
        tradeoff_path.stat().st_size / 1024.0,
    )
    return latency_fps_path, tradeoff_path


def main() -> None:
    """Validate Plotly figures and export static PNG charts from report JSON."""
    try:
        config = get_config()
        logger.info(
            "Starting benchmark visualization pipeline for '%s' (v%s).",
            config.project.name,
            config.project.version,
        )
        report_data = load_benchmark_report(config=config)
        # Validate both interactive Plotly builders produce clean figures.
        build_latency_fps_figure(report_data)
        build_tradeoff_figure(report_data)
        latency_png, tradeoff_png = export_benchmark_charts(
            report_data,
            config=config,
        )
        logger.info(
            "Visualization complete | latency_fps='%s' | tradeoff='%s'",
            latency_png,
            tradeoff_png,
        )
    except Exception:
        logger.exception("Benchmark visualization pipeline failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
