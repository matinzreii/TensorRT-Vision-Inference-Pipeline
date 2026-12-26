"""Pydantic v2 request and response schemas for the FastAPI inference service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

InferenceBackend = Literal["onnx_fp32", "onnx_int8"]

__all__ = [
    "InferenceBackend",
    "HealthResponse",
    "DetectionItem",
    "StageLatencyMs",
    "PredictionResponse",
    "BenchmarkRecordItem",
    "BenchmarkReportResponse",
]


class HealthResponse(BaseModel):
    """Service liveness and model artifact readiness response."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "status": "healthy",
                "project_name": "tensorrt-vision-inference-pipeline",
                "version": "0.1.0",
                "active_backend": "onnx_fp32",
                "available_backends": ["onnx_fp32", "onnx_int8"],
                "models_ready": {"onnx_fp32": True, "onnx_int8": True},
            }
        },
    )

    status: Literal["healthy", "degraded"] = Field(
        ..., description="Overall service health state."
    )
    project_name: str = Field(..., min_length=1, description="Project identifier.")
    version: str = Field(..., min_length=1, description="Semantic API version.")
    active_backend: str = Field(
        ..., min_length=1, description="Currently loaded inference backend."
    )
    available_backends: list[str] = Field(
        ..., description="Backends supported by this serving instance."
    )
    models_ready: dict[str, bool] = Field(
        ..., description="Readiness status map keyed by backend identifier."
    )


class DetectionItem(BaseModel):
    """Single detected object in original image pixel coordinates."""

    model_config = ConfigDict(extra="forbid")

    class_id: int = Field(..., ge=0, description="Zero-indexed COCO class ID.")
    class_name: str = Field(..., min_length=1, description="Human-readable label.")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Detection confidence score in [0.0, 1.0]."
    )
    bbox_xyxy: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box coordinates [x1, y1, x2, y2] in pixels.",
    )


class StageLatencyMs(BaseModel):
    """Per-stage wall-clock latency breakdown in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    preprocess_ms: float = Field(
        ..., ge=0.0, description="Letterbox pre-processing latency (ms)."
    )
    inference_ms: float = Field(
        ..., ge=0.0, description="Model forward-pass latency (ms)."
    )
    postprocess_ms: float = Field(
        ..., ge=0.0, description="Box decoding, NMS, and rescaling latency (ms)."
    )
    total_ms: float = Field(
        ..., ge=0.0, description="Total end-to-end pipeline latency (ms)."
    )


class PredictionResponse(BaseModel):
    """Object detection prediction payload returned by the inference endpoint."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "filename": "street.jpg",
                "backend": "onnx_fp32",
                "image_width": 1280,
                "image_height": 720,
                "num_detections": 1,
                "detections": [
                    {
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.91,
                        "bbox_xyxy": [140.5, 112.0, 320.2, 610.8],
                    }
                ],
                "latency": {
                    "preprocess_ms": 4.2,
                    "inference_ms": 30.1,
                    "postprocess_ms": 1.3,
                    "total_ms": 35.6,
                },
                "estimated_fps": 28.09,
            }
        },
    )

    filename: str = Field(..., min_length=1, description="Uploaded image filename.")
    backend: str = Field(
        ..., min_length=1, description="Inference backend used for prediction."
    )
    image_width: int = Field(..., gt=0, description="Original image width in pixels.")
    image_height: int = Field(..., gt=0, description="Original image height in pixels.")
    num_detections: int = Field(
        ..., ge=0, description="Count of detections retained after NMS."
    )
    detections: list[DetectionItem] = Field(
        ..., description="Ordered list of detected objects."
    )
    latency: StageLatencyMs = Field(..., description="Per-stage latency breakdown.")
    estimated_fps: float = Field(
        ..., ge=0.0, description="Estimated throughput derived from total latency."
    )


class BenchmarkRecordItem(BaseModel):
    """Single CPU or GPU backend entry from the unified benchmark suite."""

    model_config = ConfigDict(extra="forbid")

    backend: str = Field(..., min_length=1, description="Backend display label.")
    device: str = Field(..., min_length=1, description="Execution device name.")
    precision: str = Field(..., min_length=1, description="Numeric precision mode.")
    model_size_mb: float = Field(
        ..., ge=0.0, description="Serialized model or engine artifact size (MB)."
    )
    mean_latency_ms: float = Field(..., gt=0.0, description="Mean latency (ms).")
    p50_ms: float = Field(..., gt=0.0, description="Median (p50) latency (ms).")
    p95_ms: float = Field(..., gt=0.0, description="95th percentile latency (ms).")
    p99_ms: float = Field(..., gt=0.0, description="99th percentile latency (ms).")
    throughput_fps: float = Field(..., gt=0.0, description="Sustained FPS.")
    speedup: float | None = Field(
        default=None, gt=0.0, description="Relative speedup vs. baseline."
    )
    map50: float | None = Field(
        default=None, ge=0.0, le=1.0, description="COCO128 mAP@0.5 score."
    )
    map50_95: float | None = Field(
        default=None, ge=0.0, le=1.0, description="COCO128 mAP@0.5:0.95 score."
    )

    @classmethod
    def from_report_row(cls, row: dict[str, Any]) -> BenchmarkRecordItem:
        """Construct a validated record from a raw unified benchmark JSON row.

        Accepts key aliases produced across CPU, GPU, and merged report formats
        (``size_mb``/``engine_size_mb``/``model_size_mb`` and
        ``speedup_vs_baseline``/``speedup_vs_pytorch``/``speedup``).
        """
        size_mb = row.get(
            "model_size_mb",
            row.get("size_mb", row.get("engine_size_mb")),
        )
        speedup = row.get(
            "speedup",
            row.get("speedup_vs_baseline", row.get("speedup_vs_pytorch")),
        )
        return cls(
            backend=row["backend"],
            device=row.get("device") or row.get("gpu_name") or "Unknown",
            precision=row["precision"],
            model_size_mb=size_mb,
            mean_latency_ms=row["mean_latency_ms"],
            p50_ms=row["p50_ms"],
            p95_ms=row["p95_ms"],
            p99_ms=row["p99_ms"],
            throughput_fps=row["throughput_fps"],
            speedup=speedup,
            map50=row.get("map50"),
            map50_95=row.get("map50_95"),
        )


class BenchmarkReportResponse(BaseModel):
    """Unified CPU and Tesla T4 GPU benchmark report API response."""

    model_config = ConfigDict(extra="forbid")

    cpu_info: dict[str, Any] = Field(
        default_factory=dict, description="Local CPU hardware and runtime metadata."
    )
    gpu_info: dict[str, Any] | None = Field(
        default=None, description="Tesla T4 GPU hardware and TensorRT metadata."
    )
    records: list[BenchmarkRecordItem] = Field(
        ..., description="Unified CPU and GPU benchmark entries."
    )
    generated_at_utc: str | None = Field(
        default=None, description="ISO-8601 UTC timestamp of report generation."
    )
    model: str = Field(
        default="yolov8n", min_length=1, description="Benchmarked model name."
    )
