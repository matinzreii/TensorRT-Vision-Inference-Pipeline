"""FastAPI serving layer for real-time ONNX Runtime YOLOv8 inference."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Final

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from app.schemas import (
    BenchmarkRecordItem,
    BenchmarkReportResponse,
    DetectionItem,
    HealthResponse,
    InferenceBackend,
    PredictionResponse,
    StageLatencyMs,
)
from src.inference.vision_detector import (
    SUPPORTED_ONNX_BACKENDS,
    InferenceResult,
    OnnxBackendType,
    VisionDetector,
    draw_detections,
    ensure_onnx_models_ready,
)
from src.utils.config_loader import AppConfig, get_config
from src.utils.logger import get_logger

MAX_UPLOAD_BYTES: Final[int] = 15 * 1024 * 1024  # 15 MiB
JPEG_ENCODE_QUALITY: Final[int] = 90
EXPOSED_HEADERS: Final[tuple[str, ...]] = (
    "X-Backend",
    "X-Num-Detections",
    "X-Total-Latency-Ms",
    "X-Estimated-FPS",
)

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize, warm up, and tear down the shared ONNX Runtime detector."""
    cfg = get_config()
    application.state.config = cfg
    application.state.detector = None
    application.state.startup_error = None

    configured_backend = cfg.runtime.active_backend
    initial_backend: OnnxBackendType = (
        configured_backend  # type: ignore[assignment]
        if configured_backend in SUPPORTED_ONNX_BACKENDS
        else "onnx_fp32"
    )

    try:
        logger.info(
            "Starting FastAPI service '%s' (v%s) with initial backend='%s'.",
            cfg.project.name,
            cfg.project.version,
            initial_backend,
        )
        ensure_onnx_models_ready(cfg)
        detector = VisionDetector(
            backend=initial_backend,
            config=cfg,
            auto_bootstrap=False,
        )

        # Lightweight dummy warmup pass to eliminate first-request cold latency.
        height, width = cfg.model.input_size
        warmup_image = np.zeros((height, width, 3), dtype=np.uint8)
        warmup_result = detector.predict(warmup_image)
        application.state.detector = detector
        logger.info(
            "Model warmup complete | backend='%s' | total=%.2f ms (inference=%.2f ms).",
            warmup_result.backend,
            warmup_result.total_ms,
            warmup_result.inference_ms,
        )
    except Exception as exc:
        application.state.startup_error = str(exc)
        logger.exception(
            "Detector initialization failed; running in degraded mode so "
            "/health remains reachable."
        )

    yield

    application.state.detector = None
    logger.info("FastAPI service shutdown complete.")


_startup_config = get_config()

app = FastAPI(
    title=_startup_config.project.name,
    version=_startup_config.project.version,
    description=(
        "CPU-first ONNX Runtime serving API for YOLOv8n object detection "
        "(FP32 and INT8 quantized) alongside unified CPU & NVIDIA Tesla T4 "
        "TensorRT benchmark telemetry."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=list(EXPOSED_HEADERS),
)


def _get_config_from_app(request: Request) -> AppConfig:
    """Return the app-scoped ``AppConfig``, falling back to ``get_config()``."""
    return getattr(request.app.state, "config", None) or get_config()


def _get_detector_or_503(request: Request) -> VisionDetector:
    """Retrieve the active ``VisionDetector`` or raise HTTP 503 if degraded."""
    detector: VisionDetector | None = getattr(request.app.state, "detector", None)
    if detector is None:
        startup_error = getattr(request.app.state, "startup_error", None)
        detail = (
            f"Inference detector is unavailable (degraded mode): {startup_error}"
            if startup_error
            else "Inference detector is unavailable (degraded mode)."
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return detector


async def _decode_upload_image(file: UploadFile) -> tuple[str, np.ndarray]:
    """Read, validate, and OpenCV-decode an uploaded image into a BGR array."""
    filename = file.filename or "upload.jpg"
    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Uploaded image exceeds maximum allowed size of "
                f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            ),
        )

    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or unsupported image file: '{filename}'.",
        )
    return filename, image


def _execute_detection(
    detector: VisionDetector,
    image: np.ndarray,
    backend: InferenceBackend,
    conf_threshold: float,
    iou_threshold: float,
) -> InferenceResult:
    """Switch backend if needed and execute synchronous ONNX Runtime inference."""
    try:
        if detector.backend != backend:
            detector.switch_backend(backend)
        return detector.predict(
            image,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def _execute_and_render_jpeg(
    detector: VisionDetector,
    image: np.ndarray,
    backend: InferenceBackend,
    conf_threshold: float,
    iou_threshold: float,
) -> tuple[InferenceResult, bytes]:
    """Run detection, draw bounding boxes, and encode the result as JPEG bytes."""
    result = _execute_detection(
        detector=detector,
        image=image,
        backend=backend,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    annotated = draw_detections(image, result.detections)
    encode_ok, encoded = cv2.imencode(
        ".jpg",
        annotated,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_ENCODE_QUALITY],
    )
    if not encode_ok:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to encode annotated image as JPEG.",
        )
    return result, encoded.tobytes()


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Return service health, active backend, and ONNX artifact readiness."""
    cfg = _get_config_from_app(request)
    detector: VisionDetector | None = getattr(request.app.state, "detector", None)

    models_ready = {
        "onnx_fp32": cfg.paths.onnx_fp32_path.exists(),
        "onnx_int8": cfg.paths.onnx_int8_path.exists(),
    }
    active_backend = detector.backend if detector is not None else cfg.runtime.active_backend
    is_healthy = detector is not None and models_ready.get(active_backend, False)

    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        project_name=cfg.project.name,
        version=cfg.project.version,
        active_backend=active_backend,
        available_backends=list(SUPPORTED_ONNX_BACKENDS),
        models_ready=models_ready,
    )


@app.get("/benchmarks", response_model=BenchmarkReportResponse, tags=["Benchmarks"])
def get_benchmarks(request: Request) -> BenchmarkReportResponse:
    """Return the unified CPU and Tesla T4 GPU benchmark telemetry report."""
    cfg = _get_config_from_app(request)
    report_path = cfg.paths.benchmark_report_path
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark report not found at '{report_path.name}'.",
        )

    try:
        raw_data: Any = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise ValueError("Benchmark report root must be a JSON object.")
        hardware = raw_data.get("hardware", {})
        project = raw_data.get("project", {})
        raw_rows = raw_data.get("all_benchmarks", [])
        records = [BenchmarkRecordItem.from_report_row(row) for row in raw_rows]
    except Exception as exc:
        logger.exception("Failed to parse benchmark report '%s'.", report_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to parse benchmark report: {exc}",
        ) from exc

    return BenchmarkReportResponse(
        cpu_info=hardware.get("cpu") or {},
        gpu_info=hardware.get("gpu"),
        records=records,
        generated_at_utc=raw_data.get("generated_at_utc"),
        model=project.get("model", cfg.model.architecture),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_json(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, BMP)."),
    backend: InferenceBackend = Query(
        default="onnx_fp32",
        description="ONNX Runtime CPU backend to execute.",
    ),
    conf_threshold: float = Query(
        default=0.25,
        ge=0.01,
        le=0.99,
        description="Minimum detection confidence threshold.",
    ),
    iou_threshold: float = Query(
        default=0.45,
        ge=0.05,
        le=0.95,
        description="NMS Intersection-over-Union threshold.",
    ),
) -> PredictionResponse:
    """Run object detection on an uploaded image and return JSON predictions."""
    detector = _get_detector_or_503(request)
    filename, image = await _decode_upload_image(file)
    result = await run_in_threadpool(
        _execute_detection,
        detector,
        image,
        backend,
        conf_threshold,
        iou_threshold,
    )

    image_height, image_width = result.image_shape
    estimated_fps = round(1000.0 / max(result.total_ms, 1e-6), 2)
    return PredictionResponse(
        filename=filename,
        backend=result.backend,
        image_width=image_width,
        image_height=image_height,
        num_detections=len(result.detections),
        detections=[
            DetectionItem(
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=round(det.confidence, 4),
                bbox_xyxy=[round(coord, 2) for coord in det.bbox_xyxy],
            )
            for det in result.detections
        ],
        latency=StageLatencyMs(
            preprocess_ms=round(result.preprocess_ms, 3),
            inference_ms=round(result.inference_ms, 3),
            postprocess_ms=round(result.postprocess_ms, 3),
            total_ms=round(result.total_ms, 3),
        ),
        estimated_fps=estimated_fps,
    )


@app.post(
    "/predict/image",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}},
    tags=["Inference"],
)
async def predict_annotated_image(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, BMP)."),
    backend: InferenceBackend = Query(
        default="onnx_fp32",
        description="ONNX Runtime CPU backend to execute.",
    ),
    conf_threshold: float = Query(
        default=0.25,
        ge=0.01,
        le=0.99,
        description="Minimum detection confidence threshold.",
    ),
    iou_threshold: float = Query(
        default=0.45,
        ge=0.05,
        le=0.95,
        description="NMS Intersection-over-Union threshold.",
    ),
) -> Response:
    """Run detection on an uploaded image and return an annotated JPEG image."""
    detector = _get_detector_or_503(request)
    _, image = await _decode_upload_image(file)
    result, jpeg_bytes = await run_in_threadpool(
        _execute_and_render_jpeg,
        detector,
        image,
        backend,
        conf_threshold,
        iou_threshold,
    )

    estimated_fps = round(1000.0 / max(result.total_ms, 1e-6), 2)
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "X-Backend": result.backend,
            "X-Num-Detections": str(len(result.detections)),
            "X-Total-Latency-Ms": f"{result.total_ms:.2f}",
            "X-Estimated-FPS": f"{estimated_fps:.2f}",
        },
    )
