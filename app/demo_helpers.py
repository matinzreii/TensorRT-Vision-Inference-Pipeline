"""Helper utilities and dual-precision comparator for the Streamlit demo UI."""

from __future__ import annotations

import importlib.util
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import cv2
import httpx
import numpy as np

from src.inference.postprocessor import Detection
from src.inference.vision_detector import (
    OnnxBackendType,
    VisionDetector,
    draw_detections,
    ensure_onnx_models_ready,
)
from src.utils.config_loader import AppConfig, get_config
from src.utils.logger import get_logger

VISION_API_ENV_VAR: Final[str] = "VISION_API_URL"
DEFAULT_API_TIMEOUT_SEC: Final[float] = 15.0
AGREEMENT_IOU_THRESHOLD: Final[float] = 0.50
JPEG_UPLOAD_QUALITY: Final[int] = 92

logger = get_logger(__name__)

_DETECTOR_LOCK: Final[threading.Lock] = threading.Lock()
_CACHED_DETECTOR: VisionDetector | None = None


@dataclass(frozen=True)
class SampleScene:
    """Bundled or synthetic sample scene for one-click live demo inference."""

    label: str
    description: str
    source: str
    image_bgr: np.ndarray

    @property
    def image_rgb(self) -> np.ndarray:
        """Return an RGB copy of the scene image suitable for Streamlit display."""
        return cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class SingleInferenceOutput:
    """Annotated detection output and timing telemetry for one ONNX backend."""

    backend: OnnxBackendType
    execution_mode: Literal["api", "local"]
    annotated_rgb: np.ndarray
    detections: list[Detection]
    image_shape: tuple[int, int]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    estimated_fps: float
    model_size_mb: float


@dataclass(frozen=True)
class PrecisionComparisonOutput:
    """Side-by-side FP32 vs. INT8 inference results and agreement summary."""

    fp32: SingleInferenceOutput
    int8: SingleInferenceOutput
    size_reduction_pct: float
    compression_ratio: float
    speedup_int8_vs_fp32: float
    latency_delta_ms: float
    agreement_summary: dict[str, Any]


def _find_ultralytics_assets_dir() -> Path | None:
    """Locate ``ultralytics/assets/`` without importing PyTorch."""
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or not spec.origin:
        return None
    assets_dir = Path(spec.origin).resolve().parent / "assets"
    return assets_dir if assets_dir.is_dir() else None


def _build_synthetic_street_scene() -> np.ndarray:
    """Create a clean (720, 1280, 3) BGR fallback street traffic scene."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Sky gradient and urban horizon
    for y in range(360):
        ratio = y / 360.0
        img[y, :] = (
            int(215 - 55 * ratio),
            int(165 - 35 * ratio),
            int(95 - 15 * ratio),
        )
    # Distant buildings
    buildings = [
        (0, 160, 170, 360, (92, 86, 78)),
        (180, 120, 340, 360, (74, 72, 68)),
        (355, 200, 520, 360, (104, 96, 88)),
        (820, 145, 1020, 360, (82, 78, 74)),
        (1035, 185, 1280, 360, (96, 90, 82)),
    ]
    for x1, y1, x2, y2, color in buildings:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    # Road surface & lane markings
    img[360:, :] = (58, 58, 62)
    cv2.line(img, (640, 360), (640, 720), (0, 210, 245), 4)
    for y in range(385, 710, 70):
        cv2.line(img, (340, y), (290, y + 35), (235, 235, 235), 4)
        cv2.line(img, (940, y), (990, y + 35), (235, 235, 235), 4)
    # Stylized bus silhouette
    cv2.rectangle(img, (420, 290), (770, 540), (45, 95, 210), -1)
    cv2.rectangle(img, (440, 320), (750, 415), (210, 225, 235), -1)
    cv2.circle(img, (490, 548), 28, (25, 25, 28), -1)
    cv2.circle(img, (700, 548), 28, (25, 25, 28), -1)
    # Stylized sedan
    cv2.rectangle(img, (860, 440), (1120, 545), (185, 140, 40), -1)
    cv2.rectangle(img, (900, 395), (1075, 445), (215, 225, 235), -1)
    cv2.circle(img, (915, 550), 22, (25, 25, 28), -1)
    cv2.circle(img, (1065, 550), 22, (25, 25, 28), -1)
    return img


def _build_synthetic_crosswalk_scene() -> np.ndarray:
    """Create a clean (720, 1280, 3) BGR fallback urban crosswalk scene."""
    img = np.full((720, 1280, 3), (62, 64, 68), dtype=np.uint8)
    img[:260, :] = (165, 150, 130)
    cv2.rectangle(img, (0, 260), (1280, 325), (130, 132, 136), -1)
    # Zebra crosswalk stripes
    for x in range(110, 1170, 135):
        pts = np.array(
            [[x, 455], [x + 80, 455], [x + 95, 650], [x - 15, 650]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], (238, 240, 242))
    # Stylized pedestrian silhouettes
    for px, shirt_color in ((370, (60, 150, 220)), (760, (190, 95, 65))):
        cv2.circle(img, (px, 315), 24, (190, 205, 225), -1)
        cv2.rectangle(img, (px - 28, 342), (px + 28, 455), shirt_color, -1)
        cv2.rectangle(img, (px - 24, 455), (px - 4, 560), (45, 50, 65), -1)
        cv2.rectangle(img, (px + 4, 455), (px + 24, 560), (45, 50, 65), -1)
    return img


def _load_asset_or_fallback(
    assets_dir: Path | None,
    filename: str,
    fallback_fn: Any,
) -> tuple[np.ndarray, str]:
    """Load an Ultralytics bundled asset image or return a synthetic fallback."""
    if assets_dir is not None:
        candidate = assets_dir / filename
        if candidate.is_file():
            loaded = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
            if loaded is not None and loaded.ndim == 3 and loaded.shape[2] == 3:
                return loaded, f"ultralytics/assets/{filename}"
            logger.warning("Failed to decode bundled sample '%s'; using fallback.", candidate)
    return fallback_fn(), "synthetic_fallback"


def get_sample_images() -> dict[str, SampleScene]:
    """Return ready-to-use demo scenes backed by Ultralytics assets or fallbacks.

    Returns:
        Dictionary mapping user-facing scene titles to ``SampleScene`` objects.
    """
    assets_dir = _find_ultralytics_assets_dir()

    street_img, street_source = _load_asset_or_fallback(
        assets_dir, "bus.jpg", _build_synthetic_street_scene
    )
    crosswalk_img, crosswalk_source = _load_asset_or_fallback(
        assets_dir, "zidane.jpg", _build_synthetic_crosswalk_scene
    )

    return {
        "Street Traffic Scene": SampleScene(
            label="Street Traffic Scene",
            description="Multi-object transit scene (bus & pedestrians).",
            source=street_source,
            image_bgr=street_img,
        ),
        "Urban Crosswalk Scene": SampleScene(
            label="Urban Crosswalk Scene",
            description="People-focused scene for confidence/NMS inspection.",
            source=crosswalk_source,
            image_bgr=crosswalk_img,
        ),
    }


def decode_uploaded_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes into a BGR ``np.ndarray``.

    Args:
        image_bytes: Raw image file bytes (JPEG, PNG, WebP, or BMP).

    Returns:
        Decoded 3-channel BGR image array.

    Raises:
        ValueError: If bytes are empty or cannot be decoded as an image.
    """
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Could not decode uploaded file as a valid BGR image.")
    return image


def _get_model_size_mb(cfg: AppConfig, backend: OnnxBackendType) -> float:
    """Return the serialized ONNX artifact size in MB for ``backend``."""
    target = (
        cfg.paths.onnx_fp32_path
        if backend == "onnx_fp32"
        else cfg.paths.onnx_int8_path
    )
    if not target.exists():
        return 0.0
    return round(target.stat().st_size / (1024 * 1024), 2)


def get_cached_detector(
    config: AppConfig | None = None,
    backend: OnnxBackendType = "onnx_fp32",
) -> VisionDetector:
    """Return a thread-safe cached ``VisionDetector`` instance.

    Bootstraps missing ONNX artifacts via ``ensure_onnx_models_ready()`` on
    first load so standalone deployments (e.g., Hugging Face Spaces) work
    without a separate FastAPI backend process.
    """
    global _CACHED_DETECTOR
    cfg = config or get_config()
    with _DETECTOR_LOCK:
        if _CACHED_DETECTOR is None:
            ensure_onnx_models_ready(cfg)
            _CACHED_DETECTOR = VisionDetector(
                backend=backend,
                config=cfg,
                auto_bootstrap=False,
            )
            logger.info(
                "Initialized cached in-process VisionDetector (backend='%s').",
                backend,
            )
        elif _CACHED_DETECTOR.backend != backend:
            _CACHED_DETECTOR.switch_backend(backend)
        return _CACHED_DETECTOR


def _try_api_inference(
    image_bgr: np.ndarray,
    backend: OnnxBackendType,
    conf_threshold: float,
    iou_threshold: float,
    api_url: str,
    cfg: AppConfig,
    timeout_sec: float,
) -> SingleInferenceOutput | None:
    """Attempt inference against a remote FastAPI ``/predict`` endpoint."""
    encode_ok, encoded = cv2.imencode(
        ".jpg",
        image_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_UPLOAD_QUALITY],
    )
    if not encode_ok:
        logger.warning("JPEG encoding failed before API call; falling back locally.")
        return None

    endpoint = f"{api_url.rstrip('/')}/predict"
    try:
        response = httpx.post(
            endpoint,
            params={
                "backend": backend,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
            },
            files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
            timeout=timeout_sec,
        )
        response.raise_for_status()
        payload = response.json()

        detections = [
            Detection(
                class_id=int(item["class_id"]),
                class_name=str(item["class_name"]),
                confidence=float(item["confidence"]),
                bbox_xyxy=(
                    float(item["bbox_xyxy"][0]),
                    float(item["bbox_xyxy"][1]),
                    float(item["bbox_xyxy"][2]),
                    float(item["bbox_xyxy"][3]),
                ),
            )
            for item in payload["detections"]
        ]
        latency = payload["latency"]
        annotated_bgr = draw_detections(image_bgr, detections)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        return SingleInferenceOutput(
            backend=backend,
            execution_mode="api",
            annotated_rgb=annotated_rgb,
            detections=detections,
            image_shape=(int(payload["image_height"]), int(payload["image_width"])),
            preprocess_ms=float(latency["preprocess_ms"]),
            inference_ms=float(latency["inference_ms"]),
            postprocess_ms=float(latency["postprocess_ms"]),
            total_ms=float(latency["total_ms"]),
            estimated_fps=float(payload["estimated_fps"]),
            model_size_mb=_get_model_size_mb(cfg, backend),
        )
    except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError) as exc:
        logger.warning(
            "FastAPI endpoint '%s' unavailable (%s); falling back to local "
            "ONNX Runtime detector.",
            endpoint,
            exc,
        )
        return None


def run_single_inference(
    image_bgr: np.ndarray,
    backend: OnnxBackendType = "onnx_fp32",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    *,
    api_url: str | None = None,
    config: AppConfig | None = None,
    timeout_sec: float = DEFAULT_API_TIMEOUT_SEC,
) -> SingleInferenceOutput:
    """Run detection via FastAPI (if configured & reachable) or local ONNX Runtime.

    Args:
        image_bgr: Input BGR image array of shape ``(H, W, 3)``.
        backend: Target ONNX Runtime backend (``"onnx_fp32"`` or ``"onnx_int8"``).
        conf_threshold: Minimum detection confidence threshold.
        iou_threshold: NMS IoU threshold.
        api_url: Optional FastAPI base URL. Falls back to ``VISION_API_URL`` env
            var, then seamlessly to an in-process ``VisionDetector``.
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        timeout_sec: HTTP timeout in seconds when calling ``api_url``.

    Returns:
        ``SingleInferenceOutput`` containing annotated RGB image and metrics.
    """
    cfg = config or get_config()
    effective_api_url = (
        api_url if api_url is not None else os.getenv(VISION_API_ENV_VAR, "")
    ).strip()

    if effective_api_url:
        api_output = _try_api_inference(
            image_bgr=image_bgr,
            backend=backend,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            api_url=effective_api_url,
            cfg=cfg,
            timeout_sec=timeout_sec,
        )
        if api_output is not None:
            return api_output

    detector = get_cached_detector(cfg, backend=backend)
    result = detector.predict(
        image_bgr,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    annotated_bgr = draw_detections(image_bgr, result.detections)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    estimated_fps = round(1000.0 / max(result.total_ms, 1e-6), 2)

    return SingleInferenceOutput(
        backend=backend,
        execution_mode="local",
        annotated_rgb=annotated_rgb,
        detections=result.detections,
        image_shape=result.image_shape,
        preprocess_ms=round(result.preprocess_ms, 3),
        inference_ms=round(result.inference_ms, 3),
        postprocess_ms=round(result.postprocess_ms, 3),
        total_ms=round(result.total_ms, 3),
        estimated_fps=estimated_fps,
        model_size_mb=_get_model_size_mb(cfg, backend),
    )


def _compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two XYXY boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _compute_detection_agreement(
    fp32_dets: list[Detection],
    int8_dets: list[Detection],
    iou_threshold: float = AGREEMENT_IOU_THRESHOLD,
) -> dict[str, Any]:
    """Compute 1-to-1 same-class IoU agreement between FP32 and INT8 detections."""
    matched_int8: set[int] = set()
    matched_ious: list[float] = []
    conf_deltas: list[float] = []
    shared_classes: list[str] = []
    fp32_only_classes: list[str] = []

    for fp_det in fp32_dets:
        best_idx: int | None = None
        best_iou = iou_threshold
        for idx, i8_det in enumerate(int8_dets):
            if idx in matched_int8 or i8_det.class_id != fp_det.class_id:
                continue
            iou = _compute_box_iou(fp_det.bbox_xyxy, i8_det.bbox_xyxy)
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is not None:
            matched_int8.add(best_idx)
            matched_ious.append(best_iou)
            conf_deltas.append(abs(fp_det.confidence - int8_dets[best_idx].confidence))
            shared_classes.append(fp_det.class_name)
        else:
            fp32_only_classes.append(fp_det.class_name)

    int8_only_classes = [
        det.class_name
        for idx, det in enumerate(int8_dets)
        if idx not in matched_int8
    ]

    fp32_count = len(fp32_dets)
    int8_count = len(int8_dets)
    matched_count = len(matched_ious)
    total_count = fp32_count + int8_count
    agreement_rate_pct = (
        100.0
        if total_count == 0
        else round((2.0 * matched_count / total_count) * 100.0, 1)
    )

    return {
        "iou_threshold": iou_threshold,
        "fp32_count": fp32_count,
        "int8_count": int8_count,
        "matched_count": matched_count,
        "agreement_rate_pct": agreement_rate_pct,
        "mean_matched_iou": (
            round(float(np.mean(matched_ious)), 3) if matched_ious else None
        ),
        "mean_confidence_delta": (
            round(float(np.mean(conf_deltas)), 4) if conf_deltas else None
        ),
        "shared_classes": sorted(set(shared_classes)),
        "fp32_only_classes": sorted(set(fp32_only_classes)),
        "int8_only_classes": sorted(set(int8_only_classes)),
    }


def run_precision_comparison(
    image_bgr: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    *,
    api_url: str | None = None,
    config: AppConfig | None = None,
    timeout_sec: float = DEFAULT_API_TIMEOUT_SEC,
) -> PrecisionComparisonOutput:
    """Run FP32 and INT8 ONNX inference on the same image and compare results.

    Args:
        image_bgr: Source BGR image array of shape ``(H, W, 3)``.
        conf_threshold: Minimum detection confidence threshold.
        iou_threshold: NMS IoU threshold.
        api_url: Optional FastAPI base URL with seamless local fallback.
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        timeout_sec: HTTP timeout in seconds when calling ``api_url``.

    Returns:
        ``PrecisionComparisonOutput`` containing both annotated results, size
        and latency deltas, and detection agreement statistics.
    """
    cfg = config or get_config()
    fp32_output = run_single_inference(
        image_bgr=image_bgr,
        backend="onnx_fp32",
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        api_url=api_url,
        config=cfg,
        timeout_sec=timeout_sec,
    )
    int8_output = run_single_inference(
        image_bgr=image_bgr,
        backend="onnx_int8",
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        api_url=api_url,
        config=cfg,
        timeout_sec=timeout_sec,
    )

    if fp32_output.model_size_mb > 0.0 and int8_output.model_size_mb > 0.0:
        compression_ratio = round(
            fp32_output.model_size_mb / int8_output.model_size_mb, 2
        )
        size_reduction_pct = round(
            (1.0 - (int8_output.model_size_mb / fp32_output.model_size_mb)) * 100.0,
            2,
        )
    else:
        compression_ratio = 0.0
        size_reduction_pct = 0.0

    speedup = round(
        fp32_output.total_ms / max(int8_output.total_ms, 1e-6),
        2,
    )
    latency_delta_ms = round(int8_output.total_ms - fp32_output.total_ms, 3)
    agreement = _compute_detection_agreement(
        fp32_output.detections,
        int8_output.detections,
    )

    return PrecisionComparisonOutput(
        fp32=fp32_output,
        int8=int8_output,
        size_reduction_pct=size_reduction_pct,
        compression_ratio=compression_ratio,
        speedup_int8_vs_fp32=speedup,
        latency_delta_ms=latency_delta_ms,
        agreement_summary=agreement,
    )


def _run_self_test() -> None:
    """Verify sample loading, precision comparison, and API fallback logic."""
    scenes = get_sample_images()
    assert len(scenes) >= 2
    assert "Street Traffic Scene" in scenes
    assert "Urban Crosswalk Scene" in scenes

    for scene in scenes.values():
        assert scene.image_bgr.ndim == 3 and scene.image_bgr.shape[2] == 3
        assert scene.image_rgb.shape == scene.image_bgr.shape
        logger.info(
            "Sample scene ready | label='%s' | source='%s' | shape=%s",
            scene.label,
            scene.source,
            scene.image_bgr.shape,
        )

    test_image = scenes["Street Traffic Scene"].image_bgr
    comparison = run_precision_comparison(test_image, conf_threshold=0.25, iou_threshold=0.45)

    assert comparison.fp32.annotated_rgb.shape == test_image.shape
    assert comparison.int8.annotated_rgb.shape == test_image.shape
    assert comparison.fp32.model_size_mb > comparison.int8.model_size_mb > 0.0
    assert comparison.fp32.total_ms > 0.0 and comparison.int8.total_ms > 0.0
    assert 0.0 <= comparison.agreement_summary["agreement_rate_pct"] <= 100.0

    # Verify seamless fallback to local VisionDetector when API URL is unreachable.
    fallback_out = run_single_inference(
        test_image,
        backend="onnx_fp32",
        api_url="http://127.0.0.1:9",
        timeout_sec=0.5,
    )
    assert fallback_out.execution_mode == "local"

    logger.info(
        "Comparison self-test PASSED | "
        "FP32: %.2f MB, %.2f ms (%.1f FPS), %d dets | "
        "INT8: %.2f MB, %.2f ms (%.1f FPS), %d dets | "
        "size_reduction=%.2f%% (%.2fx) | agreement=%.1f%% | fallback=local OK",
        comparison.fp32.model_size_mb,
        comparison.fp32.total_ms,
        comparison.fp32.estimated_fps,
        len(comparison.fp32.detections),
        comparison.int8.model_size_mb,
        comparison.int8.total_ms,
        comparison.int8.estimated_fps,
        len(comparison.int8.detections),
        comparison.size_reduction_pct,
        comparison.compression_ratio,
        comparison.agreement_summary["agreement_rate_pct"],
    )


if __name__ == "__main__":
    _run_self_test()
