"""ONNX Runtime CPU vision inference engine and bounding box renderer."""

from __future__ import annotations

import colorsys
import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import cv2
import numpy as np
import onnxruntime as ort

from src.inference.postprocessor import (
    Detection,
    letterbox_preprocess,
    postprocess_yolov8_output,
)
from src.utils.config_loader import AppConfig, get_config
from src.utils.logger import get_logger

OnnxBackendType = Literal["onnx_fp32", "onnx_int8"]
SUPPORTED_ONNX_BACKENDS: Final[tuple[OnnxBackendType, ...]] = (
    "onnx_fp32",
    "onnx_int8",
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class InferenceResult:
    """Structured single-image detection output and stage latency breakdown."""

    detections: list[Detection]
    backend: str
    image_shape: tuple[int, int]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize inference output and timing metrics to a JSON-safe dict."""
        return {
            "backend": self.backend,
            "image_shape": [self.image_shape[0], self.image_shape[1]],
            "num_detections": len(self.detections),
            "detections": [det.to_dict() for det in self.detections],
            "preprocess_ms": round(self.preprocess_ms, 3),
            "inference_ms": round(self.inference_ms, 3),
            "postprocess_ms": round(self.postprocess_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


def ensure_onnx_models_ready(
    config: AppConfig | None = None,
    *,
    require_fp32: bool = True,
    require_int8: bool = True,
) -> tuple[Path, Path]:
    """Ensure required ONNX model artifacts exist, bootstrapping if missing.

    Lazily imports PyTorch/Ultralytics export and quantization modules only when
    an ONNX artifact is actually missing, keeping cold-start fast and GPU-free
    on pre-built CPU deployments.

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        require_fp32: Whether to ensure the FP32 ONNX artifact exists.
        require_int8: Whether to ensure the INT8 ONNX artifact exists.

    Returns:
        Tuple of ``(onnx_fp32_path, onnx_int8_path)``.
    """
    cfg = config or get_config()
    fp32_path = cfg.paths.onnx_fp32_path
    int8_path = cfg.paths.onnx_int8_path

    needs_fp32 = not fp32_path.exists() and (
        require_fp32 or (require_int8 and not int8_path.exists())
    )
    if needs_fp32:
        logger.warning(
            "FP32 ONNX artifact missing at '%s'; running export bootstrap.",
            fp32_path,
        )
        from src.export.onnx_exporter import export_yolov8_to_onnx

        export_yolov8_to_onnx(cfg)

    if require_int8 and not int8_path.exists():
        logger.warning(
            "INT8 ONNX artifact missing at '%s'; running quantization bootstrap.",
            int8_path,
        )
        from src.export.quantizer import quantize_onnx_to_int8

        quantize_onnx_to_int8(cfg)

    return fp32_path, int8_path


class VisionDetector:
    """Thread-safe ONNX Runtime CPU object detector supporting FP32 and INT8."""

    def __init__(
        self,
        backend: OnnxBackendType = "onnx_fp32",
        config: AppConfig | None = None,
        *,
        auto_bootstrap: bool = True,
    ) -> None:
        """Initialize the detector and load the requested ONNX Runtime session.

        Args:
            backend: Initial ONNX Runtime backend (``"onnx_fp32"`` or
                ``"onnx_int8"``).
            config: Optional pre-loaded ``AppConfig``. Defaults to
                ``get_config()``.
            auto_bootstrap: If ``True``, export/quantize missing ONNX artifacts
                automatically via ``ensure_onnx_models_ready``.

        Raises:
            ValueError: If ``backend`` is not supported.
            FileNotFoundError: If the model artifact is missing and
                ``auto_bootstrap`` is ``False``.
        """
        if backend not in SUPPORTED_ONNX_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{backend}'. "
                f"Expected one of {SUPPORTED_ONNX_BACKENDS}."
            )

        self.config: AppConfig = config or get_config()
        self._auto_bootstrap: bool = auto_bootstrap
        self._lock: threading.RLock = threading.RLock()
        self._sessions: dict[OnnxBackendType, ort.InferenceSession] = {}
        self._io_names: dict[OnnxBackendType, tuple[str, str]] = {}
        self._backend: OnnxBackendType = backend

        self.switch_backend(backend)

    @property
    def backend(self) -> OnnxBackendType:
        """Return the currently active ONNX Runtime backend identifier."""
        return self._backend

    @property
    def available_backends(self) -> tuple[OnnxBackendType, ...]:
        """Return all supported ONNX Runtime CPU backends."""
        return SUPPORTED_ONNX_BACKENDS

    @property
    def model_path(self) -> Path:
        """Return the resolved ONNX artifact path for the active backend."""
        return self._resolve_backend_path(self._backend)

    def _resolve_backend_path(self, backend: OnnxBackendType) -> Path:
        """Map a backend identifier to its configured ONNX file path."""
        if backend == "onnx_fp32":
            return self.config.paths.onnx_fp32_path
        return self.config.paths.onnx_int8_path

    def switch_backend(self, backend: OnnxBackendType) -> Path:
        """Switch the active ONNX Runtime backend, loading and caching on demand.

        Args:
            backend: Target backend (``"onnx_fp32"`` or ``"onnx_int8"``).

        Returns:
            Resolved path to the active ONNX model artifact.

        Raises:
            ValueError: If ``backend`` is not supported.
            FileNotFoundError: If the model file cannot be found.
        """
        if backend not in SUPPORTED_ONNX_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{backend}'. "
                f"Expected one of {SUPPORTED_ONNX_BACKENDS}."
            )

        with self._lock:
            target_path = self._resolve_backend_path(backend).resolve()
            if backend not in self._sessions:
                if self._auto_bootstrap:
                    ensure_onnx_models_ready(
                        self.config,
                        require_fp32=(backend == "onnx_fp32"),
                        require_int8=(backend == "onnx_int8"),
                    )
                if not target_path.exists():
                    raise FileNotFoundError(
                        f"ONNX artifact for backend '{backend}' not found at "
                        f"'{target_path}'."
                    )

                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
                session = ort.InferenceSession(
                    str(target_path),
                    sess_options=session_options,
                    providers=["CPUExecutionProvider"],
                )
                input_name = session.get_inputs()[0].name
                output_name = session.get_outputs()[0].name
                self._sessions[backend] = session
                self._io_names[backend] = (input_name, output_name)

                size_mb = target_path.stat().st_size / (1024 * 1024)
                logger.info(
                    "Loaded ONNX Runtime session: backend='%s' | path='%s' | "
                    "size=%.2f MB | input='%s' | output='%s'.",
                    backend,
                    target_path,
                    size_mb,
                    input_name,
                    output_name,
                )

            self._backend = backend
            logger.info("Active inference backend set to '%s'.", self._backend)
            return target_path

    def predict(
        self,
        image: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> InferenceResult:
        """Run end-to-end detection on a BGR image with per-stage timing.

        Args:
            image: Input BGR image array of shape ``(H, W, 3)``.
            conf_threshold: Optional confidence threshold override. Defaults to
                ``config.model.confidence_threshold``.
            iou_threshold: Optional NMS IoU threshold override. Defaults to
                ``config.model.iou_threshold``.

        Returns:
            ``InferenceResult`` containing detections, active backend, image
            dimensions, and stage latencies in milliseconds.
        """
        effective_conf = (
            self.config.model.confidence_threshold
            if conf_threshold is None
            else conf_threshold
        )
        effective_iou = (
            self.config.model.iou_threshold if iou_threshold is None else iou_threshold
        )

        t0 = time.perf_counter()
        input_tensor, meta = letterbox_preprocess(
            image,
            input_size=self.config.model.input_size,
        )
        t1 = time.perf_counter()

        with self._lock:
            active_backend = self._backend
            session = self._sessions[active_backend]
            input_name, output_name = self._io_names[active_backend]
            raw_output = session.run([output_name], {input_name: input_tensor})[0]
        t2 = time.perf_counter()

        detections = postprocess_yolov8_output(
            raw_output=np.asarray(raw_output),
            meta=meta,
            conf_threshold=effective_conf,
            iou_threshold=effective_iou,
        )
        t3 = time.perf_counter()

        return InferenceResult(
            detections=detections,
            backend=active_backend,
            image_shape=meta.orig_shape,
            preprocess_ms=(t1 - t0) * 1000.0,
            inference_ms=(t2 - t1) * 1000.0,
            postprocess_ms=(t3 - t2) * 1000.0,
            total_ms=(t3 - t0) * 1000.0,
        )


def _class_color_bgr(class_id: int) -> tuple[int, int, int]:
    """Generate a deterministic, high-contrast BGR color for a class ID."""
    hue = ((class_id * 137.508) % 360.0) / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))


def _contrast_text_color(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Select dark or white label text based on background perceptual luminance."""
    b, g, r = bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (15, 23, 42) if luminance > 155.0 else (255, 255, 255)


def draw_detections(
    image: np.ndarray,
    detections: Sequence[Detection],
) -> np.ndarray:
    """Render styled bounding boxes and label pills onto a copy of ``image``.

    Scales stroke thickness, font size, and pill padding dynamically to image
    resolution and clamps every label pill safely inside image boundaries.

    Args:
        image: Source BGR image array of shape ``(H, W, 3)``.
        detections: Sequence of decoded ``Detection`` objects to draw.

    Returns:
        Annotated copy of ``image`` (original array is never mutated).

    Raises:
        ValueError: If ``image`` is not a non-empty 3-channel array.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] <= 0
        or image.shape[1] <= 0
    ):
        raise ValueError(
            "Expected a non-empty BGR image with shape (H, W, 3), "
            f"got {getattr(image, 'shape', type(image).__name__)}."
        )

    annotated = image.copy()
    if not detections:
        return annotated

    img_h, img_w = annotated.shape[:2]
    min_dim = float(min(img_h, img_w))
    box_thickness = max(2, int(round(min_dim / 320.0)))
    font_scale = max(0.45, min(1.15, min_dim / 1000.0))
    text_thickness = max(1, int(round(font_scale * 2.0)))
    pad_x = max(5, int(round(font_scale * 10.0)))
    pad_y = max(4, int(round(font_scale * 8.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        color = _class_color_bgr(det.class_id)
        text_color = _contrast_text_color(color)

        x1 = int(round(max(0.0, min(float(img_w - 1), det.bbox_xyxy[0]))))
        y1 = int(round(max(0.0, min(float(img_h - 1), det.bbox_xyxy[1]))))
        x2 = int(round(max(0.0, min(float(img_w - 1), det.bbox_xyxy[2]))))
        y2 = int(round(max(0.0, min(float(img_h - 1), det.bbox_xyxy[3]))))
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            thickness=box_thickness,
            lineType=cv2.LINE_AA,
        )

        label = f"{det.class_name} {det.confidence:.0%}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, text_thickness
        )
        pill_w = text_w + 2 * pad_x
        pill_h = text_h + baseline + 2 * pad_y

        # Default pill directly above the top-left corner; flip inside if clipped.
        pill_x1 = max(0, min(x1, img_w - pill_w))
        pill_x2 = min(img_w, pill_x1 + pill_w)
        if y1 - pill_h >= 0:
            pill_y1 = y1 - pill_h
            pill_y2 = y1
        else:
            pill_y1 = max(0, min(y1, img_h - pill_h))
            pill_y2 = min(img_h, pill_y1 + pill_h)

        cv2.rectangle(
            annotated,
            (pill_x1, pill_y1),
            (pill_x2, pill_y2),
            color,
            thickness=-1,
        )
        text_origin = (pill_x1 + pad_x, pill_y2 - pad_y - baseline)
        cv2.putText(
            annotated,
            label,
            text_origin,
            font,
            font_scale,
            text_color,
            thickness=text_thickness,
            lineType=cv2.LINE_AA,
        )

    return annotated


def _run_cli_verification() -> None:
    """Verify VisionDetector across FP32/INT8 backends and box rendering."""
    synthetic_image = np.full((720, 1280, 3), fill_value=114, dtype=np.uint8)
    original_snapshot = synthetic_image.copy()

    detector = VisionDetector(backend="onnx_fp32")
    for target_backend in SUPPORTED_ONNX_BACKENDS:
        if detector.backend != target_backend:
            detector.switch_backend(target_backend)

        result = detector.predict(synthetic_image)
        serialized = json.dumps(result.to_dict())
        assert serialized and result.backend == target_backend
        assert result.image_shape == (720, 1280)
        logger.info(
            "Inference check | backend=%s | detections=%d | preprocess=%.2f ms | "
            "inference=%.2f ms | postprocess=%.2f ms | total=%.2f ms",
            result.backend,
            len(result.detections),
            result.preprocess_ms,
            result.inference_ms,
            result.postprocess_ms,
            result.total_ms,
        )

    sample_detections = [
        Detection(
            class_id=0,
            class_name="person",
            confidence=0.92,
            bbox_xyxy=(4.0, 4.0, 260.0, 420.0),  # Tests top-edge pill clamping
        ),
        Detection(
            class_id=2,
            class_name="car",
            confidence=0.87,
            bbox_xyxy=(1080.0, 320.0, 1278.0, 620.0),  # Tests right-edge clamping
        ),
    ]
    annotated = draw_detections(synthetic_image, sample_detections)
    assert annotated.shape == synthetic_image.shape
    assert annotated.dtype == synthetic_image.dtype
    assert np.array_equal(synthetic_image, original_snapshot), "Input image mutated!"
    assert not np.array_equal(annotated, synthetic_image), "Annotated copy unchanged!"
    logger.info(
        "Visualization check PASSED | rendered %d sample detections without "
        "mutating input.",
        len(sample_detections),
    )


if __name__ == "__main__":
    _run_cli_verification()
