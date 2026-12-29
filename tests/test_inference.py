"""Automated unit and integration tests for vision pre/post-processing and inference."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.inference.postprocessor import (
    COCO_CLASSES,
    Detection,
    LetterboxMeta,
    letterbox_preprocess,
    postprocess_yolov8_output,
)
from src.inference.vision_detector import (
    OnnxBackendType,
    VisionDetector,
    draw_detections,
    ensure_onnx_models_ready,
)


@pytest.fixture(scope="module")
def ready_onnx_models() -> tuple[Path, Path]:
    """Ensure FP32 and INT8 ONNX artifacts exist for fresh CI runners."""
    return ensure_onnx_models_ready()


@pytest.fixture(scope="module")
def shared_detector(ready_onnx_models: tuple[Path, Path]) -> VisionDetector:
    """Create a shared ONNX Runtime detector reused across backend tests."""
    del ready_onnx_models
    return VisionDetector(backend="onnx_fp32", auto_bootstrap=False)


@pytest.fixture
def landscape_bgr_image() -> np.ndarray:
    """Return a synthetic 1280x720 BGR image."""
    return np.full((720, 1280, 3), fill_value=128, dtype=np.uint8)


def test_coco_classes_integrity() -> None:
    """Verify the canonical 80 COCO labels tuple."""
    assert len(COCO_CLASSES) == 80
    assert COCO_CLASSES[0] == "person"
    assert COCO_CLASSES[1] == "bicycle"
    assert COCO_CLASSES[79] == "toothbrush"


def test_letterbox_preprocess_landscape_shape_dtype_and_meta(
    landscape_bgr_image: np.ndarray,
) -> None:
    """Verify tensor shape, normalization, padding color, and metadata on 16:9 input."""
    tensor, meta = letterbox_preprocess(landscape_bgr_image, input_size=(640, 640))

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0

    assert meta.orig_shape == (720, 1280)
    assert math.isclose(meta.scale_ratio, 0.5, rel_tol=1e-6)
    assert math.isclose(meta.pad_w, 0.0, abs_tol=1e-6)
    assert math.isclose(meta.pad_h, 140.0, abs_tol=1e-6)
    # Top padding border should carry normalized gray value 114 / 255.
    assert math.isclose(float(tensor[0, 0, 0, 0]), 114.0 / 255.0, abs_tol=1e-5)


def test_letterbox_preprocess_portrait_odd_aspect() -> None:
    """Verify symmetric padding yields exact 640x640 output for odd portrait sizes."""
    portrait = np.full((1000, 501, 3), fill_value=200, dtype=np.uint8)
    tensor, meta = letterbox_preprocess(portrait, input_size=(640, 640))

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert meta.orig_shape == (1000, 501)
    assert math.isclose(meta.scale_ratio, 0.64, rel_tol=1e-6)
    assert meta.pad_w > 0.0
    assert math.isclose(meta.pad_h, 0.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    ("bad_image", "bad_size"),
    [
        (np.zeros((640, 640), dtype=np.uint8), (640, 640)),
        (np.zeros((640, 640, 3), dtype=np.uint8), (0, 640)),
        (np.zeros((640, 640, 3), dtype=np.uint8), (640, -1)),
    ],
)
def test_letterbox_preprocess_invalid_inputs_raise(
    bad_image: np.ndarray,
    bad_size: tuple[int, int],
) -> None:
    """Verify invalid image shapes and target dimensions raise ValueError."""
    with pytest.raises(ValueError):
        letterbox_preprocess(bad_image, input_size=bad_size)


def test_postprocess_confidence_class_aware_nms_and_rescaling() -> None:
    """Verify confidence filtering, class-aware NMS, and coordinate inversion."""
    meta = LetterboxMeta(
        scale_ratio=0.5,
        pad_w=0.0,
        pad_h=140.0,
        orig_shape=(720, 1280),
    )
    raw = np.zeros((1, 84, 8400), dtype=np.float32)

    # Duplicate 'person' (id=0): lower confidence box must be suppressed by NMS.
    raw[0, :4, 0] = (320.0, 320.0, 100.0, 100.0)
    raw[0, 4 + 0, 0] = 0.92
    raw[0, :4, 1] = (324.0, 322.0, 100.0, 100.0)
    raw[0, 4 + 0, 1] = 0.85
    # Same coordinates, different class 'backpack' (id=24): must be retained.
    raw[0, :4, 2] = (320.0, 320.0, 100.0, 100.0)
    raw[0, 4 + 24, 2] = 0.88
    # Low-confidence 'car' (id=2): must be filtered out.
    raw[0, :4, 3] = (100.0, 200.0, 80.0, 40.0)
    raw[0, 4 + 2, 3] = 0.10

    detections = postprocess_yolov8_output(
        raw_output=raw,
        meta=meta,
        conf_threshold=0.25,
        iou_threshold=0.45,
    )

    assert len(detections) == 2
    assert [det.class_name for det in detections] == ["person", "backpack"]
    assert math.isclose(detections[0].confidence, 0.92, abs_tol=1e-5)
    assert math.isclose(detections[1].confidence, 0.88, abs_tol=1e-5)

    expected_xyxy = (540.0, 260.0, 740.0, 460.0)
    for actual, expected in zip(detections[0].bbox_xyxy, expected_xyxy):
        assert math.isclose(actual, expected, abs_tol=1e-3)


def test_postprocess_border_clamping_2d_and_empty() -> None:
    """Verify border clamping, 2D (84, 8400) support, and empty output handling."""
    meta = LetterboxMeta(
        scale_ratio=0.5,
        pad_w=0.0,
        pad_h=140.0,
        orig_shape=(720, 1280),
    )
    raw_empty = np.zeros((1, 84, 8400), dtype=np.float32)
    assert postprocess_yolov8_output(raw_empty, meta, 0.25, 0.45) == []

    raw_2d = np.zeros((84, 8400), dtype=np.float32)
    raw_2d[:4, 0] = (635.0, 520.0, 80.0, 140.0)
    raw_2d[4 + 16, 0] = 0.78  # 'dog' extending past bottom-right corner
    raw_2d[:4, 1] = (-10.0, 120.0, 60.0, 80.0)
    raw_2d[4 + 0, 1] = 0.65  # 'person' extending past top-left corner

    detections = postprocess_yolov8_output(raw_2d, meta, 0.25, 0.45)
    assert len(detections) == 2

    dog_det = next(d for d in detections if d.class_name == "dog")
    assert 0.0 <= dog_det.bbox_xyxy[0] < dog_det.bbox_xyxy[2] <= 1280.0
    assert 0.0 <= dog_det.bbox_xyxy[1] < dog_det.bbox_xyxy[3] <= 720.0
    assert math.isclose(dog_det.bbox_xyxy[2], 1280.0, abs_tol=1e-3)
    assert math.isclose(dog_det.bbox_xyxy[3], 720.0, abs_tol=1e-3)

    person_det = next(d for d in detections if d.class_name == "person")
    assert math.isclose(person_det.bbox_xyxy[0], 0.0, abs_tol=1e-3)
    assert math.isclose(person_det.bbox_xyxy[1], 0.0, abs_tol=1e-3)


def test_postprocess_invalid_arguments_raise() -> None:
    """Verify invalid thresholds, scale ratio, or tensor shape raise ValueError."""
    meta = LetterboxMeta(scale_ratio=0.5, pad_w=0.0, pad_h=140.0, orig_shape=(720, 1280))
    valid_raw = np.zeros((1, 84, 8400), dtype=np.float32)

    with pytest.raises(ValueError):
        postprocess_yolov8_output(valid_raw, meta, conf_threshold=1.2)
    with pytest.raises(ValueError):
        postprocess_yolov8_output(valid_raw, meta, iou_threshold=-0.1)
    with pytest.raises(ValueError):
        postprocess_yolov8_output(
            valid_raw,
            LetterboxMeta(scale_ratio=0.0, pad_w=0.0, pad_h=0.0, orig_shape=(640, 640)),
        )
    with pytest.raises(ValueError):
        postprocess_yolov8_output(np.zeros((2, 84, 8400), dtype=np.float32), meta)


@pytest.mark.parametrize("backend", ["onnx_fp32", "onnx_int8"])
def test_vision_detector_both_backends(
    shared_detector: VisionDetector,
    landscape_bgr_image: np.ndarray,
    backend: OnnxBackendType,
) -> None:
    """Verify VisionDetector executes cleanly across both FP32 and INT8 backends."""
    shared_detector.switch_backend(backend)
    assert shared_detector.backend == backend

    result = shared_detector.predict(landscape_bgr_image)
    assert result.backend == backend
    assert result.image_shape == (720, 1280)
    assert result.preprocess_ms >= 0.0
    assert result.inference_ms >= 0.0
    assert result.postprocess_ms >= 0.0
    assert result.total_ms > 0.0

    payload = result.to_dict()
    encoded = json.dumps(payload)
    assert json.loads(encoded)["backend"] == backend


def test_vision_detector_invalid_backend_raises(
    shared_detector: VisionDetector,
) -> None:
    """Verify unsupported backend identifiers raise ValueError."""
    with pytest.raises(ValueError):
        shared_detector.switch_backend("tensorrt_invalid")  # type: ignore[arg-type]


def test_draw_detections_non_mutated_copy(landscape_bgr_image: np.ndarray) -> None:
    """Verify draw_detections returns a modified copy without mutating the source."""
    snapshot = landscape_bgr_image.copy()

    empty_copy = draw_detections(landscape_bgr_image, [])
    assert empty_copy is not landscape_bgr_image
    assert np.array_equal(empty_copy, snapshot)

    sample_detections = [
        Detection(
            class_id=0,
            class_name="person",
            confidence=0.91,
            bbox_xyxy=(2.0, 2.0, 240.0, 410.0),  # Top-left pill clamping
        ),
        Detection(
            class_id=2,
            class_name="car",
            confidence=0.84,
            bbox_xyxy=(980.0, 280.0, 1278.0, 620.0),  # Right-edge pill clamping
        ),
    ]
    annotated = draw_detections(landscape_bgr_image, sample_detections)

    assert annotated is not landscape_bgr_image
    assert annotated.shape == landscape_bgr_image.shape
    assert annotated.dtype == landscape_bgr_image.dtype
    assert np.array_equal(landscape_bgr_image, snapshot)
    assert not np.array_equal(annotated, landscape_bgr_image)
