"""Letterbox pre-processing and YOLOv8 output decoding / NMS post-processing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

LETTERBOX_PAD_COLOR: Final[tuple[int, int, int]] = (114, 114, 114)
# Class-separation offset ensuring cv2.dnn.NMSBoxes runs class-aware NMS.
NMS_CLASS_OFFSET_PX: Final[float] = 7680.0

COCO_CLASSES: Final[tuple[str, ...]] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


@dataclass(frozen=True)
class LetterboxMeta:
    """Geometry metadata required to invert letterbox padding and scaling."""

    scale_ratio: float
    pad_w: float
    pad_h: float
    orig_shape: tuple[int, int]


@dataclass(frozen=True)
class Detection:
    """Decoded single-object detection in original image pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, object]:
        """Serialize the detection into a JSON-compatible dictionary."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": [round(coord, 2) for coord in self.bbox_xyxy],
        }


def letterbox_preprocess(
    image: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize and symmetrically pad a BGR image into an NCHW float32 tensor.

    Preserves the source aspect ratio, pads borders with ``(114, 114, 114)``,
    converts BGR to RGB, scales pixels to ``[0.0, 1.0]`` ``float32``, and
    transposes into a C-contiguous ``(1, 3, H, W)`` tensor.

    Args:
        image: Input BGR image array of shape ``(H, W, 3)``.
        input_size: Target model input resolution as ``(height, width)``.

    Returns:
        Tuple of ``(input_tensor, LetterboxMeta)``.

    Raises:
        ValueError: If ``image`` is not a non-empty 3-channel image or
            ``input_size`` dimensions are non-positive.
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

    target_h, target_w = input_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError(
            f"input_size dimensions must be positive integers, got {input_size}."
        )

    orig_h, orig_w = image.shape[:2]
    scale_ratio = min(target_h / orig_h, target_w / orig_w)
    new_w = max(1, int(round(orig_w * scale_ratio)))
    new_h = max(1, int(round(orig_h * scale_ratio)))

    # Symmetric padding matching Ultralytics rounding for odd/even deltas.
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    if (new_w, new_h) != (orig_w, orig_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=LETTERBOX_PAD_COLOR,
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)

    meta = LetterboxMeta(
        scale_ratio=float(scale_ratio),
        pad_w=float(left),
        pad_h=float(top),
        orig_shape=(int(orig_h), int(orig_w)),
    )
    return tensor, meta


def postprocess_yolov8_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    class_names: tuple[str, ...] = COCO_CLASSES,
) -> list[Detection]:
    """Decode raw YOLOv8 output tensors, run class-aware NMS, and rescale boxes.

    Args:
        raw_output: Raw prediction array shaped ``(1, 84, 8400)`` or
            ``(84, 8400)`` (generally ``(1, 4 + C, N)`` or ``(4 + C, N)``).
        meta: ``LetterboxMeta`` produced by ``letterbox_preprocess``.
        conf_threshold: Minimum class confidence score required to retain a box.
        iou_threshold: IoU threshold for non-maximum suppression.
        class_names: Ordered class label lookup table (defaults to 80 COCO names).

    Returns:
        List of ``Detection`` objects sorted by ``confidence`` descending with
        bounding boxes mapped and clamped to original image pixel coordinates.

    Raises:
        ValueError: If thresholds, metadata scale, or tensor shape are invalid.
    """
    if not (0.0 <= conf_threshold <= 1.0):
        raise ValueError(
            f"conf_threshold must be within [0.0, 1.0], got {conf_threshold}."
        )
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(
            f"iou_threshold must be within [0.0, 1.0], got {iou_threshold}."
        )
    if meta.scale_ratio <= 0.0:
        raise ValueError(
            f"meta.scale_ratio must be positive, got {meta.scale_ratio}."
        )

    output = np.asarray(raw_output, dtype=np.float32)
    if output.ndim == 3:
        if output.shape[0] != 1:
            raise ValueError(
                f"Expected batch size 1 for 3D output, got shape {output.shape}."
            )
        output = output[0]
    if output.ndim != 2 or output.shape[0] <= 4:
        raise ValueError(
            "Expected raw YOLOv8 output shaped (1, 4+C, N) or (4+C, N), "
            f"got {tuple(raw_output.shape)}."
        )

    # Transpose to (num_anchors, 4 + num_classes).
    preds = output.T
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(preds.shape[0]), class_ids]

    keep_mask = confidences >= conf_threshold
    if not np.any(keep_mask):
        return []

    kept_boxes = preds[keep_mask, :4]
    kept_scores = confidences[keep_mask]
    kept_class_ids = class_ids[keep_mask]

    cx = kept_boxes[:, 0]
    cy = kept_boxes[:, 1]
    bw = kept_boxes[:, 2]
    bh = kept_boxes[:, 3]
    half_w = bw * 0.5
    half_h = bh * 0.5

    x1 = cx - half_w
    y1 = cy - half_h
    x2 = cx + half_w
    y2 = cy + half_h

    # Offset coordinates per class ID so NMS suppresses only same-class overlaps.
    class_offsets = kept_class_ids.astype(np.float32) * NMS_CLASS_OFFSET_PX
    nms_boxes = np.stack(
        [x1 + class_offsets, y1 + class_offsets, bw, bh],
        axis=1,
    ).tolist()
    scores_list = kept_scores.astype(float).tolist()

    raw_indices = cv2.dnn.NMSBoxes(
        bboxes=nms_boxes,
        scores=scores_list,
        score_threshold=float(conf_threshold),
        nms_threshold=float(iou_threshold),
    )
    if len(raw_indices) == 0:
        return []
    keep_indices: list[int] = np.asarray(raw_indices).reshape(-1).tolist()

    orig_h, orig_w = meta.orig_shape
    max_x = float(orig_w)
    max_y = float(orig_h)

    detections: list[Detection] = []
    for idx in keep_indices:
        ox1 = float(np.clip((x1[idx] - meta.pad_w) / meta.scale_ratio, 0.0, max_x))
        oy1 = float(np.clip((y1[idx] - meta.pad_h) / meta.scale_ratio, 0.0, max_y))
        ox2 = float(np.clip((x2[idx] - meta.pad_w) / meta.scale_ratio, 0.0, max_x))
        oy2 = float(np.clip((y2[idx] - meta.pad_h) / meta.scale_ratio, 0.0, max_y))

        if ox2 <= ox1 or oy2 <= oy1:
            continue

        cid = int(kept_class_ids[idx])
        cname = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        detections.append(
            Detection(
                class_id=cid,
                class_name=cname,
                confidence=float(kept_scores[idx]),
                bbox_xyxy=(ox1, oy1, ox2, oy2),
            )
        )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def _run_sanity_check() -> None:
    """Verify letterbox pre-processing and YOLOv8 post-processing synthetically."""
    assert len(COCO_CLASSES) == 80, f"Expected 80 COCO classes, got {len(COCO_CLASSES)}"
    assert COCO_CLASSES[0] == "person"
    assert COCO_CLASSES[1] == "bicycle"
    assert COCO_CLASSES[79] == "toothbrush"

    synthetic_img = np.full((720, 1280, 3), fill_value=128, dtype=np.uint8)
    tensor, meta = letterbox_preprocess(synthetic_img, input_size=(640, 640))

    assert tensor.shape == (1, 3, 640, 640), f"Bad tensor shape: {tensor.shape}"
    assert tensor.dtype == np.float32, f"Bad tensor dtype: {tensor.dtype}"
    assert tensor.flags["C_CONTIGUOUS"], "Tensor must be C-contiguous"
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
    assert meta.orig_shape == (720, 1280)
    assert math.isclose(meta.scale_ratio, 0.5, rel_tol=1e-6)
    assert math.isclose(meta.pad_w, 0.0, abs_tol=1e-6)
    assert math.isclose(meta.pad_h, 140.0, abs_tol=1e-6)

    raw_output = np.zeros((1, 84, 8400), dtype=np.float32)
    # Two overlapping 'person' boxes (lower score should be suppressed by NMS).
    raw_output[0, :4, 0] = (320.0, 320.0, 100.0, 100.0)
    raw_output[0, 4 + 0, 0] = 0.92
    raw_output[0, :4, 1] = (324.0, 322.0, 100.0, 100.0)
    raw_output[0, 4 + 0, 1] = 0.85
    # Same coordinates, different class ('backpack', id=24): must be retained.
    raw_output[0, :4, 2] = (320.0, 320.0, 100.0, 100.0)
    raw_output[0, 4 + 24, 2] = 0.88
    # Low-confidence 'car' (id=2): must be filtered out.
    raw_output[0, :4, 3] = (100.0, 200.0, 80.0, 40.0)
    raw_output[0, 4 + 2, 3] = 0.10
    # Border-overflowing 'dog' (id=16): must clamp cleanly to [0, 1280] x [0, 720].
    raw_output[0, :4, 4] = (630.0, 520.0, 60.0, 120.0)
    raw_output[0, 4 + 16, 4] = 0.75

    detections = postprocess_yolov8_output(
        raw_output=raw_output,
        meta=meta,
        conf_threshold=0.25,
        iou_threshold=0.45,
    )
    assert len(detections) == 3, f"Expected 3 detections, got {len(detections)}"
    assert [det.class_name for det in detections] == ["person", "backpack", "dog"]

    # Check exact un-letterboxed coords for anchor 0: (320-50)/0.5=540, (320-50-140)/0.5=260
    expected_person_box = (540.0, 260.0, 740.0, 460.0)
    for actual, expected in zip(detections[0].bbox_xyxy, expected_person_box):
        assert math.isclose(actual, expected, abs_tol=1e-3), (
            f"Coordinate mismatch: got {actual}, expected {expected}"
        )

    # Check clamping for overflowing 'dog' box.
    dx1, dy1, dx2, dy2 = detections[2].bbox_xyxy
    assert 0.0 <= dx1 < dx2 <= 1280.0 and 0.0 <= dy1 < dy2 <= 720.0
    assert math.isclose(dx2, 1280.0, abs_tol=1e-3)
    assert math.isclose(dy2, 720.0, abs_tol=1e-3)

    # Check 2D (84, 8400) input support yields identical detections.
    detections_2d = postprocess_yolov8_output(raw_output[0], meta, 0.25, 0.45)
    assert len(detections_2d) == 3

    print(
        f"Sanity check PASSED | tensor={tensor.shape} {tensor.dtype} | "
        f"meta={meta} | detections={len(detections)}"
    )
    for det in detections:
        print(f"  - {det.to_dict()}")


if __name__ == "__main__":
    _run_sanity_check()
