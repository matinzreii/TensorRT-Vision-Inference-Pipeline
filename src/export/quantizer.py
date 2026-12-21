"""Dynamic INT8 quantization and sanity verification for ONNX vision models."""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.utils.config_loader import AppConfig, get_config
from src.utils.logger import get_logger

DEFAULT_OP_TYPES_TO_QUANTIZE: Final[tuple[str, ...]] = ("Conv", "MatMul")
DEFAULT_SANITY_SEED: Final[int] = 42
YOLO_DETECTION_STRIDES: Final[tuple[int, int, int]] = (8, 16, 32)

logger = get_logger(__name__)


@dataclass(frozen=True)
class QuantizationVerificationResult:
    """Compression and inference sanity summary for a quantized ONNX model."""

    fp32_path: Path
    int8_path: Path
    fp32_size_mb: float
    int8_size_mb: float
    compression_ratio: float
    size_reduction_pct: float
    input_shape: tuple[int, int, int, int]
    output_shape: tuple[int, ...]
    expected_output_shape: tuple[int, ...]
    all_finite: bool
    passed: bool


def _find_dfl_conv_nodes(model_path: Path) -> list[str]:
    """Identify DFL projection Conv nodes to keep in FP32 for box stability.

    In YOLOv8 detection heads, the Distribution Focal Loss (DFL) convolution
    projects discrete bin probabilities onto box offsets using only 16 fixed
    weights. Excluding it from INT8 quantization preserves numerical stability
    with negligible size impact.

    Args:
        model_path: Path to the preprocessed ONNX model file.

    Returns:
        Sorted list of matching DFL ``Conv`` node names.
    """
    model = onnx.load(str(model_path))
    dfl_nodes = [
        node.name
        for node in model.graph.node
        if node.op_type == "Conv" and "dfl" in node.name.lower()
    ]
    return sorted(dfl_nodes)


def _expected_yolo_output_shape(
    input_size: tuple[int, int],
    num_classes: int,
) -> tuple[int, int, int]:
    """Compute the expected raw YOLOv8 detection output tensor shape.

    Args:
        input_size: Model input resolution as ``(height, width)``.
        num_classes: Number of target detection classes.

    Returns:
        Expected output shape ``(1, 4 + num_classes, total_anchors)``.
    """
    height, width = input_size
    total_anchors = sum(
        (height // stride) * (width // stride) for stride in YOLO_DETECTION_STRIDES
    )
    return (1, 4 + num_classes, total_anchors)


def quantize_onnx_to_int8(
    config: AppConfig | None = None,
    *,
    fp32_path: Path | None = None,
    int8_path: Path | None = None,
    op_types_to_quantize: Sequence[str] = DEFAULT_OP_TYPES_TO_QUANTIZE,
    exclude_dfl_head: bool = True,
) -> Path:
    """Pre-process and dynamically quantize an FP32 ONNX model to INT8.

    Runs ``quant_pre_process`` into an isolated temporary directory before
    applying ``quantize_dynamic`` with ``QuantType.QUInt8`` weights. The
    temporary preprocessed graph is automatically removed on exit.

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        fp32_path: Optional override path to the source FP32 ONNX artifact.
        int8_path: Optional override path for the quantized INT8 ONNX output.
        op_types_to_quantize: Operator types eligible for dynamic quantization.
        exclude_dfl_head: Whether to exclude DFL projection ``Conv`` nodes so
            bounding-box decoding stays numerically stable.

    Returns:
        Resolved path to the saved INT8 ONNX model file.

    Raises:
        FileNotFoundError: If the source FP32 ONNX model does not exist.
        RuntimeError: If quantization fails to write a non-empty artifact.
    """
    cfg = config or get_config()
    source_fp32 = (fp32_path or cfg.paths.onnx_fp32_path).resolve()
    target_int8 = (int8_path or cfg.paths.onnx_int8_path).resolve()

    if not source_fp32.exists():
        raise FileNotFoundError(
            f"FP32 ONNX model not found at '{source_fp32}'. "
            "Run 'python -m src.export.onnx_exporter' first."
        )

    target_int8.parent.mkdir(parents=True, exist_ok=True)
    op_types = list(op_types_to_quantize)

    logger.info(
        "Starting dynamic INT8 quantization: source='%s' -> target='%s' "
        "(ops=%s, weight_type=QUInt8, exclude_dfl_head=%s).",
        source_fp32,
        target_int8,
        op_types,
        exclude_dfl_head,
    )

    with tempfile.TemporaryDirectory(prefix="ort_quant_") as tmp_dir:
        preprocessed_path = Path(tmp_dir) / f"{source_fp32.stem}_preprocessed.onnx"
        logger.info(
            "Running quant_pre_process into temporary file '%s'.",
            preprocessed_path,
        )
        quant_pre_process(
            input_model=str(source_fp32),
            output_model_path=str(preprocessed_path),
        )

        nodes_to_exclude: list[str] = []
        if exclude_dfl_head:
            nodes_to_exclude = _find_dfl_conv_nodes(preprocessed_path)
            if nodes_to_exclude:
                logger.info(
                    "Excluding DFL head node(s) from INT8 quantization: %s.",
                    nodes_to_exclude,
                )

        quantize_dynamic(
            model_input=str(preprocessed_path),
            model_output=str(target_int8),
            op_types_to_quantize=op_types,
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=nodes_to_exclude or None,
        )

    if not target_int8.exists() or target_int8.stat().st_size == 0:
        raise RuntimeError(
            f"Quantization completed, but output artifact is missing or empty: "
            f"'{target_int8}'."
        )

    int8_size_mb = target_int8.stat().st_size / (1024 * 1024)
    logger.info(
        "Dynamic INT8 quantization complete: path='%s', size=%.2f MB.",
        target_int8,
        int8_size_mb,
    )
    return target_int8


def verify_quantized_model(
    config: AppConfig | None = None,
    *,
    fp32_path: Path | None = None,
    int8_path: Path | None = None,
    seed: int = DEFAULT_SANITY_SEED,
) -> QuantizationVerificationResult:
    """Verify INT8 ONNX compression ratio and CPU runtime output sanity.

    Loads the quantized artifact with ``CPUExecutionProvider``, executes a
    deterministic ``(1, 3, H, W)`` float32 tensor, checks the expected output
    shape, and verifies that all values are finite (no NaNs or Infs).

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        fp32_path: Optional override path to the reference FP32 ONNX model.
        int8_path: Optional override path to the quantized INT8 ONNX model.
        seed: Random seed for generating the deterministic input tensor.

    Returns:
        ``QuantizationVerificationResult`` with compression and sanity metrics.

    Raises:
        FileNotFoundError: If either the FP32 or INT8 model file is missing.
        ValueError: If file sizes are invalid, output shape mismatches, or
            non-finite values (NaN/Inf) are produced.
    """
    cfg = config or get_config()
    target_fp32 = (fp32_path or cfg.paths.onnx_fp32_path).resolve()
    target_int8 = (int8_path or cfg.paths.onnx_int8_path).resolve()

    if not target_fp32.exists():
        raise FileNotFoundError(f"FP32 ONNX model not found: '{target_fp32}'.")
    if not target_int8.exists():
        raise FileNotFoundError(f"INT8 ONNX model not found: '{target_int8}'.")

    fp32_bytes = target_fp32.stat().st_size
    int8_bytes = target_int8.stat().st_size
    if fp32_bytes <= 0 or int8_bytes <= 0:
        raise ValueError(
            f"Model files must be non-empty: fp32_bytes={fp32_bytes}, "
            f"int8_bytes={int8_bytes}."
        )

    fp32_size_mb = fp32_bytes / (1024 * 1024)
    int8_size_mb = int8_bytes / (1024 * 1024)
    compression_ratio = fp32_bytes / int8_bytes
    size_reduction_pct = (1.0 - (int8_bytes / fp32_bytes)) * 100.0

    height, width = cfg.model.input_size
    input_shape = (1, 3, height, width)
    expected_output_shape = _expected_yolo_output_shape(
        cfg.model.input_size,
        cfg.model.num_classes,
    )
    rng = np.random.default_rng(seed)
    dummy_np = rng.random(input_shape, dtype=np.float32)

    logger.info(
        "Running CPU sanity inference on INT8 model '%s' with input shape=%s "
        "(seed=%d).",
        target_int8,
        input_shape,
        seed,
    )
    session = ort.InferenceSession(
        str(target_int8),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ort_raw = session.run([output_name], {input_name: dummy_np})[0]
    ort_output = np.asarray(ort_raw, dtype=np.float32)
    actual_output_shape = tuple(ort_output.shape)

    if actual_output_shape != expected_output_shape:
        logger.error(
            "Output shape mismatch: expected=%s vs actual=%s.",
            expected_output_shape,
            actual_output_shape,
        )
        raise ValueError(
            f"Quantized model output shape mismatch: expected "
            f"{expected_output_shape}, got {actual_output_shape}."
        )

    nan_count = int(np.isnan(ort_output).sum())
    inf_count = int(np.isinf(ort_output).sum())
    all_finite = nan_count == 0 and inf_count == 0
    if not all_finite:
        logger.error(
            "Non-finite values detected in INT8 output: nan=%d, inf=%d.",
            nan_count,
            inf_count,
        )
        raise ValueError(
            f"Quantized model produced non-finite values: "
            f"nan_count={nan_count}, inf_count={inf_count}."
        )

    logger.info(
        "Quantization metrics: fp32_size=%.2f MB | int8_size=%.2f MB | "
        "compression_ratio=%.2fx | size_reduction=%.2f%% | input_shape=%s | "
        "output_shape=%s | all_finite=%s",
        fp32_size_mb,
        int8_size_mb,
        compression_ratio,
        size_reduction_pct,
        input_shape,
        actual_output_shape,
        all_finite,
    )

    return QuantizationVerificationResult(
        fp32_path=target_fp32,
        int8_path=target_int8,
        fp32_size_mb=fp32_size_mb,
        int8_size_mb=int8_size_mb,
        compression_ratio=compression_ratio,
        size_reduction_pct=size_reduction_pct,
        input_shape=input_shape,
        output_shape=actual_output_shape,
        expected_output_shape=expected_output_shape,
        all_finite=all_finite,
        passed=True,
    )


def main() -> None:
    """Quantize YOLOv8n FP32 ONNX to INT8 and validate CPU inference."""
    try:
        config = get_config()
        logger.info(
            "Starting ONNX INT8 quantization pipeline for '%s' (v%s).",
            config.project.name,
            config.project.version,
        )
        int8_path = quantize_onnx_to_int8(config)
        result = verify_quantized_model(config, int8_path=int8_path)
        logger.info(
            "Summary | artifact='%s' | fp32=%.2f MB | int8=%.2f MB | "
            "compression=%.2fx | reduction=%.2f%% | input=%s | output=%s | "
            "all_finite=%s | status=PASSED",
            result.int8_path,
            result.fp32_size_mb,
            result.int8_size_mb,
            result.compression_ratio,
            result.size_reduction_pct,
            result.input_shape,
            result.output_shape,
            result.all_finite,
        )
    except Exception:
        logger.exception("ONNX INT8 quantization and verification failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
