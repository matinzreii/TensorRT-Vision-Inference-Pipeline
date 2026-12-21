"""PyTorch-to-ONNX (FP32) export and numerical parity verification utilities."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from src.utils.config_loader import AppConfig, get_config
from src.utils.logger import get_logger

DEFAULT_ONNX_OPSET: Final[int] = 17
DEFAULT_PARITY_ATOL: Final[float] = 1e-2
DEFAULT_PARITY_SEED: Final[int] = 42

logger = get_logger(__name__)


@dataclass(frozen=True)
class ParityVerificationResult:
    """Numerical parity verification summary for an exported ONNX model."""

    onnx_path: Path
    model_size_mb: float
    input_shape: tuple[int, int, int, int]
    pytorch_output_shape: tuple[int, ...]
    onnx_output_shape: tuple[int, ...]
    max_abs_diff: float
    mean_abs_diff: float
    tolerance: float
    passed: bool


def _extract_primary_output(raw_output: object) -> np.ndarray:
    """Extract the primary prediction tensor from a YOLO forward pass.

    Ultralytics ``DetectionModel.forward()`` in eval mode returns a
    ``(predictions, feature_maps)`` tuple where the first element matches the
    exported ONNX ``output0`` tensor.

    Args:
        raw_output: Return value from the PyTorch model forward call.

    Returns:
        NumPy ``float32`` array containing the primary predictions.

    Raises:
        TypeError: If the extracted output is not a ``torch.Tensor``.
    """
    primary = raw_output[0] if isinstance(raw_output, (tuple, list)) else raw_output
    if not isinstance(primary, torch.Tensor):
        raise TypeError(
            "Expected torch.Tensor as primary PyTorch output, "
            f"got {type(primary).__name__}."
        )
    return primary.detach().cpu().numpy().astype(np.float32, copy=False)


def _load_yolo_model(weights_path: Path, architecture: str) -> YOLO:
    """Load a YOLO model from disk, downloading weights into place if missing.

    Args:
        weights_path: Target filesystem path for the PyTorch checkpoint.
        architecture: Architecture identifier (e.g., ``"yolov8n"``) used as a
            fallback filename if Ultralytics downloads into the working dir.

    Returns:
        Loaded ``ultralytics.YOLO`` model instance.

    Raises:
        FileNotFoundError: If the weights cannot be located after loading.
    """
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if weights_path.exists():
        logger.info("Loading existing PyTorch weights from '%s'.", weights_path)
    else:
        logger.info(
            "PyTorch weights not found at '%s'; downloading via Ultralytics.",
            weights_path,
        )

    model = YOLO(str(weights_path))

    if not weights_path.exists():
        fallback_path = Path(f"{architecture}.pt").resolve()
        if fallback_path.exists():
            shutil.move(str(fallback_path), str(weights_path))
            logger.info("Moved downloaded weights to '%s'.", weights_path)
        else:
            raise FileNotFoundError(
                f"Expected PyTorch weights at '{weights_path}' after download, "
                "but file was not found."
            )

    return model


def export_yolov8_to_onnx(
    config: AppConfig | None = None,
    *,
    opset: int = DEFAULT_ONNX_OPSET,
    simplify: bool = True,
    dynamic: bool = False,
) -> Path:
    """Export a YOLOv8 PyTorch model to a static FP32 ONNX artifact.

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        opset: Target ONNX opset version.
        simplify: Whether to simplify the exported graph via Ultralytics/onnxslim.
        dynamic: Whether to export dynamic input/output axes.

    Returns:
        Resolved path to the exported ONNX FP32 model file.

    Raises:
        FileNotFoundError: If PyTorch weights cannot be resolved or downloaded.
        RuntimeError: If Ultralytics fails to produce the ONNX artifact.
    """
    cfg = config or get_config()
    weights_path = cfg.paths.pytorch_weights
    target_onnx_path = cfg.paths.onnx_fp32_path
    input_size = list(cfg.model.input_size)

    target_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = _load_yolo_model(weights_path, cfg.model.architecture)

    logger.info(
        "Exporting '%s' to ONNX (opset=%d, imgsz=%s, simplify=%s, dynamic=%s).",
        cfg.model.architecture,
        opset,
        input_size,
        simplify,
        dynamic,
    )
    exported_file = model.export(
        format="onnx",
        opset=opset,
        imgsz=input_size,
        simplify=simplify,
        dynamic=dynamic,
        device="cpu",
    )

    if not exported_file:
        raise RuntimeError("Ultralytics export returned an empty output path.")

    exported_path = Path(exported_file).resolve()
    if not exported_path.exists():
        raise RuntimeError(
            f"Export reported success, but artifact is missing: '{exported_path}'."
        )

    resolved_target = target_onnx_path.resolve()
    if exported_path != resolved_target:
        resolved_target.unlink(missing_ok=True)
        shutil.move(str(exported_path), str(resolved_target))

    size_mb = resolved_target.stat().st_size / (1024 * 1024)
    logger.info(
        "ONNX FP32 export complete: path='%s', size=%.2f MB.",
        resolved_target,
        size_mb,
    )
    return resolved_target


def verify_onnx_export(
    config: AppConfig | None = None,
    *,
    onnx_path: Path | None = None,
    weights_path: Path | None = None,
    atol: float = DEFAULT_PARITY_ATOL,
    seed: int = DEFAULT_PARITY_SEED,
) -> ParityVerificationResult:
    """Validate ONNX graph integrity and numerical parity against PyTorch.

    Checks the exported graph with ``onnx.checker.check_model`` and compares
    raw outputs on a deterministic ``(1, 3, H, W)`` float32 tensor between
    PyTorch (CPU) and ONNX Runtime (``CPUExecutionProvider``).

    Args:
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        onnx_path: Optional override path to the exported ONNX file.
        weights_path: Optional override path to the reference PyTorch weights.
        atol: Maximum allowed absolute difference between raw outputs.
        seed: Random seed for generating the deterministic input tensor.

    Returns:
        ``ParityVerificationResult`` containing shapes, error metrics, and status.

    Raises:
        FileNotFoundError: If either the ONNX file or PyTorch weights are missing.
        ValueError: If output shapes differ or ``max_abs_diff`` exceeds ``atol``.
    """
    cfg = config or get_config()
    target_onnx_path = (onnx_path or cfg.paths.onnx_fp32_path).resolve()
    target_weights_path = (weights_path or cfg.paths.pytorch_weights).resolve()

    if not target_onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: '{target_onnx_path}'.")
    if not target_weights_path.exists():
        raise FileNotFoundError(f"PyTorch weights not found: '{target_weights_path}'.")

    logger.info("Validating ONNX graph structure for '%s'.", target_onnx_path)
    onnx_model = onnx.load(str(target_onnx_path))
    onnx.checker.check_model(onnx_model)
    model_size_mb = target_onnx_path.stat().st_size / (1024 * 1024)
    logger.info(
        "ONNX graph check passed: size=%.2f MB, opset=%s.",
        model_size_mb,
        [opset.version for opset in onnx_model.opset_import],
    )

    height, width = cfg.model.input_size
    input_shape = (1, 3, height, width)
    rng = np.random.default_rng(seed)
    dummy_np = rng.random(input_shape, dtype=np.float32)
    dummy_torch = torch.from_numpy(dummy_np)

    logger.info(
        "Running parity check on deterministic input shape=%s (seed=%d).",
        input_shape,
        seed,
    )
    yolo_model = YOLO(str(target_weights_path))
    pt_module = yolo_model.model.to("cpu").float().eval()
    with torch.inference_mode():
        raw_pt_output = pt_module(dummy_torch)
    pt_output = _extract_primary_output(raw_pt_output)

    session = ort.InferenceSession(
        str(target_onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ort_raw = session.run([output_name], {input_name: dummy_np})[0]
    ort_output = np.asarray(ort_raw, dtype=np.float32)

    if pt_output.shape != ort_output.shape:
        logger.error(
            "Output shape mismatch: PyTorch=%s vs ONNX=%s.",
            pt_output.shape,
            ort_output.shape,
        )
        raise ValueError(
            f"Output shape mismatch between PyTorch {pt_output.shape} "
            f"and ONNX Runtime {ort_output.shape}."
        )

    abs_diff = np.abs(pt_output - ort_output)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    passed = max_abs_diff <= atol

    logger.info(
        "Parity metrics: size=%.2f MB | input_shape=%s | output_shape=%s | "
        "max_abs_diff=%.6e | mean_abs_diff=%.6e | tolerance=%.6e | passed=%s",
        model_size_mb,
        input_shape,
        pt_output.shape,
        max_abs_diff,
        mean_abs_diff,
        atol,
        passed,
    )

    if not passed:
        raise ValueError(
            f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6e} "
            f"exceeds tolerance={atol:.6e}."
        )

    return ParityVerificationResult(
        onnx_path=target_onnx_path,
        model_size_mb=model_size_mb,
        input_shape=input_shape,
        pytorch_output_shape=tuple(pt_output.shape),
        onnx_output_shape=tuple(ort_output.shape),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        tolerance=atol,
        passed=passed,
    )


def main() -> None:
    """Export YOLOv8n to FP32 ONNX and run numerical parity verification."""
    try:
        config = get_config()
        logger.info(
            "Starting ONNX FP32 export pipeline for '%s' (v%s).",
            config.project.name,
            config.project.version,
        )
        onnx_path = export_yolov8_to_onnx(config)
        result = verify_onnx_export(config, onnx_path=onnx_path)
        logger.info(
            "Summary | artifact='%s' | size=%.2f MB | input=%s | output=%s | "
            "max_abs_diff=%.6e | mean_abs_diff=%.6e | status=PASSED",
            result.onnx_path,
            result.model_size_mb,
            result.input_shape,
            result.onnx_output_shape,
            result.max_abs_diff,
            result.mean_abs_diff,
        )
    except Exception:
        logger.exception("ONNX FP32 export and verification pipeline failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
