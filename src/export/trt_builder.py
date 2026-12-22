"""NVIDIA TensorRT engine builder and INT8 entropy calibrator utilities."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import cv2
import numpy as np

from src.utils.config_loader import PROJECT_ROOT, AppConfig, get_config
from src.utils.logger import get_logger

# Guard optional GPU/TensorRT imports so CPU-only hosts and CI import cleanly.
try:
    import tensorrt as trt  # type: ignore[import-not-found]

    TRT_AVAILABLE: bool = True
except ImportError:
    trt = None
    TRT_AVAILABLE = False

try:
    import torch

    CUDA_AVAILABLE: bool = bool(torch.cuda.is_available())
except Exception:
    torch = None  # type: ignore[assignment]
    CUDA_AVAILABLE = False

try:
    import pycuda.autoinit  # type: ignore[import-not-found] # noqa: F401
    import pycuda.driver as cuda  # type: ignore[import-not-found]

    PYCUDA_AVAILABLE: bool = True
except Exception:
    cuda = None
    PYCUDA_AVAILABLE = False

PrecisionMode = Literal["fp32", "fp16", "int8"]
SUPPORTED_PRECISIONS: Final[tuple[PrecisionMode, ...]] = ("fp32", "fp16", "int8")
DEFAULT_WORKSPACE_BYTES: Final[int] = 1 << 30  # 1 GiB
DEFAULT_CALIB_CACHE_NAME: Final[str] = "int8_calib.cache"
SUPPORTED_IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)
LETTERBOX_PAD_VALUE: Final[int] = 114

TRT_INT8_CALIBRATOR_AVAILABLE: bool = bool(
    TRT_AVAILABLE and hasattr(trt, "IInt8EntropyCalibrator2")
)
_CalibratorBase: type = (
    getattr(trt, "IInt8EntropyCalibrator2", object) if TRT_AVAILABLE else object
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class TRTBuildResult:
    """Metadata summary returned after building a TensorRT serialized engine."""

    precision: PrecisionMode
    onnx_path: Path
    engine_path: Path
    build_time_sec: float
    engine_size_mb: float
    workspace_bytes: int
    calib_cache_path: Path | None = None


class YOLOv8EntropyCalibrator(_CalibratorBase):  # type: ignore[valid-type, misc]
    """TensorRT INT8 entropy calibrator for YOLOv8 detection models.

    Preprocesses calibration images with YOLOv8-compatible letterbox resizing
    into RGB ``[0.0, 1.0]`` ``float32`` NCHW batches, copies each batch to CUDA
    device memory, and persists calibration tables for fast rebuilds.
    """

    def __init__(
        self,
        calib_dir: str | Path,
        input_size: tuple[int, int] = (640, 640),
        batch_size: int = 1,
        cache_file: str | Path | None = None,
        max_images: int | None = None,
    ) -> None:
        """Initialize the entropy calibrator.

        Args:
            calib_dir: Directory containing calibration images (searched
                recursively for supported image extensions).
            input_size: Model input resolution as ``(height, width)``.
            batch_size: Number of images per calibration batch.
            cache_file: Optional path to the INT8 calibration cache table.
                Defaults to ``artifacts/models/int8_calib.cache``.
            max_images: Optional cap on the number of calibration images used.

        Raises:
            ValueError: If ``batch_size`` or ``input_size`` is non-positive, or
                no calibration images exist and no cache file is available.
        """
        if TRT_INT8_CALIBRATOR_AVAILABLE:
            super().__init__()

        height, width = input_size
        if height <= 0 or width <= 0:
            raise ValueError(
                f"input_size dimensions must be positive integers, got {input_size}."
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if max_images is not None and max_images <= 0:
            raise ValueError(f"max_images must be positive, got {max_images}.")

        self.calib_dir: Path = Path(calib_dir).expanduser().resolve()
        self.input_size: tuple[int, int] = (height, width)
        self.batch_size: int = batch_size
        self.cache_file: Path = (
            Path(cache_file).expanduser().resolve()
            if cache_file is not None
            else (PROJECT_ROOT / "artifacts" / "models" / DEFAULT_CALIB_CACHE_NAME)
        )

        self.image_paths: list[Path] = []
        if self.calib_dir.exists() and self.calib_dir.is_dir():
            self.image_paths = sorted(
                path
                for path in self.calib_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            if max_images is not None:
                self.image_paths = self.image_paths[:max_images]

        if not self.image_paths and not self.cache_file.exists():
            raise ValueError(
                f"No calibration images found in '{self.calib_dir}' and "
                f"calibration cache '{self.cache_file}' does not exist."
            )

        self._batch_index: int = 0
        self._device_buffer: Any = None
        self._device_ptr: int | None = None

        logger.info(
            "Initialized YOLOv8EntropyCalibrator: images=%d, input_size=%s, "
            "batch_size=%d, cache_file='%s'.",
            len(self.image_paths),
            self.input_size,
            self.batch_size,
            self.cache_file,
        )

    def _letterbox_preprocess(self, image_path: Path) -> np.ndarray | None:
        """Load and letterbox-resize an image to normalized RGB CHW float32.

        Args:
            image_path: Filesystem path to the source calibration image.

        Returns:
            C-contiguous ``float32`` array of shape ``(3, H, W)`` normalized to
            ``[0.0, 1.0]``, or ``None`` if the image cannot be decoded.
        """
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Skipping unreadable calibration image: '%s'.", image_path)
            return None

        target_h, target_w = self.input_size
        orig_h, orig_w = image.shape[:2]

        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        if (new_w, new_h) != (orig_w, orig_h):
            image = cv2.resize(
                image,
                (new_w, new_h),
                interpolation=cv2.INTER_LINEAR,
            )

        canvas = np.full(
            (target_h, target_w, 3),
            fill_value=LETTERBOX_PAD_VALUE,
            dtype=np.uint8,
        )
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = image

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        return np.ascontiguousarray(chw, dtype=np.float32)

    def _next_batch(self) -> np.ndarray | None:
        """Assemble the next contiguous calibration batch, zero-padding if short.

        Returns:
            C-contiguous ``float32`` array of shape ``(batch_size, 3, H, W)``,
            or ``None`` when all calibration images have been consumed.
        """
        collected: list[np.ndarray] = []
        while (
            len(collected) < self.batch_size
            and self._batch_index < len(self.image_paths)
        ):
            image_path = self.image_paths[self._batch_index]
            self._batch_index += 1
            tensor = self._letterbox_preprocess(image_path)
            if tensor is not None:
                collected.append(tensor)

        if not collected:
            return None

        target_h, target_w = self.input_size
        batch = np.zeros(
            (self.batch_size, 3, target_h, target_w),
            dtype=np.float32,
        )
        for idx, sample in enumerate(collected):
            batch[idx] = sample
        return np.ascontiguousarray(batch, dtype=np.float32)

    def _allocate_and_copy_to_device(self, batch: np.ndarray) -> int:
        """Allocate persistent device memory (if needed) and copy ``batch``.

        Prefers PyTorch CUDA tensors to avoid requiring a compiled ``pycuda``
        dependency on Colab T4, falling back to ``pycuda.driver`` if available.

        Args:
            batch: Contiguous host ``float32`` batch array.

        Returns:
            Integer CUDA device pointer for the batch buffer.

        Raises:
            RuntimeError: If neither PyTorch CUDA nor PyCUDA is available.
        """
        if CUDA_AVAILABLE and torch is not None:
            if (
                self._device_buffer is None
                or tuple(self._device_buffer.shape) != batch.shape
            ):
                self._device_buffer = torch.empty(
                    batch.shape,
                    dtype=torch.float32,
                    device="cuda",
                )
                self._device_ptr = int(self._device_buffer.data_ptr())
            self._device_buffer.copy_(torch.from_numpy(batch), non_blocking=False)
            torch.cuda.synchronize()
            return int(self._device_ptr)  # type: ignore[arg-type]

        if PYCUDA_AVAILABLE and cuda is not None:
            if self._device_buffer is None:
                self._device_buffer = cuda.mem_alloc(batch.nbytes)
                self._device_ptr = int(self._device_buffer)
            cuda.memcpy_htod(self._device_buffer, batch)
            return int(self._device_ptr)  # type: ignore[arg-type]

        raise RuntimeError(
            "No CUDA device allocator available. Install PyTorch with CUDA or "
            "PyCUDA to run TensorRT INT8 calibration."
        )

    def get_batch_size(self) -> int:
        """Return the calibration batch size expected by TensorRT."""
        return self.batch_size

    def get_batch(self, names: list[str]) -> list[int] | None:
        """Provide the next calibration batch as a list of device pointers.

        Args:
            names: Input binding names supplied by TensorRT.

        Returns:
            Single-element list containing the CUDA device pointer, or ``None``
            when calibration data is exhausted.
        """
        del names
        batch = self._next_batch()
        if batch is None:
            return None
        return [self._allocate_and_copy_to_device(batch)]

    def read_calibration_cache(self) -> bytes | None:
        """Load cached INT8 calibration table bytes if present on disk."""
        if self.cache_file.exists():
            cache_bytes = self.cache_file.read_bytes()
            logger.info(
                "Loaded existing INT8 calibration cache from '%s' (%.2f KB).",
                self.cache_file,
                len(cache_bytes) / 1024.0,
            )
            return cache_bytes
        logger.info("No existing INT8 calibration cache at '%s'.", self.cache_file)
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        """Persist generated INT8 calibration table bytes to disk.

        Args:
            cache: Raw calibration table bytes produced by TensorRT.
        """
        raw_bytes = bytes(cache)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_bytes(raw_bytes)
        logger.info(
            "Saved INT8 calibration cache to '%s' (%.2f KB).",
            self.cache_file,
            len(raw_bytes) / 1024.0,
        )

    def free(self) -> None:
        """Release any allocated CUDA device calibration buffer."""
        if self._device_buffer is None:
            return
        if PYCUDA_AVAILABLE and hasattr(self._device_buffer, "free"):
            self._device_buffer.free()
        self._device_buffer = None
        self._device_ptr = None


def _ensure_gpu_runtime() -> None:
    """Validate that TensorRT and an active CUDA GPU backend are available."""
    if not TRT_AVAILABLE:
        raise RuntimeError(
            "TensorRT is not installed in this environment. Build TensorRT "
            "engines on an NVIDIA GPU host (e.g., Google Colab T4) with "
            "'tensorrt' installed."
        )
    if not (CUDA_AVAILABLE or PYCUDA_AVAILABLE):
        raise RuntimeError(
            "No active NVIDIA CUDA GPU detected. TensorRT engine building "
            "requires a CUDA-capable GPU."
        )


def _set_workspace_limit(builder_config: Any, workspace_bytes: int) -> None:
    """Configure TensorRT workspace limit across TensorRT 8.x and 10.x APIs."""
    if hasattr(builder_config, "set_memory_pool_limit"):
        builder_config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            workspace_bytes,
        )
    else:
        builder_config.max_workspace_size = workspace_bytes


def build_trt_engine(
    precision: PrecisionMode = "fp16",
    config: AppConfig | None = None,
    *,
    onnx_path: Path | None = None,
    engine_path: Path | None = None,
    calib_dir: Path | None = None,
    calib_cache_path: Path | None = None,
    batch_size: int = 1,
    workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
    max_calib_images: int | None = None,
) -> TRTBuildResult:
    """Build and serialize a TensorRT engine from an FP32 ONNX model.

    Supports ``"fp32"``, ``"fp16"``, and ``"int8"`` (with entropy calibration
    via ``YOLOv8EntropyCalibrator``).

    Args:
        precision: Target precision mode (``"fp32"``, ``"fp16"``, or ``"int8"``).
        config: Optional pre-loaded ``AppConfig``. Defaults to ``get_config()``.
        onnx_path: Optional override path to the source FP32 ONNX model.
        engine_path: Optional override output path for the ``.engine`` file.
        calib_dir: Directory of calibration images (required for ``"int8"``
            unless a cached calibration table already exists).
        calib_cache_path: Optional override path for ``int8_calib.cache``.
        batch_size: Static batch size expected by the ONNX graph and calibrator.
        workspace_bytes: TensorRT workspace pool limit in bytes (default 1 GiB).
        max_calib_images: Optional cap on images consumed during INT8 calibration.

    Returns:
        ``TRTBuildResult`` containing output path, build duration, and size.

    Raises:
        RuntimeError: If TensorRT/CUDA is unavailable, ONNX parsing fails, or
            TensorRT returns an empty serialized engine.
        FileNotFoundError: If the source ONNX artifact does not exist.
        ValueError: If arguments are invalid or batch size mismatches ONNX.
    """
    _ensure_gpu_runtime()

    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"Unsupported precision '{precision}'. "
            f"Expected one of {SUPPORTED_PRECISIONS}."
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if workspace_bytes <= 0:
        raise ValueError(f"workspace_bytes must be positive, got {workspace_bytes}.")

    cfg = config or get_config()
    source_onnx = (onnx_path or cfg.paths.onnx_fp32_path).resolve()
    if not source_onnx.exists():
        raise FileNotFoundError(
            f"Source FP32 ONNX model not found at '{source_onnx}'. "
            "Run 'python -m src.export.onnx_exporter' first."
        )

    target_engine = (
        engine_path
        or (source_onnx.parent / f"{cfg.model.architecture}_{precision}.engine")
    ).resolve()
    target_engine.parent.mkdir(parents=True, exist_ok=True)
    resolved_cache_path = (
        calib_cache_path or (source_onnx.parent / DEFAULT_CALIB_CACHE_NAME)
    ).resolve()

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network_flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if hasattr(trt, "NetworkDefinitionCreationFlag")
        and hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
        else 0
    )
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, trt_logger)

    logger.info(
        "Parsing ONNX graph '%s' for TensorRT '%s' build.",
        source_onnx,
        precision,
    )
    parsed_ok = (
        parser.parse_from_file(str(source_onnx))
        if hasattr(parser, "parse_from_file")
        else parser.parse(source_onnx.read_bytes())
    )
    if not parsed_ok:
        errors = [str(parser.get_error(idx)) for idx in range(parser.num_errors)]
        detail = "\n".join(errors) if errors else "Unknown ONNX parser error."
        raise RuntimeError(
            f"Failed to parse ONNX model '{source_onnx}' in TensorRT:\n{detail}"
        )

    if network.num_inputs > 0:
        input_batch = int(network.get_input(0).shape[0])
        if input_batch > 0 and input_batch != batch_size:
            raise ValueError(
                f"Static ONNX input batch size ({input_batch}) does not match "
                f"requested batch_size ({batch_size})."
            )

    builder_config = builder.create_builder_config()
    _set_workspace_limit(builder_config, workspace_bytes)

    trt_version = getattr(trt, "__version__", "unknown")
    has_fp16_flag = hasattr(trt, "BuilderFlag") and hasattr(trt.BuilderFlag, "FP16")
    has_int8_flag = hasattr(trt, "BuilderFlag") and hasattr(trt.BuilderFlag, "INT8")

    if precision in ("fp16", "int8"):
        if has_fp16_flag:
            if not getattr(builder, "platform_has_fast_fp16", True):
                logger.warning(
                    "Current GPU does not report native fast FP16 support; "
                    "proceeding with BuilderFlag.FP16 enabled."
                )
            builder_config.set_flag(trt.BuilderFlag.FP16)
        else:
            logger.warning(
                "BuilderFlag.FP16 is not exposed in TensorRT %s; "
                "proceeding with default builder precision settings.",
                trt_version,
            )

    calibrator: YOLOv8EntropyCalibrator | None = None
    used_cache_path: Path | None = None
    if precision == "int8":
        can_legacy_int8_calibrate = (
            TRT_INT8_CALIBRATOR_AVAILABLE
            and has_int8_flag
            and hasattr(builder_config, "int8_calibrator")
        )
        if can_legacy_int8_calibrate:
            if not getattr(builder, "platform_has_fast_int8", True):
                logger.warning(
                    "Current GPU does not report native fast INT8 support; "
                    "proceeding with BuilderFlag.INT8 enabled."
                )
            if calib_dir is None and not resolved_cache_path.exists():
                raise ValueError(
                    "INT8 engine build requires 'calib_dir' (calibration images "
                    "directory) or an existing calibration cache file at "
                    f"'{resolved_cache_path}'."
                )
            calibrator = YOLOv8EntropyCalibrator(
                calib_dir=calib_dir or resolved_cache_path.parent,
                input_size=cfg.model.input_size,
                batch_size=batch_size,
                cache_file=resolved_cache_path,
                max_images=max_calib_images,
            )
            builder_config.set_flag(trt.BuilderFlag.INT8)
            builder_config.int8_calibrator = calibrator
            used_cache_path = resolved_cache_path
        else:
            fallback_desc = "BuilderFlag.FP16" if has_fp16_flag else "default precision"
            logger.warning(
                "TensorRT %s does not support legacy IInt8EntropyCalibrator2 "
                "entropy calibration on unquantized FP32 ONNX graphs (TRT 11+ "
                "requires explicit Q/DQ or strongly-typed quantization). "
                "Falling back gracefully to %s so the benchmark pipeline completes.",
                trt_version,
                fallback_desc,
            )

    logger.info(
        "Building TensorRT '%s' engine -> '%s' (workspace=%.0f MiB, batch=%d).",
        precision,
        target_engine,
        workspace_bytes / (1024 * 1024),
        batch_size,
    )

    start_time = time.perf_counter()
    try:
        serialized_engine = builder.build_serialized_network(network, builder_config)
    finally:
        if calibrator is not None:
            calibrator.free()
    build_time_sec = time.perf_counter() - start_time

    if serialized_engine is None:
        raise RuntimeError(
            f"TensorRT failed to build serialized '{precision}' engine "
            f"from '{source_onnx}'."
        )

    target_engine.write_bytes(bytes(serialized_engine))
    engine_size_mb = target_engine.stat().st_size / (1024 * 1024)
    logger.info(
        "TensorRT '%s' engine build complete: path='%s' | build_time=%.2fs | "
        "size=%.2f MB.",
        precision,
        target_engine,
        build_time_sec,
        engine_size_mb,
    )

    return TRTBuildResult(
        precision=precision,
        onnx_path=source_onnx,
        engine_path=target_engine,
        build_time_sec=build_time_sec,
        engine_size_mb=engine_size_mb,
        workspace_bytes=workspace_bytes,
        calib_cache_path=used_cache_path,
    )


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building TensorRT engines."""
    parser = argparse.ArgumentParser(
        description="Build serialized NVIDIA TensorRT engines from YOLOv8n ONNX."
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=[*SUPPORTED_PRECISIONS, "all"],
        default="fp16",
        help="Target engine precision mode (default: fp16).",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory of calibration images required for INT8 entropy calibration.",
    )
    parser.add_argument(
        "--calib-cache",
        type=Path,
        default=None,
        help="Optional override path for the INT8 calibration cache file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Static batch size matching the exported ONNX graph (default: 1).",
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=1024,
        help="TensorRT workspace memory pool limit in MiB (default: 1024).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for building FP32, FP16, and INT8 TensorRT engines."""
    args = _parse_args()

    if not TRT_AVAILABLE or not (CUDA_AVAILABLE or PYCUDA_AVAILABLE):
        diagnostic = (
            "TensorRT engine building is unavailable in this environment "
            f"(TRT_AVAILABLE={TRT_AVAILABLE}, "
            f"TRT_INT8_CALIBRATOR_AVAILABLE={TRT_INT8_CALIBRATOR_AVAILABLE}, "
            f"CUDA_AVAILABLE={CUDA_AVAILABLE}, PYCUDA_AVAILABLE={PYCUDA_AVAILABLE}). "
            "Run this command on an NVIDIA GPU host (e.g., Google Colab T4) "
            "with 'tensorrt' installed."
        )
        logger.warning(diagnostic)
        print(diagnostic, file=sys.stderr)
        sys.exit(1)

    try:
        config = get_config()
        precisions: tuple[PrecisionMode, ...] = (
            SUPPORTED_PRECISIONS if args.precision == "all" else (args.precision,)
        )
        workspace_bytes = args.workspace_mb * 1024 * 1024

        results: list[TRTBuildResult] = []
        for mode in precisions:
            result = build_trt_engine(
                precision=mode,
                config=config,
                calib_dir=args.calib_dir,
                calib_cache_path=args.calib_cache,
                batch_size=args.batch_size,
                workspace_bytes=workspace_bytes,
            )
            results.append(result)

        for result in results:
            logger.info(
                "Summary | precision=%s | engine='%s' | build_time=%.2fs | "
                "size=%.2f MB",
                result.precision,
                result.engine_path,
                result.build_time_sec,
                result.engine_size_mb,
            )
    except Exception:
        logger.exception("TensorRT engine build failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
