"""Typed YAML configuration loader with cross-platform path resolution."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Final[Path] = PROJECT_ROOT / "configs" / "config.yaml"
CONFIG_ENV_VAR: Final[str] = "VISION_CONFIG_PATH"

BackendType = Literal[
    "pytorch",
    "onnx_fp32",
    "onnx_int8",
    "tensorrt_fp32",
    "tensorrt_fp16",
    "tensorrt_int8",
]


def _resolve_project_path(
    raw_path: str | Path,
    base_dir: Path = PROJECT_ROOT,
) -> Path:
    """Resolve a path relative to the project root across Windows and Linux.

    Normalizes backslash separators in string inputs so Windows-authored YAML
    paths resolve cleanly on POSIX hosts (Colab / Hugging Face Spaces) and
    vice versa.

    Args:
        raw_path: Relative or absolute filesystem path.
        base_dir: Base directory used when ``raw_path`` is relative.

    Returns:
        Absolute, normalized ``Path`` instance.
    """
    if isinstance(raw_path, str):
        normalized = raw_path.strip().replace("\\", "/")
        candidate = Path(normalized).expanduser()
    else:
        candidate = raw_path.expanduser()

    if candidate.is_absolute():
        return candidate.resolve()
    return (base_dir / candidate).resolve()


class ProjectConfig(BaseModel):
    """Project metadata configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1, description="Project package name.")
    version: str = Field(..., min_length=1, description="Semantic version string.")


class ModelConfig(BaseModel):
    """Model architecture and post-processing hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    architecture: str = Field(..., min_length=1, description="Model architecture tag.")
    input_size: tuple[int, int] = Field(
        ..., description="Model input resolution as (height, width)."
    )
    confidence_threshold: float = Field(
        ..., gt=0.0, le=1.0, description="Minimum detection confidence threshold."
    )
    iou_threshold: float = Field(
        ..., gt=0.0, le=1.0, description="NMS Intersection-over-Union threshold."
    )
    num_classes: int = Field(..., gt=0, description="Number of target classes.")

    @field_validator("input_size")
    @classmethod
    def validate_input_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        """Ensure input height and width are strictly positive integers."""
        height, width = value
        if height <= 0 or width <= 0:
            raise ValueError(
                f"input_size dimensions must be positive integers, got {value}."
            )
        return (height, width)


class PathsConfig(BaseModel):
    """Resolved filesystem paths for weights, exported models, and reports."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pytorch_weights: Path
    onnx_fp32_path: Path
    onnx_int8_path: Path
    benchmark_report_path: Path

    @field_validator(
        "pytorch_weights",
        "onnx_fp32_path",
        "onnx_int8_path",
        "benchmark_report_path",
        mode="before",
    )
    @classmethod
    def resolve_path_field(cls, value: Any, info: ValidationInfo) -> Path:
        """Resolve string or Path entries relative to the configured base dir."""
        if not isinstance(value, (str, Path)):
            raise TypeError(
                f"Expected str or Path for '{info.field_name}', "
                f"got {type(value).__name__}."
            )
        base_dir: Path = PROJECT_ROOT
        if info.context and "base_dir" in info.context:
            base_dir = Path(info.context["base_dir"])
        return _resolve_project_path(value, base_dir=base_dir)


class RuntimeConfig(BaseModel):
    """Runtime execution and benchmarking settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_backend: BackendType = Field(
        default="onnx_fp32",
        description="Default inference backend identifier.",
    )
    warmup_runs: int = Field(
        ..., ge=0, description="Number of untimed warmup iterations."
    )
    benchmark_runs: int = Field(
        ..., gt=0, description="Number of timed benchmark iterations."
    )


class AppConfig(BaseModel):
    """Root application configuration schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project: ProjectConfig
    model: ModelConfig
    paths: PathsConfig
    runtime: RuntimeConfig

    def get_active_model_path(self) -> Path:
        """Return the resolved model artifact path for ``runtime.active_backend``.

        Raises:
            ValueError: If ``active_backend`` refers to a TensorRT engine not
                mapped in the CPU ``paths`` configuration.
        """
        backend_path_map: dict[str, Path] = {
            "pytorch": self.paths.pytorch_weights,
            "onnx_fp32": self.paths.onnx_fp32_path,
            "onnx_int8": self.paths.onnx_int8_path,
        }
        model_path = backend_path_map.get(self.runtime.active_backend)
        if model_path is None:
            raise ValueError(
                f"Backend '{self.runtime.active_backend}' does not have a "
                "model path configured in CPU PathsConfig."
            )
        return model_path


def _resolve_config_file(config_path: str | Path | None) -> Path:
    """Determine the absolute path to the YAML configuration file."""
    raw_target: str | Path | None = config_path or os.getenv(CONFIG_ENV_VAR)
    if raw_target is None:
        return DEFAULT_CONFIG_PATH.resolve()

    normalized = (
        Path(raw_target.strip().replace("\\", "/")).expanduser()
        if isinstance(raw_target, str)
        else raw_target.expanduser()
    )
    if normalized.is_absolute():
        return normalized.resolve()

    cwd_candidate = (Path.cwd() / normalized).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (PROJECT_ROOT / normalized).resolve()


@lru_cache(maxsize=8)
def _load_config_from_file(
    resolved_config_path: Path,
    resolved_base_dir: Path,
) -> AppConfig:
    """Read, parse, and validate a YAML config file with caching."""
    if not resolved_config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {resolved_config_path}"
        )

    with resolved_config_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)

    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Expected a YAML mapping at the root of {resolved_config_path}, "
            f"got {type(raw_data).__name__}."
        )

    return AppConfig.model_validate(
        raw_data,
        context={"base_dir": resolved_base_dir},
    )


def get_config(
    config_path: str | Path | None = None,
    base_dir: Path | None = None,
) -> AppConfig:
    """Load and validate the application configuration.

    Resolution priority for the YAML file path:
        1. Explicit ``config_path`` argument.
        2. ``VISION_CONFIG_PATH`` environment variable.
        3. ``<PROJECT_ROOT>/configs/config.yaml``.

    Args:
        config_path: Optional path to a YAML configuration file.
        base_dir: Optional base directory for resolving relative artifact paths.
            Defaults to ``PROJECT_ROOT``.

    Returns:
        Validated, immutable ``AppConfig`` instance.
    """
    resolved_config_path = _resolve_config_file(config_path)
    resolved_base_dir = (
        base_dir.expanduser().resolve() if base_dir is not None else PROJECT_ROOT
    )
    return _load_config_from_file(resolved_config_path, resolved_base_dir)


def clear_config_cache() -> None:
    """Clear the cached configuration instances (useful in test isolation)."""
    _load_config_from_file.cache_clear()
