"""Structured console and rotating file logger utilities."""

from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Final

from src.utils.config_loader import PROJECT_ROOT

DEFAULT_LOG_FILE: Final[Path] = PROJECT_ROOT / "logs" / "app.log"
LOG_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"
)
LOG_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
DEFAULT_MAX_BYTES: Final[int] = 5 * 1024 * 1024  # 5 MB
DEFAULT_BACKUP_COUNT: Final[int] = 3

_HANDLER_LOCK: Final[threading.Lock] = threading.Lock()
_FILE_HANDLERS: dict[Path, RotatingFileHandler] = {}


def _resolve_log_level(level: int | str | None) -> int | str:
    """Resolve the effective logging level from argument or environment."""
    if level is not None:
        return level.upper() if isinstance(level, str) else level
    return os.getenv("LOG_LEVEL", "INFO").upper()


def _get_or_create_file_handler(
    resolved_log_file: Path,
    formatter: logging.Formatter,
) -> RotatingFileHandler | None:
    """Return a shared ``RotatingFileHandler`` for ``resolved_log_file``.

    Sharing a single handler instance per target file prevents concurrent
    rollover ``PermissionError`` (``[WinError 32]``) on Windows when multiple
    module loggers write to ``logs/app.log``.

    Falls back to ``None`` if the filesystem is read-only or inaccessible.
    """
    with _HANDLER_LOCK:
        existing = _FILE_HANDLERS.get(resolved_log_file)
        if existing is not None:
            return existing

        try:
            resolved_log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                filename=resolved_log_file,
                maxBytes=DEFAULT_MAX_BYTES,
                backupCount=DEFAULT_BACKUP_COUNT,
                encoding="utf-8",
            )
            handler.setFormatter(formatter)
        except OSError as exc:
            sys.stderr.write(
                f"WARNING | src.utils.logger | Failed to initialize file log "
                f"handler at '{resolved_log_file}': {exc}. "
                "Continuing with console logging only.\n"
            )
            return None

        _FILE_HANDLERS[resolved_log_file] = handler
        return handler


def _has_console_handler(logger: logging.Logger) -> bool:
    """Check whether a non-file stdout/stderr stream handler is attached."""
    return any(
        isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )


def get_logger(
    name: str,
    level: int | str | None = None,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure and return a structured console and rotating file logger.

    Repeated calls with the same ``name`` (e.g., across Streamlit reruns or
    FastAPI worker reloads) will not attach duplicate handlers.

    Args:
        name: Logger namespace, typically ``__name__``.
        level: Optional logging level override (e.g., ``"DEBUG"`` or
            ``logging.INFO``). Defaults to ``LOG_LEVEL`` env var or ``"INFO"``.
        log_file: Optional path to the rotating log file. Defaults to
            ``<PROJECT_ROOT>/logs/app.log``.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(_resolve_log_level(level))
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    if not _has_console_handler(logger):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    target_log_file = (
        Path(log_file).expanduser().resolve()
        if log_file is not None
        else DEFAULT_LOG_FILE.resolve()
    )
    file_handler = _get_or_create_file_handler(target_log_file, formatter)
    if file_handler is not None and file_handler not in logger.handlers:
        logger.addHandler(file_handler)

    return logger
