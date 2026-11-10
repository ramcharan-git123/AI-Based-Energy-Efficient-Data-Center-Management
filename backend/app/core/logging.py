"""Structured Logging Configuration.

Provides standardized logging across console and persistent file sinks
with proper exception tracing and contextual formatting.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from backend.app.core.config import WORKSPACE_ROOT, settings


def setup_logging(
    level: str | None = None,
    log_to_file: bool | None = None,
    log_dir_name: str | None = None,
) -> logging.Logger:
    """Initialize root and application loggers."""
    log_level_str = level or settings.logging.level
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    log_format = settings.logging.format
    date_format = "%Y-%m-%d %H:%M:%S"

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Avoid adding duplicate handlers on multiple setup calls
    if not root_logger.handlers:
        formatter = logging.Formatter(fmt=log_format, datefmt=date_format)

        # 1. Console Stream Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # 2. File Handler (Optional / Configured)
        should_file_log = settings.logging.file_logging if log_to_file is None else log_to_file
        if should_file_log:
            log_dir = WORKSPACE_ROOT / (log_dir_name or settings.logging.log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "app.log"

            file_handler = RotatingFileHandler(
                filename=log_file,
                maxBytes=10 * 1024 * 1024,  # 10 MB per log file
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

    return logging.getLogger("ai_datacenter")


def get_logger(name: str) -> logging.Logger:
    """Retrieve a named child logger under the application namespace."""
    return logging.getLogger(f"ai_datacenter.{name}")


# Default logger initialization
logger = setup_logging()
