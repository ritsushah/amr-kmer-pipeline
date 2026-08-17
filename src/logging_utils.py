"""Structured logging helpers shared across pipeline modules."""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class UTCFormatter(logging.Formatter):
    """Format timestamps in UTC ISO-8601."""

    converter = time.gmtime


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once with a UTC stderr handler."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)
    if root.handlers:
        for handler in root.handlers:
            handler.setLevel(numeric_level)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(numeric_level)
    handler.setFormatter(UTCFormatter(LOG_FORMAT, DATE_FORMAT))
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)


def log_event(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    """Log ``message`` plus structured ``key=value`` fields."""
    if fields:
        serialized = " ".join(f"{key}={_format_field(value)}" for key, value in fields.items())
        logger.log(level, "%s | %s", message, serialized)
        return
    logger.log(level, "%s", message)


def _format_field(value: Any) -> str:
    if isinstance(value, str):
        if any(char.isspace() for char in value):
            return repr(value)
        return value
    return repr(value)
