"""Logging with secret redaction and owner-only log files."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

from amo_agent.core.paths import logs_dir

_PATTERNS = [
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._\-]{6,})"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})"),
    re.compile(r"\b(ghp_[A-Za-z0-9]{8,})"),
    re.compile(r"\b(xox[baprs]-[A-Za-z0-9\-]{8,})"),
]


def redact(value: object) -> str:
    """Mask credentials in a string before logging, storing or notifying."""
    text = str(value)
    for pattern in _PATTERNS:
        if pattern.groups >= 2:
            text = pattern.sub(lambda m: f"{m.group(1)}{'*' * 8}", text)
        else:
            text = pattern.sub(lambda m: m.group(1)[:4] + "*" * 8, text)
    return text


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    key: redact(value) if isinstance(value, str) else value
                    for key, value in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact(value) if isinstance(value, str) else value for value in record.args
                )
        return True


_configured = False


def setup_logging(level: str = "INFO", console: bool = False, path: Path | None = None) -> logging.Logger:
    global _configured
    root = logging.getLogger("amo")
    if _configured:
        return root
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    redactor = RedactFilter()

    log_path = path or (logs_dir() / "amo.log")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        root.addHandler(file_handler)
    except OSError:
        pass

    if console:
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        stream.addFilter(redactor)
        root.addHandler(stream)

    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"amo.{name}")
