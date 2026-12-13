"""Filesystem locations and secure file helpers.

Source code lives in the project checkout; private runtime data (databases,
memories, logs, exports) lives outside the source tree by default and can be
redirected with ``AMO_DATA_DIR`` / ``AMO_CONFIG_DIR`` / ``AMO_CONFIG``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

APP_NAME = "amo-agent-gr"


def _expand(value: str) -> Path:
    return Path(value).expanduser()


def data_dir() -> Path:
    env = os.environ.get("AMO_DATA_DIR")
    if env:
        return _expand(env).resolve()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = _expand(xdg) if xdg else Path.home() / ".local" / "share"
    return (base / APP_NAME).resolve()


def config_dir() -> Path:
    env = os.environ.get("AMO_CONFIG_DIR")
    if env:
        return _expand(env).resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = _expand(xdg) if xdg else Path.home() / ".config"
    return (base / APP_NAME).resolve()


def config_path() -> Path:
    env = os.environ.get("AMO_CONFIG")
    if env:
        return _expand(env).resolve()
    return config_dir() / "config.json"


def database_path() -> Path:
    return data_dir() / "amo.db"


def logs_dir() -> Path:
    return data_dir() / "logs"


def plugins_dir() -> Path:
    return data_dir() / "plugins"


def exports_dir() -> Path:
    return data_dir() / "exports"


def ensure_runtime_dirs() -> dict[str, Path]:
    """Create the private runtime directories with owner-only permissions."""
    dirs = {
        "data": data_dir(),
        "config": config_dir(),
        "logs": logs_dir(),
        "plugins": plugins_dir(),
        "exports": exports_dir(),
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
        try:
            path.chmod(0o700)
        except OSError:
            pass
    return dirs


def atomic_write_secure(path: Path, text: str) -> None:
    """Atomically write ``text`` with 0600 permissions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def is_termux() -> bool:
    """Best-effort detection of an Android Termux environment."""
    prefix = os.environ.get("PREFIX", "")
    return "com.termux" in prefix or os.environ.get("TERMUX_VERSION") is not None
