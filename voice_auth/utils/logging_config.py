"""Central logging configuration.

Log messages must never contain raw audio or biometric representations;
log identifiers, scores and decisions only.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def setup_logging(log_dir: Path | None = None, level: int = logging.INFO) -> None:
    """Configure console logging and, if ``log_dir`` is given, a rotating file."""
    root = logging.getLogger()
    if getattr(root, "_voice_auth_configured", False):
        return
    root.setLevel(level)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "voice_auth.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)

    # TensorFlow and numba are very verbose at INFO level.
    for noisy in ("tensorflow", "numba", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._voice_auth_configured = True  # type: ignore[attr-defined]
