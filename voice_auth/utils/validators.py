"""Input validation helpers for user IDs and audio files."""

from __future__ import annotations

import re
from pathlib import Path

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")
ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".ogg"})
MAX_AUDIO_FILE_BYTES = 50 * 1024 * 1024


class ValidationError(ValueError):
    """Raised when user-supplied input is invalid."""


def validate_user_id(user_id: str) -> str:
    """Return the stripped user ID or raise :class:`ValidationError`.

    Allowed: 3-32 characters, letters, digits, ``_``, ``.`` and ``-``,
    starting with a letter or digit.
    """
    if not isinstance(user_id, str):
        raise ValidationError("User ID must be text.")
    cleaned = user_id.strip()
    if not USER_ID_PATTERN.fullmatch(cleaned):
        raise ValidationError(
            "User ID must be 3-32 characters: letters, digits, '_', '.' or '-', "
            "starting with a letter or digit."
        )
    return cleaned


def validate_display_name(name: str) -> str:
    cleaned = (name or "").strip()
    if len(cleaned) > 64:
        raise ValidationError("Display name must be at most 64 characters.")
    if any(ord(ch) < 32 for ch in cleaned):
        raise ValidationError("Display name contains control characters.")
    return cleaned


def validate_audio_path(path: str | Path) -> Path:
    """Check that ``path`` is an existing, reasonably sized audio file."""
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"Audio file not found: {p}")
    if p.suffix.lower() not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValidationError(f"Unsupported audio format '{p.suffix}'. Allowed: {allowed}")
    size = p.stat().st_size
    if size == 0:
        raise ValidationError(f"Audio file is empty: {p}")
    if size > MAX_AUDIO_FILE_BYTES:
        raise ValidationError(f"Audio file is larger than {MAX_AUDIO_FILE_BYTES // (1024 * 1024)} MB.")
    return p
