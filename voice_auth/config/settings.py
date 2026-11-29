"""Application settings.

All paths are resolved relative to the project root (or to the directory in
the ``VOICE_AUTH_HOME`` environment variable) so the project never depends on
hard-coded absolute paths.  User-editable values are persisted in the SQLite
``settings`` table; this module only defines defaults and validation.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def app_home() -> Path:
    """Return the base directory for runtime data (database, logs, models)."""
    override = os.environ.get("VOICE_AUTH_HOME")
    return Path(override).expanduser().resolve() if override else PROJECT_ROOT


def default_db_path() -> Path:
    return app_home() / "data" / "voice_auth.db"


def default_log_dir() -> Path:
    return app_home() / "logs"


def default_artifacts_dir() -> Path:
    return app_home() / "artifacts"


# Features accepted as anti-spoofing CNN input: two cepstra and the full
# log-power spectrogram.
ANTISPOOF_FEATURES = ("mfcc", "lfcc", "spectrogram")


class SettingsError(ValueError):
    """Raised when a setting value is out of its permitted range."""


@dataclass
class Settings:
    """Tunable parameters shared by enrollment, training and authentication.

    The same feature-extraction values MUST be used for training and
    inference; changing them after training invalidates the trained model.
    """

    # --- Audio capture / preprocessing -------------------------------------
    sample_rate: int = 16000            # Hz, all audio is resampled to this
    record_seconds: float = 4.0         # default microphone recording length
    min_speech_seconds: float = 1.0     # minimum voiced duration after VAD
    max_duration_seconds: float = 15.0  # reject longer recordings
    vad_top_db: float = 30.0            # dB below peak treated as silence
    min_level_dbfs: float = -45.0       # RMS level below this = too quiet
    max_clipping_ratio: float = 0.01    # fraction of clipped samples allowed
    min_snr_db: float = 10.0            # estimated speech-to-noise ratio

    # --- Feature extraction (MFCC) -----------------------------------------
    n_mfcc: int = 20
    n_mels: int = 40
    n_fft: int = 512                    # 32 ms at 16 kHz
    win_length: int = 400               # 25 ms at 16 kHz
    hop_length: int = 160               # 10 ms at 16 kHz
    antispoof_frames: int = 400         # fixed CNN input length (~4 s)
    # Anti-spoofing CNN input: "mfcc" (mel filterbank) or "lfcc" (linear
    # filterbank); both keep n_mfcc coefficients plus deltas. "spectrogram"
    # keeps all n_fft // 2 + 1 log-power bins (no deltas). Speaker
    # verification always uses MFCC.
    antispoof_feature: str = "mfcc"
    n_lfcc_filters: int = 20            # linear triangular filters (LFCC only)

    # --- Decision thresholds -----------------------------------------------
    # Probability that audio is bona fide must be >= this to pass.
    antispoof_threshold: float = 0.5
    # Cosine similarity to the enrolled template must be >= this to pass.
    # NOTE: the default is NOT calibrated; calibrate with evaluate_speaker.
    speaker_threshold: float = 0.80

    # --- Enrollment / storage ----------------------------------------------
    enrollment_samples: int = 3
    store_raw_audio: bool = False       # research option, off by default
    asvspoof_root: str = ""             # path to the ASVspoof 2019 LA folder

    def validate(self) -> None:
        """Raise :class:`SettingsError` if any value is out of range."""
        checks: list[tuple[bool, str]] = [
            (8000 <= self.sample_rate <= 48000, "sample_rate must be 8000-48000 Hz"),
            (1.0 <= self.record_seconds <= 30.0, "record_seconds must be 1-30"),
            (0.2 <= self.min_speech_seconds <= self.max_duration_seconds,
             "min_speech_seconds must be >= 0.2 and <= max_duration_seconds"),
            (self.max_duration_seconds <= 60.0, "max_duration_seconds must be <= 60"),
            (10.0 <= self.vad_top_db <= 80.0, "vad_top_db must be 10-80"),
            (-90.0 <= self.min_level_dbfs <= 0.0, "min_level_dbfs must be -90-0"),
            (0.0 <= self.max_clipping_ratio <= 1.0, "max_clipping_ratio must be 0-1"),
            (0.0 <= self.min_snr_db <= 60.0, "min_snr_db must be 0-60"),
            (5 <= self.n_mfcc <= self.n_mels, "n_mfcc must be 5..n_mels"),
            (self.win_length <= self.n_fft, "win_length must be <= n_fft"),
            (0 < self.hop_length <= self.win_length, "hop_length must be 1..win_length"),
            (50 <= self.antispoof_frames <= 2000, "antispoof_frames must be 50-2000"),
            (self.antispoof_feature in ANTISPOOF_FEATURES,
             f"antispoof_feature must be one of {', '.join(ANTISPOOF_FEATURES)}"),
            (5 <= self.n_lfcc_filters <= self.n_fft // 2 + 1, "n_lfcc_filters must be 5..n_fft/2+1"),
            (self.antispoof_feature != "lfcc" or self.n_mfcc <= self.n_lfcc_filters,
             "n_mfcc must be <= n_lfcc_filters for LFCC"),
            (0.0 < self.antispoof_threshold < 1.0, "antispoof_threshold must be in (0, 1)"),
            (-1.0 < self.speaker_threshold < 1.0, "speaker_threshold must be in (-1, 1)"),
            (1 <= self.enrollment_samples <= 10, "enrollment_samples must be 1-10"),
        ]
        errors = [msg for ok, msg in checks if not ok]
        if errors:
            raise SettingsError("; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Settings":
        """Build settings from a dict, ignoring unknown keys and coercing types."""
        settings = cls()
        for f in fields(cls):
            if f.name not in values:
                continue
            default = getattr(settings, f.name)
            raw = values[f.name]
            if isinstance(default, bool):
                value: Any = raw if isinstance(raw, bool) else str(raw).lower() in {"1", "true", "yes"}
            else:
                value = type(default)(raw)
            setattr(settings, f.name, value)
        settings.validate()
        return settings
