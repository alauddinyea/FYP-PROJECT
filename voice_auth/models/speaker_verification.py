"""Speaker verification (Module D), kept separate from anti-spoofing.

Current implementation: **baseline only**.

:class:`MfccStatsEmbedder` represents a speaker by the mean and standard
deviation of MFCCs over voiced frames, compared with cosine similarity. This
is a classic, transparent baseline that captures some vocal-tract
characteristics, but it is also sensitive to microphone, room, and spoken
content, and it is NOT a reliable biometric. Its threshold is uncalibrated
until ``python -m voice_auth.training.evaluate_speaker`` is run on a speaker
dataset. A pretrained neural speaker-embedding model (e.g. an x-vector or
ECAPA-TDNN network trained on VoxCeleb) is the documented upgrade path; see
``docs/limitations.md``.

:class:`StandardizedMfccStatsEmbedder` (``mfcc_stats_s2_v1@<version>``) is an
EXPERIMENTAL second method version (research strategy S2): the v1 embedding
standardized per dimension with background statistics fitted on calibration
speakers, stored as a versioned, SHA-256 verified package. It is not active;
it has no calibrated threshold; templates of one method are never compared
with embeddings of another (the user must re-enroll).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from voice_auth.config.settings import Settings
from voice_auth.features.mfcc_extractor import extract_mfcc


class SpeakerEmbedder(Protocol):
    """Anything that maps a preprocessed speech signal to a fixed vector."""

    method: str

    def embed(self, signal: np.ndarray, sample_rate: int) -> np.ndarray: ...


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero vector.")
    return (vector / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Embedding size mismatch: {a.shape} vs {b.shape}.")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        raise ValueError("Cannot compare a zero vector.")
    return float(np.dot(a, b) / denom)


class MfccStatsEmbedder:
    """BASELINE speaker representation: [mean, std] of MFCC c1..c(n-1).

    c0 (overall energy) is dropped because it mostly reflects loudness and
    microphone distance rather than the speaker.
    """

    method = "mfcc_stats_v1"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def embed(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        mfcc = extract_mfcc(signal, sample_rate, self.settings)[1:]
        stats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
        return l2_normalize(stats)


# ----------------------------------------------------------------- S2 (experimental)
# S2 = per-dimension standardization of the mfcc_stats_v1 embedding with background
# statistics fitted on calibration speakers only (research/sv_sprint_20261123, strategy S2):
#     s2(x) = l2_normalize((v1(x) - mu) / sd),   sd = std + 1e-12 (ddof 0)
# The method name carries the background version ("mfcc_stats_s2_v1@<version>") so a
# template made with other statistics is refused by SpeakerVerifier's method check.
# S2 is NOT the active method: ModelManager.speaker_embedder() still returns mfcc_stats_v1.
S2_BASE_METHOD = "mfcc_stats_v1"
S2_PREFIX = "mfcc_stats_s2_v1"
S2_KIND = "speaker_s2_background"
S2_DIR = "speaker_s2"                 # artifacts/speaker_s2/<version>/
S2_CONFIG = "config.json"
S2_EPS = 1e-12
# Settings that change the v1 embedding; they must equal those the statistics were fitted with.
S2_COMPATIBILITY_KEYS = ("sample_rate", "n_mfcc", "n_mels", "n_fft", "win_length", "hop_length", "vad_top_db")


class BackgroundStatsError(ValueError):
    """The S2 background statistics are missing, altered or incompatible."""


def s2_method(version: str) -> str:
    return f"{S2_PREFIX}@{version}"


def s2_version(method: str) -> str | None:
    """The background version named by an S2 method string, or None if it is not S2."""
    prefix = S2_PREFIX + "@"
    return method[len(prefix):] or None if method.startswith(prefix) else None


def _sha256(path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class BackgroundStats:
    """Per-dimension mean / std of v1 embeddings over calibration utterances."""

    mu: np.ndarray       # (d,) float64
    sd: np.ndarray       # (d,) float64, > 0
    version: str
    source: str
    n_utterances: int
    n_speakers: int

    @classmethod
    def load(cls, model_dir, settings: Settings) -> "BackgroundStats":
        """Load and verify a package (config, SHA-256, shapes, values, settings) or raise."""
        import json
        from pathlib import Path

        model_dir = Path(model_dir)
        cfg_path = model_dir / S2_CONFIG
        if not cfg_path.is_file():
            raise BackgroundStatsError(f"S2 background statistics not found: {cfg_path}")
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackgroundStatsError(f"S2 background configuration is corrupt: {exc}") from None
        if not isinstance(cfg, dict) or cfg.get("kind") != S2_KIND or cfg.get("base_method") != S2_BASE_METHOD:
            raise BackgroundStatsError(f"{model_dir.name} is not an S2 background-statistics package.")
        version = cfg.get("version")
        if not isinstance(version, str) or not version or version != model_dir.name:
            raise BackgroundStatsError(f"S2 package version {version!r} does not match its folder {model_dir.name!r}.")
        if "eval" in str(cfg.get("source", "")).lower().split("_"):
            raise BackgroundStatsError("S2 background statistics fitted on evaluation data are not allowed.")
        entry = cfg.get("file")
        name = entry.get("file") if isinstance(entry, dict) else None
        digest = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(name, str) or Path(name).name != name or not isinstance(digest, str):
            raise BackgroundStatsError("S2 configuration has an invalid file entry.")
        path = model_dir / name
        if not path.is_file():
            raise BackgroundStatsError(f"S2 background statistics file not found: {path}")
        if _sha256(path) != digest.lower():
            raise BackgroundStatsError(f"S2 background file {name} does not match its recorded SHA-256.")
        fitted = cfg.get("feature_settings") or {}
        differing = [k for k in S2_COMPATIBILITY_KEYS if fitted.get(k) != getattr(settings, k)]
        if differing:
            raise BackgroundStatsError("Current audio settings differ from those the S2 statistics were fitted "
                                       f"with ({', '.join(differing)}).")
        try:
            with np.load(path, allow_pickle=False) as z:
                mu, sd = np.asarray(z["mu"], np.float64), np.asarray(z["sd"], np.float64)
        except Exception as exc:
            raise BackgroundStatsError(f"Cannot read S2 background statistics: {exc}") from None
        dim = 2 * (settings.n_mfcc - 1)
        if (mu.shape != (dim,) or sd.shape != (dim,) or not np.all(np.isfinite(mu))
                or not np.all(np.isfinite(sd)) or not np.all(sd > 0)):
            raise BackgroundStatsError(f"Invalid S2 background statistics (expected {dim} finite values, sd > 0).")
        return cls(mu, sd, version, str(cfg.get("source", "")), int(cfg.get("n_utterances", 0)),
                   int(cfg.get("n_speakers", 0)))


def fit_background(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S2 statistics from v1 embeddings ``(n, d)`` of calibration utterances (research ``fit_transform('S2')``)."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("Need at least 2 embeddings to fit S2 statistics.")
    return x.mean(axis=0), x.std(axis=0) + S2_EPS


def write_background(out_dir, mu: np.ndarray, sd: np.ndarray, *, source: str, speakers: list[str],
                     n_utterances: int, settings: Settings, extra: dict | None = None) -> "BackgroundStats":
    """Write a new package ``out_dir`` (its name is the version); never overwrites. Returns it re-loaded."""
    import json
    from pathlib import Path

    if "eval" in source.lower().split("_"):
        raise BackgroundStatsError("Refusing to store statistics fitted on evaluation data.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez(out_dir / "background.npz", mu=np.asarray(mu, np.float64), sd=np.asarray(sd, np.float64))
    cfg = {
        "kind": S2_KIND, "version": out_dir.name, "method": s2_method(out_dir.name),
        "base_method": S2_BASE_METHOD, "transform": "l2_normalize((v1 - mu) / sd)",
        "source": source, "n_utterances": int(n_utterances), "n_speakers": len(speakers),
        "speakers": sorted(speakers), "dim": int(len(mu)),
        "feature_settings": {k: getattr(settings, k) for k in S2_COMPATIBILITY_KEYS},
        "file": {"file": "background.npz", "sha256": _sha256(out_dir / "background.npz")},
        "status": "experimental; not active; no calibrated threshold", **(extra or {}),
    }
    (out_dir / S2_CONFIG).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return BackgroundStats.load(out_dir, settings)


class StandardizedMfccStatsEmbedder:
    """EXPERIMENTAL S2: standardized mfcc_stats_v1 (same features; background statistics required)."""

    def __init__(self, settings: Settings, background: BackgroundStats) -> None:
        self.base = MfccStatsEmbedder(settings)
        self.background = background
        self.method = s2_method(background.version)

    def from_base(self, v1: np.ndarray) -> np.ndarray:
        """S2 vector from a v1 embedding (used by ``embed`` and by batch evaluations)."""
        return l2_normalize((np.asarray(v1, np.float64) - self.background.mu) / self.background.sd)

    def embed(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        return self.from_base(self.base.embed(signal, sample_rate))


@dataclass(frozen=True)
class SpeakerResult:
    score: float          # cosine similarity in [-1, 1]
    threshold: float
    passed: bool
    method: str


class SpeakerVerifier:
    """Compares a test embedding with an enrolled template."""

    def __init__(self, embedder: SpeakerEmbedder, threshold: float) -> None:
        self.embedder = embedder
        self.threshold = threshold

    def verify(self, test_embedding: np.ndarray, template: np.ndarray, template_method: str) -> SpeakerResult:
        if template_method != self.embedder.method:
            raise ValueError(
                f"Enrollment was created with '{template_method}' but the active embedder is "
                f"'{self.embedder.method}'. The user must re-enroll."
            )
        score = cosine_similarity(test_embedding, template)
        return SpeakerResult(score=score, threshold=self.threshold, passed=score >= self.threshold,
                             method=self.embedder.method)
