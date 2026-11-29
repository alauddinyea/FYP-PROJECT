"""ASVspoof 2019 Logical Access (LA) protocol parsing.

Protocol line format: ``SPEAKER_ID FILE_ID - SYSTEM_ID KEY`` where KEY is
``bonafide`` or ``spoof`` and SYSTEM_ID is ``-`` for bona fide audio or the
attack ID (A01-A19). See docs/dataset_setup.md.

The official speaker-verification (ASV) protocols are read by
:func:`load_asv_protocol`, for the dev partition only: the eval partition is
reserved for final testing and is refused.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PARTITIONS: dict[str, tuple[str, str]] = {
    "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
    "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
}
PROTOCOL_DIR = "ASVspoof2019_LA_cm_protocols"
COLUMNS = ["speaker", "file_id", "unused", "system", "key"]
ASV_PROTOCOL_DIR = "ASVspoof2019_LA_asv_protocols"
# Partitions whose ASV protocols may be read (never eval).
ASV_PARTITIONS = ("dev",)
ASV_TRIAL_KINDS = {"target", "nontarget", "spoof"}


class DatasetError(RuntimeError):
    """The dataset is missing, incomplete or malformed."""


@dataclass
class AsvProtocol:
    """Official ASV enrollment lists and gender-independent trials of one partition."""

    enrollment: dict[str, list[str]]   # target speaker -> enrollment audio paths
    gender: dict[str, str]             # target speaker -> "female" / "male"
    trials: pd.DataFrame               # speaker, file_id, system, kind, path, gender


def load_asv_protocol(root: Path | str, partition: str = "dev") -> AsvProtocol:
    """Read the official speaker-verification protocol of ``partition`` (dev only).

    Raises :class:`DatasetError` for any other partition before touching its files.
    """
    if partition not in ASV_PARTITIONS:
        raise DatasetError(f"Refusing to read the '{partition}' speaker-verification protocol: only "
                           f"{', '.join(ASV_PARTITIONS)} may be used (eval is reserved for final testing).")
    root = Path(root) if root else Path()
    if not str(root) or not root.is_dir():
        raise DatasetError(f"ASVspoof 2019 LA folder not found: '{root}'.")
    protocol_dir = root / ASV_PROTOCOL_DIR
    audio_dir = root / PARTITIONS[partition][0] / "flac"
    enrollment: dict[str, list[str]] = {}
    gender: dict[str, str] = {}
    for sex in ("female", "male"):
        path = protocol_dir / f"ASVspoof2019.LA.asv.{partition}.{sex}.trn.txt"
        if not path.is_file():
            raise DatasetError(f"ASV enrollment list not found: {path}")
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                speaker, files = line.split()
                enrollment[speaker] = [str(audio_dir / f"{f}.flac") for f in files.split(",")]
                gender[speaker] = sex
    path = protocol_dir / f"ASVspoof2019.LA.asv.{partition}.gi.trl.txt"
    if not path.is_file():
        raise DatasetError(f"ASV trial list not found: {path}")
    trials = pd.read_csv(path, sep=r"\s+", header=None, names=["speaker", "file_id", "system", "kind"],
                         dtype=str, engine="python")
    if trials.empty or trials["kind"].isna().any() or set(trials["kind"]) - ASV_TRIAL_KINDS:
        raise DatasetError(f"ASV trial list {path.name} is empty or malformed.")
    unknown = sorted(set(trials["speaker"]) - set(enrollment))
    if unknown:
        raise DatasetError(f"Trials for speakers without enrollment lists: {unknown[:3]}")
    trials["path"] = [str(audio_dir / f"{fid}.flac") for fid in trials["file_id"]]
    trials["gender"] = trials["speaker"].map(gender)
    return AsvProtocol(enrollment, gender, trials)


def read_protocol(path: Path) -> pd.DataFrame:
    """Parse a CM protocol file into a DataFrame with a 0/1 ``label`` column."""
    if not path.is_file():
        raise DatasetError(f"Protocol file not found: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, dtype=str, engine="python")
    if df.empty or df["key"].isna().any():
        raise DatasetError(f"Protocol file {path.name} is empty or malformed.")
    unknown = set(df["key"]) - {"bonafide", "spoof"}
    if unknown:
        raise DatasetError(f"Unknown labels in {path.name}: {sorted(unknown)}")
    df["label"] = (df["key"] == "bonafide").astype(int)
    return df.drop(columns="unused")


def load_partition(root: Path | str, partition: str, check_files: bool = True) -> pd.DataFrame:
    """Protocol rows of one partition plus an absolute ``path`` column.

    Rows whose audio file is missing are dropped with a warning; an error is
    raised if no audio is found at all.
    """
    if partition not in PARTITIONS:
        raise DatasetError(f"Unknown partition '{partition}'. Use one of {list(PARTITIONS)}.")
    root = Path(root) if root else Path()
    if not str(root) or not root.is_dir():
        raise DatasetError(
            f"ASVspoof 2019 LA folder not found: '{root}'. Download the dataset (see "
            "docs/dataset_setup.md) and pass --asvspoof-root or set it in Settings."
        )
    audio_dir_name, protocol_name = PARTITIONS[partition]
    df = read_protocol(root / PROTOCOL_DIR / protocol_name)
    audio_dir = root / audio_dir_name / "flac"
    if not audio_dir.is_dir():
        raise DatasetError(f"Audio folder not found: {audio_dir}")
    df["path"] = [str(audio_dir / f"{fid}.flac") for fid in df["file_id"]]
    if check_files:
        exists = df["path"].map(lambda p: Path(p).is_file())
        missing = int((~exists).sum())
        if missing == len(df):
            raise DatasetError(f"None of the {len(df)} audio files listed for '{partition}' exist in {audio_dir}.")
        if missing:
            logger.warning("%d of %d '%s' audio files are missing and were skipped.", missing, len(df), partition)
            df = df[exists].reset_index(drop=True)
    return df


def stratified_subset(df: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """Random subset of at most ``limit`` rows preserving the class ratio.

    Used only for quick experiments; the subset size is recorded in the
    model/evaluation metadata so that results are never mistaken for
    full-partition results.
    """
    if not limit or limit >= len(df):
        return df
    fraction = limit / len(df)
    parts = [group.sample(n=max(1, round(len(group) * fraction)), random_state=seed)
             for _, group in df.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def describe(df: pd.DataFrame) -> dict[str, int]:
    return {"n": int(len(df)), "bonafide": int(df["label"].sum()), "spoof": int((df["label"] == 0).sum())}
