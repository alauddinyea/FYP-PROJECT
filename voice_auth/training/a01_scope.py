"""A01-only LFCC-GMM validation, implementing docs/a01_scope.md (LOCKED CRITERIA v1.0).

Steps of the locked protocol (section 7) and the sub-command that runs each one::

    Step 2  calibrate   CAL = dev bona fide + dev A01 -> threshold T (dev EER point, round 4)
    Step 3  evaluate    IND-SPOOF = train A01 (never scored) at T -> D2 (A01 EER), D3 (A01 FAR)
    Step 4  mic-precheck / mic-lock / mic-score
                        MIC = >= 30 fresh genuine recordings, >= 5 speakers -> M1, M2, M3
    Step 5  record      builds the registry record from the verified outputs (no database write)

Every scoring call goes through the application's own path, the same one ``AuthenticationService``
uses (``calibrate_gmm_dev.score_paths``)::

    load_audio_file -> preprocess() (standardise, quality check, VAD, peak normalisation)
    -> GmmAntiSpoofDetector -> mean frame LLR; bona fide when LLR >= T

Safety rules enforced here (and covered by tests/test_a01_scope.py):

* The evaluation partition is never read. Paths are checked before use (main process and
  workers); only the train/dev protocol file names are used; CAL IDs must start with ``LA_D_``,
  IND-SPOOF IDs with ``LA_T_``; the dataset protocols, the model package and the backend file
  are compared with the locked SHA-256 values of section 12 before anything is scored.
* Inputs are only read (the database through SQLite ``mode=ro&immutable=1``). Their SHA-256 are
  compared before and after each run. Nothing is registered and no threshold is applied.
* Every run writes a NEW folder under ``artifacts/experiments/a01_scope/`` with an
  ``OUTPUT_SHA256.txt``; nothing is overwritten.
* ``evaluate`` and ``mic-score`` run ONCE: an exclusive lock file is created just before the
  first file is scored and is never removed by this tool. A crash after that point leaves the
  lock in place; re-running would need a documented amendment (section 13).
* T is read only from the Step 2 output, after its SHA-256 is checked against that folder's
  ``OUTPUT_SHA256.txt``. T is never adjusted after an independent result.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from voice_auth.config.settings import Settings
from voice_auth.models.gmm_antispoof import BACKEND_FILE, CONFIG_FILE, LFCC_GMM, check_gmm_dir, load_backend_config
from voice_auth.training import asvspoof
from voice_auth.training.calibrate_gmm_dev import read_settings, score_paths
from voice_auth.training.train_gmm_baseline import is_eval_path
from voice_auth.utils.metrics import classification_report, compute_eer

# ---------------------------------------------------------------- locked protocol constants
SCOPE_DOC = "docs/a01_scope.md"
SCOPE_VERSION = "1.0"
ATTACK = "A01"
BONAFIDE_SYSTEM = "-"
DEV_PREFIX, TRAIN_PREFIX = "LA_D_", "LA_T_"
EXPECTED_T = 0.1657            # section 6.5
T_TOLERANCE = 0.001            # section 6.5: a larger difference must be investigated
LIMITS = {                     # section 5, fixed before scoring
    "D2_a01_eer_max": 0.05,
    "D3_a01_far_max": 0.10,
    "M1_frr_max": 0.05,
    "M2_mic_rejection_max": 0.10,
    "M3_min_recordings": 30,
    "M3_min_speakers": 5,
}
BOOTSTRAP_REPS = 1000          # section 5
SEED = 20261125                # fixed in the tool (section 5)
EXPECTED_SPOOF_TRAINING = (["A02", "A03", "A04", "A05", "A06"], 19000)   # risk L4
DEFAULT_ROOT = r"C:\datasets\ASVspoof2019\LA\LA"
RUNS_SUBDIR = Path("artifacts") / "experiments" / "a01_scope"
EVAL_LOCK = "IND_SPOOF_EVALUATION.lock"
MIC_SCORE_LOCK = "MIC_SCORING.lock"          # MIC-PHONE (primary, decides M1-M3; protocol v1.1)
MIC_PC_SCORE_LOCK = "MIC_PC_SCORING.lock"     # MIC-PC (confirmatory, reported only)
MIC_CHANNELS = ("phone", "pc")
MIC_MANIFEST = "mic_manifest.csv"
MIC_LOCK_INFO = "MANIFEST_LOCK.json"

# Section 12 baseline SHA-256 (locked 2026-11-25). Paths are relative to the demo home or dataset root.
LOCKED_MODEL_FILES = {
    "config.json": "b0322bed204e3ce251b73fc141df3234be911895047a5d24298bc6116ed21816",
    "gmm_bonafide.npz": "57067492f6cea12f74125ed9128cf3895f91033032e1f3232e5516904e8986b0",
    "gmm_spoof_heldout_A01.npz": "cb8fe4f21475daa91fca45c1a34baeccd3da2bfc03cc0fa4d5733c1133f51e51",
    "report.json": "c2b80eb346ea3d8b700dd4aa774f692ddb6dbc448c81e796af7cbb794aaa5071",
}
LOCKED_BACKEND_SHA = "fa18a9a162bd6688efa2e928f44bfe9368345e9895d0a0e607cc4114d48e0cf1"  # threshold 0.0
LOCKED_PROTOCOLS = {
    "train": "65a289e4009400b42bb4f1e47ac60938d93f7f595452d1f220d35defc3de8ab8",
    "dev": "2fedaebf1ba3ae1a9bb7d3ec916804ac237b4eee063a27fa92e6549f03d129c7",
}
LOCKED_SCORING_SOURCE = {     # "any change before Step 4 must be disclosed"
    "voice_auth/models/gmm_antispoof.py": "f5e484cd31f23716451b084fd45f101a23d8396698e2c8aae697c573620cdf92",
    "voice_auth/features/lfcc_extractor.py": "6923a7b56bbe585defe1888af07334c27388167ec2adb8bfbc76065bf256b74c",
    "voice_auth/features/mfcc_extractor.py": "3cc8b2bdbdeaa0e2ddd4e7cfc78e0194125b63248b5c0bbb416506771a419a11",
    "voice_auth/audio/preprocessing.py": "696d4e9e532ea6c003eedbe27b81e199c277f2841298da2a368c7f8420c0c321",
    "voice_auth/audio/quality_check.py": "1e05414311e7716964270e899f4c170b057f59104eaf8232bcd5a0ada76d6a93",
    "voice_auth/config/settings.py": "a2fe546cbdc61a36ef62e7cf144e26abf18fc9601031c0af0a53ee416ab8dfa1",
    "voice_auth/utils/metrics.py": "8aa965d2f5d20e37a99157937d6f17c14b2a0e2e22e100f68db8b49dde458fc3",
}
# Section 11: previously scored recordings, which may never be part of MIC.
EXCLUDED_MIC_SHA256 = frozenset("""
b79f042447f2b9546108377c2efabc448aba3cdb2968be4c62ada10a3f98e330 e694cf550b29673c2b7576032f59e4b87ec5dbeb57efdbceb9a09528e3c82e09
f87b12b64fe1b38fe64948629fdb8e413f7d8f71b8284ad55b22855616fd4381 fe3897dc0683177df6d1d123cd8c9cce54ac88d6b934ca20eb24a8f5d4a3e15b
a3a2e000e25828a3d0c9cb9dedfe0e36bc0e492e5fd10df3f48fcd8de6172ac5 040a8df2581f3590d6480576da031085c36ed6798a4a4f78b07804e7b81daeef
d6b30388ea7d3a67d91e3e98250ffb754ef914c7935b800baf5bd919ded64fd2 1f61f0d5557dfa40883c9c2f53dcc75330133f13887794b4c0e87dbf2bd69898
2d59d913d11c6370e03c2c6dd663c6c2f0002c65dfd4f5ae569cd1c1507ce014 2c443b6686f69c46767c766de10d90fc524ac8a030f031d90fd8a9c9c5d2d608
cf8ab3a1d50e9c2f4e20c0d05f37b9a3e367bdb48cdb4e07c4150f7d7b843c1a 21ac1ad074d6d5d689fe84f84eec95e91f581aa7f332869d81e526b53bc7d75f
9ae777f8f8ba5fe558593b37028899257bc1bfe945e2c02f2c5cb2f1638bee00 85fb77c53405bc1be9bff4723ec2aca4f8d19b8ce898fd6cf5b934613f4d7974
b5e4d9f1cf20e7a91f4bca9728171ff7ba12aa2313a82886eb1fa9cd00383bed 90e17d124c03db23416e019ab5a6804447f167e82a360ea7a755c79f7a75c256
0c612a66dfeb3b98c90a8df680b15bba63a60424efee2d154ffa68a22e18a35a 5480d3810c9e2591080b5cd52ddca17cd3ff715bc02ef159d697a6096fb1c6a0
e7f33fc1ba0ba3cdb43faddbc7d4748fc3e6e34d9f5cae150cea4db77a33561f c2f8f1a3e37c3929d495dcce247b648b216026de069a92ad0888e31cc5c4a8b0
3c85e649b033c2cafb3902d4475399f7442236758f8cc2b69467e1c08c2fcc46 72bb5fba4dce3c6f7260f1bd6cc2dc9e9d049ab753dcbb48ae88abfec0f1c02d
3509d229fb794118cd2eaabf5533b090cbd652129200b11b029beff266915169 c9d2cf2df3b0157cae26ba21437db1a0bd667d2cde44779fc60b21b3536667eb
b53e275060b565922343d118883c42bbed3db42b51a843d92b5a266d8ebab392 576b71d2428cab99e49e4348244090a735b8947a654b7ee0109dba7d37b61f18
ec428261ed2b93e5336f1e224e576c93f451b4ae3307e48ae27e80f8cd391544 8681b2599e78b0306f8bb82a5b5474aa9632fe74971ced540d4e0a8a06d99ab9
06f94efee8fc6c1914ec5156b1315157d0879776f45910dbc46b2077f1ba13a6
""".split())
MIC_PARTICIPANT_COLUMNS = ("file", "speaker", "previously_recorded", "consent", "date", "microphone", "room")


class A01Error(RuntimeError):
    """The step cannot proceed safely; nothing was scored after this point."""


# ---------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def runs_dir(project: Path | None = None) -> Path:
    return (project or project_root()) / RUNS_SUBDIR


def new_run_dir(base: Path, kind: str) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"{kind}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    if out.exists():
        raise A01Error(f"Output folder already exists (never overwritten): {out}")
    out.mkdir()
    return out


def refuse_eval(*paths: Any) -> None:
    for p in paths:
        if p is not None and is_eval_path(p):
            raise A01Error(f"Refusing a path inside the evaluation partition: {p}")


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_output_hashes(out: Path) -> None:
    with open(out / "OUTPUT_SHA256.txt", "w", encoding="utf-8", newline="\n") as f:  # LF: sha256sum -c works
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "OUTPUT_SHA256.txt":
                f.write(f"{sha256_file(p)}  {p.relative_to(out).as_posix()}\n")


def read_output_hashes(run: Path) -> dict[str, str]:
    path = run / "OUTPUT_SHA256.txt"
    if not path.is_file():
        raise A01Error(f"{run} has no OUTPUT_SHA256.txt")
    hashes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            hashes[name] = digest
    return hashes


def verified_output_file(run: Path, name: str) -> Path:
    """``run/name`` after checking its SHA-256 against the run's OUTPUT_SHA256.txt."""
    expected = read_output_hashes(run).get(name)
    path = run / name
    if expected is None or not path.is_file():
        raise A01Error(f"{name} is not a recorded output of {run}")
    if sha256_file(path) != expected:
        raise A01Error(f"{path} was modified after the run (SHA-256 mismatch)")
    return path


def lock_once(path: Path, info: dict[str, Any]) -> None:
    """Create ``path`` exclusively; fail if it exists (once-only rule)."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise A01Error(f"{path.name} exists: this step has already been run once and may not be re-run "
                       f"(see {SCOPE_DOC} section 7). Lock content: {path.read_text(encoding='utf-8')}") from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


# ---------------------------------------------------------------------------- input checks
@dataclass(frozen=True)
class Inputs:
    home: Path
    root: Path
    settings: Settings
    settings_source: str
    model_dir: Path
    version: str
    configured_threshold: float
    checks: dict[str, Any]


def check_inputs(home: Path, root: Path, partitions: Sequence[str], project: Path | None = None,
                 strict_hashes: bool = True) -> Inputs:
    """Verify the model package, backend file, protocols and source against section 12 (read only)."""
    refuse_eval(home, root)
    settings, source = read_settings(home / "data" / "voice_auth.db")
    backend = load_backend_config(home / "artifacts")
    if backend.backend != LFCC_GMM:
        raise A01Error(f"{BACKEND_FILE} does not select the LFCC-GMM backend.")
    model_dir = home / "artifacts" / backend.model_path
    problem = check_gmm_dir(model_dir, settings)
    if problem:
        raise A01Error(f"LFCC-GMM package problem: {problem}")
    config = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    checks: dict[str, Any] = {"model_files": {}, "protocols": {}, "source": {}}
    for name, expected in LOCKED_MODEL_FILES.items():
        actual = sha256_file(model_dir / name)
        checks["model_files"][name] = {"sha256": actual, "matches_section_12": actual == expected}
    backend_sha = sha256_file(home / "artifacts" / BACKEND_FILE)
    checks["backend_file"] = {"sha256": backend_sha, "matches_section_12": backend_sha == LOCKED_BACKEND_SHA,
                              "llr_threshold": backend.llr_threshold,
                              # Step 5 (approved 2026-11-27) changed only the threshold to T, via apply-a01-threshold
                              "step5_threshold_applied": backend.llr_threshold == EXPECTED_T}
    for part in partitions:
        path = root / asvspoof.PROTOCOL_DIR / asvspoof.PARTITIONS[part][1]
        refuse_eval(path)
        actual = sha256_file(path)
        checks["protocols"][part] = {"file": path.name, "sha256": actual,
                                     "matches_section_12": actual == LOCKED_PROTOCOLS[part]}
    proj = project or project_root()
    for rel, expected in LOCKED_SCORING_SOURCE.items():
        actual = sha256_file(proj / rel)
        checks["source"][rel] = {"sha256": actual, "matches_section_12": actual == expected}
    checks["source_changed"] = [r for r, v in checks["source"].items() if not v["matches_section_12"]]
    # Risk L4: the spoof GMM must not have seen A01.
    report = json.loads((model_dir / "report.json").read_text(encoding="utf-8"))
    attacks, n_spoof = _spoof_training(report)
    checks["L4_spoof_training"] = {"attacks": attacks, "utterances": n_spoof,
                                   "ok": (attacks, n_spoof) == EXPECTED_SPOOF_TRAINING}
    if strict_hashes:
        bad = ([f"model {n}" for n, v in checks["model_files"].items() if not v["matches_section_12"]]
               + [f"protocol {p}" for p, v in checks["protocols"].items() if not v["matches_section_12"]])
        if not (checks["backend_file"]["matches_section_12"] or checks["backend_file"]["step5_threshold_applied"]):
            bad.append(f"{BACKEND_FILE}")
        if bad:
            raise A01Error("Locked inputs differ from section 12: " + ", ".join(bad))
        if not checks["L4_spoof_training"]["ok"]:
            raise A01Error(f"report.json does not show A02-A06 / 19,000 spoof training utterances: "
                           f"{checks['L4_spoof_training']}")
    return Inputs(home, root, settings, source, model_dir, config["version"], backend.llr_threshold, checks)


def _spoof_training(report: dict[str, Any]) -> tuple[list[str], int | None]:
    """(attacks, utterance count) of the deployed heldout_A01 spoof GMM (``folds.heldout_A01``)."""
    entry = report.get("folds", {}).get("heldout_A01")
    if not isinstance(entry, dict) or "spoof_training_attacks" not in entry:
        return [], None
    if entry.get("excluded_attacks") != [ATTACK]:
        return [], None
    n = entry.get("spoof_training_utterances")
    return sorted(entry["spoof_training_attacks"]), int(n) if isinstance(n, (int, float)) else None


def protected_files(inp: Inputs, partitions: Sequence[str]) -> list[Path]:
    files = [inp.home / "artifacts" / BACKEND_FILE, inp.home / "data" / "voice_auth.db"]
    files += sorted(p for p in inp.model_dir.iterdir() if p.is_file())
    files += [inp.root / asvspoof.PROTOCOL_DIR / asvspoof.PARTITIONS[p][1] for p in partitions]
    return files


def hash_all(files: Sequence[Path]) -> dict[str, str]:
    return {str(p): sha256_file(p) for p in files if p.is_file()}


# ---------------------------------------------------------------------------- data sets
def load_cal_set(root: Path) -> pd.DataFrame:
    """CAL: every dev bona fide and dev A01 file (section 4.2)."""
    df = asvspoof.load_partition(root, "dev")
    df = df[(df["system"] == BONAFIDE_SYSTEM) | (df["system"] == ATTACK)].reset_index(drop=True)
    _validate_rows(df, DEV_PREFIX, allow_bonafide=True)
    return df


def load_ind_spoof_set(root: Path) -> pd.DataFrame:
    """IND-SPOOF: every train A01 file (section 4.2); bona fide rows are excluded by construction."""
    df = asvspoof.load_partition(root, "train")
    df = df[df["system"] == ATTACK].reset_index(drop=True)
    _validate_rows(df, TRAIN_PREFIX, allow_bonafide=False)
    return df


def _validate_rows(df: pd.DataFrame, prefix: str, allow_bonafide: bool) -> None:
    if df.empty:
        raise A01Error("No files selected.")
    bad = [p for p in df["path"] if is_eval_path(p)]
    if bad:
        raise A01Error(f"Refusing evaluation-partition paths ({len(bad)}), e.g. {bad[0]}")
    if not df["file_id"].str.startswith(prefix).all():
        raise A01Error(f"Every file ID must start with {prefix}.")
    if df["file_id"].duplicated().any():
        raise A01Error("Duplicate file IDs.")
    bona = df["key"] == "bonafide"
    if not (bona == (df["system"] == BONAFIDE_SYSTEM)).all() or not (df["label"] == bona.astype(int)).all():
        raise A01Error("Protocol labels are inconsistent (bona fide must have system '-').")
    if not allow_bonafide and bona.any():
        raise A01Error("IND-SPOOF must contain A01 spoofs only.")
    if set(df.loc[~bona, "system"]) - {ATTACK}:
        raise A01Error("Only A01 spoofs may be selected.")


def score_frame(df: pd.DataFrame, inp: Inputs, workers: int,
                scorer: Callable[..., list[dict[str, Any]]] = score_paths) -> pd.DataFrame:
    """Score ``df['path']`` on the application path; columns of calibrate_gmm_dev plus the protocol."""
    rows = scorer(df["path"].tolist(), inp.model_dir, inp.settings, inp.configured_threshold, workers)
    rows = sorted(rows, key=lambda r: r["index"])
    for r in rows:
        r.pop("feature_mean", None)
    scored = pd.concat([df.drop(columns=["path"]).reset_index(drop=True),
                        pd.DataFrame(rows).drop(columns=["index"])], axis=1)
    for col in ("llr", "ll_bonafide", "ll_spoof", "frac_frames_bonafide", "n_frames", "llr_no_vad",
                "duration_s", "speech_s", "snr_db", "level_dbfs", "predict_llr"):
        if col not in scored:
            scored[col] = np.nan
    scored["quality_ok"] = scored.get("quality_ok", pd.Series(False, index=scored.index)).fillna(False).astype(bool)
    scored["error"] = scored.get("error", pd.Series("", index=scored.index)).fillna("")
    scored["quality_errors"] = scored.get("quality_errors", pd.Series("", index=scored.index)).fillna("")
    return scored


def usable(scored: pd.DataFrame) -> pd.DataFrame:
    """Quality-passing files with a finite LLR (section 6.2)."""
    return scored[scored["quality_ok"] & np.isfinite(scored["llr"].astype(float))].copy()


# ---------------------------------------------------------------------------- metrics
def select_threshold(cal_usable: pd.DataFrame) -> dict[str, Any]:
    """Section 6.3-6.5: T = compute_eer threshold (bona fide = 1, A01 = 0), rounded to 4 decimals."""
    y, s = cal_usable["label"].to_numpy(int), cal_usable["llr"].to_numpy(float)
    eer, raw = compute_eer(y, s)
    t = round(raw, 4)
    diff = abs(t - EXPECTED_T)
    return {"threshold": t, "threshold_raw": raw, "dev_a01_eer": eer, "expected": EXPECTED_T,
            "difference_from_expected": diff, "within_tolerance": bool(diff <= T_TOLERANCE),
            "tolerance": T_TOLERANCE, "n_bonafide": int((y == 1).sum()), "n_a01": int((y == 0).sum())}


def rates(labels: np.ndarray, scores: np.ndarray, t: float) -> dict[str, Any]:
    rep = classification_report(labels, scores, t)
    acc = scores >= t
    return {"threshold": float(t), "far": rep["far"], "frr": rep["frr"], "accuracy": rep["accuracy"],
            "confusion_matrix": rep["confusion_matrix"], "confusion_matrix_layout":
            "rows = true [spoof, bona fide], columns = predicted [spoof, bona fide]",
            "n_bonafide": int((labels == 1).sum()), "n_spoof": int((labels == 0).sum()),
            "spoof_accepted": int((acc & (labels == 0)).sum()),
            "bonafide_rejected": int((~acc & (labels == 1)).sum())}


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def summary(values: np.ndarray) -> dict[str, float] | None:
    values = np.asarray(values, float)
    if values.size == 0:
        return None
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {"n": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4]), "max": float(values.max())}


def stratified_bootstrap(bona: pd.DataFrame, spoof: pd.DataFrame, t: float, reps: int = BOOTSTRAP_REPS,
                         seed: int = SEED) -> dict[str, Any]:
    """95% CIs of EER, FAR at T and FRR at T, resampling bona fide and spoof SPEAKERS independently
    (the two groups are disjoint speaker populations, risk L14)."""
    rng = np.random.default_rng(seed)
    bg = [g["llr"].to_numpy(float) for _, g in bona.groupby("speaker")]
    sg = [g["llr"].to_numpy(float) for _, g in spoof.groupby("speaker")]
    eers, fars, frrs = [], [], []
    for _ in range(reps):
        b = np.concatenate([bg[i] for i in rng.integers(0, len(bg), len(bg))])
        s = np.concatenate([sg[i] for i in rng.integers(0, len(sg), len(sg))])
        y = np.r_[np.ones(b.size), np.zeros(s.size)].astype(int)
        eers.append(compute_eer(y, np.r_[b, s])[0])
        fars.append(float((s >= t).mean()))
        frrs.append(float((b < t).mean()))

    def ci(v: list[float]) -> list[float]:
        lo, hi = np.percentile(v, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {"replicates": reps, "seed": seed, "bonafide_speakers": len(bg), "spoof_speakers": len(sg),
            "eer_ci95": ci(eers), "far_at_T_ci95": ci(fars), "frr_at_T_ci95": ci(frrs),
            "method": "speaker bootstrap, bona fide and spoof speakers resampled independently"}


def per_speaker(df: pd.DataFrame, t: float, accepted_is_error: bool) -> list[dict[str, Any]]:
    out = []
    for spk, g in df.groupby("speaker"):
        acc = (g["llr"].to_numpy(float) >= t)
        errors = acc if accepted_is_error else ~acc
        out.append({"speaker": spk, "n": int(len(g)), "errors": int(errors.sum()),
                    "rate": float(errors.mean()), "median_llr": float(np.median(g["llr"]))})
    return out


def counts(scored: pd.DataFrame) -> dict[str, Any]:
    return {"files": int(len(scored)), "quality_rejected": int((~scored["quality_ok"]).sum()),
            "errors": int((scored["error"] != "").sum()),
            "scored_model_level": int(len(usable(scored))),
            "quality_rejected_reasons": {k: int(v) for k, v in
                                         scored.loc[~scored["quality_ok"], "quality_errors"].value_counts().items()}}


# ---------------------------------------------------------------------------- plots
def roc_det_plots(labels: np.ndarray, scores: np.ndarray, t: float, out: Path, title: str,
                  prefix: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    from sklearn.metrics import roc_curve

    far, tpr, _ = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    frr = 1 - tpr
    far_t = float((scores[labels == 0] >= t).mean())
    frr_t = float((scores[labels == 1] < t).mean())
    files = []

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(far, tpr, lw=1.5)
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.scatter([far_t], [1 - frr_t], c="red", zorder=3, label=f"T = {t:g}")
    ax.set(xlabel="False acceptance rate (A01 accepted)", ylabel="1 − FRR (bona fide accepted)",
           title=f"ROC — {title}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_roc.png", dpi=120)
    plt.close(fig)
    files.append(f"{prefix}_roc.png")

    eps = 1e-4
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(norm.ppf(np.clip(far, eps, 1 - eps)), norm.ppf(np.clip(frr, eps, 1 - eps)), lw=1.5)
    ax.scatter([norm.ppf(np.clip(far_t, eps, 1 - eps))], [norm.ppf(np.clip(frr_t, eps, 1 - eps))], c="red",
               zorder=3, label=f"T = {t:g}")
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    ax.set_xticks(norm.ppf(ticks), [f"{100 * v:g}%" for v in ticks])
    ax.set_yticks(norm.ppf(ticks), [f"{100 * v:g}%" for v in ticks])
    ax.set(xlabel="FAR (A01 accepted)", ylabel="FRR (bona fide rejected)", title=f"DET — {title}")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_det.png", dpi=120)
    plt.close(fig)
    files.append(f"{prefix}_det.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(np.percentile(scores, 0.5), np.percentile(scores, 99.5), 80)
    ax.hist(scores[labels == 1], bins=bins, alpha=0.6, density=True, label="bona fide")
    ax.hist(scores[labels == 0], bins=bins, alpha=0.6, density=True, label="A01 spoof")
    ax.axvline(t, c="red", ls="--", label=f"T = {t:g}")
    ax.set(xlabel="LLR = log p(x|bona fide) − log p(x|spoof)", ylabel="density", title=f"Scores — {title}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_scores.png", dpi=120)
    plt.close(fig)
    files.append(f"{prefix}_scores.png")
    return files


def confusion_plot(matrix: list[list[int]], out: Path, title: str, name: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    m = np.asarray(matrix)
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["spoof", "bona fide"])
    ax.set_yticks([0, 1], ["A01 spoof", "bona fide"])
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)
    return name


# ---------------------------------------------------------------------------- Step 2
def run_calibrate(home: Path, root: Path, workers: int, base: Path | None = None,
                  scorer: Callable[..., list[dict[str, Any]]] = score_paths,
                  project: Path | None = None, strict_hashes: bool = True) -> Path:
    inp = check_inputs(home, root, ["dev"], project, strict_hashes)
    df = load_cal_set(root)
    files = protected_files(inp, ["dev"])
    before = hash_all(files)
    out = new_run_dir(base or runs_dir(project), "step2_calibration")
    print(f"Step 2 (CAL): {len(df)} dev files ({int(df['label'].sum())} bona fide, "
          f"{int((df['label'] == 0).sum())} A01); model {inp.version}; output {out}", flush=True)
    t0 = time.time()
    scored = score_frame(df, inp, workers, scorer)
    elapsed = time.time() - t0
    u = usable(scored)
    sel = select_threshold(u)
    t = sel["threshold"]
    y, s = u["label"].to_numpy(int), u["llr"].to_numpy(float)
    predict_check = scored["predict_llr"].notna()
    metrics = {
        "label": "DEVELOPMENT (CAL). Previously examined data; used only to choose T (risk L6).",
        "scope_doc": SCOPE_DOC, "scope_version": SCOPE_VERSION, "model_version": inp.version,
        "set": "CAL = ASVspoof 2019 LA dev bona fide + dev A01",
        "counts": counts(scored), "threshold_rule": "section 6: compute_eer threshold, round(T, 4)",
        "selection": sel, "roc_auc": auc(y, s), "at_T": rates(y, s, t),
        "a01_llr": summary(u.loc[u["label"] == 0, "llr"]), "bonafide_llr": summary(u.loc[u["label"] == 1, "llr"]),
        "predict_path_check": {"files": int(predict_check.sum()),
                               "max_abs_difference": float((scored.loc[predict_check, "predict_llr"]
                                                            - scored.loc[predict_check, "llr"]).abs().max())
                               if predict_check.any() else None},
    }
    scored.to_csv(out / "cal_scores.csv", index=False)
    plots = roc_det_plots(y, s, t, out, "CAL (dev A01, development)", "cal")
    plots.append(confusion_plot(metrics["at_T"]["confusion_matrix"], out, f"CAL at T = {t:g}", "cal_confusion.png"))
    after = hash_all(files)
    threshold = {"threshold": t, "threshold_raw": sel["threshold_raw"], "model_version": inp.version,
                 "rule": metrics["threshold_rule"], "n_bonafide": sel["n_bonafide"], "n_a01": sel["n_a01"],
                 "scoring_path": "load_audio_file -> preprocess() -> GmmAntiSpoofDetector (mean frame LLR)",
                 "within_tolerance": sel["within_tolerance"], "expected": EXPECTED_T,
                 "accept_rule": "bona fide when LLR >= threshold", "scope": ATTACK}
    write_json(out / "threshold.json", threshold)
    write_json(out / "metrics.json", metrics)
    write_json(out / "run_info.json", _run_info(inp, elapsed, workers, before, after, plots, "step2_calibrate"))
    write_output_hashes(out)
    print(f"Step 2: T = {t} (raw {sel['threshold_raw']:.6f}; expected {EXPECTED_T}, difference "
          f"{sel['difference_from_expected']:.6f}); dev A01 EER {sel['dev_a01_eer']:.2%}; "
          f"n = {sel['n_bonafide']} bona fide + {sel['n_a01']} A01 (quality-passing)", flush=True)
    if before != after:
        raise A01Error("A protected input changed during the run.")
    if not sel["within_tolerance"]:
        raise A01Error(f"T = {t} differs from the expected {EXPECTED_T} by more than {T_TOLERANCE}: "
                       "investigate before Step 3 (section 6.5).")
    return out


def _run_info(inp: Inputs, elapsed: float, workers: int, before: dict[str, str], after: dict[str, str],
              plots: list[str], step: str, **extra: Any) -> dict[str, Any]:
    return {"created": datetime.now().isoformat(timespec="seconds"), "step": step, "argv": sys.argv,
            "scope_doc": SCOPE_DOC, "scope_version": SCOPE_VERSION, "model_version": inp.version,
            "model_dir": str(inp.model_dir), "configured_threshold_unchanged": inp.configured_threshold,
            "settings_source": inp.settings_source, "settings": inp.settings.to_dict(),
            "workers": workers, "scoring_seconds": round(elapsed, 1), "python": platform.python_version(),
            "input_checks": inp.checks, "inputs_before": before, "inputs_after": after,
            "inputs_unchanged": before == after, "plots": plots,
            "note": "Nothing was registered and no threshold was applied.", **extra}


# ---------------------------------------------------------------------------- Step 3
def read_calibration(cal_run: Path) -> tuple[float, dict[str, Any], pd.DataFrame]:
    """T and the CAL scores of a Step 2 run, both SHA-verified."""
    refuse_eval(cal_run)
    threshold = json.loads(verified_output_file(cal_run, "threshold.json").read_text(encoding="utf-8"))
    if not threshold.get("within_tolerance") or threshold.get("scope") != ATTACK:
        raise A01Error("The Step 2 output is not a valid A01 calibration within tolerance.")
    t = threshold["threshold"]
    if not isinstance(t, (int, float)) or not math.isfinite(t) or round(t, 4) != t:
        raise A01Error(f"Invalid threshold in the Step 2 output: {t!r}")
    cal = pd.read_csv(verified_output_file(cal_run, "cal_scores.csv"), keep_default_na=False,
                      na_values=[""], dtype={"quality_errors": str, "error": str})
    cal["error"] = cal["error"].fillna("")
    cal["quality_errors"] = cal["quality_errors"].fillna("")
    cal["quality_ok"] = cal["quality_ok"].astype(str).str.lower().eq("true")
    return float(t), threshold, cal


def run_evaluate(home: Path, root: Path, cal_run: Path, workers: int, check_only: bool = False,
                 base: Path | None = None, scorer: Callable[..., list[dict[str, Any]]] = score_paths,
                 project: Path | None = None, strict_hashes: bool = True) -> Path | None:
    inp = check_inputs(home, root, ["train", "dev"], project, strict_hashes)
    t, threshold, cal = read_calibration(cal_run)
    if threshold.get("model_version") != inp.version:
        raise A01Error("The calibration was made for a different model version.")
    spoof_df = load_ind_spoof_set(root)
    bona_ds = cal[cal["label"] == 1]
    if not bona_ds["file_id"].str.startswith(DEV_PREFIX).all():
        raise A01Error("IND-BONA-DS must be dev bona fide (LA_D_) only.")
    speakers = sorted(spoof_df["speaker"].unique())
    print(f"Step 3 (IND-SPOOF): {len(spoof_df)} train A01 files, {len(speakers)} speakers; "
          f"IND-BONA-DS: {len(bona_ds)} dev bona fide (scores from the SHA-verified Step 2 output); "
          f"T = {t}", flush=True)
    base = base or runs_dir(project)
    base.mkdir(parents=True, exist_ok=True)
    if check_only:
        lock = base / EVAL_LOCK
        print(f"CHECK ONLY: inputs verified; nothing scored. Lock present: {lock.exists()}", flush=True)
        return None
    files = protected_files(inp, ["train", "dev"])
    before = hash_all(files)
    lock_once(base / EVAL_LOCK, {"created": datetime.now().isoformat(timespec="seconds"),
                                 "calibration_run": str(cal_run), "threshold": t, "files": int(len(spoof_df))})
    out = new_run_dir(base, "step3_ind_spoof")
    t0 = time.time()
    scored = score_frame(spoof_df, inp, workers, scorer)
    elapsed = time.time() - t0
    spoof_u = usable(scored)
    bona_u = usable(bona_ds)
    y = np.r_[np.ones(len(bona_u)), np.zeros(len(spoof_u))].astype(int)
    s = np.r_[bona_u["llr"].to_numpy(float), spoof_u["llr"].to_numpy(float)]
    eer, eer_t = compute_eer(y, s)
    at_t = rates(y, s, t)
    d3 = float((spoof_u["llr"].to_numpy(float) >= t).mean())
    # System level: a quality-check failure is a rejection (the app never accepts it).
    sys_spoof_acc = (scored["quality_ok"] & (scored["llr"].astype(float) >= t)).to_numpy()
    sys_bona_acc = (bona_ds["quality_ok"] & (bona_ds["llr"].astype(float) >= t)).to_numpy()
    criteria = {
        "D1": {"description": "Dev A01 calibration recorded", "pass": True, "calibration_run": str(cal_run),
               "threshold": t, "n_bonafide": threshold["n_bonafide"], "n_a01": threshold["n_a01"]},
        "D2": {"description": "Independent A01 EER (IND-SPOOF vs IND-BONA-DS)", "value": eer,
               "limit": LIMITS["D2_a01_eer_max"], "pass": bool(eer <= LIMITS["D2_a01_eer_max"])},
        "D3": {"description": "A01 FAR at T (IND-SPOOF)", "value": d3, "limit": LIMITS["D3_a01_far_max"],
               "pass": bool(d3 <= LIMITS["D3_a01_far_max"]),
               "accepted": int((spoof_u["llr"] >= t).sum()), "n": int(len(spoof_u))},
    }
    dataset_ready = all(c["pass"] for c in criteria.values())
    metrics = {
        "label": "INDEPENDENT A01 EVALUATION (Step 3). IND-SPOOF was never scored before this run.",
        "scope_doc": SCOPE_DOC, "scope_version": SCOPE_VERSION, "model_version": inp.version,
        "threshold": t, "calibration_run": str(cal_run),
        "ind_spoof": {"set": "ASVspoof 2019 LA train A01 (LA_T_)", "speakers": speakers,
                      "counts": counts(scored), "llr": summary(spoof_u["llr"])},
        "ind_bona_ds": {"set": "ASVspoof 2019 LA dev bona fide (LA_D_), scores from Step 2",
                        "counts": counts(bona_ds), "llr": summary(bona_u["llr"]),
                        "note": "EER does not depend on T, so CAL's use of these files does not bias D2"},
        "criteria": criteria, "dataset_a01_ready": dataset_ready,
        "eer": eer, "eer_threshold": eer_t, "roc_auc": auc(y, s), "at_T": at_t,
        "at_eer_point": rates(y, s, eer_t),
        "system_level_at_T": {"description": "quality-check failures counted as rejections",
                              "far": float(sys_spoof_acc.mean()), "frr": float((~sys_bona_acc).mean()),
                              "n_spoof": int(sys_spoof_acc.size), "n_bonafide": int(sys_bona_acc.size)},
        "per_speaker_far": per_speaker(spoof_u, t, accepted_is_error=True),
        "bootstrap": stratified_bootstrap(bona_u, spoof_u, t),
        "predict_path_check": {"files": int(scored["predict_llr"].notna().sum()),
                               "max_abs_difference": float((scored["predict_llr"] - scored["llr"]).abs().max())
                               if scored["predict_llr"].notna().any() else None},
        "disclosures": ["L1: the 20 IND-SPOOF speakers' real voices trained the bona fide GMM",
                        "L2: same A01 TTS system as CAL; new utterances and speakers, not a new attack system",
                        "L14: IND-SPOOF (train speakers) and IND-BONA-DS (dev speakers) are disjoint groups",
                        "A01 only: A02-A06 and unknown attacks are not covered"],
    }
    scored.to_csv(out / "ind_spoof_scores.csv", index=False)
    plots = roc_det_plots(y, s, t, out, "IND-SPOOF (train A01) vs dev bona fide", "ind")
    plots.append(confusion_plot(at_t["confusion_matrix"], out, f"Independent A01 at T = {t:g}", "ind_confusion.png"))
    after = hash_all(files)
    write_json(out / "metrics.json", metrics)
    write_json(out / "run_info.json", _run_info(inp, elapsed, workers, before, after, plots, "step3_evaluate",
                                                calibration_run=str(cal_run),
                                                calibration_threshold_sha256=sha256_file(cal_run / "threshold.json")))
    write_output_hashes(out)
    print(f"Step 3: A01 EER {eer:.2%} (D2 limit 5%: {'PASS' if criteria['D2']['pass'] else 'FAIL'}); "
          f"A01 FAR at T {d3:.2%} (D3 limit 10%: {'PASS' if criteria['D3']['pass'] else 'FAIL'}); "
          f"Dataset A01 READY: {dataset_ready}", flush=True)
    if before != after:
        raise A01Error("A protected input changed during the run.")
    return out


# ---------------------------------------------------------------------------- Step 4
def quality_only(paths: Sequence[Path], settings: Settings) -> list[dict[str, Any]]:
    """Application quality check for each file. No anti-spoofing model is loaded: no LLR is computed."""
    from voice_auth.audio.preprocessing import load_audio_file, preprocess

    out = []
    for p in paths:
        row: dict[str, Any] = {"file": str(p)}
        try:
            audio, sr = load_audio_file(p)
            processed = preprocess(audio, sr, settings)
            q = processed.quality.summary()
            row.update(quality_ok=bool(processed.ok), errors="; ".join(q["errors"]),
                       warnings="; ".join(q.get("warnings", [])), duration_s=q["duration_s"],
                       speech_s=q["speech_s"], snr_db=q["snr_db"], level_dbfs=q["level_dbfs"],
                       source_sample_rate=int(sr))
        except Exception as exc:
            row.update(quality_ok=False, errors=f"{type(exc).__name__}: {exc}")
        out.append(row)
    return out


def wav_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".wav" and p.is_file())


def read_participants(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in MIC_PARTICIPANT_COLUMNS if c not in df.columns]
    if missing:
        raise A01Error(f"{path.name} lacks column(s): {', '.join(missing)}")
    if df["file"].duplicated().any():
        raise A01Error("Duplicate file entries in the participant sheet.")
    if not df["consent"].str.strip().str.lower().isin({"yes", "signed", "true"}).all():
        raise A01Error("Every MIC recording needs recorded consent (consent = yes/signed).")
    if not df["previously_recorded"].str.strip().str.lower().isin({"yes", "no", "true", "false"}).all():
        raise A01Error("Fill in previously_recorded (yes/no) for every recording.")
    return df


def run_mic_lock(mic_dir: Path, participants_csv: Path, settings: Settings, base: Path | None = None,
                 project: Path | None = None) -> Path:
    """Lock the MIC manifest (section 8). Quality only, no LLR. Refuses section 11 recordings."""
    mic_dir = Path(mic_dir)
    refuse_eval(mic_dir)
    proj = project or project_root()
    for forbidden in (proj, proj.parent / "demo_home"):
        try:
            mic_dir.resolve().relative_to(forbidden.resolve())
            raise A01Error(f"MIC recordings must be stored outside the project and demo_home ({forbidden}).")
        except ValueError:
            pass
    sheet = read_participants(participants_csv)
    files = wav_files(mic_dir)
    rel = {p.relative_to(mic_dir).as_posix(): p for p in files}
    listed = set(sheet["file"].str.replace("\\", "/", regex=False))
    if listed != set(rel):
        raise A01Error(f"The participant sheet and the folder differ: only in sheet {sorted(listed - set(rel))[:5]}, "
                       f"only in folder {sorted(set(rel) - listed)[:5]}")
    quality = {Path(r["file"]).relative_to(mic_dir).as_posix(): r for r in quality_only(files, settings)}
    rows = []
    for _, r in sheet.iterrows():
        f = r["file"].replace("\\", "/")
        digest = sha256_file(rel[f])
        if digest in EXCLUDED_MIC_SHA256:
            raise A01Error(f"{f} is a previously scored recording (section 11) and may not be part of MIC.")
        q = quality[f]
        rows.append({**{c: r[c] for c in MIC_PARTICIPANT_COLUMNS}, "file": f, "sha256": digest,
                     "duration_s": q.get("duration_s"), "quality_ok_at_lock": q.get("quality_ok"),
                     "quality_errors_at_lock": q.get("errors", "")})
    manifest = pd.DataFrame(rows)
    if manifest["sha256"].duplicated().any():
        raise A01Error("Two MIC files have identical content.")
    n_rec, n_spk = len(manifest), manifest["speaker"].nunique()
    out = new_run_dir(base or runs_dir(project), "step4_mic_manifest")
    manifest.to_csv(out / MIC_MANIFEST, index=False)
    info = {"created": datetime.now().isoformat(timespec="seconds"), "mic_dir": str(mic_dir.resolve()),
            "participants_csv": str(participants_csv), "participants_csv_sha256": sha256_file(participants_csv),
            "manifest_sha256": sha256_file(out / MIC_MANIFEST), "recordings": n_rec, "speakers": int(n_spk),
            "new_speakers": int(manifest.loc[~manifest["previously_recorded"].str.lower().isin({"yes", "true"}),
                                             "speaker"].nunique()),
            "quality_failures_at_lock": int((~manifest["quality_ok_at_lock"].astype(bool)).sum()),
            "M3_preview": {"recordings": n_rec, "speakers": int(n_spk),
                           "meets": bool(n_rec >= LIMITS["M3_min_recordings"] and n_spk >= LIMITS["M3_min_speakers"])},
            "note": "Quality check only; no anti-spoofing score was computed. After this lock no file may be "
                    "added, removed or replaced (section 8)."}
    write_json(out / MIC_LOCK_INFO, info)
    write_output_hashes(out)
    print(f"Step 4 lock: {n_rec} recordings from {n_spk} speakers; manifest SHA-256 {info['manifest_sha256']}; "
          f"quality failures at lock {info['quality_failures_at_lock']}. Output {out}", flush=True)
    return out


def run_mic_score(home: Path, cal_run: Path, manifest_run: Path, base: Path | None = None,
                  scorer: Callable[..., list[dict[str, Any]]] = score_paths, project: Path | None = None,
                  strict_hashes: bool = True, channel: str = "phone") -> Path:
    """Score the locked MIC set ONCE at T (M1-M3). Every file hash is checked against the manifest."""
    refuse_eval(home, cal_run, manifest_run)
    settings, source = read_settings(home / "data" / "voice_auth.db")
    backend = load_backend_config(home / "artifacts")
    model_dir = home / "artifacts" / backend.model_path
    problem = check_gmm_dir(model_dir, settings)
    if backend.backend != LFCC_GMM or problem:
        raise A01Error(f"LFCC-GMM not usable: {problem or 'backend is not lfcc_gmm'}")
    t, threshold, _ = read_calibration(cal_run)
    manifest = pd.read_csv(verified_output_file(manifest_run, MIC_MANIFEST), dtype=str, keep_default_na=False)
    lock_info = json.loads(verified_output_file(manifest_run, MIC_LOCK_INFO).read_text(encoding="utf-8"))
    mic_dir = Path(lock_info["mic_dir"])
    paths = [mic_dir / f for f in manifest["file"]]
    for p, digest in zip(paths, manifest["sha256"]):
        if not p.is_file() or sha256_file(p) != digest:
            raise A01Error(f"{p} is missing or differs from the locked manifest.")
    version = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))["version"]
    if version != threshold.get("model_version"):
        raise A01Error("The calibration was made for a different model version.")
    inp = Inputs(home, Path(), settings, source, model_dir, version, backend.llr_threshold, {})
    files = [home / "artifacts" / BACKEND_FILE, home / "data" / "voice_auth.db", *paths,
             *sorted(p for p in model_dir.iterdir() if p.is_file())]
    before = hash_all(files)
    if channel not in MIC_CHANNELS:
        raise A01Error(f"channel must be one of {MIC_CHANNELS}")
    base = base or runs_dir(project)
    lock_once(base / (MIC_SCORE_LOCK if channel == "phone" else MIC_PC_SCORE_LOCK),
              {"created": datetime.now().isoformat(timespec="seconds"), "channel": channel,
               "manifest_run": str(manifest_run), "threshold": t, "files": len(paths)})
    out = new_run_dir(base, "step4_mic_scores" if channel == "phone" else "step4_mic_pc_scores")
    df = manifest.copy()
    df["path"] = [str(p) for p in paths]
    df["label"] = 1
    t0 = time.time()
    scored = score_frame(df, inp, 1, scorer)
    elapsed = time.time() - t0
    # Section 8: a locked file that fails the quality check at scoring time counts as a rejection.
    accepted = (scored["quality_ok"] & (scored["llr"].astype(float) >= t)).to_numpy()
    rejected = int((~accepted).sum())
    n, n_spk = len(scored), scored["speaker"].nunique()
    frr = rejected / n if n else math.nan
    m3 = bool(n >= LIMITS["M3_min_recordings"] and n_spk >= LIMITS["M3_min_speakers"])
    criteria = {
        "M1": {"description": "Bona fide FRR at T (MIC)", "value": frr, "limit": LIMITS["M1_frr_max"],
               "rejected": rejected, "n": n, "pass": bool(frr <= LIMITS["M1_frr_max"])},
        "M2": {"description": "Genuine microphone rejection at T (same measurement as M1)", "value": frr,
               "limit": LIMITS["M2_mic_rejection_max"], "pass": bool(frr <= LIMITS["M2_mic_rejection_max"])},
        "M3": {"description": "MIC set size", "recordings": n, "speakers": int(n_spk),
               "limit": f">= {LIMITS['M3_min_recordings']} recordings from >= {LIMITS['M3_min_speakers']} speakers",
               "pass": m3},
    }
    rng = np.random.default_rng(SEED)
    groups = [accepted[(scored["speaker"] == s).to_numpy()] for s in sorted(scored["speaker"].unique())]
    boot = [1 - np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
            for _ in range(BOOTSTRAP_REPS)] if groups else []
    metrics = {
        "label": "MIC VALIDATION (Step 4). Fresh genuine microphone recordings, scored once.",
        "channel": channel, "decides_readiness": channel == "phone",
        "channel_note": ("MIC-PHONE: own phones, remote, converted by mic-import (protocol v1.1)" if channel == "phone"
                         else "MIC-PC: PC microphone; confirmatory, reported only (protocol v1.1)"),
        "threshold": t, "calibration_run": str(cal_run), "manifest_run": str(manifest_run),
        "manifest_sha256": lock_info["manifest_sha256"], "criteria": criteria,
        "operational_mic_pass": all(c["pass"] for c in criteria.values()),
        "quality_failures_at_scoring": int((~scored["quality_ok"]).sum()),
        "per_speaker_frr": [{"speaker": s, "n": int(g.size), "rejected": int((~g).sum()), "frr": float((~g).mean())}
                            for s, g in zip(sorted(scored["speaker"].unique()), groups)],
        "frr_bootstrap_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])] if boot else None,
        "llr": summary(usable(scored)["llr"]),
        "confidence_note": f"With {n} recordings, one rejection changes the FRR by {100 / max(n, 1):.1f} points.",
    }
    scored.to_csv(out / "mic_scores.csv", index=False)
    after = hash_all(files)
    write_json(out / "metrics.json", metrics)
    write_json(out / "run_info.json", _run_info(inp, elapsed, 1, before, after, [], "step4_mic_score"))
    write_output_hashes(out)
    print(f"Step 4: FRR {frr:.2%} ({rejected}/{n}); M1 {'PASS' if criteria['M1']['pass'] else 'FAIL'}, "
          f"M2 {'PASS' if criteria['M2']['pass'] else 'FAIL'}, M3 {'PASS' if m3 else 'FAIL'}", flush=True)
    if before != after:
        raise A01Error("A protected input changed during the run.")
    return out


# ---------------------------------------------------------------------------- Step 4 (v1.1): MIC-PHONE import
RAW_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".3gp", ".amr", ".mp4"}
SOUNDFILE_EXTENSIONS = {".wav", ".flac", ".ogg", ".opus", ".mp3"}
IMPORT_MANIFEST = "import_manifest.csv"


def find_ffmpeg(project: Path | None = None) -> Path | None:
    import shutil

    local = (project or project_root()) / "tools" / "ffmpeg" / "ffmpeg.exe"
    if local.is_file():
        return local
    found = shutil.which("ffmpeg")
    return Path(found) if found else None


def decode_raw(path: Path, ffmpeg: Path | None) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Decode a received file WITHOUT any processing: (frames[, channels]) float32, sample rate, format info."""
    import soundfile as sf

    ext = path.suffix.lower()
    if ext in SOUNDFILE_EXTENSIONS:
        info = sf.info(str(path))
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return audio, int(sr), {"decoder": f"soundfile/libsndfile {sf.__libsndfile_version__}",
                                "format": info.format, "subtype": info.subtype, "channels": info.channels}
    if ffmpeg is None:
        raise A01Error(f"{path.name}: {ext} files need ffmpeg (not available). Tell the assistant; nothing was "
                       "converted.")
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "decoded.wav"  # lossless float WAV at the ORIGINAL rate and channel count
        subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-c:a", "pcm_f32le", str(out)],
                       check=True, capture_output=True)
        audio, sr = sf.read(str(out), dtype="float32", always_2d=False)
        channels = 1 if audio.ndim == 1 else audio.shape[1]
    return audio, int(sr), {"decoder": f"ffmpeg {ffmpeg} (sha256 {sha256_file(ffmpeg)[:16]}…)",
                            "format": ext.lstrip("."), "subtype": "", "channels": channels}


def run_mic_import(raw_dir: Path, out_dir: Path, settings: Settings | None = None, project: Path | None = None,
                   ffmpeg: Path | None = None) -> Path:
    """v1.1 MIC-PHONE: convert received phone recordings to 16 kHz mono 16-bit WAV (format change only).

    ``raw_dir/<speaker>/<files>`` -> ``out_dir/<speaker>/<stem>.wav`` with ``import_manifest.csv`` (raw and WAV
    SHA-256, original format) and a ``participants.csv`` to complete (consent, previously_recorded) before
    ``mic-lock``. No trimming, gain change, filtering or denoising; quality check only (no LLR).
    """
    from voice_auth.audio.preprocessing import resample, save_audio_file, to_mono

    settings = settings or Settings()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    refuse_eval(raw_dir, out_dir)
    proj = (project or project_root()).resolve()
    for folder in (raw_dir, out_dir):
        for forbidden in (proj, proj.parent / "demo_home"):
            if folder.resolve() == forbidden or forbidden in folder.resolve().parents:
                raise A01Error(f"MIC recordings must stay outside the project and demo_home ({forbidden}).")
    if out_dir.exists():
        raise A01Error(f"{out_dir} exists; the import never overwrites (use a new folder).")
    speakers = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    files = [(spk.name, f) for spk in speakers for f in sorted(spk.iterdir())
             if f.is_file() and f.suffix.lower() in RAW_AUDIO_EXTENSIONS]
    if not files:
        raise A01Error(f"No audio files in {raw_dir}\\<speaker>\\ folders.")
    others = [f for spk in speakers for f in spk.iterdir() if f.is_file() and f.suffix.lower()
              not in RAW_AUDIO_EXTENSIONS]
    digests = [sha256_file(f) for _, f in files]
    if len(set(digests)) != len(digests):
        raise A01Error("Two received files are identical; ask the speaker which one is correct.")
    bad = [f.name for (_, f), d in zip(files, digests) if d in EXCLUDED_MIC_SHA256]
    if bad:
        raise A01Error(f"Previously scored recordings may not be part of MIC (section 11): {bad}")
    ffmpeg = ffmpeg or find_ffmpeg(project)
    decoded = [decode_raw(f, ffmpeg) for _, f in files]  # decode everything first: fail before writing
    out_dir.mkdir(parents=True)
    rows, sheet = [], []
    for (spk, f), digest, (audio, sr, info) in zip(files, digests, decoded):
        mono = to_mono(audio)
        wav = resample(mono, sr, settings.sample_rate) if sr != settings.sample_rate else mono.astype(np.float32)
        rel = f"{spk}/{f.stem}.wav"
        if (out_dir / rel).exists():
            raise A01Error(f"Two files of {spk} share the name {f.stem}; rename one in the raw folder.")
        save_audio_file(out_dir / rel, wav, settings.sample_rate)
        rows.append({"file": rel, "speaker": spk, "raw_file": f"{spk}/{f.name}", "raw_sha256": digest,
                     "raw_format": info["format"], "raw_subtype": info["subtype"], "raw_sample_rate": sr,
                     "raw_channels": info["channels"], "raw_duration_s": round(mono.size / sr, 3),
                     "decoder": info["decoder"], "wav_sha256": sha256_file(out_dir / rel),
                     "wav_duration_s": round(wav.size / settings.sample_rate, 3),
                     "samples_clipped": int(np.sum(np.abs(wav) > 1.0))})
        sheet.append({"file": rel, "speaker": spk, "previously_recorded": "", "consent": "",
                      "date": "", "microphone": "own phone (remote)", "room": "remote"})
    quality = {Path(q["file"]).relative_to(out_dir).as_posix(): q
               for q in quality_only([out_dir / r["file"] for r in rows], settings)}
    for r in rows:
        q = quality[r["file"]]
        r.update(quality_ok=q.get("quality_ok"), quality_errors=q.get("errors", ""), speech_s=q.get("speech_s"))
    pd.DataFrame(rows).to_csv(out_dir / IMPORT_MANIFEST, index=False)
    pd.DataFrame(sheet, columns=list(MIC_PARTICIPANT_COLUMNS)).to_csv(out_dir / "participants.csv", index=False)
    n_spk = len({r["speaker"] for r in rows})
    print(f"Imported {len(rows)} files from {n_spk} speakers into {out_dir}. Others ignored: {[o.name for o in others]}")
    for r in rows:
        print(f"  {r['file']:<22} {r['raw_format']:<6} {r['raw_sample_rate']:>6} Hz {r['raw_channels']} ch "
              f"{r['raw_duration_s']:>5.1f} s  quality {'PASS' if r['quality_ok'] else 'FAIL: ' + r['quality_errors']}")
    print("No anti-spoofing score was computed. Next: fill in 'consent' (yes) and 'previously_recorded' (yes/no) "
          f"in {out_dir / 'participants.csv'}, then run mic-lock.")
    return out_dir


# ---------------------------------------------------------------------------- Step 5 record
def build_record(cal_run: Path, eval_run: Path, mic_run: Path | None = None) -> dict[str, Any]:
    """Registry metrics for ``antispoof_lfcc_gmm`` from SHA-verified outputs (no database write).

    The record states the A01 scope, the two readiness levels and the evidence file hashes;
    :mod:`voice_auth.models.a01_readiness` re-checks every limit when the application starts.
    """
    t, threshold, _ = read_calibration(cal_run)
    ev = json.loads(verified_output_file(eval_run, "metrics.json").read_text(encoding="utf-8"))
    if ev.get("threshold") != t or ev.get("model_version") != threshold.get("model_version"):
        raise A01Error("The evaluation does not belong to this calibration.")
    record: dict[str, Any] = {
        "scope": ATTACK, "scope_doc": SCOPE_DOC, "scope_version": SCOPE_VERSION,
        "statement": "A01 only. A02-A06 and unknown attacks are not covered.",
        "calibration": {"partition": "dev", "attack": ATTACK, "n": threshold["n_bonafide"] + threshold["n_a01"],
                        "n_bonafide": threshold["n_bonafide"], "n_a01": threshold["n_a01"], "threshold": t,
                        "run": str(cal_run), "threshold_sha256": sha256_file(cal_run / "threshold.json")},
        "dataset": {"threshold": t, "a01_eer": ev["criteria"]["D2"]["value"], "a01_far": ev["criteria"]["D3"]["value"],
                    "n_spoof": ev["criteria"]["D3"]["n"], "n_bonafide": ev["at_T"]["n_bonafide"],
                    "roc_auc": ev["roc_auc"], "dataset_a01_ready": ev["dataset_a01_ready"],
                    "run": str(eval_run), "metrics_sha256": sha256_file(eval_run / "metrics.json")},
        "limits": dict(LIMITS),
    }
    if mic_run is not None:
        mic = json.loads(verified_output_file(mic_run, "metrics.json").read_text(encoding="utf-8"))
        if mic.get("channel", "phone") != "phone" or mic.get("decides_readiness") is False:
            raise A01Error("Only the MIC-PHONE run decides M1-M3 (protocol v1.1); MIC-PC is reported only.")
        if mic.get("threshold") != t:
            raise A01Error("The MIC scoring used a different threshold.")
        c = mic["criteria"]
        record["mic"] = {"threshold": t, "frr": c["M1"]["value"], "rejected": c["M1"]["rejected"],
                         "n": c["M3"]["recordings"], "speakers": c["M3"]["speakers"],
                         "operational_mic_pass": mic["operational_mic_pass"], "run": str(mic_run),
                         "channel": mic.get("channel", "phone"),
                         "manifest_sha256": mic["manifest_sha256"],
                         "metrics_sha256": sha256_file(mic_run / "metrics.json")}
    return record


# ---------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="A01-only LFCC-GMM validation (docs/a01_scope.md, locked v1.0)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "evaluate", "mic-score"):
        sp = sub.add_parser(name)
        sp.add_argument("--home", required=True, help="VoiceID data folder (read only)")
        sp.add_argument("--asvspoof-root", default=DEFAULT_ROOT)
        sp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        if name != "calibrate":
            sp.add_argument("--calibration", required=True, help="Step 2 output folder")
    sub.choices["evaluate"].add_argument("--check-only", action="store_true",
                                         help="verify inputs and file lists only; nothing is scored")
    sub.choices["mic-score"].add_argument("--manifest", required=True, help="Step 4 manifest folder")
    sub.choices["mic-score"].add_argument("--channel", required=True, choices=MIC_CHANNELS,
                                          help="phone = MIC-PHONE (decides M1-M3); pc = MIC-PC (reported only)")
    pc = sub.add_parser("mic-precheck", help="quality check only (no LLR) for a folder of WAV files")
    pc.add_argument("--dir", required=True)
    pc.add_argument("--home", help="read settings from this home's database (read only)")
    pl = sub.add_parser("mic-lock", help="lock the MIC manifest (quality only, no LLR)")
    pl.add_argument("--dir", required=True)
    pl.add_argument("--participants", required=True, help=f"CSV with columns {', '.join(MIC_PARTICIPANT_COLUMNS)}")
    pl.add_argument("--home", help="read settings from this home's database (read only)")
    pi = sub.add_parser("mic-import", help="v1.1: convert received phone recordings to 16 kHz WAV (quality only)")
    pi.add_argument("--raw", required=True, help=r"folder with one sub-folder per speaker, e.g. D:\VOICEID-A01-MIC-RAW")
    pi.add_argument("--out", required=True, help=r"NEW folder for the WAV files, e.g. D:\VOICEID-A01-MIC")
    pi.add_argument("--home", help="read settings from this home's database (read only)")
    pr = sub.add_parser("record", help="print the registry record built from verified outputs (no write)")
    pr.add_argument("--calibration", required=True)
    pr.add_argument("--evaluation", required=True)
    pr.add_argument("--mic")
    args = p.parse_args(argv)

    if args.cmd == "calibrate":
        run_calibrate(Path(args.home), Path(args.asvspoof_root), args.workers)
    elif args.cmd == "evaluate":
        run_evaluate(Path(args.home), Path(args.asvspoof_root), Path(args.calibration), args.workers,
                     check_only=args.check_only)
    elif args.cmd == "mic-score":
        run_mic_score(Path(args.home), Path(args.calibration), Path(args.manifest), channel=args.channel)
    elif args.cmd in ("mic-precheck", "mic-lock"):
        settings = read_settings(Path(args.home) / "data" / "voice_auth.db")[0] if args.home else Settings()
        if args.cmd == "mic-precheck":
            rows = quality_only(wav_files(Path(args.dir)), settings)
            w = csv.DictWriter(sys.stdout, fieldnames=["file", "quality_ok", "errors", "duration_s", "speech_s",
                                                       "snr_db", "level_dbfs", "source_sample_rate"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
            print(f"# {sum(r['quality_ok'] for r in rows)}/{len(rows)} pass the quality check. "
                  "No anti-spoofing score was computed.", file=sys.stderr)
        else:
            run_mic_lock(Path(args.dir), Path(args.participants), settings)
    elif args.cmd == "mic-import":
        settings = read_settings(Path(args.home) / "data" / "voice_auth.db")[0] if args.home else Settings()
        run_mic_import(Path(args.raw), Path(args.out), settings)
    elif args.cmd == "record":
        print(json.dumps(build_record(Path(args.calibration), Path(args.evaluation),
                                      Path(args.mic) if args.mic else None), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
