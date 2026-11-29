"""LFCC-GMM DEVELOPMENT calibration and analysis. Experimental evidence only: nothing is registered.

    python -m voice_auth.training.calibrate_gmm_dev --home D:\\...\\demo_home --out D:\\...\\gmm_dev_<ts>
        [--asvspoof-root C:\\datasets\\ASVspoof2019\\LA\\LA] [--workers N] [--limit N] [--mic-dir DIR]

Scores every file of the ASVspoof 2019 LA **development** partition (bona fide and all six attacks
A01-A06) with the LFCC-GMM selected in ``<home>/artifacts/antispoof_backend.json``, through the
application's own path:

    load_audio_file -> preprocess() (standardize, quality check, VAD, peak normalization)
    -> GmmAntiSpoofDetector frames -> mean frame LLR = log p(x|bona fide) - log p(x|spoof)

This is exactly what ``AuthenticationService`` runs (checked on a sample of files against
``GmmAntiSpoofDetector.predict``). Files that fail the application's quality check are recorded
(the application would reject them before anti-spoofing) and kept out of the model-level metrics.

Reported: overall EER and the threshold at the development EER point (bona fide accepted when
``LLR >= threshold``), ROC AUC, FAR / FRR and the confusion matrix at that threshold and at the
configured threshold, per-attack EER / AUC / FAR, the genuine (bona fide) rejection rate,
speaker-bootstrap confidence intervals, and an A04 investigation: score distributions, the
bona fide and spoof GMM log-likelihoods separately, frame-level agreement, a preprocessing
ablation (no silence removal), and per-coefficient feature differences.

Safety (enforced in code and covered by tests):
* the partition is fixed to ``dev`` (no option); every path is checked against the evaluation
  markers before it is read; every file ID must start with ``LA_D_``;
* the database is opened read-only (SQLite ``mode=ro&immutable=1``), only to read the settings;
  ``DatabaseManager`` (whose ``initialize()`` writes) is never used;
* ``antispoof_backend.json`` and the model package are only read; their SHA-256 are compared
  before and after the run; the configured threshold is never changed;
* the selected threshold is written only into the new output folder; ``--out`` must not exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from voice_auth.audio.preprocessing import load_audio_file, normalize_peak, preprocess, standardize
from voice_auth.config.settings import Settings
from voice_auth.models.gmm_antispoof import (
    BACKEND_FILE,
    CONFIG_FILE,
    LFCC_GMM,
    GmmAntiSpoofDetector,
    check_gmm_dir,
    load_backend_config,
)
from voice_auth.training import asvspoof
from voice_auth.training.train_gmm_baseline import is_eval_path
from voice_auth.utils.metrics import classification_report, compute_eer

logger = logging.getLogger(__name__)

PARTITION = "dev"           # fixed: this script never reads any other partition
DEV_PREFIX = "LA_D_"
ATTACKS = ("A01", "A02", "A03", "A04", "A05", "A06")
BONAFIDE_SYSTEM = "-"
DEV_CRITERION_EER = 0.15     # the documented 15% figure, applied here to DEV as experimental evidence
BOOTSTRAP_REPS = 1000
SEED = 20261125
CHECK_EVERY = 100            # every N-th file is also scored with GmmAntiSpoofDetector.predict
DEFAULT_ROOT = r"C:\datasets\ASVspoof2019\LA\LA"
EVIDENCE_NOTE = ("DEVELOPMENT EVIDENCE ONLY. This is not a readiness decision: the documented acceptance "
                 "criterion applies to one full evaluation-partition run, which was not performed. "
                 "Nothing was registered and no threshold was changed.")


class CalibrationError(RuntimeError):
    """The run cannot proceed safely."""


# ----------------------------------------------------------------------- inputs (read-only)
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_settings(db_path: Path) -> tuple[Settings, str]:
    """Application settings from the database, opened READ-ONLY (immutable); defaults if absent."""
    if not db_path.is_file():
        return Settings(), "defaults (no database)"
    uri = f"file:{db_path.as_posix()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = dict(conn.execute("SELECT key, value FROM settings").fetchall())
    values = {}
    for key, raw in rows.items():
        try:
            values[key] = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            values[key] = raw
    known = set(Settings().to_dict())
    return Settings.from_dict({k: v for k, v in values.items() if k in known}), f"read-only: {db_path}"


def protected_inputs(home: Path, model_dir: Path, protocol: Path) -> dict[str, str]:
    """SHA-256 of every input that must not change (checked again after the run)."""
    files = [home / "artifacts" / BACKEND_FILE, home / "data" / "voice_auth.db", protocol]
    files += sorted(p for p in model_dir.iterdir() if p.is_file())
    return {str(p): sha256_file(p) for p in files if p.is_file()}


def load_dev_protocol(root: Path, limit: int | None = None, seed: int = SEED) -> pd.DataFrame:
    """Development protocol rows with labels (1 = bona fide, 0 = spoof), validated."""
    if is_eval_path(root):
        raise CalibrationError("The dataset root points into the evaluation partition.")
    df = asvspoof.load_partition(root, PARTITION)
    if asvspoof.PARTITIONS[PARTITION][1] != "ASVspoof2019.LA.cm.dev.trl.txt":
        raise CalibrationError("Unexpected development protocol name.")
    bad = [p for p in df["path"] if is_eval_path(p)]
    if bad:
        raise CalibrationError(f"Refusing evaluation-partition paths ({len(bad)}), e.g. {bad[0]}")
    if not df["file_id"].str.startswith(DEV_PREFIX).all():
        raise CalibrationError("Every development file ID must start with LA_D_.")
    bona = df["key"] == "bonafide"
    if not ((bona == (df["system"] == BONAFIDE_SYSTEM)).all() and (df["label"] == bona.astype(int)).all()):
        raise CalibrationError("Protocol labels are inconsistent (bona fide must have system '-').")
    unknown = set(df.loc[~bona, "system"]) - set(ATTACKS)
    if unknown:
        raise CalibrationError(f"Unexpected attack systems in the development protocol: {sorted(unknown)}")
    if df["file_id"].duplicated().any():
        raise CalibrationError("Duplicate file IDs in the development protocol.")
    if limit:  # stratified subset: the same number of files from bona fide and from each attack
        keep = [g.sample(n=min(len(g), max(1, limit // 7)), random_state=seed).index
                for _, g in df.groupby("system")]
        df = df.loc[np.concatenate(keep)].sort_index()
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------- scoring (worker)
_W: dict[str, Any] = {}


def _init_worker(model_dir: str, settings: dict[str, Any], threshold: float) -> None:
    s = Settings.from_dict(settings)
    _W["settings"] = s
    _W["detector"] = GmmAntiSpoofDetector.load(Path(model_dir), s, threshold)


def _frame_stats(det: GmmAntiSpoofDetector, signal: np.ndarray, sr: int) -> dict[str, Any]:
    x = det.frames(signal, sr)
    if x.shape[0] == 0:
        raise ValueError("no feature frames")
    bona, spoof = det.bonafide.score_samples(x), det.spoof.score_samples(x)
    diff = bona - spoof
    return {"llr": float(np.mean(diff)), "ll_bonafide": float(np.mean(bona)), "ll_spoof": float(np.mean(spoof)),
            "frac_frames_bonafide": float(np.mean(diff > 0)), "n_frames": int(x.shape[0]),
            "feature_mean": x.mean(axis=0).astype(np.float32)}


def score_one(task: tuple[int, str]) -> dict[str, Any]:
    """Score one file on the application path (+ a no-silence-removal ablation). Never raises."""
    index, path = task
    if is_eval_path(path):  # second guard, inside the worker
        raise CalibrationError(f"Refusing evaluation-partition path: {path}")
    det, s = _W["detector"], _W["settings"]
    row: dict[str, Any] = {"index": index, "error": ""}
    try:
        audio, sr = load_audio_file(path)
        processed = preprocess(audio, sr, s)  # the application's own preprocessing
        q = processed.quality.summary()
        row.update(quality_ok=bool(processed.ok), quality_errors="; ".join(q["errors"]),
                   duration_s=q["duration_s"], speech_s=q["speech_s"], snr_db=q["snr_db"],
                   level_dbfs=q["level_dbfs"])
        if processed.signal.size:
            stats = _frame_stats(det, processed.signal, processed.sample_rate)
            row["feature_mean"] = stats.pop("feature_mean")
            row.update(stats)
            if index % CHECK_EVERY == 0:  # identical to the authentication call
                row["predict_llr"] = float(det.predict(processed.signal, processed.sample_rate, s).score)
        # Ablation: same model, no silence removal (standardize + peak normalization only).
        nv = _frame_stats(det, normalize_peak(standardize(audio, sr, s)), s.sample_rate)
        row["llr_no_vad"] = nv["llr"]
    except Exception as exc:  # recorded, never hidden
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def score_paths(paths: list[str], model_dir: Path, settings: Settings, threshold: float,
                workers: int) -> list[dict[str, Any]]:
    tasks = list(enumerate(paths))
    init = (str(model_dir), settings.to_dict(), threshold)
    start, out = time.time(), []
    if workers <= 1:
        _init_worker(*init)
        for i, t in enumerate(tasks, 1):
            out.append(score_one(t))
            _progress(i, len(tasks), start)
        return out
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=init) as pool:
        for i, row in enumerate(pool.map(score_one, tasks, chunksize=32), 1):
            out.append(row)
            _progress(i, len(tasks), start)
    return out


def _progress(done: int, total: int, start: float) -> None:
    if done % 1000 == 0 or done == total:
        rate = done / max(time.time() - start, 1e-9)
        print(f"  scored {done}/{total} ({rate:.1f} files/s)", flush=True)


# ----------------------------------------------------------------------- metrics
def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def rates_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """FAR (spoof accepted), FRR (bona fide rejected), confusion matrix; accepted when score >= threshold."""
    rep = classification_report(labels, scores, threshold)
    return {"threshold": float(threshold), "far": rep["far"], "frr": rep["frr"],
            "confusion_matrix": rep["confusion_matrix"], "accuracy": rep["accuracy"],
            "n_bonafide": int((labels == 1).sum()), "n_spoof": int((labels == 0).sum()),
            "spoof_accepted": int(((scores >= threshold) & (labels == 0)).sum()),
            "bonafide_rejected": int(((scores < threshold) & (labels == 1)).sum())}


def score_summary(values: np.ndarray) -> dict[str, float]:
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {"n": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4]), "max": float(values.max())}


def bootstrap_eer(df: pd.DataFrame, score: str, reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict[str, Any]:
    """95% CI of the EER, resampling speakers with replacement (files of one speaker are not independent)."""
    rng = np.random.default_rng(seed)
    groups = {spk: g for spk, g in df.groupby("speaker")}
    speakers = list(groups)
    eers = []
    for _ in range(reps):
        sample = pd.concat([groups[s] for s in rng.choice(speakers, size=len(speakers), replace=True)])
        if sample["label"].nunique() < 2:
            continue
        eers.append(compute_eer(sample["label"].to_numpy(), sample[score].to_numpy())[0])
    lo, hi = np.percentile(eers, [2.5, 97.5])
    return {"eer_ci95": [float(lo), float(hi)], "replicates": len(eers), "speakers": len(speakers)}


def cohens_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-dimension standardized mean difference (a - b) / pooled SD."""
    va, vb = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    return (a.mean(axis=0) - b.mean(axis=0)) / np.where(pooled > 0, pooled, np.nan)


def compute_metrics(scores: pd.DataFrame, features: np.ndarray | None, configured: float,
                    with_bootstrap: bool = True) -> dict[str, Any]:
    """All development metrics. ``scores`` has label, system, speaker, llr, llr_no_vad, quality_ok, ..."""
    usable = scores[scores["quality_ok"] & np.isfinite(scores["llr"])].copy()
    y, s = usable["label"].to_numpy(), usable["llr"].to_numpy()
    eer, thr = compute_eer(y, s)
    m: dict[str, Any] = {"note": EVIDENCE_NOTE, "partition": PARTITION}
    m["counts"] = {
        "files": int(len(scores)), "scored_model_level": int(len(usable)),
        "quality_rejected": int((~scores["quality_ok"]).sum()), "errors": int((scores["error"] != "").sum()),
        "per_system": {k: int(v) for k, v in scores["system"].value_counts().sort_index().items()},
        "quality_rejected_per_system": {k: int(v) for k, v in
                                        scores.loc[~scores["quality_ok"], "system"].value_counts().sort_index().items()},
    }
    sel = rates_at(y, s, thr)
    m["overall"] = {"eer": eer, "eer_threshold": thr, "roc_auc": _auc(y, s),
                    "at_selected_threshold": sel, "at_configured_threshold": rates_at(y, s, configured),
                    "genuine_rejection_rate_at_selected": sel["frr"]}
    if with_bootstrap:
        m["overall"]["bootstrap"] = bootstrap_eer(usable, "llr")
    # System level: what the application would do, including the quality check.
    all_y = scores["label"].to_numpy()
    accepted = (scores["quality_ok"] & np.isfinite(scores["llr"]) & (scores["llr"] >= thr)).to_numpy()
    m["system_level_at_selected"] = {
        "description": "includes files the quality check rejects (a rejected file is never accepted)",
        "far": float(accepted[all_y == 0].mean()), "frr": float((~accepted[all_y == 1]).mean())}
    m["criterion"] = {"dev_eer": eer, "limit": DEV_CRITERION_EER, "meets_dev_figure": bool(eer <= DEV_CRITERION_EER),
                      "statement": EVIDENCE_NOTE}

    bona = usable[usable["label"] == 1]
    per = {}
    for attack in ATTACKS:
        att = usable[usable["system"] == attack]
        if att.empty:
            continue
        ya = np.r_[np.ones(len(bona)), np.zeros(len(att))].astype(int)
        sa = np.r_[bona["llr"].to_numpy(), att["llr"].to_numpy()]
        e, t = compute_eer(ya, sa)
        entry = {"n": int(len(att)), "eer": e, "eer_threshold": t, "roc_auc": _auc(ya, sa),
                 "far_at_selected": float((att["llr"] >= thr).mean()),
                 "far_at_configured": float((att["llr"] >= configured).mean()),
                 "llr": score_summary(att["llr"].to_numpy()),
                 "ll_bonafide_mean": float(att["ll_bonafide"].mean()), "ll_spoof_mean": float(att["ll_spoof"].mean()),
                 "frac_frames_bonafide_mean": float(att["frac_frames_bonafide"].mean()),
                 "speech_s_mean": float(att["speech_s"].mean()), "duration_s_mean": float(att["duration_s"].mean())}
        nv = att["llr_no_vad"].to_numpy()
        bnv = bona["llr_no_vad"].to_numpy()
        ok = np.isfinite(nv).all() and np.isfinite(bnv).all()
        if ok:
            e2, _ = compute_eer(ya, np.r_[bnv, nv])
            entry["no_vad_ablation"] = {"eer": e2, "roc_auc": _auc(ya, np.r_[bnv, nv]),
                                        "llr_median": float(np.median(nv))}
        per[attack] = entry
    m["per_attack"] = per
    m["bonafide"] = {"llr": score_summary(bona["llr"].to_numpy()),
                     "ll_bonafide_mean": float(bona["ll_bonafide"].mean()), "ll_spoof_mean": float(bona["ll_spoof"].mean()),
                     "frac_frames_bonafide_mean": float(bona["frac_frames_bonafide"].mean()),
                     "speech_s_mean": float(bona["speech_s"].mean()), "duration_s_mean": float(bona["duration_s"].mean())}
    if np.isfinite(usable["llr_no_vad"]).all():
        e3, t3 = compute_eer(y, usable["llr_no_vad"].to_numpy())
        m["no_vad_ablation_overall"] = {"eer": e3, "eer_threshold": t3, "roc_auc": _auc(y, usable["llr_no_vad"].to_numpy())}

    if features is not None:
        feats = features[usable.index.to_numpy()]
        fb = feats[(usable["label"] == 1).to_numpy()]
        fd: dict[str, Any] = {}
        for attack in ATTACKS:
            fa = feats[(usable["system"] == attack).to_numpy()]
            if len(fa) < 3:
                continue
            d = cohens_d(fa, fb)
            order = np.argsort(-np.abs(np.nan_to_num(d)))
            fd[attack] = {"mean_abs_d": float(np.nanmean(np.abs(d))), "max_abs_d": float(np.nanmax(np.abs(d))),
                          "top_dims": [int(i) for i in order[:5]], "d": [float(v) for v in d]}
        m["feature_differences"] = {"description": "Cohen's d of per-file mean LFCC(+deltas) vs bona fide; "
                                                   "dims 0-19 static, 20-39 delta, 40-59 delta-delta",
                                    "per_attack": fd}
    checked = scores["predict_llr"].dropna() if "predict_llr" in scores else pd.Series(dtype=float)
    if len(checked):
        diff = (scores.loc[checked.index, "llr"] - checked).abs()
        m["application_path_check"] = {"files_checked": int(len(checked)), "max_abs_diff_vs_predict": float(diff.max())}
    return m


def compare_reference(scores: pd.DataFrame, reference_csv: Path) -> dict[str, Any] | None:
    """Compare with the saved experiment scores (experiment preprocessing) for the same files."""
    if not reference_csv.is_file():
        return None
    ref = pd.read_csv(reference_csv)
    merged = scores.merge(ref[["file_id", "score"]], on="file_id", how="inner")
    merged = merged[merged["quality_ok"] & np.isfinite(merged["llr"])]
    if merged.empty:
        return None
    d = (merged["llr"] - merged["score"])
    per = {k: {"n": int(len(g)), "mean_diff": float((g["llr"] - g["score"]).mean()),
               "max_abs_diff": float((g["llr"] - g["score"]).abs().max())} for k, g in merged.groupby("system")}
    return {"reference": str(reference_csv), "matched": int(len(merged)), "max_abs_diff": float(d.abs().max()),
            "mean_abs_diff": float(d.abs().mean()), "per_system": per}


# ----------------------------------------------------------------------- plots
def make_plots(scores: pd.DataFrame, metrics: dict[str, Any], out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    usable = scores[scores["quality_ok"] & np.isfinite(scores["llr"])]
    bona = usable[usable["label"] == 1]["llr"]
    thr = metrics["overall"]["eer_threshold"]
    files = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    bins = np.linspace(np.percentile(usable["llr"], 0.5), np.percentile(usable["llr"], 99.5), 80)
    for ax, attack in zip(axes.ravel(), ATTACKS):
        att = usable[usable["system"] == attack]["llr"]
        ax.hist(bona, bins=bins, alpha=0.55, density=True, label=f"bona fide (n={len(bona)})")
        ax.hist(att, bins=bins, alpha=0.55, density=True, label=f"{attack} (n={len(att)})")
        ax.axvline(thr, color="k", ls="--", lw=1, label=f"dev EER thr {thr:.3f}")
        ax.axvline(0.0, color="grey", ls=":", lw=1, label="configured 0")
        e = metrics["per_attack"].get(attack, {}).get("eer", float("nan"))
        ax.set_title(f"{attack}: per-attack EER {e:.1%}")
        ax.legend(fontsize=7)
    fig.supxlabel("LLR (bona fide - spoof); accepted as bona fide when LLR >= threshold")
    fig.tight_layout()
    fig.savefig(out / "llr_by_attack.png", dpi=110)
    plt.close(fig)
    files.append("llr_by_attack.png")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for attack in ATTACKS:
        att = usable[usable["system"] == attack]["llr"]
        yy = np.r_[np.ones(len(bona)), np.zeros(len(att))]
        fpr, tpr, _ = roc_curve(yy, np.r_[bona, att])
        ax.plot(fpr, tpr, label=f"{attack} (AUC {metrics['per_attack'][attack]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("FAR (spoof accepted)")
    ax.set_ylabel("1 - FRR (bona fide accepted)")
    ax.set_title("ROC per attack (development)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc_by_attack.png", dpi=110)
    plt.close(fig)
    files.append("roc_by_attack.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, g in [("bona fide", usable[usable["label"] == 1])] + \
                    [(a, usable[usable["system"] == a]) for a in ATTACKS]:
        ax.scatter(g["ll_bonafide"], g["ll_spoof"], s=2, alpha=0.25, label=label)
    lims = [usable[["ll_bonafide", "ll_spoof"]].min().min(), usable[["ll_bonafide", "ll_spoof"]].max().max()]
    ax.plot(lims, lims, "k:", lw=1)
    ax.set_xlabel("mean log p(x | bona fide GMM)")
    ax.set_ylabel("mean log p(x | spoof GMM)")
    ax.set_title("Both GMM likelihoods per file (diagonal = LLR 0)")
    ax.legend(markerscale=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gmm_likelihoods.png", dpi=110)
    plt.close(fig)
    files.append("gmm_likelihoods.png")

    fd = metrics.get("feature_differences", {}).get("per_attack", {})
    if fd:
        fig, ax = plt.subplots(figsize=(10, 4))
        for attack, v in fd.items():
            ax.plot(np.abs(v["d"]), label=attack, lw=2.2 if attack == "A04" else 1)
        for x in (19.5, 39.5):
            ax.axvline(x, color="grey", lw=0.8)
        ax.set_xlabel("feature dimension (0-19 LFCC, 20-39 delta, 40-59 delta-delta)")
        ax.set_ylabel("|Cohen's d| vs bona fide")
        ax.set_title("How far each attack's per-file mean features are from bona fide")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "feature_differences.png", dpi=110)
        plt.close(fig)
        files.append("feature_differences.png")
    return files


# ----------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--home", required=True, help="VoiceID data folder (artifacts + data); read only")
    parser.add_argument("--out", required=True, help="NEW output folder (must not exist)")
    parser.add_argument("--asvspoof-root", default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, help="stratified SUBSET (smoke tests only; reported as a subset)")
    parser.add_argument("--mic-dir", help="optional folder of own genuine recordings (supplementary, read only)")
    parser.add_argument("--reference-csv", help="saved experiment dev scores to compare with (optional)")
    parser.add_argument("--no-bootstrap", action="store_true", help="skip the speaker bootstrap (tests)")
    args = parser.parse_args(argv)

    home, out, root = Path(args.home), Path(args.out), Path(args.asvspoof_root)
    if out.exists():
        raise CalibrationError(f"Output folder already exists (never overwritten): {out}")
    if is_eval_path(out) or is_eval_path(home):
        raise CalibrationError("Refusing a path inside the evaluation partition.")
    settings, settings_source = read_settings(home / "data" / "voice_auth.db")
    backend = load_backend_config(home / "artifacts")
    if backend.backend != LFCC_GMM:
        raise CalibrationError(f"{BACKEND_FILE} does not select the LFCC-GMM backend.")
    model_dir = home / "artifacts" / backend.model_path
    problem = check_gmm_dir(model_dir, settings)
    if problem:
        raise CalibrationError(f"LFCC-GMM package problem: {problem}")
    configured = backend.llr_threshold
    version = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))["version"]
    protocol = root / asvspoof.PROTOCOL_DIR / asvspoof.PARTITIONS[PARTITION][1]
    before = protected_inputs(home, model_dir, protocol)

    df = load_dev_protocol(root, args.limit)
    print(f"Development partition: {len(df)} files ({'SUBSET' if args.limit else 'FULL'}), model {version}, "
          f"configured threshold {configured:g} (read only), settings {settings_source}", flush=True)
    t0 = time.time()
    rows = score_paths(df["path"].tolist(), model_dir, settings, configured, args.workers)
    elapsed = time.time() - t0
    rows.sort(key=lambda r: r["index"])
    feats = np.stack([r.pop("feature_mean") if "feature_mean" in r else np.full(60, np.nan, np.float32)
                      for r in rows])
    scored = pd.concat([df.drop(columns=["path"]).reset_index(drop=True),
                        pd.DataFrame(rows).drop(columns=["index"])], axis=1)
    for col in ("llr", "llr_no_vad", "ll_bonafide", "ll_spoof", "frac_frames_bonafide", "n_frames"):
        if col not in scored:
            scored[col] = np.nan
    scored["quality_ok"] = scored.get("quality_ok", False)
    scored["quality_ok"] = scored["quality_ok"].fillna(False).astype(bool)
    scored["error"] = scored["error"].fillna("")

    metrics = compute_metrics(scored, feats, configured, with_bootstrap=not args.no_bootstrap)
    metrics["subset"] = bool(args.limit)
    ref = Path(args.reference_csv) if args.reference_csv else None
    if ref is not None:
        metrics["experiment_path_comparison"] = compare_reference(scored, ref)

    out.mkdir(parents=True)
    thr = metrics["overall"]["eer_threshold"]
    scored["accepted_at_selected"] = scored["quality_ok"] & (scored["llr"] >= thr)
    scored["accepted_at_configured"] = scored["quality_ok"] & (scored["llr"] >= configured)
    scored.to_csv(out / "dev_scores.csv", index=False)
    np.save(out / "feature_means.npy", feats)

    if args.mic_dir:  # supplementary: own genuine recordings through the same path
        mic = sorted(str(p) for p in Path(args.mic_dir).rglob("*.wav"))
        mic_rows = score_paths(mic, model_dir, settings, configured, 1)
        mdf = pd.DataFrame([{k: v for k, v in r.items() if k != "feature_mean"} for r in mic_rows])
        mdf.insert(0, "file", [str(Path(p).relative_to(args.mic_dir)) for p in mic])
        mdf.to_csv(out / "mic_genuine_scores.csv", index=False)
        ok = mdf[mdf["quality_ok"].fillna(False).astype(bool)]
        metrics["supplementary_mic_genuine"] = {
            "folder": args.mic_dir, "files": int(len(mdf)), "scored": int(len(ok)),
            "rejected_at_selected": int((ok["llr"] < thr).sum()),
            "rejected_at_configured": int((ok["llr"] < configured).sum()),
            "llr": score_summary(ok["llr"].to_numpy()) if len(ok) else None,
            "note": "own microphone recordings, different channel from ASVspoof; supplementary only"}

    plots = make_plots(scored, metrics, out)
    after = protected_inputs(home, model_dir, protocol)
    run = {"created": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv, "model_version": version,
           "model_dir": str(model_dir), "configured_threshold": configured, "selected_threshold": thr,
           "settings_source": settings_source, "settings": settings.to_dict(), "partition": PARTITION,
           "subset": bool(args.limit), "workers": args.workers, "scoring_seconds": round(elapsed, 1),
           "python": platform.python_version(), "inputs_before": before, "inputs_after": after,
           "inputs_unchanged": before == after, "plots": plots, "note": EVIDENCE_NOTE}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    with open(out / "OUTPUT_SHA256.txt", "w", encoding="utf-8") as f:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name != "OUTPUT_SHA256.txt":
                f.write(f"{sha256_file(p)}  {p.name}\n")
    o = metrics["overall"]
    print(f"Dev EER {o['eer']:.2%} at LLR {o['eer_threshold']:.4f} (AUC {o['roc_auc']:.4f}); "
          f"FAR {o['at_selected_threshold']['far']:.2%} FRR {o['at_selected_threshold']['frr']:.2%}; "
          f"per-attack EER " + ", ".join(f"{a} {v['eer']:.1%}" for a, v in metrics["per_attack"].items()))
    print(f"Inputs unchanged: {before == after}. Output: {out}")
    print(EVIDENCE_NOTE)
    if before != after:
        raise CalibrationError("A protected input changed during the run.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
