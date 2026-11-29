"""ECAPA-TDNN speaker-verification validation, implementing docs/sv_scope.md (LOCKED CRITERIA v1.0).

    python -m voice_auth.training.ecapa_validation validate --home <demo_home> --set librispeech_heldout
    python -m voice_auth.training.ecapa_validation validate --home <demo_home> --set asvspoof_train_bonafide
    python -m voice_auth.training.ecapa_validation record --run <held-out run folder>

The threshold under test is the one configured in ``<home>/artifacts/speaker_ecapa.json`` (0.606); it
is never changed here. Every recording goes through the application's own path::

    load_audio_file -> preprocess() -> EcapaEmbedder (worker process) -> L2-normalised 192-dim embedding
    template = l2_normalize(mean of 3 enrollment embeddings); score = cosine; accept when score >= threshold

Safety: inputs are read only (hashes compared before/after); the ASVspoof evaluation partition is
refused; the HELD-OUT set is scored ONCE (exclusive lock); no embedding is written to disk, only
trial scores; every run writes a NEW folder under ``artifacts/experiments/sv_ecapa/``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from voice_auth.audio.preprocessing import load_audio_file, preprocess
from voice_auth.config.settings import Settings
from voice_auth.models.ecapa_speaker import (
    ECAPA_CONFIG,
    EcapaEmbedder,
    EcapaWorker,
    load_ecapa_config,
    package_problem,
)
from voice_auth.models.speaker_verification import cosine_similarity, l2_normalize
from voice_auth.training import asvspoof
from voice_auth.training.a01_scope import (
    A01Error,
    hash_all,
    lock_once,
    new_run_dir,
    project_root,
    read_settings,
    refuse_eval,
    sha256_file,
    verified_output_file,
    write_json,
    write_output_hashes,
)
from voice_auth.utils.metrics import compute_eer

SCOPE_DOC = "docs/sv_scope.md"
SCOPE_VERSION = "1.0"
SET_HELDOUT = "librispeech_heldout"                  # v1 held-out (20 test-clean speakers), spent
SET_ASV = "asvspoof_train_bonafide"                  # supplementary only
SET_HELDOUT2 = "librispeech_train100_heldout"        # v2 held-out (40 train-clean-100 speakers)
SET_CAL = "librispeech_testclean40_calibration"      # v2 calibration (all 40 test-clean speakers)
SET_HELDOUT3 = "librispeech_train100_heldout3"       # v3 held-out (40 further train-clean-100 speakers)
SET_CAL3 = "sv_pooled80_calibration"                 # v3 calibration (pooled v2 CAL + v2 HELD-OUT-2 trials)
SETS = (SET_HELDOUT, SET_ASV, SET_HELDOUT2, SET_HELDOUT3)
DECIDING = (SET_HELDOUT, SET_HELDOUT2, SET_HELDOUT3)
CAL_SETS = (SET_CAL, SET_CAL3)
SOURCES = {SET_HELDOUT: "librispeech_test_clean_heldout20", SET_HELDOUT2: "librispeech_train_clean_100_heldout40",
           SET_HELDOUT3: "librispeech_train_clean_100_heldout40_v3"}
SCOPE_VERSIONS = {SET_HELDOUT2: "2.0", SET_HELDOUT3: "3.0"}
HELDOUT3_LOCK = "HELDOUT3_SCORING.lock"
HELDOUT3_SEED = 20261128
V3_FAR_TARGET = 0.001
TRAIN100_ROOT = Path(r"C:\datasets\LibriSpeech\LibriSpeech\train-clean-100")
HELDOUT2_PER_SEX = 20
HELDOUT2_LOCK = "HELDOUT2_SCORING.lock"
HELDOUT_SPEAKERS = ("1188", "121", "1221", "2094", "2300", "2830", "2961", "3575", "3729", "4077",
                    "4507", "4970", "5639", "672", "7729", "8224", "8230", "8455", "8463", "8555")
LIBRI_ROOT = Path(r"D:\datasets\LibriSpeech\test-clean\LibriSpeech\test-clean")
ASV_ROOT = Path(r"C:\datasets\ASVspoof2019\LA\LA")
N_ENROLL, N_TEST = 3, 10
SEED = 20261127
BOOTSTRAP_REPS = 1000
LIMITS = {"V1_far_max": 0.01, "V2_frr_max": 0.05, "V3_min_speakers": 20, "V3_min_genuine": 200}
RECORD_NAME = "speaker_ecapa_validation"
RUNS_SUBDIR = Path("artifacts") / "experiments" / "sv_ecapa"
HELDOUT_LOCK = "HELDOUT_SCORING.lock"
THRESHOLD_RULE = "compute_eer threshold on CAL-SV (genuine = 1), round(T, 4) (docs/sv_scope.md v2)"


class SvError(A01Error):
    """The validation cannot proceed safely."""


# ---------------------------------------------------------------------------- data
def librispeech_files(root: Path = LIBRI_ROOT, speakers: Sequence[str] = HELDOUT_SPEAKERS) -> dict[str, list[Path]]:
    out = {}
    for spk in speakers:
        files = sorted((root / spk).rglob("*.flac"))
        if not files:
            raise SvError(f"No LibriSpeech files for speaker {spk} in {root}")
        out[spk] = files
    return out


def testclean_speakers(root: Path = LIBRI_ROOT) -> list[str]:
    """All test-clean speaker IDs (CAL-SV, v2)."""
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def heldout2_speakers(root: Path = TRAIN100_ROOT) -> list[str]:
    """v2 HELD-OUT-2: 20 F + 20 M train-clean-100 speakers, drawn with one seeded generator (F first).

    The draw uses metadata only (``SPEAKERS.TXT``); speaker IDs are sorted numerically before drawing.
    """
    rows = [[x.strip() for x in line.split("|")] for line in
            (root.parent / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines() if not line.startswith(";")]
    subset = [r for r in rows if len(r) > 2 and r[2] == "train-clean-100"]
    rng = np.random.default_rng(SEED)
    chosen: list[str] = []
    for sex in ("F", "M"):
        ids = sorted((r[0] for r in subset if r[1] == sex), key=int)
        chosen += [str(x) for x in rng.choice(ids, size=HELDOUT2_PER_SEX, replace=False)]
    return sorted(chosen, key=int)


def heldout3_speakers(root: Path = TRAIN100_ROOT) -> list[str]:
    """v3 HELD-OUT-3: 20 F + 20 M further train-clean-100 speakers (HELD-OUT-2 excluded), seed 20261128."""
    used = set(heldout2_speakers(root))
    rows = [[x.strip() for x in line.split("|")] for line in
            (root.parent / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines() if not line.startswith(";")]
    subset = [r for r in rows if len(r) > 2 and r[2] == "train-clean-100" and r[0] not in used]
    rng = np.random.default_rng(HELDOUT3_SEED)
    chosen: list[str] = []
    for sex in ("F", "M"):
        ids = sorted((r[0] for r in subset if r[1] == sex), key=int)
        chosen += [str(x) for x in rng.choice(ids, size=HELDOUT2_PER_SEX, replace=False)]
    return sorted(chosen, key=int)


def librispeech_gender(root: Path = LIBRI_ROOT) -> dict[str, str]:
    path = root.parent / "SPEAKERS.TXT"
    gender: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split("|")]
            if not line.startswith(";") and len(parts) > 2:
                gender[parts[0]] = parts[1]
    return gender


def asvspoof_train_bonafide_files(root: Path = ASV_ROOT) -> dict[str, list[Path]]:
    refuse_eval(root)
    df = asvspoof.load_partition(root, "train")
    df = df[(df["system"] == "-") & (df["key"] == "bonafide")]
    if not df["file_id"].str.startswith("LA_T_").all():
        raise SvError("ASVspoof train bona fide IDs must start with LA_T_.")
    refuse_eval(*df["path"])
    return {spk: sorted(Path(p) for p in g["path"]) for spk, g in df.groupby("speaker")}


def speaker_seed(speaker: str) -> int:
    digits = "".join(ch for ch in speaker if ch.isdigit())
    return SEED + int(digits or 0)


def select(files: dict[str, list[Path]], quality_ok: Callable[[Path], bool]) -> tuple[dict[str, dict[str, list[Path]]],
                                                                                      dict[str, str]]:
    """Section 3: quality-passing files, seeded shuffle, first 3 enrollment, next 10 tests."""
    chosen, excluded = {}, {}
    for spk, paths in files.items():
        ok = [p for p in sorted(paths) if quality_ok(p)]
        if len(ok) < N_ENROLL + N_TEST:
            excluded[spk] = f"only {len(ok)} quality-passing files (< {N_ENROLL + N_TEST})"
            continue
        order = np.random.default_rng(speaker_seed(spk)).permutation(len(ok))
        picked = [ok[i] for i in order[:N_ENROLL + N_TEST]]
        chosen[spk] = {"enroll": picked[:N_ENROLL], "test": picked[N_ENROLL:]}
    return chosen, excluded


# ---------------------------------------------------------------------------- scoring
def make_trials(selection: dict[str, dict[str, list[Path]]], embed: Callable[[Path], np.ndarray]) -> pd.DataFrame:
    templates, tests = {}, []
    for spk, sel in selection.items():
        templates[spk] = l2_normalize(np.mean([embed(p) for p in sel["enroll"]], axis=0))
        tests += [(spk, p, embed(p)) for p in sel["test"]]
    rows = []
    for test_spk, path, emb in tests:
        for tmpl_spk, tmpl in templates.items():
            rows.append({"template_speaker": tmpl_spk, "test_speaker": test_spk, "test_file": path.name,
                         "label": int(tmpl_spk == test_spk), "score": cosine_similarity(emb, tmpl)})
    return pd.DataFrame(rows)


def evaluate(trials: pd.DataFrame, threshold: float, gender: dict[str, str] | None = None) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    y, s = trials["label"].to_numpy(int), trials["score"].to_numpy(float)
    acc = s >= threshold
    gen, imp = y == 1, y == 0
    far, frr = float(acc[imp].mean()), float((~acc[gen]).mean())
    eer, eer_t = compute_eer(y, s)
    g, i = s[gen], s[imp]
    speakers = sorted(trials["test_speaker"].unique())
    m: dict[str, Any] = {
        "threshold": float(threshold), "accept_rule": "same speaker when cosine >= threshold",
        "n_speakers": len(speakers), "n_genuine": int(gen.sum()), "n_impostor": int(imp.sum()),
        "far": far, "frr": frr, "false_accepts": int((acc & imp).sum()), "false_rejects": int((~acc & gen).sum()),
        "confusion_matrix": [[int((~acc & imp).sum()), int((acc & imp).sum())],
                             [int((~acc & gen).sum()), int((acc & gen).sum())]],
        "confusion_matrix_layout": "rows = true [impostor, genuine], columns = predicted [reject, accept]",
        "eer": eer, "eer_threshold": eer_t, "roc_auc": float(roc_auc_score(y, s)),
        "d_prime": float((g.mean() - i.mean()) / math.sqrt(0.5 * (g.var() + i.var()))),
        "genuine": _summary(g), "impostor": _summary(i), "margin_min_genuine_minus_max_impostor": float(g.min() - i.max()),
        "per_speaker": [{"speaker": spk, "frr": float((~acc[gen & (trials["test_speaker"] == spk).to_numpy()]).mean()),
                         "genuine_min": float(s[gen & (trials["test_speaker"] == spk).to_numpy()].min()),
                         "impostor_max_as_template": float(s[imp & (trials["template_speaker"] == spk).to_numpy()].max())}
                        for spk in speakers],
        "worst_impostor_pairs": (trials[imp].groupby(["template_speaker", "test_speaker"])["score"].max()
                                 .sort_values(ascending=False).head(5).reset_index().to_dict("records")),
    }
    if gender:
        same = np.array([gender.get(a) == gender.get(b) for a, b in zip(trials["template_speaker"],
                                                                         trials["test_speaker"])])
        m["same_gender_far"] = float(acc[imp & same].mean()) if (imp & same).any() else None
        m["cross_gender_far"] = float(acc[imp & ~same].mean()) if (imp & ~same).any() else None
        m["gender"] = {spk: gender.get(spk) for spk in speakers}
    m["bootstrap"] = _bootstrap(trials, threshold)
    return m


def _summary(v: np.ndarray) -> dict[str, float]:
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "min": float(v.min()), "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "mean": float(v.mean()), "p75": float(q[3]), "p95": float(q[4]), "max": float(v.max())}


def _bootstrap(trials: pd.DataFrame, t: float) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    speakers = sorted(trials["test_speaker"].unique())
    by_test = {spk: trials[trials["test_speaker"] == spk] for spk in speakers}
    fars, frrs, eers = [], [], []
    for _ in range(BOOTSTRAP_REPS):
        sample = rng.choice(speakers, size=len(speakers), replace=True)
        chosen = set(sample)
        parts = [by_test[spk][by_test[spk]["template_speaker"].isin(chosen)] for spk in sample]
        d = pd.concat(parts)
        y, s = d["label"].to_numpy(int), d["score"].to_numpy(float)
        if y.min() == y.max():
            continue
        fars.append(float((s[y == 0] >= t).mean()))
        frrs.append(float((s[y == 1] < t).mean()))
        eers.append(compute_eer(y, s)[0])

    def ci(v):
        return [float(x) for x in np.percentile(v, [2.5, 97.5])]

    return {"replicates": len(fars), "seed": SEED, "far_ci95": ci(fars), "frr_ci95": ci(frrs), "eer_ci95": ci(eers),
            "method": "speaker bootstrap (test speakers resampled; impostor templates restricted to the sample)"}


def criteria(m: dict[str, Any]) -> dict[str, Any]:
    c = {
        "V1": {"description": "FAR at the configured threshold", "value": m["far"], "limit": LIMITS["V1_far_max"],
               "pass": bool(m["far"] <= LIMITS["V1_far_max"])},
        "V2": {"description": "FRR at the configured threshold", "value": m["frr"], "limit": LIMITS["V2_frr_max"],
               "pass": bool(m["frr"] <= LIMITS["V2_frr_max"])},
        "V3": {"description": "data size", "speakers": m["n_speakers"], "genuine": m["n_genuine"],
               "limit": f">= {LIMITS['V3_min_speakers']} speakers and >= {LIMITS['V3_min_genuine']} genuine trials",
               "pass": bool(m["n_speakers"] >= LIMITS["V3_min_speakers"] and m["n_genuine"] >= LIMITS["V3_min_genuine"])},
    }
    return c


def plots(trials: pd.DataFrame, t: float, out: Path, title: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    from sklearn.metrics import roc_curve

    y, s = trials["label"].to_numpy(int), trials["score"].to_numpy(float)
    far, tpr, _ = roc_curve(y, s, pos_label=1, drop_intermediate=False)
    frr = 1 - tpr
    far_t, frr_t = float((s[y == 0] >= t).mean()), float((s[y == 1] < t).mean())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].hist(s[y == 0], bins=60, alpha=0.6, density=True, label="impostor")
    axes[0].hist(s[y == 1], bins=30, alpha=0.6, density=True, label="genuine")
    axes[0].axvline(t, c="red", ls="--", label=f"threshold {t:g}")
    axes[0].set(xlabel="cosine similarity", ylabel="density", title=f"Scores — {title}")
    axes[0].legend()
    axes[1].plot(far, tpr)
    axes[1].scatter([far_t], [1 - frr_t], c="red", zorder=3, label=f"threshold {t:g}")
    axes[1].plot([0, 1], [0, 1], ls=":", c="grey")
    axes[1].set(xlabel="FAR", ylabel="1 − FRR", title="ROC")
    axes[1].legend(loc="lower right")
    eps = 1e-4
    axes[2].plot(norm.ppf(np.clip(far, eps, 1 - eps)), norm.ppf(np.clip(frr, eps, 1 - eps)))
    axes[2].scatter([norm.ppf(np.clip(far_t, eps, 1 - eps))], [norm.ppf(np.clip(frr_t, eps, 1 - eps))], c="red",
                    zorder=3, label=f"threshold {t:g}")
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    axes[2].set_xticks(norm.ppf(ticks), [f"{100 * v:g}%" for v in ticks])
    axes[2].set_yticks(norm.ppf(ticks), [f"{100 * v:g}%" for v in ticks])
    axes[2].set(xlabel="FAR", ylabel="FRR", title="DET")
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "sv_curves.png", dpi=110)
    plt.close(fig)
    return ["sv_curves.png"]


# ---------------------------------------------------------------------------- run
def app_quality(settings: Settings) -> Callable[[Path], bool]:
    def ok(path: Path) -> bool:
        audio, sr = load_audio_file(path)
        return bool(preprocess(audio, sr, settings).ok)
    return ok


def app_embedder(embedder: Any, settings: Settings) -> Callable[[Path], np.ndarray]:
    def embed(path: Path) -> np.ndarray:
        audio, sr = load_audio_file(path)
        processed = preprocess(audio, sr, settings)
        if not processed.ok:
            raise SvError(f"{path.name} failed the quality check at embedding time")
        return embedder.embed(processed.signal, processed.sample_rate)
    return embed


def run_validation(home: Path, set_name: str, base: Path | None = None,
                   files: dict[str, list[Path]] | None = None,
                   embed_factory: Callable[[Any, Settings], Callable[[Path], np.ndarray]] | None = None,
                   quality: Callable[[Path], bool] | None = None, project: Path | None = None,
                   calibration: Path | None = None) -> Path:
    if set_name not in SETS:
        raise SvError(f"Unknown set {set_name!r}")
    refuse_eval(home)
    settings, settings_source = read_settings(home / "data" / "voice_auth.db")
    present, config, problem = load_ecapa_config(home / "artifacts")
    if not present or config is None:
        raise SvError(f"ECAPA is not configured: {problem or 'speaker_ecapa.json absent or disabled'}")
    if embed_factory is None:  # the real model: verify the package first
        problem = package_problem(config)
        if problem:
            raise SvError(problem)
    threshold, threshold_source = config.threshold, config.threshold_source
    if set_name in (SET_HELDOUT2, SET_HELDOUT3):  # the threshold comes ONLY from the SHA-verified calibration
        if calibration is None:
            raise SvError("This held-out set needs --calibration.")
        cal = read_sv_calibration(Path(calibration))
        expected_cal = SET_CAL if set_name == SET_HELDOUT2 else SET_CAL3
        if cal["set"] != expected_cal:
            raise SvError(f"{set_name} must be validated at a {expected_cal} threshold.")
        if cal["method"] != config.method:
            raise SvError("The calibration was made for a different ECAPA model.")
        rule = "EER point" if set_name == SET_HELDOUT2 else "fixed FAR <= 0.1% point (80 speakers)"
        threshold, threshold_source = cal["threshold"], f"CAL-SV {rule}, {Path(calibration).name}"
    if files is None:
        files = (librispeech_files() if set_name == SET_HELDOUT else
                 librispeech_files(TRAIN100_ROOT, heldout2_speakers()) if set_name == SET_HELDOUT2 else
                 librispeech_files(TRAIN100_ROOT, heldout3_speakers()) if set_name == SET_HELDOUT3 else
                 asvspoof_train_bonafide_files())
    if set_name == SET_HELDOUT and sorted(files) != sorted(HELDOUT_SPEAKERS):
        raise SvError("The held-out set must be exactly the 20 pre-registered speakers.")
    if set_name == SET_HELDOUT2 and set(files) != set(heldout2_speakers()):
        raise SvError("HELD-OUT-2 must be exactly the 40 pre-registered train-clean-100 speakers.")
    if set_name == SET_HELDOUT3 and set(files) != set(heldout3_speakers()):
        raise SvError("HELD-OUT-3 must be exactly the 40 pre-registered train-clean-100 speakers.")
    protected = [home / "artifacts" / ECAPA_CONFIG, home / "data" / "voice_auth.db",
                 *[config.model_dir / n for n in sorted(config.files)]]
    before = hash_all(protected)
    base = base or (project or project_root()) / RUNS_SUBDIR
    base.mkdir(parents=True, exist_ok=True)
    print(f"{set_name}: {len(files)} speakers; selecting by quality check only (no embedding)...", flush=True)
    selection, excluded = select(files, quality or app_quality(settings))
    worker = None
    if embed_factory is None:  # start the model BEFORE the once-only lock (a start failure scores nothing)
        worker = EcapaWorker(config, base / f"ecapa_worker_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log")
        worker.start()
    if set_name in DECIDING:
        lock_once(base / {SET_HELDOUT: HELDOUT_LOCK, SET_HELDOUT2: HELDOUT2_LOCK, SET_HELDOUT3: HELDOUT3_LOCK}[set_name],
                  {"created": datetime.now().isoformat(timespec="seconds"),
                                        "threshold": threshold, "method": config.method,
                                        "speakers": sorted(selection)})
    out = new_run_dir(base, set_name)
    t0 = time.time()
    try:
        if worker is not None:
            embed = app_embedder(EcapaEmbedder(config, worker), settings)
        else:
            embed = embed_factory(config, settings)
        print(f"  embedding {sum(len(v['enroll']) + len(v['test']) for v in selection.values())} files "
              f"for {len(selection)} speakers (excluded: {len(excluded)})", flush=True)
        trials = make_trials(selection, embed)
    finally:
        if worker is not None:
            worker.close()
    elapsed = time.time() - t0
    gender = (librispeech_gender() if set_name == SET_HELDOUT else
              librispeech_gender(TRAIN100_ROOT) if set_name in (SET_HELDOUT2, SET_HELDOUT3) else None)
    m = evaluate(trials, threshold, gender)
    c = criteria(m)
    decides = set_name in DECIDING
    result = {
        "label": ("HELD-OUT VALIDATION (decides V1-V3). Speakers never scored before this run." if decides
                  else "SUPPLEMENTARY (cross-corpus). Reported only; never decides readiness."),
        "scope_doc": SCOPE_DOC, "scope_version": SCOPE_VERSIONS.get(set_name, SCOPE_VERSION),
        "calibration_run": str(calibration) if calibration else None, "scope_doc_sha256": sha256_file(
            (project or project_root()) / SCOPE_DOC), "set": set_name, "method": config.method,
        "model": config.model, "revision": config.revision, "threshold": threshold,
        "threshold_source": threshold_source, "excluded_speakers": excluded,
        "selection": {spk: {"enroll": [p.name for p in v["enroll"]], "test": [p.name for p in v["test"]]}
                      for spk, v in selection.items()},
        "metrics": m, "criteria": c, "passed": bool(decides and all(v["pass"] for v in c.values())),
        "decides_readiness": decides,
    }
    trials.to_csv(out / "trials.csv", index=False)
    plot_files = plots(trials, threshold, out, set_name)
    after = hash_all(protected)
    write_json(out / "metrics.json", result)
    write_json(out / "run_info.json", {
        "created": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv, "seconds": round(elapsed, 1),
        "python": platform.python_version(), "settings_source": settings_source, "settings": settings.to_dict(),
        "inputs_before": before, "inputs_after": after, "inputs_unchanged": before == after, "plots": plot_files,
        "note": "No embedding was saved. Nothing was registered and no threshold was changed."})
    write_output_hashes(out)
    print(f"{set_name}: FAR {m['far']:.2%} ({m['false_accepts']}/{m['n_impostor']}), FRR {m['frr']:.2%} "
          f"({m['false_rejects']}/{m['n_genuine']}), EER {m['eer']:.2%} at {m['eer_threshold']:.3f}, "
          f"AUC {m['roc_auc']:.4f}; " + ", ".join(f"{k} {'PASS' if v['pass'] else 'FAIL'}" for k, v in c.items())
          + (f"; VALIDATED: {result['passed']}" if decides else " (supplementary)"), flush=True)
    if before != after:
        raise SvError("A protected input changed during the run.")
    return out


def read_sv_calibration(run: Path) -> dict[str, Any]:
    """The SHA-verified ``threshold.json`` of a CAL-SV run."""
    cal = json.loads(verified_output_file(Path(run), "threshold.json").read_text(encoding="utf-8"))
    t = cal.get("threshold")
    if (cal.get("set") not in CAL_SETS or isinstance(t, bool) or not isinstance(t, (int, float))
            or not math.isfinite(t) or not -1 < t < 1 or round(t, 4) != t):
        raise SvError(f"{run} is not a valid CAL-SV calibration.")
    return cal


def run_calibration(home: Path, base: Path | None = None, files: dict[str, list[Path]] | None = None,
                    embed_factory: Callable[[Any, Settings], Callable[[Path], np.ndarray]] | None = None,
                    quality: Callable[[Path], bool] | None = None, project: Path | None = None) -> Path:
    """v2 CAL-SV: all 40 test-clean speakers -> EER-point threshold (rounded to 4 decimals)."""
    refuse_eval(home)
    settings, settings_source = read_settings(home / "data" / "voice_auth.db")
    present, config, problem = load_ecapa_config(home / "artifacts")
    if not present or config is None:
        raise SvError(f"ECAPA is not configured: {problem or 'speaker_ecapa.json absent or disabled'}")
    if embed_factory is None:
        problem = package_problem(config)
        if problem:
            raise SvError(problem)
    if files is None:
        files = librispeech_files(LIBRI_ROOT, testclean_speakers())
    protected = [home / "artifacts" / ECAPA_CONFIG, home / "data" / "voice_auth.db",
                 *[config.model_dir / n for n in sorted(config.files)]]
    before = hash_all(protected)
    base = base or (project or project_root()) / RUNS_SUBDIR
    base.mkdir(parents=True, exist_ok=True)
    print(f"{SET_CAL}: {len(files)} speakers; selecting by quality check only...", flush=True)
    selection, excluded = select(files, quality or app_quality(settings))
    out = new_run_dir(base, SET_CAL)
    t0 = time.time()
    worker = None
    try:
        if embed_factory is None:
            worker = EcapaWorker(config, out / "ecapa_worker.log")
            embed = app_embedder(EcapaEmbedder(config, worker), settings)
        else:
            embed = embed_factory(config, settings)
        trials = make_trials(selection, embed)
    finally:
        if worker is not None:
            worker.close()
    elapsed = time.time() - t0
    eer, raw = compute_eer(trials["label"].to_numpy(int), trials["score"].to_numpy(float))
    t = round(raw, 4)
    m = evaluate(trials, t, librispeech_gender(LIBRI_ROOT) if embed_factory is None else None)
    threshold = {"set": SET_CAL, "threshold": t, "threshold_raw": raw, "eer": eer, "rule": THRESHOLD_RULE,
                 "method": config.method, "revision": config.revision, "n_speakers": m["n_speakers"],
                 "n_genuine": m["n_genuine"], "n_impostor": m["n_impostor"], "excluded_speakers": excluded,
                 "accept_rule": "same speaker when cosine >= threshold"}
    trials.to_csv(out / "trials.csv", index=False)
    plot_files = plots(trials, t, out, SET_CAL)
    after = hash_all(protected)
    write_json(out / "threshold.json", threshold)
    write_json(out / "metrics.json", {"label": "CALIBRATION (CAL-SV, previously examined speakers). Development "
                                               "figures only; chooses the threshold.", "metrics": m,
                                      "threshold": threshold, "selection": {
                                          spk: {"enroll": [p.name for p in v["enroll"]],
                                                "test": [p.name for p in v["test"]]} for spk, v in selection.items()}})
    write_json(out / "run_info.json", {
        "created": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv, "seconds": round(elapsed, 1),
        "python": platform.python_version(), "settings_source": settings_source, "inputs_before": before,
        "inputs_after": after, "inputs_unchanged": before == after, "plots": plot_files,
        "note": "No embedding was saved. Nothing was registered and no threshold was changed."})
    write_output_hashes(out)
    print(f"{SET_CAL}: T = {t} (raw {raw:.6f}); calibration EER {eer:.2%}; FAR {m['far']:.2%}, FRR {m['frr']:.2%} "
          f"at T; {m['n_speakers']} speakers, {m['n_genuine']} genuine / {m['n_impostor']} impostor", flush=True)
    if before != after:
        raise SvError("A protected input changed during the run.")
    return out


def far_point_threshold(impostor: np.ndarray, far: float = V3_FAR_TARGET) -> float:
    """v3 rule: smallest value above the (k+1)-th highest impostor score, k = floor(far * n), ROUNDED UP to 4 dp."""
    import math as _m

    x = np.sort(np.asarray(impostor, float))
    k = int(np.floor(far * x.size))
    raw = float(np.nextafter(x[x.size - k - 1], np.inf))
    return _m.ceil(raw * 10000) / 10000


def run_calibration_v3(cal_run: Path, heldout2_run: Path, base: Path | None = None,
                       project: Path | None = None) -> Path:
    """CAL-SV3: pooled, SHA-verified trials of the v2 CAL-SV and HELD-OUT-2 runs -> fixed-FAR 0.1% threshold."""
    cal = read_sv_calibration(Path(cal_run))
    h2 = json.loads(verified_output_file(Path(heldout2_run), "metrics.json").read_text(encoding="utf-8"))
    if cal["set"] != SET_CAL or h2.get("set") != SET_HELDOUT2 or h2.get("method") != cal["method"]:
        raise SvError("CAL-SV3 needs the v2 CAL-SV run and the v2 HELD-OUT-2 run of the same model.")
    parts = [pd.read_csv(verified_output_file(Path(r), "trials.csv")) for r in (cal_run, heldout2_run)]
    trials = pd.concat(parts, ignore_index=True)
    y, s = trials["label"].to_numpy(int), trials["score"].to_numpy(float)
    t = far_point_threshold(s[y == 0])
    m = evaluate(trials, t)
    base = base or (project or project_root()) / RUNS_SUBDIR
    out = new_run_dir(base, SET_CAL3)
    threshold = {"set": SET_CAL3, "threshold": t, "far_target": V3_FAR_TARGET,
                 "rule": "smallest threshold with pooled impostor acceptance <= 0.1%, rounded up to 4 dp "
                         "(docs/sv_scope.md v3)", "method": cal["method"], "revision": cal["revision"],
                 "sources": [str(cal_run), str(heldout2_run)], "n_speakers": m["n_speakers"],
                 "n_genuine": m["n_genuine"], "n_impostor": m["n_impostor"],
                 "calibration_far": m["far"], "calibration_frr": m["frr"],
                 "accept_rule": "same speaker when cosine >= threshold"}
    plot_files = plots(trials, t, out, SET_CAL3)
    write_json(out / "threshold.json", threshold)
    write_json(out / "metrics.json", {"label": "CALIBRATION v3 (pooled, previously examined). Chooses the "
                                               "threshold only.", "metrics": m, "threshold": threshold})
    write_json(out / "run_info.json", {"created": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                                       "python": platform.python_version(), "plots": plot_files,
                                       "note": "No embedding computed or saved; trials read from SHA-verified runs."})
    write_output_hashes(out)
    print(f"{SET_CAL3}: T = {t}; calibration FAR {m['far']:.3%} ({m['false_accepts']}/{m['n_impostor']}), "
          f"FRR {m['frr']:.2%} ({m['false_rejects']}/{m['n_genuine']}); {m['n_speakers']} speakers", flush=True)
    return out


def build_record(run: Path) -> dict[str, Any]:
    """Registry metrics for ``speaker_ecapa_validation`` from a SHA-verified held-out run (no DB write)."""
    m = json.loads(verified_output_file(run, "metrics.json").read_text(encoding="utf-8"))
    if m.get("set") not in DECIDING or not m.get("decides_readiness"):
        raise SvError("Only a held-out run can be registered.")
    met = m["metrics"]
    return {"method": m["method"], "revision": m["revision"], "threshold": m["threshold"],
            "calibration_source": m["threshold_source"], "source": SOURCES[m["set"]],
            "calibration_run": m.get("calibration_run"), "scope_doc": SCOPE_DOC,
            "scope_version": m.get("scope_version", SCOPE_VERSION),
            "validation": {"far": met["far"], "frr": met["frr"], "eer": met["eer"], "roc_auc": met["roc_auc"],
                           "n_speakers": met["n_speakers"], "n_genuine": met["n_genuine"],
                           "n_impostor": met["n_impostor"], "far_ci95": met["bootstrap"]["far_ci95"],
                           "frr_ci95": met["bootstrap"]["frr_ci95"]},
            "criteria": {k: v["pass"] for k, v in m["criteria"].items()}, "passed": m["passed"],
            "limits": dict(LIMITS), "run": str(run), "metrics_sha256": sha256_file(run / "metrics.json")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ECAPA-TDNN validation (docs/sv_scope.md, locked v1.0)")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--home", required=True)
    v.add_argument("--set", required=True, choices=SETS)
    v.add_argument("--calibration", help="CAL-SV run folder (required for the v2 held-out set)")
    c = sub.add_parser("calibrate", help="v2 CAL-SV: EER-point threshold on the 40 test-clean speakers")
    c.add_argument("--home", required=True)
    c3 = sub.add_parser("calibrate-v3", help="v3: fixed-FAR 0.1% threshold on the pooled v2 trials")
    c3.add_argument("--calibration", required=True, help="v2 CAL-SV run")
    c3.add_argument("--heldout2", required=True, help="v2 HELD-OUT-2 run")
    r = sub.add_parser("record")
    r.add_argument("--run", required=True)
    args = p.parse_args(argv)
    if args.cmd == "validate":
        run_validation(Path(args.home), args.set, calibration=Path(args.calibration) if args.calibration else None)
    elif args.cmd == "calibrate":
        run_calibration(Path(args.home))
    elif args.cmd == "calibrate-v3":
        run_calibration_v3(Path(args.calibration), Path(args.heldout2))
    else:
        print(json.dumps(build_record(Path(args.run)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
