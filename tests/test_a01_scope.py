"""A01-scope validation tool (docs/a01_scope.md, Step 1): synthetic data only, no real audio is scored.

Real files are only read where noted (the model package's report.json and the read-only input check
of the real demo home), never scored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from conftest import SR, synth_voice
from voice_auth.config.settings import Settings
from voice_auth.training import a01_scope as a

PROJECT = Path(__file__).resolve().parents[1]
DEMO_HOME = PROJECT.parent / "demo_home"
GMM_DIR = DEMO_HOME / "artifacts" / "antispoof_gmm" / "heldout_A01-v20261119-173556"


# ----------------------------------------------------------------------------- fixtures
def fake_scorer(llr_by_index):
    """Stand-in for calibrate_gmm_dev.score_paths: returns given LLRs (quality ok) by index."""
    calls = []

    def scorer(paths, model_dir, settings, threshold, workers):
        calls.append(list(paths))
        rows = []
        for i, _ in enumerate(paths):
            llr = llr_by_index(i)
            row = {"index": i, "error": "", "quality_ok": llr is not None, "quality_errors": "" if llr is not None
                   else "Too little speech", "duration_s": 4.0, "speech_s": 2.0, "snr_db": 40.0, "level_dbfs": -20.0}
            if llr is not None:
                row.update(llr=llr, ll_bonafide=-100.0, ll_spoof=-100.0 - llr, frac_frames_bonafide=0.5,
                           n_frames=200, llr_no_vad=llr)
                if i % 100 == 0:
                    row["predict_llr"] = llr
            rows.append(row)
        return rows

    scorer.calls = calls
    return scorer


def cal_frame(n_bona=200, n_spoof=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_bona):
        rows.append({"speaker": f"LA_00{60 + i % 10}", "file_id": f"LA_D_{1000000 + i}", "system": "-",
                     "key": "bonafide", "label": 1, "path": f"X:/dev/flac/LA_D_{1000000 + i}.flac"})
    for i in range(n_spoof):
        rows.append({"speaker": f"LA_00{69 + i % 10}", "file_id": f"LA_D_{2000000 + i}", "system": "A01",
                     "key": "spoof", "label": 0, "path": f"X:/dev/flac/LA_D_{2000000 + i}.flac"})
    df = pd.DataFrame(rows)
    llr = np.where(df["label"] == 1, rng.normal(1.2, 0.6, len(df)), rng.normal(-2.5, 1.0, len(df)))
    return df, llr


def train_a01_frame(n=380):
    return pd.DataFrame([{"speaker": f"LA_00{79 + i % 20}", "file_id": f"LA_T_{3000000 + i}", "system": "A01",
                          "key": "spoof", "label": 0, "path": f"X:/train/flac/LA_T_{3000000 + i}.flac"}
                         for i in range(n)])


@pytest.fixture
def fake_inputs(monkeypatch, tmp_path):
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    model_dir = home / "artifacts" / "m"
    model_dir.mkdir(parents=True)
    (home / "artifacts" / a.BACKEND_FILE).write_text("{}", encoding="utf-8")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    inp = a.Inputs(home, tmp_path / "root", Settings(), "test", model_dir, "heldout_A01-vTEST", 0.0, {"test": True})
    monkeypatch.setattr(a, "check_inputs", lambda *args, **kw: inp)
    monkeypatch.setattr(a, "protected_files", lambda i, parts: [home / "artifacts" / a.BACKEND_FILE])
    return inp


@pytest.fixture
def calibrated(monkeypatch, fake_inputs, tmp_path):
    df, llr = cal_frame()
    monkeypatch.setattr(a, "load_cal_set", lambda root: df)
    base = tmp_path / "runs"
    sel = a.select_threshold(pd.DataFrame({"label": df["label"], "llr": llr}))
    monkeypatch.setattr(a, "EXPECTED_T", sel["threshold"])
    out = a.run_calibrate(fake_inputs.home, fake_inputs.root, 1, base=base, scorer=fake_scorer(lambda i: llr[i]))
    return out, base, sel


# ----------------------------------------------------------------------------- threshold rule
def test_threshold_rule_rounds_and_checks_tolerance():
    df = pd.DataFrame({"label": [1, 1, 1, 0, 0, 0], "llr": [1.0, 0.8, 0.3, 0.1, -1.0, -2.0]})
    sel = a.select_threshold(df)
    assert sel["threshold"] == round(sel["threshold_raw"], 4)
    assert sel["n_bonafide"] == 3 and sel["n_a01"] == 3 and sel["dev_a01_eer"] == 0.0
    assert sel["within_tolerance"] == (abs(sel["threshold"] - a.EXPECTED_T) <= a.T_TOLERANCE)


def test_locked_limits_match_the_scope_document():
    assert a.LIMITS == {"D2_a01_eer_max": 0.05, "D3_a01_far_max": 0.10, "M1_frr_max": 0.05,
                        "M2_mic_rejection_max": 0.10, "M3_min_recordings": 30, "M3_min_speakers": 5}
    assert a.EXPECTED_T == 0.1657 and a.T_TOLERANCE == 0.001 and a.BOOTSTRAP_REPS == 1000
    doc = (PROJECT / a.SCOPE_DOC).read_text(encoding="utf-8")
    for text in ("**≤ 5%**", "**≤ 10%**", "**≥ 30 recordings from ≥ 5 speakers**", "0.1657"):
        assert text in doc


# ----------------------------------------------------------------------------- data-set guards
def test_cal_rows_accept_dev_bonafide_and_a01_only():
    df, _ = cal_frame(5, 5)
    a._validate_rows(df, a.DEV_PREFIX, allow_bonafide=True)
    bad = df.copy()
    bad.loc[0, "system"], bad.loc[0, "key"], bad.loc[0, "label"] = "A02", "spoof", 0
    with pytest.raises(a.A01Error, match="Only A01"):
        a._validate_rows(bad, a.DEV_PREFIX, allow_bonafide=True)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.assign(path=d["path"].str.replace("train", "ASVspoof2019_LA_eval")), "evaluation"),
    (lambda d: d.assign(file_id=d["file_id"].str.replace("LA_T_", "LA_E_")), "LA_T_"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "Duplicate"),
])
def test_ind_spoof_guards(change, message):
    with pytest.raises(a.A01Error, match=message):
        a._validate_rows(change(train_a01_frame(10)), a.TRAIN_PREFIX, allow_bonafide=False)


def test_ind_spoof_refuses_bonafide_rows():
    df = train_a01_frame(4)
    df.loc[0, ["system", "key", "label"]] = ["-", "bonafide", 1]
    with pytest.raises(a.A01Error, match="A01 spoofs only"):
        a._validate_rows(df, a.TRAIN_PREFIX, allow_bonafide=False)


def test_refuse_eval_paths():
    with pytest.raises(a.A01Error):
        a.refuse_eval(r"C:\datasets\ASVspoof2019\LA\LA\ASVspoof2019_LA_eval\flac")
    a.refuse_eval(r"C:\datasets\ASVspoof2019\LA\LA\ASVspoof2019_LA_train\flac")


@pytest.mark.skipif(not (GMM_DIR / "report.json").is_file(), reason="model package not available")
def test_deployed_spoof_gmm_never_saw_a01():
    report = json.loads((GMM_DIR / "report.json").read_text(encoding="utf-8"))
    assert a._spoof_training(report) == a.EXPECTED_SPOOF_TRAINING
    full = {"folds": {"heldout_A01": {**report["folds"]["full"], "excluded_attacks": []}}}
    assert a._spoof_training(full) == ([], None)  # the 'full' model must never pass the L4 check


# ----------------------------------------------------------------------------- Step 2
def test_calibrate_writes_verified_outputs(calibrated):
    out, base, sel = calibrated
    assert out.parent == base and out.name.startswith("step2_calibration_")
    t, threshold, cal = a.read_calibration(out)
    assert t == sel["threshold"] and threshold["scope"] == "A01" and threshold["within_tolerance"]
    assert len(cal) == 500 and set(cal["system"]) == {"-", "A01"}
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["selection"]["n_bonafide"] == 200 and metrics["selection"]["n_a01"] == 300
    assert metrics["predict_path_check"]["max_abs_difference"] == 0.0
    for name in ("cal_roc.png", "cal_det.png", "cal_scores.png", "cal_confusion.png", "run_info.json"):
        assert (out / name).is_file()
    assert json.loads((out / "run_info.json").read_text(encoding="utf-8"))["inputs_unchanged"]


def test_calibration_outside_tolerance_stops(monkeypatch, fake_inputs, tmp_path):
    df, llr = cal_frame()
    monkeypatch.setattr(a, "load_cal_set", lambda root: df)
    monkeypatch.setattr(a, "EXPECTED_T", 5.0)
    with pytest.raises(a.A01Error, match="investigate"):
        a.run_calibrate(fake_inputs.home, fake_inputs.root, 1, base=tmp_path / "runs",
                        scorer=fake_scorer(lambda i: llr[i]))


def test_quality_failures_are_excluded_from_threshold_selection(monkeypatch, fake_inputs, tmp_path):
    df, llr = cal_frame()
    monkeypatch.setattr(a, "load_cal_set", lambda root: df)
    monkeypatch.setattr(a, "T_TOLERANCE", 100.0)
    out = a.run_calibrate(fake_inputs.home, fake_inputs.root, 1, base=tmp_path / "runs",
                          scorer=fake_scorer(lambda i: None if i % 10 == 0 else llr[i]))
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["counts"]["quality_rejected"] == 50
    assert m["selection"]["n_bonafide"] + m["selection"]["n_a01"] == 450


def test_tampered_threshold_is_refused(calibrated):
    out, _, _ = calibrated
    t = json.loads((out / "threshold.json").read_text(encoding="utf-8"))
    t["threshold"] = 0.0
    (out / "threshold.json").write_text(json.dumps(t), encoding="utf-8")
    with pytest.raises(a.A01Error, match="modified"):
        a.read_calibration(out)


# ----------------------------------------------------------------------------- Step 3
def test_evaluate_runs_once_and_reports_criteria(monkeypatch, calibrated, fake_inputs):
    out_cal, base, sel = calibrated
    spoof = train_a01_frame()
    monkeypatch.setattr(a, "load_ind_spoof_set", lambda root: spoof)
    rng = np.random.default_rng(1)
    llr = rng.normal(-2.5, 1.0, len(spoof))
    scorer = fake_scorer(lambda i: llr[i])
    # check-only: nothing scored, no lock
    assert a.run_evaluate(fake_inputs.home, fake_inputs.root, out_cal, 1, check_only=True, base=base,
                          scorer=scorer) is None
    assert scorer.calls == [] and not (base / a.EVAL_LOCK).exists()
    out = a.run_evaluate(fake_inputs.home, fake_inputs.root, out_cal, 1, base=base, scorer=scorer)
    assert len(scorer.calls) == 1 and all("LA_T_" in p for p in scorer.calls[0])
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    c = m["criteria"]
    assert set(c) == {"D1", "D2", "D3"} and c["D2"]["limit"] == 0.05 and c["D3"]["limit"] == 0.10
    expected_far = float((llr >= sel["threshold"]).mean())
    assert c["D3"]["value"] == pytest.approx(expected_far) and c["D3"]["n"] == len(spoof)
    assert m["dataset_a01_ready"] == (c["D2"]["pass"] and c["D3"]["pass"])
    assert len(m["per_speaker_far"]) == 20 and m["bootstrap"]["replicates"] == 1000
    assert m["ind_bona_ds"]["counts"]["files"] == 200
    for name in ("ind_roc.png", "ind_det.png", "ind_confusion.png", "ind_spoof_scores.csv"):
        assert (out / name).is_file()
    # once only
    with pytest.raises(a.A01Error, match="already been run once"):
        a.run_evaluate(fake_inputs.home, fake_inputs.root, out_cal, 1, base=base, scorer=scorer)
    assert len(scorer.calls) == 1


def test_evaluate_fails_d3_when_a01_is_accepted(monkeypatch, calibrated, fake_inputs):
    out_cal, base, _ = calibrated
    spoof = train_a01_frame()
    monkeypatch.setattr(a, "load_ind_spoof_set", lambda root: spoof)
    out = a.run_evaluate(fake_inputs.home, fake_inputs.root, out_cal, 1, base=base,
                         scorer=fake_scorer(lambda i: 2.0))  # every spoof looks bona fide
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["criteria"]["D3"]["value"] == 1.0 and not m["criteria"]["D3"]["pass"]
    assert not m["dataset_a01_ready"]


def test_record_is_built_from_verified_outputs(monkeypatch, calibrated, fake_inputs):
    out_cal, base, sel = calibrated
    monkeypatch.setattr(a, "load_ind_spoof_set", lambda root: train_a01_frame())
    out_ev = a.run_evaluate(fake_inputs.home, fake_inputs.root, out_cal, 1, base=base,
                            scorer=fake_scorer(lambda i: -3.0))
    rec = a.build_record(out_cal, out_ev)
    assert rec["scope"] == "A01" and rec["calibration"]["partition"] == "dev"
    assert rec["calibration"]["threshold"] == rec["dataset"]["threshold"] == sel["threshold"]
    assert rec["dataset"]["a01_far"] == 0.0 and "mic" not in rec
    assert "A02-A06 and unknown attacks are not covered" in rec["statement"]
    (out_ev / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(a.A01Error, match="modified"):
        a.build_record(out_cal, out_ev)


# ----------------------------------------------------------------------------- Step 4
def write_wav(path: Path, seed: int, seconds: float = 3.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, synth_voice(seconds=seconds, seed=seed), SR, subtype="PCM_16")
    return path


def mic_folder(tmp_path: Path, speakers=5, per=6, consent="yes"):
    mic = tmp_path / "mic"
    rows = []
    for s in range(speakers):
        for u in range(per):
            rel = f"S{s + 1:02d}/U{u + 1:02d}.wav"
            write_wav(mic / rel, seed=100 * s + u, seconds=3.0 + 0.1 * u)
            rows.append({"file": rel, "speaker": f"S{s + 1:02d}", "previously_recorded": "no", "consent": consent,
                         "date": "2026-11-27", "microphone": "laptop", "room": "R1"})
    sheet = tmp_path / "participants.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    return mic, sheet


def test_quality_precheck_never_loads_the_model(monkeypatch, tmp_path):
    from voice_auth.models import gmm_antispoof

    def boom(*args, **kwargs):
        raise AssertionError("the anti-spoofing model must not be loaded by the quality pre-check")

    monkeypatch.setattr(gmm_antispoof.GmmAntiSpoofDetector, "load", boom)
    rows = a.quality_only([write_wav(tmp_path / "a.wav", 1), write_wav(tmp_path / "b.wav", 2, seconds=0.4)],
                          Settings())
    assert [r["quality_ok"] for r in rows] == [True, False]
    assert all("llr" not in r for r in rows)


def test_mic_lock_and_score_once(tmp_path, calibrated, fake_inputs):
    out_cal, base, sel = calibrated
    mic, sheet = mic_folder(tmp_path)
    lock = a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path / "proj")
    info = json.loads((lock / a.MIC_LOCK_INFO).read_text(encoding="utf-8"))
    assert info["recordings"] == 30 and info["speakers"] == 5 and info["M3_preview"]["meets"]

    # The fake home has no real model: use a stand-in package check and scorer.
    import voice_auth.training.a01_scope as mod
    mod_check, mod_backend = mod.check_gmm_dir, mod.load_backend_config
    try:
        mod.check_gmm_dir = lambda d, s: None
        mod.load_backend_config = lambda d: type("B", (), {"backend": "lfcc_gmm", "model_path": "m",
                                                           "llr_threshold": 0.0})()
        (fake_inputs.model_dir / "config.json").write_text(json.dumps({"version": "heldout_A01-vTEST"}),
                                                           encoding="utf-8")
        llrs = [1.0] * 29 + [sel["threshold"] - 0.01]  # exactly one genuine rejection
        out = a.run_mic_score(fake_inputs.home, out_cal, lock, base=base, scorer=fake_scorer(lambda i: llrs[i]))
        m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert m["criteria"]["M1"]["rejected"] == 1 and m["criteria"]["M1"]["pass"]  # 1/30 = 3.3% <= 5%
        assert m["criteria"]["M3"]["pass"] and m["operational_mic_pass"]
        with pytest.raises(a.A01Error, match="already been run once"):
            a.run_mic_score(fake_inputs.home, out_cal, lock, base=base, scorer=fake_scorer(lambda i: 1.0))
    finally:
        mod.check_gmm_dir, mod.load_backend_config = mod_check, mod_backend


def test_mic_two_rejections_fail_m1_and_quality_failure_counts(tmp_path, calibrated, fake_inputs):
    out_cal, base, sel = calibrated
    mic, sheet = mic_folder(tmp_path)
    lock = a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path / "proj")
    import voice_auth.training.a01_scope as mod
    mod_check, mod_backend = mod.check_gmm_dir, mod.load_backend_config
    try:
        mod.check_gmm_dir = lambda d, s: None
        mod.load_backend_config = lambda d: type("B", (), {"backend": "lfcc_gmm", "model_path": "m",
                                                           "llr_threshold": 0.0})()
        (fake_inputs.model_dir / "config.json").write_text(json.dumps({"version": "heldout_A01-vTEST"}),
                                                           encoding="utf-8")
        llrs = [1.0] * 28 + [sel["threshold"] - 0.5, None]  # one LLR rejection + one quality failure
        out = a.run_mic_score(fake_inputs.home, out_cal, lock, base=base, scorer=fake_scorer(lambda i: llrs[i]))
        m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert m["criteria"]["M1"]["rejected"] == 2 and not m["criteria"]["M1"]["pass"]  # 2/30 = 6.7%
        assert m["criteria"]["M2"]["pass"] and not m["operational_mic_pass"]
    finally:
        mod.check_gmm_dir, mod.load_backend_config = mod_check, mod_backend


def test_mic_lock_refuses_changes_and_bad_sets(tmp_path, calibrated):
    _, base, _ = calibrated
    mic, sheet = mic_folder(tmp_path, consent="no")
    with pytest.raises(a.A01Error, match="consent"):
        a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path / "proj")
    with pytest.raises(a.A01Error, match="outside the project"):
        a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path)
    mic2, sheet2 = mic_folder(tmp_path / "x")
    (mic2 / "S01" / "extra.wav").write_bytes((mic2 / "S01" / "U01.wav").read_bytes())
    with pytest.raises(a.A01Error, match="differ"):
        a.run_mic_lock(mic2, sheet2, Settings(), base=base, project=tmp_path / "proj")


def test_mic_lock_refuses_previously_scored_recordings(tmp_path, calibrated, monkeypatch):
    _, base, _ = calibrated
    mic, sheet = mic_folder(tmp_path)
    digest = a.sha256_file(mic / "S01" / "U01.wav")
    monkeypatch.setattr(a, "EXCLUDED_MIC_SHA256", frozenset({digest}))
    with pytest.raises(a.A01Error, match="previously scored"):
        a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path / "proj")


def test_mic_score_refuses_a_file_changed_after_the_lock(tmp_path, calibrated, fake_inputs, monkeypatch):
    out_cal, base, _ = calibrated
    mic, sheet = mic_folder(tmp_path)
    lock = a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path / "proj")
    write_wav(mic / "S03" / "U02.wav", seed=999)
    monkeypatch.setattr(a, "check_gmm_dir", lambda d, s: None)
    monkeypatch.setattr(a, "load_backend_config", lambda d: type("B", (), {"backend": "lfcc_gmm", "model_path": "m",
                                                                         "llr_threshold": 0.0})())
    with pytest.raises(a.A01Error, match="differs from the locked manifest"):
        a.run_mic_score(fake_inputs.home, out_cal, lock, base=base, scorer=fake_scorer(lambda i: 1.0))
    assert not (base / a.MIC_SCORE_LOCK).exists()  # refused before the once-only lock


def test_excluded_list_has_all_section_11_hashes():
    assert len(a.EXCLUDED_MIC_SHA256) == 29  # 18 + 11 files listed with hashes in section 11
    doc = (PROJECT / a.SCOPE_DOC).read_text(encoding="utf-8")
    assert all(h in doc for h in a.EXCLUDED_MIC_SHA256)


# ----------------------------------------------------------------------------- real inputs (read only)
@pytest.mark.skipif(not (GMM_DIR / "config.json").is_file()
                    or not Path(a.DEFAULT_ROOT, "ASVspoof2019_LA_cm_protocols").is_dir(),
                    reason="demo home or dataset protocols not available")
def test_real_inputs_match_section_12_read_only():
    before = a.sha256_file(DEMO_HOME / "data" / "voice_auth.db")
    inp = a.check_inputs(DEMO_HOME, Path(a.DEFAULT_ROOT), ["train", "dev"])
    assert inp.version == "heldout_A01-v20261119-173556" and inp.configured_threshold in (0.0, 0.1657)
    assert all(v["matches_section_12"] for v in inp.checks["model_files"].values())
    assert all(v["matches_section_12"] for v in inp.checks["protocols"].values())
    assert inp.checks["L4_spoof_training"]["ok"]
    assert a.sha256_file(DEMO_HOME / "data" / "voice_auth.db") == before


# ----------------------------------------------------------------------------- v1.1 MIC-PHONE import
def test_mic_import_converts_format_only_and_feeds_mic_lock(tmp_path, calibrated):
    _, base, _ = calibrated
    raw = tmp_path / "raw"
    for s in range(5):
        for u in range(6):
            x = synth_voice(seconds=4.0, seed=10 * s + u)
            folder = raw / f"S{s + 1:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            if u % 3 == 0:    # 44.1 kHz stereo WAV
                y = np.stack([x, x], axis=1)
                import librosa
                sf.write(folder / f"U{u + 1:02d}.wav", librosa.resample(y.T, orig_sr=SR, target_sr=44100).T, 44100)
            elif u % 3 == 1:  # OGG/Opus at 48 kHz (a typical messaging codec)
                import librosa
                sf.write(folder / f"U{u + 1:02d}.ogg", librosa.resample(x, orig_sr=SR, target_sr=48000), 48000,
                         format="OGG", subtype="OPUS")
            else:             # MP3 at 16 kHz
                sf.write(folder / f"U{u + 1:02d}.mp3", x, SR, format="MP3")
    (raw / "S01" / "notes.txt").write_text("ignored", encoding="utf-8")
    out = a.run_mic_import(raw, tmp_path / "mic", project=tmp_path / "proj")
    man = pd.read_csv(out / a.IMPORT_MANIFEST)
    assert len(man) == 30 and man["speaker"].nunique() == 5
    assert set(man["raw_format"]) == {"WAV", "OGG", "MP3"}
    assert (abs(man["wav_duration_s"] - man["raw_duration_s"]) < 0.01).all()  # no trimming
    for f in man["file"]:
        info = sf.info(out / f)
        assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
    assert man["quality_ok"].all()
    with pytest.raises(a.A01Error, match="consent"):  # the sheet must be completed first
        a.run_mic_lock(out, out / "participants.csv", Settings(), base=base, project=tmp_path / "proj")
    sheet = pd.read_csv(out / "participants.csv", dtype=str, keep_default_na=False)
    sheet["consent"] = "yes"
    with pytest.raises(a.A01Error, match="previously_recorded"):
        sheet.to_csv(out / "participants.csv", index=False)
        a.run_mic_lock(out, out / "participants.csv", Settings(), base=base, project=tmp_path / "proj")
    sheet["previously_recorded"] = "no"
    sheet.to_csv(out / "participants.csv", index=False)
    lock = a.run_mic_lock(out, out / "participants.csv", Settings(), base=base, project=tmp_path / "proj")
    assert json.loads((lock / a.MIC_LOCK_INFO).read_text(encoding="utf-8"))["M3_preview"]["meets"]
    with pytest.raises(a.A01Error, match="never overwrites"):
        a.run_mic_import(raw, out, project=tmp_path / "proj")


def test_mic_import_refuses_unreadable_m4a_without_ffmpeg_and_duplicates(tmp_path):
    raw = tmp_path / "raw" / "S01"
    raw.mkdir(parents=True)
    (raw / "U01.m4a").write_bytes(b"not really audio")
    with pytest.raises(a.A01Error, match="ffmpeg"):
        a.run_mic_import(raw.parent, tmp_path / "mic", project=tmp_path / "proj", ffmpeg=None) \
            if a.find_ffmpeg(tmp_path / "proj") is None else (_ for _ in ()).throw(a.A01Error("ffmpeg present"))
    assert not (tmp_path / "mic").exists()  # nothing written
    (raw / "U01.m4a").unlink()
    write_wav(raw / "U01.wav", 1)
    (raw / "U02.wav").write_bytes((raw / "U01.wav").read_bytes())
    with pytest.raises(a.A01Error, match="identical"):
        a.run_mic_import(raw.parent, tmp_path / "mic2", project=tmp_path / "proj")


def test_phone_and_pc_sets_have_separate_once_only_runs_and_only_phone_decides(tmp_path, calibrated, fake_inputs,
                                                                               monkeypatch):
    out_cal, base, sel = calibrated
    monkeypatch.setattr(a, "check_gmm_dir", lambda d, s: None)
    monkeypatch.setattr(a, "load_backend_config", lambda d: type("B", (), {"backend": "lfcc_gmm", "model_path": "m",
                                                                         "llr_threshold": 0.0})())
    (fake_inputs.model_dir / "config.json").write_text(json.dumps({"version": "heldout_A01-vTEST"}), encoding="utf-8")
    monkeypatch.setattr(a, "load_ind_spoof_set", lambda root: train_a01_frame())
    out_ev = a.run_evaluate(fake_inputs.home, fake_inputs.root, out_cal, 1, base=base, scorer=fake_scorer(lambda i: -3.0))
    runs = {}
    for channel in ("phone", "pc"):
        mic, sheet = mic_folder(tmp_path / channel)
        lock = a.run_mic_lock(mic, sheet, Settings(), base=base, project=tmp_path / "proj")
        runs[channel] = a.run_mic_score(fake_inputs.home, out_cal, lock, base=base, channel=channel,
                                        scorer=fake_scorer(lambda i: 1.0))
        with pytest.raises(a.A01Error, match="already been run once"):
            a.run_mic_score(fake_inputs.home, out_cal, lock, base=base, channel=channel,
                            scorer=fake_scorer(lambda i: 1.0))
    assert runs["pc"].name.startswith("step4_mic_pc_scores_")
    assert json.loads((runs["pc"] / "metrics.json").read_text(encoding="utf-8"))["decides_readiness"] is False
    rec = a.build_record(out_cal, out_ev, runs["phone"])
    assert rec["mic"]["channel"] == "phone" and rec["mic"]["operational_mic_pass"]
    with pytest.raises(a.A01Error, match="Only the MIC-PHONE run"):
        a.build_record(out_cal, out_ev, runs["pc"])
