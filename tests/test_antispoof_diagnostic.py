"""LFCC-GMM anti-spoofing DIAGNOSTIC: service, controller, VoiceID page, CLI, fail-closed safety.

Synthetic audio and tiny synthetic GMM packages in temporary folders only (the
real model, databases and recordings are never used). The package is NOT READY
(uncalibrated) unless a test says otherwise; the diagnostic must still score,
and authentication must still be denied.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from tests.test_gmm_antispoof import VERSION, make_package, toy_gmms, write_backend
from voice_auth.audio.preprocessing import preprocess, save_audio_file
from voice_auth.authentication.authentication_service import FAILED
from voice_auth.gui.controller import AppController
from voice_auth.models import antispoof_diagnostic as d
from voice_auth.models import gmm_antispoof as g
from voice_auth.models.antispoof_model import ModelNotReadyError


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    make_package(h / "artifacts", toy_gmms())  # LFCC-GMM selected, threshold 0.0, no registry record
    return h


@pytest.fixture
def ctl(home):
    return AppController(home)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reference_llr(ctl, audio, sr=SR):
    """Independent path: app preprocessing + the package loaded directly (no diagnostic code)."""
    det = g.GmmAntiSpoofDetector.load(ctl.models.artifacts_dir / ctl.models.backend.model_path, ctl.settings, 0.0)
    p = preprocess(audio, sr, ctl.settings)
    return det.score_signal(p.signal, p.sample_rate)


# ------------------------------------------------------------ model loading
def test_diagnostic_loads_the_package_while_authentication_loading_is_refused(ctl):
    status = ctl.models.antispoof_status()
    assert not status.ready and "UNCALIBRATED" in status.message
    det = ctl.models.load_antispoof_diagnostic()
    assert isinstance(det, g.GmmAntiSpoofDetector) and det.version == VERSION and det.threshold == 0.0
    assert ctl.models.load_antispoof_diagnostic() is det  # cached while the package is unchanged
    with pytest.raises(ModelNotReadyError):
        ctl.models.load_antispoof()  # the authentication path still refuses (fail-closed)
    assert ctl.models._gmm is None    # and nothing was cached for it


def test_diagnostic_loader_needs_the_lfcc_gmm_backend(tmp_path, db, settings):
    from voice_auth.models.model_manager import ModelManager

    with pytest.raises(ModelNotReadyError, match="LFCC-GMM backend"):
        ModelManager(db, tmp_path, settings).load_antispoof_diagnostic()  # no backend file -> CNN
    (tmp_path / g.BACKEND_FILE).write_text("{broken")
    with pytest.raises(ModelNotReadyError, match="invalid"):
        ModelManager(db, tmp_path, settings).load_antispoof_diagnostic()


# ----------------------------------------------------- scoring + preprocessing
def test_llr_is_finite_and_identical_to_the_independent_reference(ctl):
    audio = synth_voice(seed=3)
    r = ctl.antispoof_diagnostic(audio, SR, "synthetic")
    llr, frames = _reference_llr(ctl, audio)
    assert r.scored and math.isfinite(r.llr)
    assert r.llr == llr and r.n_frames == frames  # exactly the same computation
    assert r.threshold == 0.0 and r.threshold_status == d.UNCALIBRATED
    assert r.model == VERSION and not r.ready and "UNCALIBRATED" in r.readiness
    assert r.label == (d.BONAFIDE if llr >= 0.0 else d.SPOOF)
    assert r.quality["ok"] and r.speech_s > 1.0 and r.timings_ms["total"] > 0


def test_resampling_and_stereo_are_handled_like_the_application(ctl):
    from voice_auth.audio.preprocessing import resample

    mono16 = synth_voice(seed=4)
    stereo44 = np.stack([resample(mono16, SR, 44100)] * 2, axis=1)
    r = ctl.antispoof_diagnostic(stereo44, 44100, "stereo 44.1 kHz")
    assert r.scored and r.llr == _reference_llr(ctl, stereo44, 44100)[0]


@pytest.mark.parametrize("threshold, label", [(-1e6, d.BONAFIDE), (1e6, d.SPOOF)])
def test_label_follows_the_configured_threshold(home, threshold, label):
    write_backend(home / "artifacts", threshold)
    r = AppController(home).antispoof_diagnostic(synth_voice(seed=1), SR)
    assert r.scored and r.label == label and r.threshold == threshold


def test_llr_equal_to_the_threshold_is_bonafide(home):
    llr = AppController(home).antispoof_diagnostic(synth_voice(seed=2), SR).llr
    write_backend(home / "artifacts", llr)  # exact float round-trips through JSON
    r = AppController(home).antispoof_diagnostic(synth_voice(seed=2), SR)
    assert r.llr == r.threshold == llr and r.label == d.BONAFIDE  # rule: LLR >= threshold


def test_the_default_threshold_is_zero_and_uncalibrated(ctl):
    assert ctl.models.backend.llr_threshold == 0.0
    assert ctl.antispoof_display().threshold_text == "LLR 0 (UNCALIBRATED)"


# ----------------------------------------------------------- invalid audio
@pytest.mark.parametrize("audio, problem", [
    (np.zeros(0, np.float32), "invalid audio"),
    (np.full(SR, np.nan, np.float32), "invalid audio"),
    (synth_voice(seconds=0.3), "quality check"),                 # too short
    (np.zeros(3 * SR, np.float32), "quality check"),             # silence
    (np.clip(synth_voice() * 40, -1, 1), "quality check"),       # heavily clipped
])
def test_invalid_or_poor_audio_is_not_scored(ctl, audio, problem):
    r = ctl.antispoof_diagnostic(audio, SR)
    assert r.label == d.NOT_SCORED and not r.scored and r.llr is None and problem in r.error


def test_invalid_files_are_reported_not_raised(ctl, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    txt = tmp_path / "notes.txt"
    txt.write_text("x")
    for path in (tmp_path / "missing.wav", bad, txt):
        r = ctl.antispoof_diagnostic_file(path)
        assert r.label == d.NOT_SCORED and "invalid audio file" in r.error


def test_evaluation_partition_files_are_refused_unread(ctl, monkeypatch):
    def never(_path):
        raise AssertionError("the file must not be read")

    monkeypatch.setattr(ctl, "load_file", never)
    for path in (r"C:\data\LA\ASVspoof2019_LA_eval\flac\LA_E_1.flac", "x/ASVspoof2019.LA.cm.eval.trl.wav"):
        r = ctl.antispoof_diagnostic_file(path)
        assert r.label == d.NOT_SCORED and "evaluation partition" in r.error
        with pytest.raises(ValueError, match="evaluation partition"):
            ctl.load_diagnostic_file(path)


def test_a_wav_file_scores_like_the_array(ctl, tmp_path):
    audio = synth_voice(seed=5)
    path = save_audio_file(tmp_path / "s.wav", audio, SR)
    r = ctl.antispoof_diagnostic_file(path)
    assert r.scored and r.source == "s.wav"
    # 16-bit WAV rounding only (toy GMMs give LLRs of order 1e3, hence a relative tolerance)
    assert r.llr == pytest.approx(ctl.antispoof_diagnostic(audio, SR).llr, rel=1e-3)


# --------------------------------------------------- missing / altered model
def _package(home):
    return home / "artifacts" / "antispoof_gmm" / VERSION


def test_missing_model_file_is_not_scored(home):
    (_package(home) / "gmm_spoof_heldout_A01.npz").unlink()
    r = AppController(home).antispoof_diagnostic(synth_voice(), SR)
    assert r.label == d.NOT_SCORED and "not found" in r.error


def test_altered_model_file_is_not_scored_even_after_a_good_run(home):
    ctl = AppController(home)
    assert ctl.antispoof_diagnostic(synth_voice(), SR).scored
    with open(_package(home) / "gmm_bonafide.npz", "ab") as f:
        f.write(b"tampered")
    r = ctl.antispoof_diagnostic(synth_voice(), SR)  # re-verified on every run: the cache is not trusted
    assert r.label == d.NOT_SCORED and "SHA-256" in r.error


def test_missing_package_folder_and_cnn_backend_are_not_scored(home, tmp_path):
    import shutil

    shutil.rmtree(_package(home))
    assert "not found" in AppController(home).antispoof_diagnostic(synth_voice(), SR).error
    cnn = AppController(tmp_path / "cnn_home").antispoof_diagnostic(synth_voice(), SR)
    assert cnn.label == d.NOT_SCORED and "only when the LFCC-GMM backend" in cnn.error


def test_unexpected_exceptions_become_not_scored(ctl, monkeypatch):
    det = ctl.models.load_antispoof_diagnostic()

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(det, "predict", boom)
    r = ctl.antispoof_diagnostic(synth_voice(), SR)
    assert r.label == d.NOT_SCORED and "boom" in r.error and r.llr is None


def test_non_finite_llr_is_not_scored(ctl, monkeypatch):
    det = ctl.models.load_antispoof_diagnostic()
    monkeypatch.setattr(det, "score_signal", lambda *a: (float("nan"), 10))
    r = ctl.antispoof_diagnostic(synth_voice(), SR)
    assert r.label == d.NOT_SCORED and "non-finite" in r.error and r.llr is None


# ------------------------------------------------------ nothing is written
def test_the_diagnostic_writes_nothing(ctl, home, tmp_path):
    db_file = home / "data" / "voice_auth.db"
    before = _sha(db_file)
    files_before = sorted(p for p in home.rglob("*") if p.is_file())
    for seed in range(3):
        ctl.antispoof_diagnostic(synth_voice(seed=seed), SR)
    ctl.antispoof_diagnostic(np.zeros(10, np.float32), SR)
    ctl.antispoof_diagnostic_file(save_audio_file(tmp_path / "x.wav", synth_voice(), SR))
    assert _sha(db_file) == before
    assert ctl.auth_logs() == [] and ctl.users() == []
    assert sorted(p for p in home.rglob("*") if p.is_file()) == files_before
    assert json.loads((home / "artifacts" / g.BACKEND_FILE).read_text())["llr_threshold"] == 0.0


def test_authentication_still_fails_closed_after_diagnostics(ctl):
    assert ctl.enroll("dana", "Dana", [(synth_voice(seed=i), SR) for i in range(3)]).success
    assert ctl.antispoof_diagnostic(synth_voice(seed=0), SR).scored  # the model works...
    result = ctl.authenticate("dana", synth_voice(seed=0), SR)
    assert result.decision == FAILED and not result.granted     # ...but authentication is denied
    assert "anti-spoofing NOT READY" in result.reason and result.antispoof_score is None
    assert ctl.models._gmm is None


# ------------------------------------------------------------- display data
def test_headline_and_rows_never_show_not_scored_as_good(ctl):
    from voice_auth.gui import voiceid

    ok = ctl.antispoof_diagnostic(synth_voice(seed=3), SR)
    text, good = voiceid.diagnostic_headline(ok)
    assert text == f"{ok.label} (diagnostic)" and good == (ok.label == d.BONAFIDE)
    rows = voiceid.diagnostic_rows(ok)
    assert rows["llr"] == f"{ok.llr:+.4f}" and rows["threshold"] == "0 (UNCALIBRATED)"
    assert rows["readiness"].startswith("NOT READY") and rows["problem"] == "none"
    bad = ctl.antispoof_diagnostic(np.zeros(5, np.float32), SR)
    assert voiceid.diagnostic_headline(bad) == ("NOT SCORED", False)
    assert voiceid.diagnostic_rows(bad)["llr"] == "not scored"
    forged = d.DiagnosticResult(source="x", label=d.BONAFIDE)  # a label without a finite LLR
    assert voiceid.diagnostic_headline(forged) == ("NOT SCORED", False)


def test_as_dict_has_the_honest_status(ctl):
    out = ctl.antispoof_diagnostic(synth_voice(), SR).as_dict()
    assert out["threshold_status"] == "UNCALIBRATED" and out["formal_readiness"] == "NOT READY"
    assert "NOT an authentication decision" in out["note"]
    json.dumps(out)  # serialisable


# --------------------------------------------------------------------- CLI
def test_cli_antispoof_diagnose(home, tmp_path, monkeypatch, capsys):
    import app

    monkeypatch.setenv("VOICE_AUTH_HOME", str(home))
    wav = save_audio_file(tmp_path / "a.wav", synth_voice(seed=1), SR)
    assert app.main(["antispoof-diagnose", str(wav)]) == 0
    out = capsys.readouterr().out
    assert "NOT an authentication decision" in out and "LLR 0 (UNCALIBRATED)" in out
    assert "a.wav" in out and "NOT READY" in out
    assert app.main(["antispoof-diagnose", str(wav), str(tmp_path / "missing.wav"), "--json"]) == 2
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["label"] in ("BONAFIDE", "SPOOF") and rows[1]["label"] == "NOT SCORED"
    assert AppController(home).auth_logs() == []  # nothing logged


# --------------------------------------------------------------- VoiceID page
@pytest.fixture
def win(ctl, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from voice_auth.gui import voiceid

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # no display available
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    dialogs: list[tuple[str, str]] = []
    for kind in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(voiceid.messagebox, kind, lambda title, msg, kind=kind: dialogs.append((kind, msg)))
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: [])
    w = voiceid.VoiceIDWindow(root, ctl)
    w.dialogs = dialogs
    yield w
    root.destroy()


def _pump(w, timeout=20.0):
    import time

    start = time.time()
    while w.busy and time.time() - start < timeout:
        w.root.update()
        time.sleep(0.02)
    w.root.update()
    assert not w.busy


def test_page_shows_model_threshold_and_disabled_buttons(win):
    win.nav_buttons["diagnostic"].invoke()
    win.root.update()
    assert win.current == "diagnostic"
    info = win.diag_info.cget("text")
    assert "LFCC-GMM heldout_A01" in info and "LLR 0 (UNCALIBRATED)" in info and "NOT READY" in info
    assert win.diag_run_button.instate(["disabled"]) and win.diag_buttons["play"].instate(["disabled"])


def test_load_file_then_run_shows_llr_and_label(win, ctl, tmp_path):
    wav = save_audio_file(tmp_path / "sample.wav", synth_voice(seed=3), SR)
    win.show("diagnostic")
    win.load_diagnostic_file(str(wav))
    _pump(win)
    assert "sample.wav" in win.diag_sample_label.cget("text") and win.diag_run_button.instate(["!disabled"])
    win.run_diagnostic_test()
    _pump(win)
    r = win.last_diagnostic
    assert r.scored and r.source == "sample.wav"
    assert win.diag_headline.cget("text") == f"{r.label} (diagnostic)"
    assert win.diag_headline.cget("style") == ("BigGood.TLabel" if r.label == d.BONAFIDE else "BigBad.TLabel")
    assert win.diag_rows["llr"].cget("text") == f"{r.llr:+.4f}"
    assert win.diag_rows["threshold"].cget("text") == "0 (UNCALIBRATED)"
    assert win.diag_rows["readiness"].cget("text").startswith("NOT READY")
    assert ctl.auth_logs() == [] and win.dialogs == []


def test_recording_path_uses_the_recorder(win, monkeypatch):
    class FakeRecorder:
        def record(self, seconds):
            return synth_voice(seconds=seconds, seed=7)

    monkeypatch.setattr(win, "make_recorder", lambda max_seconds=None: FakeRecorder())
    win.show("diagnostic")
    win.record_diagnostic()
    _pump(win)
    assert win.diag_source == "microphone recording"
    win.run_diagnostic_test()
    _pump(win)
    assert win.last_diagnostic.scored and win.last_diagnostic.source == "microphone recording"


def test_too_short_recording_shows_not_scored(win):
    win.show("diagnostic")
    win._set_diag_audio((synth_voice(seconds=0.3), SR), "short", "short")
    win.run_diagnostic_test()
    _pump(win)
    assert win.diag_headline.cget("text") == "NOT SCORED"
    assert win.diag_headline.cget("style") == "BigBad.TLabel"
    assert "quality check" in win.diag_rows["problem"].cget("text")
    assert win.diag_rows["llr"].cget("text") == "not scored"


def test_bad_or_eval_file_shows_an_error_and_keeps_running(win, tmp_path):
    win.show("diagnostic")
    win.load_diagnostic_file(str(tmp_path / "missing.wav"))
    _pump(win)
    win.load_diagnostic_file(r"C:\LA\ASVspoof2019_LA_eval\flac\LA_E_1.flac")
    _pump(win)
    assert len(win.dialogs) == 2 and all(k == "showerror" for k, _ in win.dialogs)
    assert "evaluation partition" in win.dialogs[1][1]
    assert win.diag_audio is None and win.diag_run_button.instate(["disabled"])
    assert win.diag_buttons["load"].instate(["!disabled"])


def test_run_without_recording_warns(win):
    win.show("diagnostic")
    win.run_diagnostic_test()
    assert win.dialogs and win.dialogs[0][0] == "showwarning"


def test_cnn_home_page_explains_the_test_cannot_run(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from voice_auth.gui import voiceid

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: [])
    try:
        w = voiceid.VoiceIDWindow(root, AppController(tmp_path / "cnn"))
        w.show("diagnostic")
        assert "cannot run now" in w.diag_info.cget("text")
    finally:
        root.destroy()


def test_dashboard_still_not_ready_after_a_diagnostic(win, tmp_path):
    win.show("diagnostic")
    win._set_diag_audio((synth_voice(seed=1), SR), "x", "x")
    win.run_diagnostic_test()
    _pump(win)
    win.show("dashboard")
    assert win.check_widgets[0]["badge"].cget("text") == "NOT READY"
    assert win.overall_label.cget("text").startswith("Authentication is unavailable")
