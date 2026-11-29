"""Speaker verification: features, embeddings (v1 + experimental S2), background package,
incompatible methods, speaker diagnostic (service, controller, VoiceID page, CLI), fail-closed.

Synthetic signals ("speakers" = pitch + spectral tilt) and temporary folders/databases only.
Synthetic speakers show that the code separates what it should; they say NOTHING about
real-world accuracy.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from tests.test_authentication import FakeModels
from voice_auth.audio.preprocessing import preprocess, save_audio_file
from voice_auth.authentication.authentication_service import FAILED, AuthenticationService
from voice_auth.authentication.enrollment_service import EnrollmentService
from voice_auth.config.settings import Settings
from voice_auth.features.mfcc_extractor import FeatureError, extract_mfcc
from voice_auth.gui.controller import AppController
from voice_auth.models import speaker_diagnostic as sd
from voice_auth.models import speaker_verification as sv
from voice_auth.models.model_manager import ModelManager

SPEAKERS = {"A": (110.0, 1.0), "B": (190.0, 1.6), "C": (150.0, 0.7), "D": (240.0, 1.3), "E": (130.0, 2.0)}


def voice(spk: str, seed: int, seconds: float = 3.0) -> np.ndarray:
    f0, tilt = SPEAKERS[spk]
    return synth_voice(seconds=seconds, f0=f0, tilt=tilt, seed=seed)


def v1_embeddings(settings, spk_list=("C", "D", "E"), n=4):
    emb = MfccV1(settings)
    out = []
    for spk in spk_list:
        for seed in range(n):
            p = preprocess(voice(spk, 100 + seed), SR, settings)
            out.append(emb.embed(p.signal, p.sample_rate))
    return np.stack(out)


MfccV1 = sv.MfccStatsEmbedder


def make_background(artifacts, settings, version="vtest_bg", source="synthetic_dev_bonafide"):
    """A real package fitted on synthetic background speakers C, D, E (not the test speakers A, B)."""
    mu, sdv = sv.fit_background(v1_embeddings(settings))
    return sv.write_background(artifacts / sv.S2_DIR / version, mu, sdv, source=source,
                               speakers=["C", "D", "E"], n_utterances=12, settings=settings)


@pytest.fixture
def settings():
    return Settings()


# ------------------------------------------------------------ features / embeddings
def test_mfcc_feature_shape_and_short_signal(settings):
    feats = extract_mfcc(voice("A", 0), SR, settings)
    assert feats.shape[0] == settings.n_mfcc and feats.shape[1] > 100 and np.all(np.isfinite(feats))
    with pytest.raises(FeatureError):
        extract_mfcc(np.zeros(settings.win_length - 1, np.float32), SR, settings)


def test_v1_embedding_is_38_dim_unit_and_unchanged(settings):
    p = preprocess(voice("A", 0), SR, settings)
    e = MfccV1(settings).embed(p.signal, p.sample_rate)
    assert MfccV1.method == "mfcc_stats_v1" and e.shape == (2 * (settings.n_mfcc - 1),) == (38,)
    assert np.linalg.norm(e) == pytest.approx(1.0, abs=1e-6)
    m = extract_mfcc(p.signal, p.sample_rate, settings)[1:]  # definition: [mean, std] of c1..c19
    ref = np.concatenate([m.mean(axis=1), m.std(axis=1)])
    assert np.allclose(e, ref / np.linalg.norm(ref), atol=1e-6)


def test_s2_embedding_formula_dims_and_from_base(settings, tmp_path):
    bg = make_background(tmp_path, settings)
    s2 = sv.StandardizedMfccStatsEmbedder(settings, bg)
    assert s2.method == f"mfcc_stats_s2_v1@{bg.version}" and sv.s2_version(s2.method) == bg.version
    p = preprocess(voice("A", 1), SR, settings)
    base = MfccV1(settings).embed(p.signal, p.sample_rate)
    e = s2.embed(p.signal, p.sample_rate)
    manual = (base.astype(np.float64) - bg.mu) / bg.sd
    assert e.shape == (38,) and np.linalg.norm(e) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(e, manual / np.linalg.norm(manual), atol=1e-6)
    assert np.array_equal(e, s2.from_base(base))


def test_fit_background_matches_the_research_definition():
    x = np.random.default_rng(0).normal(size=(50, 38))
    mu, sdv = sv.fit_background(x)
    assert np.allclose(mu, x.mean(axis=0)) and np.allclose(sdv, x.std(axis=0) + 1e-12)  # ddof 0, eps 1e-12
    with pytest.raises(ValueError):
        sv.fit_background(x[:1])


def test_cosine_similarity_properties():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([-2.0, 0.5, 1.0])
    assert sv.cosine_similarity(a, a) == pytest.approx(1.0)
    assert sv.cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert sv.cosine_similarity(a, b) == pytest.approx(sv.cosine_similarity(b, a))
    assert sv.cosine_similarity(a, 3 * a) == pytest.approx(1.0)  # scale invariant
    with pytest.raises(ValueError):
        sv.cosine_similarity(a, np.zeros(3))


@pytest.mark.parametrize("use_s2", [False, True])
def test_genuine_scores_higher_than_impostor(settings, tmp_path, use_s2):
    emb = (sv.StandardizedMfccStatsEmbedder(settings, make_background(tmp_path, settings)) if use_s2
           else MfccV1(settings))

    def e(spk, seed):
        p = preprocess(voice(spk, seed), SR, settings)
        return emb.embed(p.signal, p.sample_rate)

    template = sv.l2_normalize(np.mean([e("A", s) for s in range(3)], axis=0))
    genuine = [sv.cosine_similarity(template, e("A", s)) for s in (10, 11)]
    impostor = [sv.cosine_similarity(template, e("B", s)) for s in (10, 11)]
    assert min(genuine) > max(impostor)


# ------------------------------------------------------------ background package
def test_background_roundtrip_and_never_overwrites(settings, tmp_path):
    bg = make_background(tmp_path, settings)
    again = sv.BackgroundStats.load(tmp_path / sv.S2_DIR / bg.version, settings)
    assert np.array_equal(again.mu, bg.mu) and again.n_speakers == 3 and again.source == "synthetic_dev_bonafide"
    cfg = json.loads((tmp_path / sv.S2_DIR / bg.version / "config.json").read_text())
    assert cfg["base_method"] == "mfcc_stats_v1" and cfg["dim"] == 38 and "not active" in cfg["status"]
    with pytest.raises(FileExistsError):
        make_background(tmp_path, settings)


def _pkg(tmp_path, settings):
    bg = make_background(tmp_path, settings)
    return tmp_path / sv.S2_DIR / bg.version


@pytest.mark.parametrize("damage, message", [
    ("missing_dir", "not found"),
    ("missing_npz", "not found"),
    ("altered_npz", "SHA-256"),
    ("corrupt_config", "corrupt"),
    ("wrong_kind", "not an S2"),
    ("renamed_folder", "does not match its folder"),
    ("eval_source", "evaluation data"),
])
def test_damaged_or_missing_background_is_refused(settings, tmp_path, damage, message):
    import shutil

    pkg = _pkg(tmp_path, settings)
    cfg_path = pkg / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if damage == "missing_dir":
        shutil.rmtree(pkg)
    elif damage == "missing_npz":
        (pkg / "background.npz").unlink()
    elif damage == "altered_npz":
        with open(pkg / "background.npz", "ab") as f:
            f.write(b"x")
    elif damage == "corrupt_config":
        cfg_path.write_text("{broken")
    elif damage == "wrong_kind":
        cfg_path.write_text(json.dumps({**cfg, "kind": "other"}))
    elif damage == "renamed_folder":
        pkg = pkg.rename(pkg.with_name("other_version"))
    elif damage == "eval_source":
        cfg_path.write_text(json.dumps({**cfg, "source": "asvspoof2019_la_eval_bonafide"}))
    with pytest.raises(sv.BackgroundStatsError, match=message):
        sv.BackgroundStats.load(pkg, settings)


def test_incompatible_audio_settings_and_bad_values_are_refused(settings, tmp_path):
    pkg = _pkg(tmp_path, settings)
    with pytest.raises(sv.BackgroundStatsError, match="n_mfcc"):
        sv.BackgroundStats.load(pkg, Settings(n_mfcc=13))
    bad = tmp_path / "bad" / sv.S2_DIR / "vbad"
    with pytest.raises(sv.BackgroundStatsError, match="sd > 0"):
        sv.write_background(bad, np.zeros(38), np.zeros(38), source="synthetic", speakers=["x"],
                            n_utterances=2, settings=settings)
    with pytest.raises(sv.BackgroundStatsError, match="evaluation"):
        sv.write_background(tmp_path / "e" / "v", np.zeros(38), np.ones(38), source="asvspoof2019_la_eval",
                            speakers=["x"], n_utterances=2, settings=settings)


def test_fit_cli_refuses_the_eval_partition_before_reading(tmp_path, monkeypatch):
    from voice_auth.training import fit_speaker_background as fsb

    monkeypatch.setattr(fsb, "asvspoof_utterances", lambda *a: pytest.fail("must not read"))
    assert fsb.main(["--asvspoof-root", str(tmp_path), "--partition", "eval",
                     "--artifacts-dir", str(tmp_path)]) == 2
    assert not (tmp_path / sv.S2_DIR).exists()


# ------------------------------------------------------------ manager: not activated
def test_s2_is_not_activated_and_resolution_is_strict(db, settings, tmp_path):
    bg = make_background(tmp_path, settings)
    m = ModelManager(db, tmp_path, settings)
    assert m.speaker_embedder().method == "mfcc_stats_v1"  # the active method is unchanged
    assert m.speaker_embedder_for("mfcc_stats_v1").method == "mfcc_stats_v1"
    assert m.speaker_embedder_for(sv.s2_method(bg.version)).method == sv.s2_method(bg.version)
    with pytest.raises(sv.BackgroundStatsError, match="not found"):
        m.speaker_embedder_for(sv.s2_method("v_missing"))
    for bad in ("weird_v9", "mfcc_stats_s2_v1@", "mfcc_stats_s2_v1@..", "mfcc_stats_s2_v1@../x"):
        with pytest.raises(ValueError):
            m.speaker_embedder_for(bad)
    assert m.settings.speaker_threshold == 0.8 and not m.speaker_status().ready


# ------------------------------------------------------------ incompatible enrollments
def test_s2_enrollment_is_stored_with_its_method(db, settings, tmp_path):
    bg = make_background(tmp_path, settings)
    s2 = sv.StandardizedMfccStatsEmbedder(settings, bg)
    result = EnrollmentService(db, settings, s2).enroll("sam", [(voice("A", i), SR) for i in range(3)])
    assert result.success
    rec = db.get_enrollment("sam")
    assert rec.embedding_method == sv.s2_method(bg.version) and rec.embedding.shape == (38,)


def test_verifier_refuses_other_methods(settings, tmp_path):
    bg = make_background(tmp_path, settings)
    v1 = sv.SpeakerVerifier(MfccV1(settings), 0.8)
    s2 = sv.SpeakerVerifier(sv.StandardizedMfccStatsEmbedder(settings, bg), 0.8)
    x = sv.l2_normalize(np.ones(38))
    with pytest.raises(ValueError, match="re-enroll"):
        v1.verify(x, x, sv.s2_method(bg.version))
    with pytest.raises(ValueError, match="re-enroll"):
        s2.verify(x, x, "mfcc_stats_v1")
    with pytest.raises(ValueError, match="re-enroll"):
        s2.verify(x, x, sv.s2_method("other_background"))  # same family, other statistics


def test_authentication_denies_an_s2_template_with_the_active_v1_method(db, settings, tmp_path):
    bg = make_background(tmp_path, settings)
    models = FakeModels()  # both checks READY (test stand-in) so the speaker step is reached
    service = EnrollmentService(db, settings, sv.StandardizedMfccStatsEmbedder(settings, bg), model_manager=models)
    assert service.enroll("sam", [(voice("A", i), SR) for i in range(3)]).screened
    auth = AuthenticationService(db, settings, models, embedder=MfccV1(settings))
    result = auth.authenticate("sam", voice("A", 5), SR)
    assert result.decision == FAILED and not result.granted and "re-enroll" in result.reason
    assert result.speaker_score is None


# ------------------------------------------------------------ speaker diagnostic
@pytest.fixture
def ctl(tmp_path):
    c = AppController(tmp_path / "home")
    assert c.enroll("alice", "Alice", [(voice("A", i), SR) for i in range(3)]).success  # v1, unscreened
    return c


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_diagnostic_scores_genuine_above_impostor_with_threshold_rule(ctl):
    g = ctl.speaker_diagnostic("alice", voice("A", 20), SR, "genuine")
    i = ctl.speaker_diagnostic("alice", voice("B", 20), SR, "impostor")
    for r in (g, i):
        assert r.scored and r.method == "mfcc_stats_v1" and r.threshold == 0.8
        assert r.label == (sd.MATCH if r.score >= 0.8 else sd.NO_MATCH)
        assert r.threshold_status == "UNCALIBRATED" and not r.ready and r.threshold_note == ""
        assert r.enrollment["samples"] == 3 and r.enrollment["antispoof_screened"] is False
    assert g.score > i.score


def test_diagnostic_score_equals_the_engine_computation(ctl):
    audio = voice("A", 21)
    r = ctl.speaker_diagnostic("alice", audio, SR)
    p = preprocess(audio, SR, ctl.settings)
    rec = ctl.db.get_enrollment("alice")
    assert r.score == sv.cosine_similarity(MfccV1(ctl.settings).embed(p.signal, p.sample_rate), rec.embedding)


def test_label_at_exact_threshold_is_match(ctl):
    from dataclasses import replace

    score = ctl.speaker_diagnostic("alice", voice("A", 22), SR).score
    r = sd.run_speaker_diagnostic(ctl.db, ctl.models, replace(ctl.settings, speaker_threshold=score), "alice",
                                  voice("A", 22), SR)
    assert r.score == r.threshold and r.label == sd.MATCH


@pytest.mark.parametrize("user, audio, problem", [
    ("nobody", None, "not registered"),
    ("bad id!", None, "invalid user ID"),
    ("alice", np.zeros(0, np.float32), "invalid audio"),
    ("alice", np.full(SR, np.nan, np.float32), "invalid audio"),
    ("alice", synth_voice(seconds=0.3), "quality check"),
    ("alice", np.zeros(3 * SR, np.float32), "quality check"),
])
def test_diagnostic_not_scored_cases(ctl, user, audio, problem):
    r = ctl.speaker_diagnostic(user, voice("A", 1) if audio is None else audio, SR)
    assert r.label == sd.NOT_SCORED and not r.scored and r.score is None and problem in r.error


def test_registered_user_without_enrollment_is_not_scored(ctl):
    ctl.db.add_user("bob", "Bob")
    assert "no enrollment" in ctl.speaker_diagnostic("bob", voice("B", 1), SR).error


def test_s2_template_uses_s2_and_flags_the_threshold_scale(ctl, settings):
    bg = make_background(ctl.models.artifacts_dir, ctl.settings)
    s2 = sv.StandardizedMfccStatsEmbedder(ctl.settings, bg)
    EnrollmentService(ctl.db, ctl.settings, s2).enroll("sam", [(voice("A", i), SR) for i in range(3)])
    g = ctl.speaker_diagnostic("sam", voice("A", 30), SR)
    i = ctl.speaker_diagnostic("sam", voice("B", 30), SR)
    assert g.scored and g.method == s2.method and g.active_method == "mfcc_stats_v1"
    assert "different scale" in g.threshold_note and g.score > i.score


def test_s2_template_with_missing_background_and_unknown_method_are_not_scored(ctl):
    import shutil

    bg = make_background(ctl.models.artifacts_dir, ctl.settings)
    EnrollmentService(ctl.db, ctl.settings, sv.StandardizedMfccStatsEmbedder(ctl.settings, bg)).enroll(
        "sam", [(voice("A", i), SR) for i in range(3)])
    shutil.rmtree(ctl.models.artifacts_dir / sv.S2_DIR / bg.version)
    r = ctl.speaker_diagnostic("sam", voice("A", 1), SR)
    assert r.label == sd.NOT_SCORED and "not found" in r.error
    ctl.db.add_user("old", "")
    ctl.db.save_enrollment("old", sv.l2_normalize(np.ones(20)), "legacy_method_v0", sample_count=3)
    r = ctl.speaker_diagnostic("old", voice("A", 1), SR)
    assert r.label == sd.NOT_SCORED and "re-enroll" in r.error


def test_files_eval_refusal_and_wav(ctl, tmp_path, monkeypatch):
    wav = save_audio_file(tmp_path / "a.wav", voice("A", 40), SR)
    r = ctl.speaker_diagnostic_file("alice", wav)
    assert r.scored and r.source == "a.wav"
    assert "invalid audio file" in ctl.speaker_diagnostic_file("alice", tmp_path / "missing.wav").error
    monkeypatch.setattr(ctl, "load_file", lambda p: pytest.fail("must not read"))
    r = ctl.speaker_diagnostic_file("alice", r"C:\LA\ASVspoof2019_LA_eval\flac\LA_E_1.flac")
    assert r.label == sd.NOT_SCORED and "evaluation partition" in r.error


def test_diagnostic_writes_nothing_and_authentication_still_fails_closed(ctl):
    db_file = ctl.home / "data" / "voice_auth.db"
    before = _sha(db_file)
    template = ctl.db.get_enrollment("alice").embedding.copy()
    for seed in range(3):
        ctl.speaker_diagnostic("alice", voice("A", seed + 50), SR)
    ctl.speaker_diagnostic("alice", np.zeros(5, np.float32), SR)
    assert _sha(db_file) == before and ctl.auth_logs() == []
    assert np.array_equal(ctl.db.get_enrollment("alice").embedding, template)
    assert ctl.settings.speaker_threshold == 0.8 and ctl.db.load_settings().speaker_threshold == 0.8
    result = ctl.authenticate("alice", voice("A", 60), SR)
    assert result.decision == FAILED and not result.granted
    assert "NOT READY" in result.reason and result.speaker_score is None


def test_unexpected_errors_become_not_scored(ctl, monkeypatch):
    monkeypatch.setattr(ctl.models, "speaker_status", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    r = ctl.speaker_diagnostic("alice", voice("A", 1), SR)
    assert r.label == sd.NOT_SCORED and "boom" in r.error


def test_display_helpers(ctl):
    from voice_auth.gui import voiceid

    r = ctl.speaker_diagnostic("alice", voice("A", 70), SR)
    rows = voiceid.speaker_rows(r)
    assert rows["score"].startswith(f"{r.score:+.4f}") and rows["threshold"] == "0.8 (UNCALIBRATED)"
    assert rows["readiness"].startswith("NOT READY") and "UNSCREENED" in rows["enrollment"]
    assert voiceid.speaker_headline(r)[0] == f"{r.label} (diagnostic)"
    bad = ctl.speaker_diagnostic("alice", np.zeros(3, np.float32), SR)
    assert voiceid.speaker_headline(bad) == ("NOT SCORED", False)
    forged = sd.SpeakerDiagnosticResult(source="x", user_id="alice", label=sd.MATCH)  # no score
    assert voiceid.speaker_headline(forged) == ("NOT SCORED", False)
    assert "NOT an authentication decision" in r.as_dict()["note"]


def test_cli_speaker_diagnose(ctl, tmp_path, monkeypatch, capsys):
    import app

    monkeypatch.setenv("VOICE_AUTH_HOME", str(ctl.home))
    wav = save_audio_file(tmp_path / "t.wav", voice("A", 80), SR)
    assert app.main(["speaker-diagnose", "alice", str(wav)]) == 0
    out = capsys.readouterr().out
    assert "NOT an authentication decision" in out and "t.wav" in out and "UNCALIBRATED" in out
    assert app.main(["speaker-diagnose", "alice", str(wav), str(tmp_path / "no.wav"), "--json"]) == 2
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["label"] in ("MATCH", "NO MATCH") and rows[1]["label"] == "NOT SCORED"
    assert AppController(ctl.home).auth_logs() == []


# ------------------------------------------------------------ VoiceID page
@pytest.fixture
def win(ctl, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from voice_auth.gui import voiceid

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    dialogs = []
    for kind in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(voiceid.messagebox, kind, lambda title, msg, kind=kind: dialogs.append((kind, msg)))
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: [])
    w = voiceid.VoiceIDWindow(root, ctl)
    w.dialogs = dialogs
    yield w
    root.destroy()


def _pump(w, timeout=20.0):
    import time

    t0 = time.time()
    while w.busy and time.time() - t0 < timeout:
        w.root.update()
        time.sleep(0.02)
    w.root.update()
    assert not w.busy


def test_page_lists_enrolled_users_and_runs(win, ctl, tmp_path):
    win.nav_buttons["speaker_test"].invoke()
    win.root.update()
    assert win.current == "speaker_test" and win.spk_user.get() == "alice"
    assert win.spk_run_button.instate(["disabled"])
    wav = save_audio_file(tmp_path / "g.wav", voice("A", 90), SR)
    win.load_speaker_file(str(wav))
    _pump(win)
    win.run_speaker_test()
    _pump(win)
    r = win.last_speaker
    assert r.scored and r.user_id == "alice" and r.source == "g.wav"
    assert win.spk_headline.cget("text") == f"{r.label} (diagnostic)"
    assert win.spk_rows["threshold"].cget("text") == "0.8 (UNCALIBRATED)"
    assert ctl.auth_logs() == [] and win.dialogs == []


def test_page_recording_short_audio_and_errors(win, tmp_path, monkeypatch):
    class FakeRecorder:
        def record(self, seconds):
            return voice("B", 91, seconds=seconds)

    monkeypatch.setattr(win, "make_recorder", lambda max_seconds=None: FakeRecorder())
    win.show("speaker_test")
    win.record_speaker_sample()
    _pump(win)
    win.run_speaker_test()
    _pump(win)
    assert win.last_speaker.scored and win.last_speaker.source == "microphone recording"
    win._set_spk_audio((synth_voice(seconds=0.3), SR), "short", "short")
    win.run_speaker_test()
    _pump(win)
    assert win.spk_headline.cget("text") == "NOT SCORED" and "quality check" in win.spk_rows["problem"].cget("text")
    win.load_speaker_file(r"C:\LA\ASVspoof2019_LA_eval\flac\LA_E_1.flac")
    _pump(win)
    assert win.dialogs and "evaluation partition" in win.dialogs[-1][1]


def test_page_without_enrolled_users(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from voice_auth.gui import voiceid

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: [])
    dialogs = []
    monkeypatch.setattr(voiceid.messagebox, "showwarning", lambda t, m: dialogs.append(m))
    try:
        w = voiceid.VoiceIDWindow(root, AppController(tmp_path / "empty"))
        w.show("speaker_test")
        assert "No enrolled users" in w.spk_user_info.cget("text") and w.spk_user.get() == ""
        w.run_speaker_test()
        assert dialogs and "enrolled user" in dialogs[0]
    finally:
        root.destroy()
