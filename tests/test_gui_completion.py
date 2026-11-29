"""GUI additions of 2026-11-27: waveform, validation levels on the dashboard, verified evidence lines."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import SR, synth_voice
from voice_auth.gui import controller as c
from voice_auth.gui.voiceid import waveform_envelope

PROJECT = Path(__file__).resolve().parents[1]
DEMO_HOME = PROJECT.parent / "demo_home"


def test_waveform_envelope_is_scaled_min_max():
    x = np.r_[np.zeros(100), np.linspace(-0.5, 0.25, 100)].astype(np.float32)
    env = waveform_envelope(x, 20)
    assert env.shape == (20, 2) and np.all(env[:, 0] <= env[:, 1])
    assert env.min() == pytest.approx(-1.0) and env.max() == pytest.approx(0.5)
    assert waveform_envelope(np.zeros(0), 10).shape == (0, 2)
    assert waveform_envelope(np.zeros((50, 2)), 10).shape == (10, 2)  # stereo averaged; silence -> zeros
    assert waveform_envelope(np.ones(5), 100).shape == (5, 2)


@pytest.mark.skipif(not (c.EXPERIMENTS / "a01_scope").is_dir(), reason="validation runs not available")
def test_evidence_lines_are_real_measured_results():
    ev = c.validation_evidence()
    (anti,) = ev["antispoof"]
    assert "LLR 0.1657" in anti and "EER 0.13%" in anti and "FAR 0.00%" in anti and "pass" in anti
    assert "readiness is decided only by the registry" in anti
    (spk,) = ev["speaker"]
    assert "(40 speakers) at 0.4373" in spk and "FAR 0.42%" in spk and "FRR 0.8%" in spk and "(pass;" in spk


@pytest.mark.skipif(not (c.EXPERIMENTS / "a01_scope").is_dir(), reason="validation runs not available")
def test_tampered_evidence_is_not_shown(tmp_path):
    src = sorted((c.EXPERIMENTS / "a01_scope").glob("step3_ind_spoof_*"))[-1]
    dst = tmp_path / "a01_scope" / src.name
    dst.mkdir(parents=True)
    for name in ("metrics.json", "OUTPUT_SHA256.txt"):
        shutil.copy2(src / name, dst / name)
    assert c.validation_evidence(tmp_path)["antispoof"]
    m = json.loads((dst / "metrics.json").read_text(encoding="utf-8"))
    m["criteria"]["D3"]["value"] = 0.5
    (dst / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    assert c.validation_evidence(tmp_path)["antispoof"] == ()


@pytest.fixture
def demo_copy(tmp_path):
    if not (DEMO_HOME / "data" / "voice_auth.db").is_file():
        pytest.skip("demo_home not available")
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    shutil.copy2(DEMO_HOME / "data" / "voice_auth.db", home / "data" / "voice_auth.db")
    shutil.copytree(DEMO_HOME / "artifacts", home / "artifacts")
    return home


def test_dashboard_status_shows_levels_and_stays_fail_closed(demo_copy):
    ctl = c.AppController(demo_copy)
    try:
        anti, speaker = ctl.status()
        assert not anti.ready and speaker.ready  # live state since 2026-11-27 (Step 5 + SV v3)
        assert anti.levels[0].startswith("A01 only.")
        assert "Dataset A01: READY" in anti.levels and "Operational (microphone): NOT READY" in anti.levels
        assert speaker.backend == "ECAPA-TDNN" and "validated" in speaker.threshold_text
        result = ctl.authenticate("P01_Din", synth_voice(), SR)
        assert not result.granted and result.reason.startswith("anti-spoofing NOT READY")
    finally:
        ctl.close()


def test_waveform_view_draws_on_a_canvas():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk not available: {exc}")
    try:
        from voice_auth.gui.voiceid import THEMES, WaveformView

        view = WaveformView(root, lambda: THEMES["light"], width=200, height=40)
        view.draw(synth_voice(), SR)
        lines = [i for i in view.canvas.find_all() if view.canvas.type(i) == "line"]
        assert len(lines) > 100
        view.clear("No recording")
        assert [view.canvas.type(i) for i in view.canvas.find_all()] == ["text"]
    finally:
        root.destroy()


def test_full_window_shows_real_status_and_waveform(demo_copy):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk not available: {exc}")
    from voice_auth.gui.voiceid import VoiceIDWindow

    ctl = c.AppController(demo_copy)
    try:
        win = VoiceIDWindow(root, ctl)
        win.refresh_dashboard()
        anti, speaker = win.check_widgets
        assert anti["badge"].cget("text") == "NOT READY" and speaker["badge"].cget("text") == "READY"
        assert "A01 only." in anti["levels"].cget("text") and "Dataset A01: READY" in anti["levels"].cget("text")
        assert "unavailable" in win.overall_label.cget("text")
        assert win.stat_labels["registered"].cget("text") == "4" and win.stat_labels["screened"].cget("text") == "0"
        win._set_auth_audio((synth_voice(), SR), "test")
        assert len(win.auth_wave.canvas.find_all()) > 100
        for _ in range(100):  # the quality check runs in the background; results arrive via the queue
            root.update()
            if "checking" not in win.auth_quality.cget("text"):
                break
            import time
            time.sleep(0.05)
        assert win.auth_quality.cget("text").startswith("Audio quality: OK")
    finally:
        ctl.close()
        root.destroy()
