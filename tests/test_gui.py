"""Desktop GUI: controller wiring, app.py integration and the Tk window.

Every test uses a temporary data folder and synthetic signals (no
microphone, no dataset). The real application wiring is used throughout, so
both checks are NOT READY and every attempt must fail closed. The only
stand-ins are the existing test fakes, used to show that the window displays
whatever decision the real engine returns.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import soundfile as sf
from conftest import SR, synth_voice
from test_authentication import FakeEmbedder, FakeModels

from voice_auth.authentication.authentication_service import (
    DENIED_MESSAGE,
    FAILED,
    GRANTED,
    GRANTED_MESSAGE,
    INVALID_USER,
    AuthenticationService,
)
from voice_auth.authentication.enrollment_service import UNSCREENED_WARNING, EnrollmentService
from voice_auth.gui.controller import AppController
from voice_auth.utils.validators import ValidationError


def voice_samples(n: int = 3) -> list[tuple[np.ndarray, int]]:
    return [(synth_voice(seed=i), SR) for i in range(n)]


def silence() -> tuple[np.ndarray, int]:
    return np.zeros(SR * 3, dtype=np.float32), SR


@pytest.fixture
def ctl(tmp_path) -> AppController:
    return AppController(tmp_path / "home")


def table_dump(ctl: AppController, table: str) -> list[tuple]:
    with ctl.db.connect() as conn:
        return [tuple(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY 1")]


# ------------------------------------------------------------ controller
def test_controller_uses_only_the_given_data_folder(tmp_path):
    home = tmp_path / "home"
    ctl = AppController(home)
    assert ctl.home == home
    assert ctl.db.db_path.resolve() == (home / "data" / "voice_auth.db").resolve()
    assert ctl.models.artifacts_dir.resolve() == (home / "artifacts").resolve()


def test_status_reports_both_checks_not_ready_with_current_thresholds(ctl):
    anti, speaker = ctl.status()
    assert (anti.title, speaker.title) == ("Anti-spoofing", "Speaker verification")
    assert not anti.ready and not speaker.ready
    assert anti.threshold == ctl.settings.antispoof_threshold
    assert speaker.threshold == ctl.settings.speaker_threshold
    assert anti.message and speaker.message


def test_enroll_then_verify_fails_closed_and_is_logged(ctl):
    result = ctl.enroll("alice", "Alice", voice_samples())
    assert result.success and not result.screened
    assert UNSCREENED_WARNING in result.warnings
    assert [u.user_id for u in ctl.users()] == ["alice"]

    auth = ctl.authenticate("alice", synth_voice(seed=9), SR)
    assert auth.decision == FAILED and not auth.granted
    assert auth.message == DENIED_MESSAGE
    assert "anti-spoofing NOT READY" in auth.reason
    assert auth.antispoof_score is None and auth.speaker_score is None
    (row,) = ctl.auth_logs()
    assert row["claimed_user_id"] == "alice" and row["decision"] == FAILED
    assert auth.log_id is not None


def test_unknown_and_invalid_users_are_denied_and_logged(ctl):
    for user in ("nobody", "x"):  # unknown; invalid (too short)
        auth = ctl.authenticate(user, synth_voice(seed=1), SR)
        assert auth.decision == FAILED and not auth.granted and auth.message == DENIED_MESSAGE
    logged = {r["claimed_user_id"] for r in ctl.auth_logs()}
    assert logged == {"nobody", INVALID_USER}


def test_duplicate_enrollment_is_refused_and_reenrollment_needs_replace(ctl):
    assert ctl.enroll("alice", "", voice_samples()).success
    duplicate = ctl.enroll("alice", "", voice_samples())
    assert not duplicate.success and "already exists" in duplicate.message
    assert ctl.enroll("alice", "", voice_samples(), replace_existing=True).success


def test_enrollment_with_too_few_good_samples_creates_no_user(ctl):
    result = ctl.enroll("bob", "", [voice_samples(1)[0], silence(), silence()])
    assert not result.success and result.valid_samples == 1
    assert ctl.users() == []


def test_invalid_user_id_is_rejected_at_enrollment(ctl):
    result = ctl.enroll("../evil", "", voice_samples())
    assert not result.success and "User ID" in result.message
    assert ctl.users() == []


def test_check_sample_reports_quality_and_stores_nothing(ctl):
    good = ctl.check_sample(*voice_samples(1)[0])
    bad = ctl.check_sample(*silence())
    assert good["ok"] and not good["errors"]
    assert not bad["ok"] and bad["errors"]
    assert ctl.users() == [] and ctl.auth_logs() == []


def test_load_file_validates_path_and_format(ctl, tmp_path):
    with pytest.raises(ValidationError):
        ctl.load_file(tmp_path / "missing.wav")
    wrong = tmp_path / "notes.txt"
    wrong.write_text("not audio")
    with pytest.raises(ValidationError):
        ctl.load_file(wrong)
    path = tmp_path / "ok.wav"
    sf.write(path, synth_voice(seed=0), SR)
    audio, sr = ctl.load_file(path)
    assert sr == SR and audio.size > 0


def test_delete_user_removes_user_template_and_log(ctl):
    ctl.enroll("alice", "", voice_samples())
    ctl.authenticate("alice", synth_voice(seed=9), SR)
    assert ctl.delete_user("alice")
    assert ctl.users() == [] and ctl.auth_logs() == []
    assert ctl.db.get_enrollment("alice") is None
    assert not ctl.delete_user("alice")


def test_gui_operations_never_change_settings_or_models(ctl):
    settings_before, models_before = table_dump(ctl, "settings"), table_dump(ctl, "models")
    ctl.enroll("alice", "", voice_samples())
    ctl.authenticate("alice", synth_voice(seed=9), SR)
    ctl.authenticate("nobody", synth_voice(seed=9), SR)
    ctl.status()
    assert table_dump(ctl, "settings") == settings_before
    assert table_dump(ctl, "models") == models_before
    assert ctl.db.load_settings() == ctl.settings


# ------------------------------------------------------------ app.py
def test_app_without_command_or_with_gui_command_opens_the_gui(tmp_path, monkeypatch):
    import app
    from voice_auth.gui import main_window

    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))
    calls = []
    monkeypatch.setattr(main_window, "run_gui", lambda: calls.append(1) or 0)
    assert app.main([]) == 0
    assert app.main(["gui"]) == 0
    assert len(calls) == 2


def test_app_reports_gui_startup_errors_instead_of_crashing(tmp_path, monkeypatch, capsys):
    import app
    from voice_auth.gui import main_window

    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))

    def broken():
        raise RuntimeError("no display")

    monkeypatch.setattr(main_window, "run_gui", broken)
    assert app.main([]) == 1
    assert "no display" in capsys.readouterr().out


# ------------------------------------------------------- display helpers
def test_quality_text_and_result_details(ctl):
    from voice_auth.gui.main_window import quality_text, result_details

    assert quality_text(ctl.check_sample(*voice_samples(1)[0])).startswith("OK: duration")
    bad = quality_text(ctl.check_sample(*silence()))
    assert bad.startswith("REJECTED:") and "error:" in bad
    ctl.enroll("alice", "", voice_samples())
    details = result_details(ctl.authenticate("alice", synth_voice(seed=9), SR))
    assert f"Decision: {FAILED}" in details
    assert "Anti-spoofing: not scored" in details and "Speaker: not scored" in details
    assert "Logged as entry #" in details


@pytest.mark.parametrize("message, expected", [
    ("Baseline (MFCC statistics). Threshold NOT calibrated (the default is not a calibrated value); "
     "run python -m voice_auth.training.evaluate_speaker --asv-protocol dev --register --apply-threshold",
     "Baseline (MFCC statistics). Threshold NOT calibrated (the default is not a calibrated value)."),
    ("Not trained. Train it with: python -m voice_auth.training.train_antispoof", "Not trained."),
    ("Evaluation record does not say which data it used; re-run python -m x --partition train",
     "Evaluation record does not say which data it used."),
    ("Evaluated on the calibration data (dev); evaluate on held-out data: python -m x",
     "Evaluated on the calibration data (dev)."),
    ("Trained (v1). Eval EER 30.05% exceeds the maximum acceptable 15%; this model must not be used.",
     "Trained (v1). Eval EER 30.05% exceeds the maximum acceptable 15%; this model must not be used."),
])
def test_status_text_removes_only_command_hints(message, expected):
    from voice_auth.gui.main_window import status_text

    assert status_text(message) == expected


# ------------------------------------------------------------ Tk window
@pytest.fixture
def window(ctl, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from voice_auth.gui import main_window

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # no display available
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    dialogs: list[tuple[str, str]] = []
    for kind in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(main_window.messagebox, kind,
                            lambda title, msg, kind=kind: dialogs.append((kind, msg)))
    win = main_window.MainWindow(root, ctl)
    win.dialogs = dialogs
    yield win
    root.destroy()


def pump(win, timeout: float = 60.0) -> None:
    start = time.time()
    while win.busy or not win.tasks.empty():
        win.root.update()
        time.sleep(0.02)
        assert time.time() - start < timeout, "GUI task did not finish"
    win.root.update()


def test_window_enroll_verify_and_log_flow(window):
    window.enroll_user.insert(0, "alice")
    window.enroll_name.insert(0, "Alice")
    for i, sample in enumerate(voice_samples()):
        window._set_sample(i, sample)
    assert all(label.cget("text").startswith("OK:") for label in window.sample_labels)
    window.enroll()
    pump(window)
    text = window.enroll_result.get("1.0", "end")
    assert text.startswith("SUCCESS") and "UNSCREENED" in text
    assert "alice" in window.verify_user.cget("values")

    window.verify_user.set("alice")
    window._verify_with((synth_voice(seed=9), SR))
    pump(window)
    assert window.verify_message.cget("text") == DENIED_MESSAGE
    assert window.verify_message.cget("fg") == "#b3261e"
    assert "anti-spoofing NOT READY" in window.verify_details.get("1.0", "end")
    assert len(window.user_tree.get_children()) == 1
    (row,) = window.log_tree.get_children()
    assert window.log_tree.item(row, "values")[2] == FAILED
    assert window.dialogs == []


def test_window_status_shows_not_ready_without_command_hints(window):
    texts = [w.cget("text") for w in window.status_rows.winfo_children()]
    assert texts.count("NOT READY") == 2 and "READY" not in texts
    assert not any("python -m" in t for t in texts)
    assert any("Threshold NOT calibrated" in t for t in texts)  # the reason itself stays


def test_window_log_reason_column_is_wide_and_scrollable(window):
    from voice_auth.gui.main_window import REASON_COLUMN_WIDTH

    assert int(window.log_tree.column("reason", "width")) == REASON_COLUMN_WIDTH
    assert window.log_tree.cget("xscrollcommand")


def test_window_requires_all_enrollment_samples(window):
    window.enroll_user.insert(0, "alice")
    window._set_sample(0, voice_samples(1)[0])
    window.enroll()
    assert window.dialogs and window.dialogs[0][0] == "showwarning"
    assert not window.busy and window.ctl.users() == []


def test_window_shows_failed_enrollment(window):
    window.enroll_user.insert(0, "bob")
    for i in range(3):
        window._set_sample(i, silence())
    assert all(label.cget("text").startswith("REJECTED") for label in window.sample_labels)
    window.enroll()
    pump(window)
    assert window.enroll_result.get("1.0", "end").startswith("FAILED")
    assert window.ctl.users() == []


def test_window_background_errors_are_reported_and_unblock(window):
    def broken():
        raise RuntimeError("microphone unplugged")

    window.run("testing", broken, lambda result: pytest.fail("done must not run on error"))
    pump(window)
    assert ("showerror", "microphone unplugged") in window.dialogs
    assert not window.busy and window.status_var.get() == "Error."


def test_window_refuses_a_second_task_while_busy(window):
    window.busy = True
    window.run("second", lambda: pytest.fail("must not start"), lambda result: None)
    assert window.dialogs and window.dialogs[0][0] == "showinfo"
    window.busy = False


def test_window_displays_exactly_the_engine_decision(window, ctl):
    """With the existing test fakes (READY stand-ins), the real engine decides;
    the window shows its decision unchanged. Not a biometric result."""
    from voice_auth.gui import main_window

    models = FakeModels()
    EnrollmentService(ctl.db, ctl.settings, FakeEmbedder(), model_manager=models).enroll("carol", voice_samples())
    for fakes, decision, message, colour in (
        (models, GRANTED, GRANTED_MESSAGE, main_window.GREEN),
        (FakeModels(antispoof_ready=False), FAILED, DENIED_MESSAGE, main_window.RED),
    ):
        window.ctl.auth = AuthenticationService(ctl.db, ctl.settings, fakes, embedder=FakeEmbedder())
        window.verify_user.set("carol")
        window._verify_with((synth_voice(seed=9), SR))
        pump(window)
        assert window.verify_details.get("1.0", "end").startswith(f"Decision: {decision}")
        assert window.verify_message.cget("text") == message
        assert window.verify_message.cget("fg") == colour
