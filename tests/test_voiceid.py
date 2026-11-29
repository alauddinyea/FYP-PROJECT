"""VoiceID GUI (Stage 1: shell, navigation, background tasks, app.py command).

Temporary data folders only; no microphone, no dataset, no project database.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from conftest import SR, synth_voice

from voice_auth.gui.controller import AppController, CheckStatus

FAKE_DEVICES = [
    {"index": 1, "name": "USB Mic A", "default_samplerate": 48000.0},
    {"index": 4, "name": "Headset B", "default_samplerate": 16000.0},
]


@pytest.fixture
def ctl(tmp_path, request) -> AppController:
    if getattr(request, "param", None) == "lfcc_gmm":  # home with the LFCC-GMM backend selected (uncalibrated)
        from tests.test_gmm_antispoof import make_package, toy_gmms

        make_package(tmp_path / "home" / "artifacts", toy_gmms())
    return AppController(tmp_path / "home")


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
        monkeypatch.setattr(voiceid.messagebox, kind,
                            lambda title, msg, kind=kind: dialogs.append((kind, msg)))
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: list(FAKE_DEVICES))  # no real audio hardware
    w = voiceid.VoiceIDWindow(root, ctl)
    w.dialogs = dialogs
    yield w
    root.destroy()


def pump(w, timeout: float = 10.0) -> None:
    start = time.time()
    while w.busy and time.time() - start < timeout:
        w.root.update()
        time.sleep(0.02)
    w.root.update()
    assert not w.busy, "background task did not finish"


# ------------------------------------------------------------ shell
def test_window_title_sidebar_and_data_folder(win, ctl):
    from voice_auth.gui import voiceid

    assert win.root.title().startswith("VoiceID")
    assert [b.cget("text") for b in win.nav_buttons.values()] == [t for _, t in voiceid.PAGES]
    texts = [w.cget("text") for w in win.root.winfo_children()[1].winfo_children()]  # sidebar
    assert any(str(ctl.home) in t for t in texts)
    assert win.status_var.get() == "Ready."


def test_dashboard_is_shown_first_and_every_page_opens(win):
    from voice_auth.gui import voiceid

    assert win.current == "dashboard"
    for key, _ in voiceid.PAGES:
        win.nav_buttons[key].invoke()
        win.root.update()
        assert win.current == key
        assert win.pages[key].winfo_manager() == "pack"
        assert [k for k, p in win.pages.items() if p.winfo_manager()] == [key]  # only one page visible
        assert win.nav_buttons[key].cget("style") == "NavActive.TButton"
        assert all(b.cget("style") == "Nav.TButton" for k, b in win.nav_buttons.items() if k != key)


def test_unknown_page_is_refused(win):
    with pytest.raises(KeyError):
        win.show("nowhere")
    assert win.current == "dashboard"


# ------------------------------------------------------- background tasks
def test_background_task_result_is_delivered_on_the_tk_thread(win):
    import threading

    seen = []
    win.run("Working...", lambda: threading.current_thread().name,
            lambda r: seen.append((r, threading.current_thread() is threading.main_thread())))
    assert win.busy and win.status_var.get() == "Working..."
    pump(win)
    (worker_name, on_main), = seen
    assert worker_name != threading.main_thread().name and on_main
    assert win.status_var.get() == "Ready."


def test_second_task_is_refused_while_busy(win):
    import threading

    gate = threading.Event()
    done = []
    win.run("First...", lambda: gate.wait(5), done.append)
    win.run("Second...", lambda: "second", done.append)
    assert win.dialogs == [("showinfo", "Another operation is still running.")]
    gate.set()
    pump(win)
    assert done == [True]


def test_background_error_is_reported_and_unblocks(win):
    def broken():
        raise RuntimeError("boom")

    win.run("Failing...", broken, lambda r: pytest.fail("done must not run after an error"))
    pump(win)
    assert win.dialogs == [("showerror", "boom")] and win.status_var.get() == "Error."
    ok = []
    win.run("Again...", lambda: 1, ok.append)
    pump(win)
    assert ok == [1]


def test_opening_the_shell_changes_no_settings_models_users_or_logs(ctl, win):
    def dump():
        with ctl.db.connect() as conn:
            return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1")]
                    for t in ("settings", "models", "users", "enrollments", "auth_logs")}

    before = dump()
    for key in win.pages:
        win.show(key)
        win.root.update()
    win.refresh_dashboard()
    win.set_theme("dark")
    win.device_box.current(2)
    win.on_device_selected()
    win.refresh_devices()
    assert dump() == before


# ------------------------------------------------------------ dashboard
def _cards(win):
    return [{k: w.cget("text") for k, w in widgets.items()} for widgets in win.check_widgets]


def test_dashboard_on_an_empty_system(win, ctl):
    from voice_auth.gui.main_window import status_text

    win.show("dashboard")
    assert {k: lbl.cget("text") for k, lbl in win.stat_labels.items()} == {
        "registered": "0", "enrolled": "0", "screened": "0"}
    checks = ctl.status()
    cards = _cards(win)
    assert [c["title"] for c in cards] == [c.title for c in checks]
    assert [c["badge"] for c in cards] == ["NOT READY", "NOT READY"]
    assert all("every authentication attempt is denied" in c["explanation"] for c in cards)
    assert [c["detail"] for c in cards] == [f"Details: {status_text(c.message)}" for c in checks]
    assert "unavailable" in win.overall_label.cget("text")
    assert win.overall_label.cget("style") == "Bad.TLabel"
    assert win.recent_tree.get_children() == ()
    assert win.recent_empty.cget("text") == "No authentication attempts yet."


def test_dashboard_counts_and_recent_attempts_match_the_controller(win, ctl):
    from voice_auth.gui import voiceid
    from voice_auth.models.speaker_verification import MfccStatsEmbedder

    # Test data in the temporary database only.
    assert ctl.enroll("alice", "Alice", [(synth_voice(seed=i), SR) for i in range(3)]).success  # unscreened
    ctl.db.add_user("bob", "Bob")                                                               # not enrolled
    ctl.db.add_user("carol", "Carol")                                                           # screened
    ctl.db.save_enrollment("carol", np.ones(8) / np.sqrt(8), MfccStatsEmbedder.method, 3,
                           quality={"antispoof_screened": True})
    assert not ctl.authenticate("alice", synth_voice(seed=9), SR).granted                        # logged denial
    assert not ctl.authenticate("nobody", synth_voice(seed=9), SR).granted

    win.refresh_dashboard()
    data = voiceid.dashboard_data(ctl)
    assert (data.registered, data.enrolled, data.screened) == (3, 2, 1)
    assert data.registered == len(ctl.users()) and data.enrolled == sum(u.enrolled for u in ctl.users())
    assert {k: lbl.cget("text") for k, lbl in win.stat_labels.items()} == {
        "registered": "3", "enrolled": "2", "screened": "1"}
    logs = ctl.auth_logs(limit=voiceid.RECENT_ATTEMPTS)
    rows = [tuple(win.recent_tree.item(i, "values")) for i in win.recent_tree.get_children()]
    assert rows == [(r["timestamp"], r["claimed_user_id"], r["decision"]) for r in logs]
    assert len(rows) == 2 and win.recent_empty.cget("text") == ""


def test_dashboard_refreshes_when_opened(win, ctl):
    ctl.db.add_user("dave", "Dave")
    assert win.stat_labels["registered"].cget("text") == "0"  # built before the user existed
    win.show("settings")
    win.show("dashboard")
    assert win.stat_labels["registered"].cget("text") == "1"


def test_dashboard_displays_ready_exactly_as_reported(win, ctl, monkeypatch):
    ready = [CheckStatus("Anti-spoofing", True, 0.5, "ok a"), CheckStatus("Speaker verification", True, 0.8, "ok b")]
    monkeypatch.setattr(ctl, "status", lambda: ready)
    win.refresh_dashboard()
    assert [c["badge"] for c in _cards(win)] == ["READY", "READY"]
    assert "available: both checks are READY" in win.overall_label.cget("text")
    mixed = [ready[0], CheckStatus("Speaker verification", False, 0.8, "not calibrated")]
    monkeypatch.setattr(ctl, "status", lambda: mixed)
    win.refresh_dashboard()
    assert [c["badge"] for c in _cards(win)] == ["READY", "NOT READY"]
    assert "unavailable" in win.overall_label.cget("text")


def test_dashboard_error_shows_not_available_instead_of_numbers(win, ctl, monkeypatch):
    def broken():
        raise RuntimeError("database locked")

    monkeypatch.setattr(ctl, "users", broken)
    win.refresh_dashboard()
    assert {lbl.cget("text") for lbl in win.stat_labels.values()} == {"n/a"}
    assert "database locked" in win.overall_label.cget("text")


# ------------------------------------------------------------ settings: theme
def test_theme_switching_restyles_the_window(win):
    from voice_auth.gui import voiceid

    def colours():
        s = win.style
        return (str(win.root.cget("background")), s.lookup("Main.TFrame", "background"),
                s.lookup("Card.TFrame", "background"), s.lookup("Title.TLabel", "foreground"),
                s.lookup("Treeview", "fieldbackground"), s.lookup("NavActive.TButton", "background"))

    def expected(name):
        t = voiceid.THEMES[name]
        return (t["bg"], t["bg"], t["card"], t["fg"], t["card"], t["accent"])

    win.show("settings")
    assert colours() == expected("light") and win.theme_var.get() == "light"
    win.theme_buttons["dark"].invoke()
    win.root.update()
    assert win.theme == "dark" and colours() == expected("dark")
    win.theme_buttons["light"].invoke()
    assert win.theme == "light" and colours() == expected("light")
    with pytest.raises(KeyError):
        win.set_theme("purple")
    assert win.theme == "light"


# ------------------------------------------------------------ settings: microphone
class FakeRecorder:
    created: list[dict] = []
    audio: list[np.ndarray] = []  # returned in order by record(); silence when empty

    def __init__(self, sample_rate, max_seconds=30.0, device=None):
        FakeRecorder.created.append({"sample_rate": sample_rate, "device": device})

    def record(self, seconds):
        if FakeRecorder.audio:
            return FakeRecorder.audio.pop(0)
        return np.zeros(int(seconds * 16000), dtype=np.float32)


@pytest.fixture
def fake_recorder(monkeypatch):
    from voice_auth.gui import voiceid

    FakeRecorder.created = []
    FakeRecorder.audio = []
    monkeypatch.setattr(voiceid, "AudioRecorder", FakeRecorder)
    return FakeRecorder


def test_microphone_list_comes_from_the_existing_device_query(win):
    assert list(win.device_box.cget("values")) == [
        "System default", "[1] USB Mic A (48000 Hz)", "[4] Headset B (16000 Hz)"]
    assert win.mic_device is None and win.device_box.get() == "System default"
    assert win.device_info.cget("text") == "Recordings will use: System default"


@pytest.mark.parametrize("choice, device", [(0, None), (1, 1), (2, 4)])
def test_selected_microphone_is_passed_to_the_recorder(win, ctl, fake_recorder, choice, device):
    win.device_box.current(choice)
    win.on_device_selected()
    assert win.mic_device == device
    got = []
    win.record("test", got.append)
    pump(win)
    assert fake_recorder.created == [{"sample_rate": ctl.settings.sample_rate, "device": device}]
    (audio, sr), = got
    assert sr == ctl.settings.sample_rate and audio.size > 0


def test_choice_is_kept_on_refresh_and_reset_if_the_device_disappears(win, monkeypatch):
    from voice_auth.gui import voiceid

    win.device_box.current(2)
    win.on_device_selected()
    win.refresh_devices()
    assert win.mic_device == 4 and win.device_box.get() == "[4] Headset B (16000 Hz)"
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: FAKE_DEVICES[:1])
    win.refresh_devices()
    assert win.mic_device is None and win.device_box.get() == "System default"


def test_audio_subsystem_problem_is_shown_and_default_is_used(win, monkeypatch):
    from voice_auth.audio.recorder import MicrophoneError
    from voice_auth.gui import voiceid

    def broken():
        raise MicrophoneError("PortAudio missing")

    monkeypatch.setattr(voiceid, "list_input_devices", broken)
    win.refresh_devices()
    assert list(win.device_box.cget("values")) == ["System default"] and win.mic_device is None
    assert "PortAudio missing" in win.device_info.cget("text")
    monkeypatch.setattr(voiceid, "list_input_devices", lambda: [])
    win.refresh_devices()
    assert "No microphone found" in win.device_info.cget("text")


def test_settings_show_thresholds_read_only(win, ctl):
    texts = []

    def walk(widget):
        for child in widget.winfo_children():
            if child.winfo_class() == "TLabel":
                texts.append(child.cget("text"))
            walk(child)

    walk(win.pages["settings"])
    joined = "\n".join(texts)
    assert f"Anti-spoofing threshold: {ctl.settings.antispoof_threshold}" in joined
    assert f"Speaker verification threshold: {ctl.settings.speaker_threshold}" in joined
    assert not any(c.winfo_class() in ("TEntry", "TSpinbox", "TScale")
                   for c in win.pages["settings"].winfo_children())


# ------------------------------------------------------------ app.py
def test_app_voiceid_command_opens_voiceid_and_gui_stays_the_default(tmp_path, monkeypatch):
    import app
    from voice_auth.gui import main_window, voiceid

    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))
    calls = []
    monkeypatch.setattr(main_window, "run_gui", lambda: calls.append("gui") or 0)
    monkeypatch.setattr(voiceid, "run_voiceid", lambda: calls.append("voiceid") or 0)
    assert app.main([]) == 0
    assert app.main(["gui"]) == 0
    assert app.main(["voiceid"]) == 0
    assert calls == ["gui", "gui", "voiceid"]


def test_app_reports_voiceid_startup_errors(tmp_path, monkeypatch, capsys):
    import app
    from voice_auth.gui import voiceid

    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))

    def broken():
        raise RuntimeError("no display")

    monkeypatch.setattr(voiceid, "run_voiceid", broken)
    assert app.main(["voiceid"]) == 1
    assert "no display" in capsys.readouterr().out


# ------------------------------------------------------------ register and enroll
def _wav(tmp_path, name, audio):
    from voice_auth.audio.preprocessing import save_audio_file

    return str(save_audio_file(tmp_path / name, audio, SR))


def _type(win, user, name=""):
    win.reg_user.delete(0, "end")
    win.reg_user.insert(0, user)
    win.reg_name.delete(0, "end")
    win.reg_name.insert(0, name)
    return win.update_enroll_state()


def _load_voices(win, tmp_path, seeds=(0, 1, 2)):
    for i, seed in enumerate(seeds):
        win.load_sample(i, _wav(tmp_path, f"v{seed}.wav", synth_voice(seed=seed)))
        pump(win)


def _result_text(win):
    return "\n".join(c.cget("text") for c in win.enroll_result.winfo_children())


def _enabled(button):
    return not button.instate(["disabled"])


def test_valid_registration_and_enrollment_is_stored_and_shown_unscreened(win, ctl, tmp_path):
    from voice_auth.authentication.enrollment_service import UNSCREENED_WARNING

    win.show("enroll")
    n = ctl.settings.enrollment_samples
    assert not _type(win, "alice", "Alice Tan")  # valid form, but no samples yet
    assert win.reg_message.cget("text") == "Username is available."
    assert not _enabled(win.enroll_button)
    _load_voices(win, tmp_path, seeds=range(n))
    assert all(r["ok"] for r in win.enroll_reports)
    assert all(lbl.cget("text").startswith("OK: ") for lbl in win.sample_labels)
    assert win.enroll_progress.cget("value") == n
    assert win.enroll_progress_label.cget("text") == f"{n} of {n} samples passed the quality check."
    assert _enabled(win.enroll_button)

    win.enroll_button.invoke()
    pump(win)
    text = _result_text(win)
    assert text.startswith("Enrollment successful: User 'alice' enrolled successfully")
    assert "Anti-spoofing screening: UNSCREENED" in text and UNSCREENED_WARNING in text
    # Retrievable through the existing database layer, exactly as the service stored it.
    user = ctl.db.get_user("alice")
    assert user is not None and user.display_name == "Alice Tan" and user.enrolled
    enrollment = ctl.db.get_enrollment("alice")
    assert enrollment.sample_count == n and enrollment.quality["antispoof_screened"] is False
    # Fresh form afterwards; the same name is now refused as a duplicate.
    assert win.reg_user.get() == "" and win.enroll_samples == [None] * n
    assert not _enabled(win.enroll_button)
    assert not _type(win, "alice")
    assert "already registered" in win.reg_message.cget("text")
    win.show("dashboard")
    assert win.stat_labels["enrolled"].cget("text") == "1"


def test_screened_result_is_displayed_as_reported(win, ctl, tmp_path, monkeypatch):
    from voice_auth.authentication.enrollment_service import EnrollmentResult

    monkeypatch.setattr(ctl, "enroll", lambda *a, **k: EnrollmentResult(
        True, "User 'erin' enrolled successfully from 3 recordings.", "erin", 3, 0.91, screened=True))
    _type(win, "erin")
    _load_voices(win, tmp_path)
    win.submit_enrollment()
    pump(win)
    text = _result_text(win)
    assert "SCREENED. Every sample passed" in text and "UNSCREENED" not in text


@pytest.mark.parametrize("user, name, fragment", [
    ("ab", "", "3-32 characters"),
    ("bad name", "", "3-32 characters"),
    ("-alice", "", "starting with a letter or digit"),
    ("a" * 33, "", "3-32 characters"),
    ("alice", "x" * 65, "at most 64 characters"),
    ("alice", "Al\x07ice", "control characters"),
])
def test_invalid_username_or_display_name_blocks_enrollment(win, ctl, tmp_path, user, name, fragment):
    _load_voices(win, tmp_path)
    assert not _type(win, user, name)
    assert fragment in win.reg_message.cget("text")
    assert not _enabled(win.enroll_button)
    win.submit_enrollment()  # even if called directly
    pump(win)
    assert win.dialogs and win.dialogs[-1][0] == "showwarning"
    assert ctl.users() == []


def test_empty_username_asks_for_one(win):
    assert not _type(win, "   ")
    assert win.reg_message.cget("text") == "Enter a username."


def test_duplicate_username_is_refused_and_existing_user_untouched(win, ctl, tmp_path):
    assert ctl.enroll("bob", "Bob", [(synth_voice(seed=i), SR) for i in range(3)]).success
    before = ctl.db.get_enrollment("bob")
    _load_voices(win, tmp_path, seeds=(5, 6, 7))
    for typed in ("bob", "  bob  "):
        assert not _type(win, typed, "Impostor")
        assert win.reg_message.cget("text") == "The username 'bob' is already registered."
    win.submit_enrollment()
    pump(win)
    assert win.dialogs[-1][0] == "showwarning"
    after = ctl.db.get_enrollment("bob")
    assert [u.user_id for u in ctl.users()] == ["bob"] and ctl.db.get_user("bob").display_name == "Bob"
    assert after.created_at == before.created_at and np.array_equal(after.embedding, before.embedding)


def test_missing_samples_block_enrollment(win, ctl, tmp_path):
    _type(win, "carol")
    win.load_sample(0, _wav(tmp_path, "one.wav", synth_voice(seed=0)))
    pump(win)
    n = ctl.settings.enrollment_samples
    assert win.enroll_progress_label.cget("text") == f"1 of {n} samples passed the quality check; {n - 1} more needed."
    assert not _enabled(win.enroll_button)
    win.submit_enrollment()
    pump(win)
    assert win.dialogs[-1][0] == "showwarning" and ctl.users() == []


def test_poor_quality_sample_is_rejected_and_blocks_enrollment(win, ctl, tmp_path, fake_recorder):
    _type(win, "dave")
    _load_voices(win, tmp_path, seeds=(0, 1))
    fake_recorder.audio = [np.zeros(SR * 3, dtype=np.float32)]  # recorded silence
    win.record_sample(2)
    pump(win)
    assert win.enroll_reports[2]["ok"] is False
    assert win.sample_labels[2].cget("text").startswith("REJECTED: ")
    assert win.sample_labels[2].cget("style") == "BadText.TLabel"
    assert not _enabled(win.enroll_button)
    # Replacing the bad sample with a good one unblocks the form.
    fake_recorder.audio = [synth_voice(seed=2)]
    win.record_sample(2)
    pump(win)
    assert win.enroll_reports[2]["ok"] and _enabled(win.enroll_button)


def test_service_rejection_creates_no_user_and_shows_reports(win, ctl, tmp_path, monkeypatch):
    # The screen's pre-check is fooled into accepting silence; the service must still refuse it.
    real_check = ctl.check_sample

    def lenient(audio, sr):
        report = real_check(audio, sr)
        return {**report, "ok": True, "errors": []}

    monkeypatch.setattr(ctl, "check_sample", lenient)
    _type(win, "frank")
    _load_voices(win, tmp_path, seeds=(0,))
    for i in (1, 2):
        win.load_sample(i, _wav(tmp_path, f"silence{i}.wav", np.zeros(SR * 3, dtype=np.float32)))
        pump(win)
    assert _enabled(win.enroll_button)
    win.enroll_button.invoke()
    pump(win)
    text = _result_text(win)
    assert text.startswith("Enrollment failed: Only 1 of 3 recordings passed")
    assert "Sample 2: REJECTED" in text and "Sample 3: REJECTED" in text
    assert ctl.db.get_user("frank") is None and ctl.users() == []  # no partial registration
    assert win.reg_user.get() == "frank" and all(s is not None for s in win.enroll_samples)  # kept to fix


def test_bad_file_is_reported_and_does_not_fill_the_slot(win, ctl, tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio")
    win.load_sample(0, str(bad))
    pump(win)
    assert win.dialogs[-1][0] == "showerror" and "Unsupported audio format" in win.dialogs[-1][1]
    assert win.enroll_samples[0] is None and win.sample_labels[0].cget("text") == "Not recorded yet."


def test_playback_uses_the_sample_and_reports_errors(win, tmp_path, monkeypatch):
    from voice_auth.audio.recorder import MicrophoneError
    from voice_auth.gui import voiceid

    played = []
    monkeypatch.setattr(voiceid, "play", lambda audio, sr: played.append((audio.size, sr)))
    assert not _enabled(win.sample_buttons[0]["play"])
    win.play_sample(0)  # nothing to play
    win.load_sample(0, _wav(tmp_path, "p.wav", synth_voice(seed=0)))
    pump(win)
    assert _enabled(win.sample_buttons[0]["play"])
    win.sample_buttons[0]["play"].invoke()
    assert played == [(win.enroll_samples[0][0].size, win.enroll_samples[0][1])]

    def broken(audio, sr):
        raise MicrophoneError("Playback failed: no output device")

    monkeypatch.setattr(voiceid, "play", broken)
    win.play_sample(0)
    assert win.dialogs[-1] == ("showerror", "Playback failed: no output device")


def test_recording_uses_the_selected_microphone(win, ctl, fake_recorder):
    win.device_box.current(1)
    win.on_device_selected()
    fake_recorder.audio = [synth_voice(seed=0)]
    win.record_sample(0)
    pump(win)
    assert fake_recorder.created == [{"sample_rate": ctl.settings.sample_rate, "device": 1}]
    assert win.enroll_reports[0]["ok"]


def test_clear_resets_the_form_without_touching_the_database(win, ctl, tmp_path):
    _type(win, "gina", "Gina")
    _load_voices(win, tmp_path)
    win.clear_enrollment()
    assert win.reg_user.get() == "" and win.reg_name.get() == ""
    assert win.enroll_samples == [None] * 3 and win.enroll_reports == [None] * 3
    assert win.enroll_progress.cget("value") == 0 and not _enabled(win.enroll_button)
    assert ctl.users() == []


# ------------------------------------------------------------ authenticate
from test_authentication import OTHER_VOICE, VOICE, FakeDetector, FakeEmbedder, FakeModels  # noqa: E402

from voice_auth.authentication.authentication_service import (  # noqa: E402
    DENIED_MESSAGE,
    DENIED_SPOOF,
    DENIED_VOICE,
    FAILED,
    GRANTED,
    GRANTED_MESSAGE,
    AuthenticationService,
    AuthResult,
)
from voice_auth.authentication.enrollment_service import EnrollmentService  # noqa: E402


def _engine(ctl, models, embedder=None):
    """Controlled test fixture: the REAL engine with the existing READY/NOT READY stand-ins."""
    ctl.auth = AuthenticationService(ctl.db, ctl.settings, models, embedder=embedder or FakeEmbedder())


def _enroll_screened(ctl, user="carol"):
    result = EnrollmentService(ctl.db, ctl.settings, FakeEmbedder(), model_manager=FakeModels()).enroll(
        user, [(synth_voice(seed=i), SR) for i in range(3)])
    assert result.success and result.screened


def _attempt(win, user, audio=None):
    win.show("authenticate")
    win.auth_user.set(user)
    win._set_auth_audio((synth_voice(seed=9) if audio is None else audio, SR), "test sample")
    win.authenticate_attempt()
    pump(win)
    return win.last_auth


def _operator(win):
    return {k: (s.cget("text"), d.cget("text")) for k, (s, d) in win.operator_rows.items()}


def _assert_matches_log(win, ctl, result):
    (row,) = ctl.auth_logs(limit=1)
    assert row["id"] == result.log_id and row["decision"] == result.decision and row["reason"] == result.reason
    assert _operator(win)["info"][1].endswith(f"logged as entry #{result.log_id}")


def test_auth_page_lists_registered_users(win, ctl):
    ctl.db.add_user("zoe")
    ctl.db.add_user("adam")
    win.show("authenticate")
    assert sorted(win.auth_user.cget("values")) == ["adam", "zoe"]


def test_unknown_user_is_denied_and_logged(win, ctl):
    result = _attempt(win, "nobody")
    assert result.decision == FAILED and result.reason == "unknown user" and not result.granted
    assert win.auth_decision.cget("text") == "ACCESS DENIED" and win.auth_decision.cget("style") == "BigBad.TLabel"
    assert win.auth_message.cget("text") == DENIED_MESSAGE
    op = _operator(win)
    assert op["antispoof"][0] == "NOT SCORED" and op["speaker"][0] == "NOT SCORED" and op["final"][0] == "FAILED"
    assert op["reason"][1] == "unknown user"
    _assert_matches_log(win, ctl, result)


def test_missing_audio_or_user_is_refused_before_the_engine(win, ctl):
    win.show("authenticate")
    win.auth_user.set("carol")
    assert win.auth_button.instate(["disabled"])
    win.authenticate_attempt()
    assert win.dialogs[-1] == ("showwarning", "Record or load a voice sample first.")
    win._set_auth_audio((synth_voice(seed=9), SR), "test")
    win.auth_user.set("  ")
    win.authenticate_attempt()
    assert win.dialogs[-1] == ("showwarning", "Choose or type a username first.")
    assert ctl.auth_logs() == [] and win.last_auth is None and not win.busy


def test_poor_quality_audio_fails_closed(win, ctl):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels())
    result = _attempt(win, "carol", np.zeros(SR * 3, dtype=np.float32))
    assert result.decision == FAILED and result.reason.startswith("poor audio quality")
    assert win.auth_decision.cget("text") == "ACCESS DENIED"
    op = _operator(win)
    assert (op["antispoof"][0], op["speaker"][0], op["final"][0]) == ("NOT SCORED", "NOT SCORED", "FAILED")
    _assert_matches_log(win, ctl, result)


def test_antispoofing_not_ready_with_the_real_registry(win, ctl):
    assert ctl.enroll("dora", "Dora", [(synth_voice(seed=i), SR) for i in range(3)]).success
    result = _attempt(win, "dora")  # real ModelManager: nothing registered in this folder
    assert "anti-spoofing NOT READY" in result.reason and not result.granted
    op = _operator(win)
    assert (op["antispoof"][0], op["speaker"][0], op["final"][0]) == ("NOT READY", "NOT SCORED", "NOT READY")
    assert op["antispoof"][1] == "not scored" and win.auth_decision.cget("text") == "ACCESS DENIED"
    _assert_matches_log(win, ctl, result)


def test_speaker_verification_not_ready(win, ctl):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels(speaker_ready=False))
    result = _attempt(win, "carol")
    assert "speaker verification NOT READY" in result.reason and not result.granted
    op = _operator(win)
    assert (op["antispoof"][0], op["speaker"][0], op["final"][0]) == ("NOT SCORED", "NOT READY", "NOT READY")
    assert win.auth_decision.cget("text") == "ACCESS DENIED"


@pytest.mark.parametrize("spoof_score, voice, decision, anti, speaker, final", [
    (0.9, VOICE, GRANTED, "BONAFIDE", "PASSED", "GRANTED"),
    (0.1, VOICE, DENIED_SPOOF, "SPOOF", "PASSED", "SPOOF"),
    (0.9, OTHER_VOICE, DENIED_VOICE, "BONAFIDE", "FAILED", "VOICE MISMATCH"),
    (0.1, OTHER_VOICE, DENIED_SPOOF, "SPOOF", "FAILED", "SPOOF"),
])
def test_decision_combinations_match_the_engine(win, ctl, spoof_score, voice, decision, anti, speaker, final):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels(detector=FakeDetector(spoof_score)), FakeEmbedder(voice))
    result = _attempt(win, "carol")
    assert result.decision == decision
    granted = decision == GRANTED
    assert win.auth_decision.cget("text") == ("ACCESS GRANTED" if granted else "ACCESS DENIED")
    assert win.auth_decision.cget("style") == ("BigGood.TLabel" if granted else "BigBad.TLabel")
    assert win.auth_message.cget("text") == (GRANTED_MESSAGE if granted else DENIED_MESSAGE)
    op = _operator(win)
    assert (op["antispoof"][0], op["speaker"][0], op["final"][0]) == (anti, speaker, final)
    assert op["antispoof"][1] == f"score {result.antispoof_score:.4f}, threshold {result.antispoof_threshold}"
    assert op["speaker"][1] == f"score {result.speaker_score:.4f}, threshold {result.speaker_threshold}"
    assert op["final"][1] == f"Engine decision: {result.decision}"
    _assert_matches_log(win, ctl, result)


def test_engine_error_is_shown_as_error_never_success(win, ctl):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels(detector=FakeDetector(RuntimeError("model crashed"))))
    result = _attempt(win, "carol")
    assert result.reason.startswith("internal error") and not result.granted
    op = _operator(win)
    assert (op["antispoof"][0], op["final"][0]) == ("ERROR", "ERROR")
    assert win.auth_decision.cget("text") == "ACCESS DENIED"
    _assert_matches_log(win, ctl, result)


def _result(**kw):
    base = dict(decision=FAILED, reason="x", claimed_user_id="u")
    return AuthResult(**{**base, **kw})


@pytest.mark.parametrize("result, final", [
    # The engine never produces these, but the display must still fail closed.
    (_result(decision=GRANTED, reason="both checks passed", antispoof_passed=True, speaker_passed=None), "ERROR"),
    (_result(decision=GRANTED, reason="both checks passed", antispoof_passed=None, speaker_passed=True), "ERROR"),
    (_result(decision=GRANTED, reason="both checks passed", antispoof_passed=False, speaker_passed=True), "ERROR"),
    (_result(reason="access not granted: the attempt could not be logged (disk full)",
             antispoof_passed=True, speaker_passed=True), "ERROR"),
    (_result(reason="anti-spoofing NOT READY: x"), "NOT READY"),
    (_result(reason="speaker verification NOT READY: x"), "NOT READY"),
    (_result(reason="enrollment was not anti-spoof screened; the user must re-enroll"), "FAILED"),
    (_result(decision=DENIED_SPOOF, antispoof_passed=False, speaker_passed=True), "SPOOF"),
    (_result(decision=DENIED_VOICE, antispoof_passed=True, speaker_passed=False), "VOICE MISMATCH"),
])
def test_auth_view_never_shows_success_without_grant_and_two_passes(result, final):
    from voice_auth.gui import voiceid

    view = voiceid.auth_view(result)
    assert view.final == final
    assert not view.granted and view.headline == "ACCESS DENIED" and view.message == DENIED_MESSAGE


def test_auth_view_grant_requires_both_passes():
    from voice_auth.gui import voiceid

    view = voiceid.auth_view(_result(decision=GRANTED, reason="both checks passed", antispoof_passed=True,
                                     speaker_passed=True, antispoof_score=0.9, antispoof_threshold=0.5,
                                     speaker_score=0.95, speaker_threshold=0.8))
    assert view.granted and view.headline == "ACCESS GRANTED" and view.message == GRANTED_MESSAGE
    assert (view.antispoof, view.speaker, view.final) == ("BONAFIDE", "PASSED", "GRANTED")


def test_second_task_is_refused_while_authentication_runs(win, ctl, tmp_path, monkeypatch):
    import threading

    gate = threading.Event()
    real = ctl.authenticate
    monkeypatch.setattr(ctl, "authenticate", lambda *a: (gate.wait(5), real(*a))[1])
    win.show("authenticate")
    win.auth_user.set("nobody")
    win._set_auth_audio((synth_voice(seed=9), SR), "test")
    win.authenticate_attempt()
    assert win.busy and win.auth_progress.winfo_manager() == "pack"  # processing indicator shown
    assert win.auth_button.instate(["disabled"]) and win.auth_buttons["record"].instate(["disabled"])
    win.authenticate_attempt()                                    # a second attempt
    win.load_sample(0, _wav(tmp_path, "x.wav", synth_voice(seed=1)))  # another screen's task
    assert win.dialogs == [("showinfo", "Another operation is still running.")] * 2
    gate.set()
    pump(win)
    assert win.auth_progress.winfo_manager() == "" and len(ctl.auth_logs()) == 1  # exactly one attempt ran


def test_background_error_is_reported_logged_and_unblocks(win, ctl, monkeypatch, caplog):
    def broken(*a):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(ctl, "authenticate", broken)
    with caplog.at_level("ERROR", logger="voice_auth.gui.voiceid"):
        win.show("authenticate")
        win.auth_user.set("carol")
        win._set_auth_audio((synth_voice(seed=9), SR), "test")
        win.authenticate_attempt()
        pump(win)
    assert win.dialogs[-1] == ("showerror", "database is locked")
    assert any("VoiceID task failed" in r.message for r in caplog.records)
    assert win.auth_decision.cget("text") == "" and win.auth_message.cget("text") == "Authentication did not complete."
    assert win.auth_progress.winfo_manager() == "" and not win.busy and win.last_auth is None
    assert not win.auth_button.instate(["disabled"])  # the sample is kept; the user can try again


class FakeStream:
    """Stand-in for AudioRecorder's start/stop interface (no audio hardware)."""

    instances: list = []

    def __init__(self, sample_rate, max_seconds=30.0, device=None):
        self.sample_rate, self.max_seconds, self.device = sample_rate, max_seconds, device
        self.elapsed, self.started, self.audio, self.fail = 0.0, False, synth_voice(seed=9), None
        FakeStream.instances.append(self)

    def start(self):
        if FakeStream.fail:
            raise FakeStream.fail
        self.started = True

    @property
    def elapsed_seconds(self):
        return self.elapsed

    def stop(self):
        self.started = False
        return self.audio


@pytest.fixture
def fake_stream(monkeypatch):
    from voice_auth.gui import voiceid

    FakeStream.instances, FakeStream.fail = [], None
    monkeypatch.setattr(voiceid, "AudioRecorder", FakeStream)
    return FakeStream


def test_record_stop_authenticate_workflow_uses_the_selected_microphone(win, ctl, fake_stream):
    from voice_auth.gui import voiceid

    win.device_box.current(2)
    win.on_device_selected()
    win.show("authenticate")
    b = win.auth_buttons
    assert _enabled(b["record"]) and not _enabled(b["stop"]) and not _enabled(win.auth_button)
    b["record"].invoke()
    (rec,) = fake_stream.instances
    assert rec.started and rec.device == 4 and rec.max_seconds == voiceid.MAX_ATTEMPT_SECONDS
    assert _enabled(b["stop"]) and not _enabled(b["record"]) and not _enabled(win.auth_button)
    win.authenticate_attempt()
    assert win.dialogs[-1] == ("showwarning", "Stop the recording first.")
    win.load_sample(0, "unused.wav")  # no other task may start while recording
    assert win.dialogs[-1] == ("showinfo", "Another operation is still running.")
    rec.elapsed = 2.5
    win._auth_tick()
    assert "Recording... 2.5 s" in win.auth_attempt_label.cget("text")
    b["stop"].invoke()
    assert not rec.started and win.auth_audio[1] == ctl.settings.sample_rate
    assert _enabled(win.auth_button) and _enabled(b["play"])
    win.auth_user.set("nobody")
    win.auth_button.invoke()
    pump(win)
    assert win.last_auth.reason == "unknown user" and win.auth_audio is None  # fresh sample needed next time
    assert not _enabled(win.auth_button)


def test_recording_stops_by_itself_at_the_limit(win, fake_stream):
    from voice_auth.gui import voiceid

    win.show("authenticate")
    win.start_auth_recording()
    (rec,) = fake_stream.instances
    rec.elapsed = voiceid.MAX_ATTEMPT_SECONDS
    win._auth_tick()
    assert win.auth_recorder is None and not rec.started and win.auth_audio is not None


def test_microphone_error_and_empty_recording_are_reported(win, fake_stream):
    from voice_auth.audio.recorder import MicrophoneError

    win.show("authenticate")
    fake_stream.fail = MicrophoneError("Could not open microphone: device busy")
    win.start_auth_recording()
    assert win.dialogs[-1] == ("showerror", "Could not open microphone: device busy")
    assert win.auth_recorder is None and _enabled(win.auth_buttons["record"])
    fake_stream.fail = None
    win.start_auth_recording()
    fake_stream.instances[-1].audio = np.zeros(0, dtype=np.float32)
    win.stop_auth_recording()
    assert win.auth_audio is None and "No audio was captured" in win.auth_attempt_label.cget("text")


def test_loading_an_audio_file_for_authentication(win, ctl, tmp_path):
    win.show("authenticate")
    win.load_auth_file(_wav(tmp_path, "attempt.wav", synth_voice(seed=9)))
    pump(win)
    assert win.auth_audio is not None and "from file attempt.wav" in win.auth_attempt_label.cget("text")
    bad = tmp_path / "x.txt"
    bad.write_text("no")
    win.auth_audio = None
    win.load_auth_file(str(bad))
    pump(win)
    assert win.dialogs[-1][0] == "showerror" and win.auth_audio is None


def test_operator_view_is_hidden_by_default_and_toggles(win, ctl):
    win.show("authenticate")
    assert not win.operator_var.get() and win.operator_frame.winfo_manager() == ""
    win.operator_toggle.invoke()
    assert win.operator_frame.winfo_manager() == "pack"
    win.operator_toggle.invoke()
    assert win.operator_frame.winfo_manager() == ""


def test_authentication_screen_changes_only_the_log(win, ctl):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels())

    def dump():
        with ctl.db.connect() as conn:
            return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1")]
                    for t in ("settings", "models", "users", "enrollments")}

    before = dump()
    _attempt(win, "carol")
    _attempt(win, "nobody")
    assert dump() == before and len(ctl.auth_logs()) == 2


# ------------------------------------------------------------ users and history
def _rows(tree):
    return [tuple(tree.item(i, "values")) for i in tree.get_children()]


def _shown(label):
    return label.cget("text") if label.winfo_manager() else ""


def _populate(ctl):
    """alice: enrolled UNSCREENED; bob: registered only; carol: enrolled SCREENED; plus logged attempts."""
    assert ctl.enroll("alice", "Alice Tan", [(synth_voice(seed=i), SR) for i in range(3)]).success
    ctl.db.add_user("bob", "Bob")
    _enroll_screened(ctl, "carol")
    for user in ("alice", "bob", "carol", "nobody", "alice"):
        assert not ctl.authenticate(user, synth_voice(seed=9), SR).granted  # real engine: NOT READY


def _all_tables(ctl):
    with ctl.db.connect() as conn:
        return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1")]
                for t in ("settings", "models", "users", "enrollments", "auth_logs")}


def test_records_empty_database_shows_empty_states(win):
    win.show("records")
    assert _rows(win.users_tree) == [] and _rows(win.history_tree) == []
    assert _shown(win.users_message) == "No registered users yet."
    assert _shown(win.history_message) == "No authentication attempts recorded."
    assert win.users_count.cget("text") == "0 registered"
    assert win.history_count.cget("text") == "0 attempt(s), newest first"


def test_users_table_shows_enrollment_and_screening(win, ctl):
    _populate(ctl)
    win.show("records")
    users = {u.user_id: u for u in ctl.users()}
    assert _rows(win.users_tree) == [
        ("alice", "Alice Tan", users["alice"].created_at, "Enrolled", "UNSCREENED"),
        ("bob", "Bob", users["bob"].created_at, "Not enrolled", "-"),
        ("carol", "", users["carol"].created_at, "Enrolled", "SCREENED"),
    ]
    assert win.users_count.cget("text") == "3 registered" and _shown(win.users_message) == ""
    assert list(win.history_filter.cget("values")) == ["All users", "alice", "bob", "carol"]


def test_missing_screening_flag_counts_as_unscreened(win, ctl):
    ctl.db.add_user("old")
    ctl.db.save_enrollment("old", np.ones(4) / 2, "fake_v1", 3, quality={})  # enrolled before screening existed
    win.show("records")
    assert _rows(win.users_tree)[0][3:] == ("Enrolled", "UNSCREENED")


def test_history_shows_every_logged_attempt_newest_first(win, ctl):
    _populate(ctl)
    win.show("records")
    logs = ctl.auth_logs(limit=1000)
    assert len(logs) == 5
    assert _rows(win.history_tree) == [(r["timestamp"], r["claimed_user_id"], r["decision"], r["reason"])
                                       for r in logs]
    assert win.history_count.cget("text") == "5 attempt(s), newest first" and _shown(win.history_message) == ""


def test_history_filter_by_username_and_show_all(win, ctl):
    _populate(ctl)
    win.show("records")
    win.history_filter.set("alice")
    win.refresh_history()
    rows = _rows(win.history_tree)
    assert len(rows) == 2 and {r[1] for r in rows} == {"alice"}
    assert win.history_count.cget("text") == "2 attempt(s) for 'alice', newest first"
    win.history_filter.set("  nobody ")  # an unregistered name that was attempted (typed filter)
    win.refresh_history()
    assert [r[1] for r in _rows(win.history_tree)] == ["nobody"]
    win.history_filter.set("zed")
    win.refresh_history()
    assert _rows(win.history_tree) == [] and _shown(win.history_message) == "No authentication attempts recorded for 'zed'."
    win.show_all_history()
    assert win.history_filter.get() == "All users" and len(_rows(win.history_tree)) == 5
    assert _shown(win.history_message) == ""


def test_refresh_picks_up_new_records(win, ctl):
    win.show("records")
    ctl.db.add_user("dave", "Dave")
    ctl.authenticate("dave", synth_voice(seed=9), SR)
    assert _rows(win.users_tree) == [] and _rows(win.history_tree) == []  # not re-read yet
    refresh = next(c for c in win.pages["records"].winfo_children()
                   if c.winfo_class() == "TButton" and c.cget("text") == "Refresh")
    refresh.invoke()
    assert [r[0] for r in _rows(win.users_tree)] == ["dave"] and len(_rows(win.history_tree)) == 1
    win.show("dashboard")
    ctl.db.add_user("erin")
    win.show("records")  # opening the page re-reads too
    assert [r[0] for r in _rows(win.users_tree)] == ["dave", "erin"]


def test_database_errors_are_shown_without_crashing(win, ctl, monkeypatch):
    _populate(ctl)
    win.show("records")

    def broken(*a, **k):
        raise RuntimeError("database disk image is malformed")

    monkeypatch.setattr(ctl, "users", broken)
    win.refresh_records()
    assert _rows(win.users_tree) == []
    assert _shown(win.users_message) == "Could not read users: database disk image is malformed"
    assert win.users_message.cget("style") == "BadText.TLabel"
    assert len(_rows(win.history_tree)) == 5  # history still readable
    monkeypatch.setattr(ctl, "auth_logs", broken)
    win.refresh_history()
    assert _rows(win.history_tree) == []
    assert _shown(win.history_message) == "Could not read the authentication history: database disk image is malformed"
    monkeypatch.undo()
    win.refresh_records()  # recovers once the database is readable again
    assert len(_rows(win.users_tree)) == 3 and len(_rows(win.history_tree)) == 5
    assert _shown(win.users_message) == "" and _shown(win.history_message) == ""


def test_opening_filtering_and_refreshing_change_nothing(win, ctl):
    _populate(ctl)
    before = _all_tables(ctl)
    win.show("records")
    for value in ("alice", "bob", "nobody", "All users", ""):
        win.history_filter.set(value)
        win.refresh_history()
    win.refresh_records()
    win.show_all_history()
    win.show("dashboard")
    win.show("records")
    assert _all_tables(ctl) == before


def test_records_page_has_no_delete_edit_or_reset_controls(win):
    found = []

    def walk(widget):
        for child in widget.winfo_children():
            if child.winfo_class() == "TButton":
                found.append(child.cget("text"))
            assert child.winfo_class() not in ("TEntry", "Text", "TCheckbutton", "TSpinbox")
            walk(child)

    walk(win.pages["records"])
    assert sorted(found) == ["Apply filter", "Refresh", "Show all"]


# ------------------------------------------------------------ LFCC-GMM backend (selected, uncalibrated)
def _labels(widget):
    out = []
    for child in widget.winfo_children():
        if child.winfo_class() == "TLabel":
            out.append(child.cget("text"))
        out += _labels(child)
    return out


@pytest.mark.parametrize("ctl", ["lfcc_gmm"], indirect=True)
def test_lfcc_gmm_backend_is_shown_not_ready_with_its_llr_threshold(win, ctl):
    win.show("dashboard")
    card = win.check_widgets[0]
    assert card["title"].cget("text") == "Anti-spoofing: LFCC-GMM heldout_A01 (log-likelihood ratio)"
    assert card["badge"].cget("text") == "NOT READY" and "UNCALIBRATED" in card["detail"].cget("text")
    assert win.check_widgets[1]["title"].cget("text") == "Speaker verification"
    settings_text = "\n".join(_labels(win.pages["settings"]))
    assert "Anti-spoofing backend: LFCC-GMM heldout_A01 (log-likelihood ratio)" in settings_text
    assert "Anti-spoofing threshold: LLR 0 (UNCALIBRATED)" in settings_text
    assert f"Anti-spoofing threshold: {ctl.settings.antispoof_threshold}" not in settings_text


@pytest.mark.parametrize("ctl", ["lfcc_gmm"], indirect=True)
def test_lfcc_gmm_uncalibrated_attempt_is_denied_not_ready(win, ctl):
    assert ctl.enroll("erin", "Erin", [(synth_voice(seed=i), SR) for i in range(3)]).success
    assert ctl.db.get_enrollment("erin").quality["antispoof_screened"] is False  # NOT READY: unscreened
    result = _attempt(win, "erin")  # real engine, real manager, real (toy) LFCC-GMM package
    assert result.decision == FAILED and not result.granted and result.antispoof_score is None
    assert "anti-spoofing NOT READY" in result.reason and "UNCALIBRATED" in result.reason
    op = _operator(win)
    assert (op["antispoof"][0], op["speaker"][0], op["final"][0]) == ("NOT READY", "NOT SCORED", "NOT READY")
    assert win.auth_decision.cget("text") == "ACCESS DENIED"
    _assert_matches_log(win, ctl, result)


@pytest.mark.parametrize("ctl", ["lfcc_gmm"], indirect=True)
@pytest.mark.parametrize("llr_threshold, voice, decision, anti, speaker, final", [
    (-1e6, VOICE, GRANTED, "BONAFIDE", "PASSED", "GRANTED"),
    (1e6, VOICE, DENIED_SPOOF, "SPOOF", "PASSED", "SPOOF"),
    (-1e6, OTHER_VOICE, DENIED_VOICE, "BONAFIDE", "FAILED", "VOICE MISMATCH"),
])
def test_lfcc_gmm_decisions_show_llr(win, ctl, llr_threshold, voice, decision, anti, speaker, final):
    """READY path only via a record in this test's temporary database; shows the LLR labels."""
    from tests.test_gmm_antispoof import ReadySpeaker, register, write_backend

    artifacts = ctl.home / "artifacts"
    write_backend(artifacts, -1e6)
    register(ctl.db, -1e6)
    models = ReadySpeaker(ctl.db, artifacts, ctl.settings)
    assert EnrollmentService(ctl.db, ctl.settings, FakeEmbedder(), model_manager=models).enroll(
        "carol", [(synth_voice(seed=i), SR) for i in range(3)]).screened
    if llr_threshold != -1e6:
        write_backend(artifacts, llr_threshold)
        ctl.db.register_model("antispoof_lfcc_gmm", "other", "x")  # deactivate, then record the new threshold
        register(ctl.db, llr_threshold)
        models = ReadySpeaker(ctl.db, artifacts, ctl.settings)
    ctl.models = models
    _engine(ctl, models, FakeEmbedder(voice))
    result = _attempt(win, "carol")
    assert result.decision == decision and result.antispoof_threshold == llr_threshold
    op = _operator(win)
    assert (op["antispoof"][0], op["speaker"][0], op["final"][0]) == (anti, speaker, final)
    assert op["antispoof"][1] == f"LLR {result.antispoof_score:.4f}, threshold {llr_threshold}"
    assert win.auth_decision.cget("text") == ("ACCESS GRANTED" if decision == GRANTED else "ACCESS DENIED")
    _assert_matches_log(win, ctl, result)


# ---------------------------------------- denial explanation + diagnostic trace (auth page)
@pytest.mark.parametrize("ctl", ["lfcc_gmm"], indirect=True)
def test_not_ready_denial_shows_explanation_and_labelled_diagnostic_trace(win, ctl):
    from voice_auth.gui.voiceid import TRACE_LABEL

    assert ctl.enroll("erin", "Erin", [(synth_voice(seed=i), SR) for i in range(3)]).success
    result = _attempt(win, "erin")  # real engine, real manager, real (toy) LFCC-GMM package: NOT READY
    assert not result.granted and result.reason.startswith("anti-spoofing NOT READY")
    assert win.auth_decision.cget("text") == "ACCESS DENIED" and win.auth_message.cget("text") == DENIED_MESSAGE
    assert "anti-spoofing check is NOT READY" in win.auth_explanation.cget("text")
    assert win.trace_frame.winfo_manager() == "pack" and win.last_trace is not None
    assert TRACE_LABEL in _labels(win.trace_frame)
    rows = {k: v.cget("text") for k, v in win.trace_rows.items()}
    assert rows["antispoof"].startswith("LLR ") and "UNCALIBRATED" in rows["antispoof"]
    assert "score" in rows["speaker"] and rows["quality"].startswith(("OK", "REJECTED"))
    op = _operator(win)  # operator view: the technical decision is unchanged by the trace
    assert op["final"][0] == "NOT READY" and op["reason"][1] == result.reason
    assert len(ctl.auth_logs()) == 1  # the trace logs nothing
    _assert_matches_log(win, ctl, result)


def test_other_denials_show_an_explanation_but_no_trace(win, ctl):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels())
    result = _attempt(win, "carol", np.zeros(SR * 3, dtype=np.float32))
    assert result.reason.startswith("poor audio quality")
    assert "could not be used" in win.auth_explanation.cget("text")
    assert win.trace_frame.winfo_manager() == "" and win.last_trace is None


@pytest.mark.parametrize("spoof_score, voice, expected", [
    (0.9, VOICE, "accepted as live speech and the voice matched"),
    (0.1, VOICE, "not accepted as live speech"),
    (0.9, OTHER_VOICE, "did not match"),
])
def test_explanation_follows_the_engine_decision(win, ctl, spoof_score, voice, expected):
    _enroll_screened(ctl)
    _engine(ctl, FakeModels(detector=FakeDetector(spoof_score)), FakeEmbedder(voice))
    result = _attempt(win, "carol")
    assert expected in win.auth_explanation.cget("text")
    assert win.trace_frame.winfo_manager() == "" and win.last_trace is None  # trace only when NOT READY
    assert win.auth_decision.cget("text") == ("ACCESS GRANTED" if result.granted else "ACCESS DENIED")


def test_new_attempt_clears_the_previous_explanation_and_trace(win, ctl, monkeypatch):
    import threading

    _enroll_screened(ctl)
    _engine(ctl, FakeModels())
    _attempt(win, "carol", np.zeros(SR * 3, dtype=np.float32))
    assert win.auth_explanation.cget("text")
    gate = threading.Event()
    real = ctl.authenticate
    monkeypatch.setattr(ctl, "authenticate", lambda *a: (gate.wait(5), real(*a))[1])
    win._set_auth_audio((synth_voice(seed=9), SR), "test")
    win.authenticate_attempt()
    assert win.auth_explanation.cget("text") == "" and win.trace_frame.winfo_manager() == ""
    gate.set()
    pump(win)
