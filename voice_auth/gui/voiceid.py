"""VoiceID: sidebar desktop GUI (plain Tkinter / ttk) for the existing system.

A second front end next to :mod:`voice_auth.gui.main_window`, which stays the
fallback (``python app.py gui``). VoiceID opens with ``python app.py voiceid``.

Like the original window it only collects input and displays results: every
operation goes through :class:`~voice_auth.gui.controller.AppController`
(the existing enrollment and fail-closed authentication services). Slow work
runs in a background thread and results come back to the Tk main loop through
a queue, so Tk is only touched from the main thread. Readiness, counts and
history are read, never changed; thresholds are displayed, never edited.

Stage 2: Dashboard (real counts, readiness, recent attempts) and Settings
(light/dark theme, microphone for recordings; session only, nothing stored).
Stage 3: Register & Enroll. The user is created only by the existing
``EnrollmentService.enroll`` (via the controller) when enrollment succeeds;
the screen pre-checks the form and the sample quality but the service
re-validates everything, so no requirement is bypassed.
Stage 4: Authenticate. Every decision comes from
``AppController.authenticate`` (the fail-closed engine, which also writes the
log). The screen only translates the returned AuthResult into labels; it shows
GRANTED only if ``AuthResult.granted`` is true AND both checks passed.
Stage 5: Users & History. Read-only tables of the users and the
authentication log (filter by username, refresh); no delete, edit or reset.
Anti-spoof test: record or load one recording and run the selected LFCC-GMM
(``AppController.antispoof_diagnostic``) to see its LLR and the BONAFIDE /
SPOOF label at the UNCALIBRATED threshold. Diagnostic only: it is not an
authentication, writes nothing, and does not change readiness (anti-spoofing
stays NOT READY, so every authentication is still denied).
Speaker test: choose an enrolled user, record or load a recording, and see the
cosine similarity to that user's template and MATCH / NO MATCH at the
(uncalibrated) speaker threshold (``AppController.speaker_diagnostic``).
Diagnostic only: not an authentication, no anti-spoofing check, nothing written.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np

from voice_auth import __version__
from voice_auth.audio.recorder import AudioRecorder, MicrophoneError, list_input_devices, play
from voice_auth.authentication.authentication_service import (
    DENIED_MESSAGE,
    DENIED_SPOOF,
    DENIED_VOICE,
    SCREENED_KEY,
    AuthResult,
)
from voice_auth.authentication.enrollment_service import EnrollmentResult
from voice_auth.gui.controller import TRACE_LABEL, AppController, CheckStatus, PipelineTrace
from voice_auth.models.antispoof_diagnostic import (
    BONAFIDE,
    DECISION_RULE,
    DIAGNOSTIC_NOTE,
    SPOOF,
    DiagnosticResult,
)
from voice_auth.models.speaker_diagnostic import (
    MATCH,
    NO_MATCH,
    SPEAKER_NOTE,
    SPEAKER_RULE,
    SpeakerDiagnosticResult,
)
from voice_auth.gui.main_window import AUDIO_TYPES, _tree, quality_text, status_text
from voice_auth.utils.validators import ValidationError, validate_display_name, validate_user_id

logger = logging.getLogger(__name__)

APP_NAME = "VoiceID"
FONT = "Segoe UI"
DEFAULT_DEVICE = "System default"
RECENT_ATTEMPTS = 5
MAX_ATTEMPT_SECONDS = 15.0  # a live authentication recording stops by itself after this
HISTORY_LIMIT = 500         # newest authentication attempts shown in Users & History
ALL_USERS = "All users"
# (key, sidebar title); the order is the sidebar order.
PAGES = (
    ("dashboard", "Dashboard"),
    ("enroll", "Register & Enroll"),
    ("authenticate", "Authenticate"),
    ("diagnostic", "Anti-spoof test"),
    ("speaker_test", "Speaker test"),
    ("records", "Users & History"),
    ("settings", "Settings"),
)
THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#f5f7fb", "card": "#ffffff", "sidebar": "#e6ecf5", "border": "#d0d7e2",
        "fg": "#1c1c1c", "muted": "#5f6368", "accent": "#1f5fbf", "accent_fg": "#ffffff",
        "hover": "#d3def0", "ok": "#1b7f3b", "bad": "#b3261e", "field": "#ffffff",
    },
    "dark": {
        "bg": "#1e2127", "card": "#2a2e36", "sidebar": "#16181d", "border": "#3a3f4a",
        "fg": "#e8eaed", "muted": "#9aa0a6", "accent": "#4c8dff", "accent_fg": "#ffffff",
        "hover": "#2f3540", "ok": "#57bb7a", "bad": "#f28b82", "field": "#2a2e36",
    },
}


# --------------------------------------------------------------- dashboard data
@dataclass(frozen=True)
class DashboardData:
    registered: int
    enrolled: int
    screened: int
    checks: list[CheckStatus]
    recent: list[dict[str, Any]]


def dashboard_data(ctl: AppController, recent: int = RECENT_ATTEMPTS) -> DashboardData:
    """Counts, readiness and recent attempts, read from the controller (nothing is written)."""
    users = ctl.users()
    enrolled = [u for u in users if u.enrolled]
    screened = 0
    for user in enrolled:
        enrollment = ctl.db.get_enrollment(user.user_id)
        # Same rule as the authentication engine: only an explicit True counts as screened.
        if enrollment is not None and enrollment.quality.get(SCREENED_KEY) is True:
            screened += 1
    return DashboardData(len(users), len(enrolled), screened, ctl.status(), ctl.auth_logs(limit=recent))


def readiness_explanation(check: CheckStatus) -> str:
    if check.ready:
        return ("Ready: this check runs on every authentication attempt "
                f"(threshold {check.threshold_text or check.threshold}).")
    return ("Not ready: while this check is not ready, every authentication attempt is denied "
            "(fail-closed).")


def overall_text(checks: list[CheckStatus]) -> tuple[str, bool]:
    if checks and all(c.ready for c in checks):
        return "Authentication is available: both checks are READY.", True
    return ("Authentication is unavailable: every attempt will be denied until both checks are READY.",
            False)


def waveform_envelope(audio: np.ndarray, columns: int) -> np.ndarray:
    """``(columns, 2)`` min/max of the signal per column, scaled by its peak to [-1, 1] (for drawing only)."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size == 0 or columns < 1:
        return np.zeros((0, 2), np.float32)
    peak = float(np.max(np.abs(x))) or 1.0
    edges = np.linspace(0, x.size, min(columns, x.size) + 1).astype(int)
    env = np.array([(x[a:b].min(), x[a:b].max()) for a, b in zip(edges[:-1], edges[1:]) if b > a], np.float32)
    return env / peak


class WaveformView:
    """A small canvas showing the waveform of the current recording (display only)."""

    def __init__(self, parent: tk.Misc, colors: Callable[[], dict[str, str]], width: int = 720,
                 height: int = 64) -> None:
        self.colors, self.width, self.height = colors, width, height
        self.canvas = tk.Canvas(parent, width=width, height=height, highlightthickness=1, bd=0)
        self.clear()

    def pack(self, **kwargs: Any) -> None:
        self.canvas.pack(**kwargs)

    def clear(self, text: str = "No recording") -> None:
        c = self.colors()
        self.canvas.delete("all")
        self.canvas.configure(bg=c["field"], highlightbackground=c["border"])
        self.canvas.create_text(self.width // 2, self.height // 2, text=text, fill=c["muted"], font=(FONT, 9))

    def draw(self, audio: np.ndarray, sample_rate: int) -> None:
        c = self.colors()
        self.canvas.delete("all")
        self.canvas.configure(bg=c["field"], highlightbackground=c["border"])
        env = waveform_envelope(audio, self.width)
        mid = self.height / 2
        self.canvas.create_line(0, mid, self.width, mid, fill=c["border"])
        scale = (self.height - 6) / 2
        step = self.width / max(len(env), 1)
        for i, (lo, hi) in enumerate(env):
            x = i * step
            self.canvas.create_line(x, mid - hi * scale, x, mid - lo * scale + 1, fill=c["accent"])
        seconds = np.asarray(audio).shape[0] / float(sample_rate) if sample_rate else 0.0
        self.canvas.create_text(self.width - 4, 4, text=f"{seconds:.1f} s", anchor=tk.NE, fill=c["muted"],
                                font=(FONT, 8))


def device_label(device: dict[str, Any]) -> str:
    return f"[{device['index']}] {device['name']} ({device['default_samplerate']:.0f} Hz)"


def user_rows(ctl: AppController) -> list[tuple[str, str, str, str, str]]:
    """(username, display name, registered, enrollment, screening) per user; read only."""
    rows = []
    for user in ctl.users():
        if user.enrolled:
            enrollment = ctl.db.get_enrollment(user.user_id)
            # Same rule as the authentication engine: only an explicit True counts as screened.
            screened = enrollment is not None and enrollment.quality.get(SCREENED_KEY) is True
            status, screening = "Enrolled", "SCREENED" if screened else "UNSCREENED"
        else:
            status, screening = "Not enrolled", "-"
        rows.append((user.user_id, user.display_name, user.created_at, status, screening))
    return rows


# ------------------------------------------------------------ registration
def registration_problem(ctl: AppController, user_id: str, display_name: str) -> str | None:
    """Why this username / display name cannot be registered, or None (read-only check).

    The same validators as EnrollmentService; the service checks again on submit.
    """
    try:
        cleaned = validate_user_id(user_id)
        validate_display_name(display_name)
    except ValidationError as exc:
        return str(exc)
    if ctl.db.get_user(cleaned) is not None:
        return f"The username '{cleaned}' is already registered."
    return None


def enrollment_result_lines(result: EnrollmentResult) -> list[tuple[str, str]]:
    """``(text, kind)`` lines describing the service's result; kind is ok, bad, warn or info."""
    lines = [(("Enrollment successful: " if result.success else "Enrollment failed: ") + result.message,
              "ok" if result.success else "bad")]
    if result.success:
        if result.screened:
            lines.append(("Anti-spoofing screening: SCREENED. Every sample passed the anti-spoofing check.", "ok"))
        else:
            lines.append(("Anti-spoofing screening: UNSCREENED. The anti-spoofing check was NOT READY, so this "
                          "user cannot authenticate until they re-enroll once it is READY.", "warn"))
        if result.consistency is not None:
            lines.append((f"Sample consistency (mean similarity): {result.consistency:.3f}", "info"))
    lines += [(f"Warning: {w}", "warn") for w in result.warnings]
    if not result.success:
        lines += [(f"Sample {r.get('sample')}: {quality_text(r)}", "info") for r in result.sample_reports]
    return lines


# ---------------------------------------------------------- authentication
GRANTED_STATE, NOT_READY, NOT_SCORED, ERROR = "GRANTED", "NOT READY", "NOT SCORED", "ERROR"
GOOD_STATES = {"GRANTED", "BONAFIDE", "PASSED"}
# Reasons the engine gives for errors (an exception, or an attempt that could not be logged).
_ERROR_REASONS = ("internal error", "access not granted: the attempt could not be logged")


@dataclass(frozen=True)
class AuthView:
    """Display states for one AuthResult (derived only from the result's own fields)."""

    granted: bool
    headline: str   # ACCESS GRANTED / ACCESS DENIED
    message: str    # what the person authenticating sees
    final: str      # GRANTED, SPOOF, VOICE MISMATCH, NOT READY, FAILED or ERROR
    antispoof: str  # BONAFIDE, SPOOF, NOT READY, NOT SCORED or ERROR
    speaker: str    # PASSED, FAILED, NOT READY, NOT SCORED or ERROR
    antispoof_detail: str
    speaker_detail: str
    explanation: str = ""  # plain-language reason shown on the Authenticate page


def _score_text(score: float | None, threshold: float | None, name: str = "score", note: str = "") -> str:
    return "not scored" if score is None else f"{name} {score:.4f}, threshold {threshold}{note}"


def auth_view(result: AuthResult, antispoof_score_name: str = "score", antispoof_note: str = "") -> AuthView:
    """``antispoof_score_name`` is "LLR" for the LFCC-GMM backend; ``antispoof_note`` e.g. " (UNCALIBRATED)"."""
    reason = result.reason or ""
    error = reason.startswith(_ERROR_REASONS)

    def check_state(passed: bool | None, good: str, bad: str, not_ready: str) -> str:
        if passed is True:
            return good
        if passed is False:
            return bad
        if not_ready in reason:
            return NOT_READY
        return ERROR if error else NOT_SCORED

    antispoof = check_state(result.antispoof_passed, "BONAFIDE", "SPOOF", "anti-spoofing NOT READY")
    speaker = check_state(result.speaker_passed, "PASSED", "FAILED", "speaker verification NOT READY")
    # Fail-closed display: GRANTED needs the engine's grant AND both checks passed.
    granted = result.granted and result.antispoof_passed is True and result.speaker_passed is True
    if granted:
        final = GRANTED_STATE
    elif result.granted or error:
        final = ERROR  # a grant without two passed checks is never shown as success
    elif result.decision == DENIED_SPOOF:
        final = "SPOOF"
    elif result.decision == DENIED_VOICE:
        final = "VOICE MISMATCH"
    elif "NOT READY" in reason:
        final = NOT_READY
    else:
        final = "FAILED"
    return AuthView(granted, "ACCESS GRANTED" if granted else "ACCESS DENIED",
                    result.message if granted else DENIED_MESSAGE, final, antispoof, speaker,
                    _score_text(result.antispoof_score, result.antispoof_threshold, antispoof_score_name,
                                antispoof_note),
                    _score_text(result.speaker_score, result.speaker_threshold),
                    explanation(result, granted, error))


def explanation(result: AuthResult, granted: bool | None = None, error: bool | None = None) -> str:
    """Plain-language reason shown on the Authenticate page (derived only from the engine's result).

    ``granted`` must be the fail-closed display state (grant AND both checks passed); the
    technical reason stays in the Operator view.
    """
    reason = result.reason or ""
    if granted is None:
        granted = result.granted and result.antispoof_passed is True and result.speaker_passed is True
    if error is None:
        error = reason.startswith(_ERROR_REASONS)
    if granted:
        return "The recording was accepted as live speech and the voice matched the enrolled voice."
    if error or result.granted:
        return "The attempt could not be completed because of a system error, so access is denied for safety."
    if reason.startswith("anti-spoofing NOT READY"):
        return ("Authentication is currently disabled: the anti-spoofing check is NOT READY because its "
                "threshold has not been calibrated and evaluated. Every attempt is denied until it is.")
    if reason.startswith("speaker verification NOT READY"):
        return "Authentication is currently disabled: the speaker verification check is NOT READY."
    if reason.startswith("invalid user ID"):
        return "The user ID is not valid. Check the spelling and try again."
    if reason in ("unknown user", "user has no enrollment"):
        return "This user ID is not registered or has no voice enrollment."
    if reason.startswith("enrollment was not anti-spoof screened"):
        return ("This user's voice was enrolled while anti-spoofing was NOT READY, so the enrollment was not "
                "screened. The user must enroll again before they can be authenticated.")
    if reason.startswith("poor audio quality"):
        return ("The recording could not be used (for example too short, too quiet, too noisy or clipped). "
                "Record again in a quiet place, speaking clearly for a few seconds.")
    if result.decision == DENIED_SPOOF:
        return ("The recording was not accepted as live speech (it may be a playback or a synthetic voice), "
                "so the voice was not checked.")
    if result.decision == DENIED_VOICE:
        return "The voice did not match the enrolled voice for this user."
    if "re-enroll" in reason:
        return "This user has no voice template for the current speaker check. The user must enroll again."
    return "The voice could not be verified, so access is denied."


# ---------------------------------------------- diagnostic trace (auth page)
TRACE_ROWS = (("quality", "Audio quality"), ("antispoof", "LFCC-GMM anti-spoofing"),
              ("speaker", "ECAPA speaker match"), ("note", "Note"))
TRACE_NOTE = ("These results were computed AFTER the decision above, which they cannot change. They show "
              "what each check says about this recording; access is never granted from them.")


def trace_rows(trace: PipelineTrace) -> dict[str, str]:
    """Text of each diagnostic-trace row (derived only from the two diagnostic results)."""
    a, s = trace.antispoof, trace.speaker
    quality = a.quality or s.quality
    quality_line = quality_text(quality) if quality else f"not checked: {a.error or s.error or 'unknown'}"
    if a.scored:
        anti = f"LLR {a.llr:+.4f}: {a.label} at threshold {a.threshold:g} ({a.threshold_status})"
    else:
        anti = f"not scored: {a.error}"
    if s.scored:
        status = f" ({s.threshold_status})" if s.threshold_status else ""
        speaker = f"score {s.score:+.4f}: {s.label} at threshold {s.threshold:g}{status}"
    else:
        speaker = f"not scored: {s.error}"
    note = TRACE_NOTE
    if a.scored and a.label == SPOOF:
        note += (" Here anti-spoofing labels the recording SPOOF, so in a READY system the speaker check "
                 "would not run.")
    return {"quality": quality_line, "antispoof": anti, "speaker": speaker, "note": note}


# ------------------------------------------------------ anti-spoof diagnostic
DIAGNOSTIC_ROWS = (("llr", "LLR score"), ("threshold", "Threshold"), ("rule", "Decision rule"),
                   ("model", "Model"), ("readiness", "Formal readiness"), ("audio", "Audio"),
                   ("time", "Processing time"), ("problem", "Problem"))


def diagnostic_rows(result: DiagnosticResult) -> dict[str, str]:
    """Text of each result row (derived only from the result; nothing is computed here)."""
    if result.duration_s is None or result.speech_s is None:
        audio = "-"
    else:
        audio = f"{result.duration_s:.2f} s recorded, {result.speech_s:.2f} s speech"
        if result.scored:
            audio += f", {result.n_frames} feature frames"
    status = f" ({result.threshold_status})" if result.threshold is not None else ""
    return {
        "llr": f"{result.llr:+.4f}" if result.scored else "not scored",
        "threshold": "n/a" if result.threshold is None else f"{result.threshold:g}{status}",
        "rule": DECISION_RULE,
        "model": result.model or "-",
        "readiness": (("READY" if result.ready else "NOT READY") + (f": {result.readiness}" if result.readiness
                                                                     else "")),
        "audio": audio,
        "time": f"{result.timings_ms.get('total', 0.0):.0f} ms",
        "problem": result.error or "none",
    }


def diagnostic_headline(result: DiagnosticResult) -> tuple[str, bool]:
    """(big text, good?) e.g. ("BONAFIDE (diagnostic)", True); NOT SCORED is never shown as good."""
    if result.scored and result.label == BONAFIDE:
        return "BONAFIDE (diagnostic)", True
    if result.scored and result.label == SPOOF:
        return "SPOOF (diagnostic)", False
    return "NOT SCORED", False


# --------------------------------------------------------- speaker diagnostic
SPEAKER_ROWS = (("score", "Similarity score"), ("threshold", "Threshold"), ("rule", "Decision rule"),
                ("method", "Method"), ("enrollment", "Enrollment"), ("readiness", "Formal readiness"),
                ("audio", "Audio"), ("time", "Processing time"), ("problem", "Problem"))


def speaker_rows(result: SpeakerDiagnosticResult) -> dict[str, str]:
    """Text of each result row (derived only from the result)."""
    e = result.enrollment
    if e:
        consistency = "-" if e.get("consistency") is None else f"{e['consistency']:.3f}"
        enrollment = (f"user {result.user_id}: {e.get('samples')} samples, consistency {consistency}, "
                      f"anti-spoofing {'SCREENED' if e.get('antispoof_screened') else 'UNSCREENED'}")
    else:
        enrollment = f"user {result.user_id or '-'}"
    if result.duration_s is None or result.speech_s is None:
        audio = "-"
    else:
        audio = f"{result.duration_s:.2f} s recorded, {result.speech_s:.2f} s speech"
    threshold = "n/a" if result.threshold is None else f"{result.threshold:g} ({result.threshold_status})"
    if result.threshold_note:
        threshold += f"; note: {result.threshold_note}"
    method = result.method or "-"
    if result.method and result.method != result.active_method:
        method += f" (EXPERIMENTAL; active method: {result.active_method})"
    return {
        "score": f"{result.score:+.4f} (cosine; higher = more similar)" if result.scored else "not scored",
        "threshold": threshold,
        "rule": SPEAKER_RULE,
        "method": method,
        "enrollment": enrollment,
        "readiness": ("READY" if result.ready else "NOT READY") + (f": {result.readiness}" if result.readiness else ""),
        "audio": audio,
        "time": f"{result.timings_ms.get('total', 0.0):.0f} ms",
        "problem": result.error or "none",
    }


def speaker_headline(result: SpeakerDiagnosticResult) -> tuple[str, bool]:
    """(big text, good?); NOT SCORED is never shown as good."""
    if result.scored and result.label == MATCH:
        return "MATCH (diagnostic)", True
    if result.scored and result.label == NO_MATCH:
        return "NO MATCH (diagnostic)", False
    return "NOT SCORED", False


class VoiceIDWindow:
    def __init__(self, root: tk.Tk, controller: AppController) -> None:
        self.root = root
        self.ctl = controller
        self.tasks: queue.Queue[Callable[[], None]] = queue.Queue()
        self.busy = False
        self.theme = "light"
        self.colors = dict(THEMES[self.theme])
        self.mic_device: int | None = None  # None = system default input
        self.auth_recorder: AudioRecorder | None = None  # live authentication recording in progress
        self.auth_audio: tuple[np.ndarray, int] | None = None
        self.last_auth: AuthResult | None = None
        self.diag_audio: tuple[np.ndarray, int] | None = None  # recording for the anti-spoof test
        self.diag_source = ""
        self.last_diagnostic: DiagnosticResult | None = None
        self.spk_audio: tuple[np.ndarray, int] | None = None  # recording for the speaker test
        self.spk_source = ""
        self.last_speaker: SpeakerDiagnosticResult | None = None

        root.title(f"{APP_NAME} - Voice Biometric Authentication (v{__version__})")
        root.geometry("1000x660")
        root.minsize(820, 560)
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self.apply_style()

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(root, textvariable=self.status_var, style="Status.TLabel", anchor=tk.W).pack(
            side=tk.BOTTOM, fill=tk.X)

        sidebar = ttk.Frame(root, style="Sidebar.TFrame", width=210)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text=APP_NAME, style="Brand.TLabel").pack(anchor=tk.W, padx=18, pady=(20, 2))
        ttk.Label(sidebar, text="Voice biometric authentication", style="SideMuted.TLabel").pack(
            anchor=tk.W, padx=18, pady=(0, 18))
        self.nav_buttons: dict[str, ttk.Button] = {}
        for key, title in PAGES:
            button = ttk.Button(sidebar, text=title, style="Nav.TButton", command=lambda k=key: self.show(k))
            button.pack(fill=tk.X, padx=10, pady=2)
            self.nav_buttons[key] = button
        ttk.Label(sidebar, text=f"Data folder:\n{controller.home}", style="SideMuted.TLabel",
                  wraplength=185, justify=tk.LEFT).pack(side=tk.BOTTOM, anchor=tk.W, padx=14, pady=12)

        self.main = ttk.Frame(root, style="Main.TFrame", padding=(28, 22))
        self.main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.pages: dict[str, ttk.Frame] = {key: self._placeholder(title) for key, title in PAGES}
        self.pages["dashboard"] = self._build_dashboard()
        self.pages["enroll"] = self._build_enroll()
        self.pages["authenticate"] = self._build_authenticate()
        self.pages["diagnostic"] = self._build_diagnostic()
        self.pages["speaker_test"] = self._build_speaker_test()
        self.pages["records"] = self._build_records()
        self.pages["settings"] = self._build_settings()
        self.current: str | None = None
        self.show("dashboard")
        root.after(100, self._drain)

    # ------------------------------------------------------------ appearance
    def apply_style(self) -> None:
        c, s = self.colors, self.style
        self.root.configure(background=c["bg"])
        s.configure(".", font=(FONT, 10), background=c["bg"], foreground=c["fg"],
                    bordercolor=c["border"], lightcolor=c["bg"], darkcolor=c["bg"])
        s.configure("Main.TFrame", background=c["bg"])
        s.configure("Sidebar.TFrame", background=c["sidebar"])
        s.configure("Card.TFrame", background=c["card"], relief=tk.SOLID, borderwidth=1)
        s.configure("Brand.TLabel", background=c["sidebar"], foreground=c["accent"], font=(FONT, 20, "bold"))
        s.configure("SideMuted.TLabel", background=c["sidebar"], foreground=c["muted"], font=(FONT, 9))
        s.configure("Title.TLabel", background=c["bg"], foreground=c["fg"], font=(FONT, 18, "bold"))
        s.configure("Section.TLabel", background=c["bg"], foreground=c["fg"], font=(FONT, 12, "bold"))
        s.configure("Muted.TLabel", background=c["bg"], foreground=c["muted"])
        s.configure("Good.TLabel", background=c["bg"], foreground=c["ok"], font=(FONT, 10, "bold"))
        s.configure("Bad.TLabel", background=c["bg"], foreground=c["bad"], font=(FONT, 10, "bold"))
        s.configure("CardTitle.TLabel", background=c["card"], foreground=c["fg"], font=(FONT, 11, "bold"))
        s.configure("CardValue.TLabel", background=c["card"], foreground=c["accent"], font=(FONT, 26, "bold"))
        s.configure("CardText.TLabel", background=c["card"], foreground=c["fg"])
        s.configure("CardMuted.TLabel", background=c["card"], foreground=c["muted"], font=(FONT, 9))
        s.configure("Ready.TLabel", background=c["card"], foreground=c["ok"], font=(FONT, 11, "bold"))
        s.configure("NotReady.TLabel", background=c["card"], foreground=c["bad"], font=(FONT, 11, "bold"))
        s.configure("Status.TLabel", background=c["sidebar"], foreground=c["muted"], padding=(10, 3))
        s.configure("OkText.TLabel", background=c["bg"], foreground=c["ok"])
        s.configure("BadText.TLabel", background=c["bg"], foreground=c["bad"])
        s.configure("WarnText.TLabel", background=c["bg"], foreground=c["bad"], font=(FONT, 10, "bold"))
        s.configure("TButton", background=c["card"], foreground=c["fg"], padding=(10, 4))
        s.map("TButton", background=[("active", c["hover"])], foreground=[("disabled", c["muted"])])
        s.configure("Accent.TButton", background=c["accent"], foreground=c["accent_fg"], padding=(16, 6),
                    font=(FONT, 10, "bold"))
        s.map("Accent.TButton", background=[("disabled", c["border"]), ("active", c["accent"])],
              foreground=[("disabled", c["muted"])])
        s.configure("TEntry", fieldbackground=c["field"], foreground=c["fg"], insertcolor=c["fg"])
        s.configure("TScrollbar", background=c["card"], troughcolor=c["bg"], arrowcolor=c["fg"],
                    bordercolor=c["border"])
        s.map("TScrollbar", background=[("active", c["hover"])])
        s.configure("TProgressbar", background=c["accent"], troughcolor=c["sidebar"], bordercolor=c["border"])
        s.configure("TRadiobutton", background=c["bg"], foreground=c["fg"], indicatorbackground=c["field"],
                    indicatorforeground=c["fg"])
        s.map("TRadiobutton", background=[("active", c["bg"])])
        s.configure("TCheckbutton", background=c["bg"], foreground=c["fg"], indicatorbackground=c["field"],
                    indicatorforeground=c["fg"])
        s.map("TCheckbutton", background=[("active", c["bg"])])
        s.configure("BigGood.TLabel", background=c["bg"], foreground=c["ok"], font=(FONT, 22, "bold"))
        s.configure("BigBad.TLabel", background=c["bg"], foreground=c["bad"], font=(FONT, 22, "bold"))
        s.configure("TCombobox", fieldbackground=c["field"], background=c["card"], foreground=c["fg"],
                    arrowcolor=c["fg"])
        s.map("TCombobox", fieldbackground=[("readonly", c["field"])], foreground=[("readonly", c["fg"])])
        s.configure("Treeview", background=c["card"], fieldbackground=c["card"], foreground=c["fg"])
        s.configure("Treeview.Heading", background=c["sidebar"], foreground=c["fg"], font=(FONT, 10, "bold"))
        s.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", c["accent_fg"])])
        for name, bg, fg in (("Nav.TButton", c["sidebar"], c["fg"]),
                             ("NavActive.TButton", c["accent"], c["accent_fg"])):
            s.configure(name, background=bg, foreground=fg, anchor=tk.W, padding=(14, 8),
                        borderwidth=0, focusthickness=0, font=(FONT, 10))
        s.map("Nav.TButton", background=[("active", c["hover"])])
        s.map("NavActive.TButton", background=[("active", c["accent"])])
        # Drop-down lists of comboboxes are classic Tk widgets: colour new ones via the option database.
        self.root.option_add("*TCombobox*Listbox.background", c["field"])
        self.root.option_add("*TCombobox*Listbox.foreground", c["fg"])

    def set_theme(self, name: str) -> None:
        if name not in THEMES:
            raise KeyError(f"Unknown theme: {name}")
        self.theme = name
        self.colors = dict(THEMES[name])
        self.apply_style()
        if hasattr(self, "theme_var"):
            self.theme_var.set(name)

    # ------------------------------------------------------------ navigation
    def _page(self, title: str, subtitle: str = "") -> ttk.Frame:
        frame = ttk.Frame(self.main, style="Main.TFrame")
        ttk.Label(frame, text=title, style="Title.TLabel").pack(anchor=tk.W)
        if subtitle:
            ttk.Label(frame, text=subtitle, style="Muted.TLabel").pack(anchor=tk.W, pady=(4, 14))
        return frame

    def _placeholder(self, title: str) -> ttk.Frame:
        return self._page(title, "This page will be added in a later stage.")

    def show(self, key: str) -> None:
        if key not in self.pages:
            raise KeyError(f"Unknown page: {key}")
        if self.current is not None:
            self.pages[self.current].pack_forget()
        self.pages[key].pack(fill=tk.BOTH, expand=True)
        self.current = key
        for name, button in self.nav_buttons.items():
            button.configure(style="NavActive.TButton" if name == key else "Nav.TButton")
        if key == "dashboard":
            self.refresh_dashboard()
        elif key == "authenticate":
            self.refresh_auth_users()
            self.update_auth_buttons()
        elif key == "diagnostic":
            self.refresh_diagnostic_info()
            self.update_diag_buttons()
        elif key == "speaker_test":
            self.refresh_speaker_users()
            self.update_spk_buttons()
        elif key == "records":
            self.refresh_records()

    # ------------------------------------------------------------ dashboard
    def _build_dashboard(self) -> ttk.Frame:
        frame = self._page("Welcome to VoiceID",
                           "Current state of the system, read from the database and model registry.")
        ttk.Button(frame, text="Refresh", command=self.refresh_dashboard).place(relx=1.0, y=0, anchor=tk.NE)

        stats = ttk.Frame(frame, style="Main.TFrame")
        stats.pack(fill=tk.X)
        self.stat_labels: dict[str, ttk.Label] = {}
        for col, (key, title, note) in enumerate((
            ("registered", "Registered users", "Users stored in the database"),
            ("enrolled", "Enrolled users", "Have a stored voice template"),
            ("screened", "Screened enrollments", "Passed anti-spoofing screening;\nrequired to authenticate"),
        )):
            card = ttk.Frame(stats, style="Card.TFrame", padding=14)
            card.grid(row=0, column=col, sticky=tk.NSEW, padx=(0 if col == 0 else 10, 0))
            stats.columnconfigure(col, weight=1, uniform="stat")
            ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor=tk.W)
            self.stat_labels[key] = ttk.Label(card, text="-", style="CardValue.TLabel")
            self.stat_labels[key].pack(anchor=tk.W)
            ttk.Label(card, text=note, style="CardMuted.TLabel", justify=tk.LEFT).pack(anchor=tk.W)

        ttk.Label(frame, text="Readiness", style="Section.TLabel").pack(anchor=tk.W, pady=(18, 4))
        self.overall_label = ttk.Label(frame, text="", style="Bad.TLabel", wraplength=700)
        self.overall_label.pack(anchor=tk.W, pady=(0, 6))
        checks = ttk.Frame(frame, style="Main.TFrame")
        checks.pack(fill=tk.X)
        self.check_widgets: list[dict[str, ttk.Label]] = []
        for col in range(2):  # anti-spoofing, speaker verification (AppController.status order)
            card = ttk.Frame(checks, style="Card.TFrame", padding=14)
            card.grid(row=0, column=col, sticky=tk.NSEW, padx=(0 if col == 0 else 10, 0))
            checks.columnconfigure(col, weight=1, uniform="check")
            widgets = {
                "title": ttk.Label(card, text="", style="CardTitle.TLabel"),
                "badge": ttk.Label(card, text="", style="NotReady.TLabel"),
                "explanation": ttk.Label(card, text="", style="CardText.TLabel", wraplength=330, justify=tk.LEFT),
                "levels": ttk.Label(card, text="", style="CardText.TLabel", wraplength=330, justify=tk.LEFT),
                "detail": ttk.Label(card, text="", style="CardMuted.TLabel", wraplength=330, justify=tk.LEFT),
            }
            for name in ("title", "badge", "explanation", "levels", "detail"):
                widgets[name].pack(anchor=tk.W, pady=(0, 4))
            self.check_widgets.append(widgets)

        ttk.Label(frame, text="Recent authentication attempts", style="Section.TLabel").pack(
            anchor=tk.W, pady=(18, 4))
        recent = ttk.Frame(frame, style="Main.TFrame")
        recent.pack(fill=tk.BOTH, expand=True)
        self.recent_empty = ttk.Label(recent, text="", style="Muted.TLabel")  # shown only when there are none
        self.recent_tree = _tree(recent, (("timestamp", "Date and time", 190), ("user", "User", 160),
                                          ("decision", "Decision", 280)), height=RECENT_ATTEMPTS)
        return frame

    def refresh_dashboard(self) -> None:
        try:
            data = dashboard_data(self.ctl)
        except Exception as exc:  # show it; never display made-up values
            logger.exception("Dashboard refresh failed")
            for label in self.stat_labels.values():
                label.configure(text="n/a")
            self.overall_label.configure(text=f"Status not available: {exc}", style="Bad.TLabel")
            return
        for key in ("registered", "enrolled", "screened"):
            self.stat_labels[key].configure(text=str(getattr(data, key)))
        text, available = overall_text(data.checks)
        self.overall_label.configure(text=text, style="Good.TLabel" if available else "Bad.TLabel")
        for widgets, check in zip(self.check_widgets, data.checks):
            widgets["title"].configure(text=f"{check.title}: {check.backend}" if check.backend else check.title)
            widgets["badge"].configure(text="READY" if check.ready else "NOT READY",
                                       style="Ready.TLabel" if check.ready else "NotReady.TLabel")
            widgets["explanation"].configure(text=readiness_explanation(check))
            widgets["levels"].configure(text="\n".join(f"• {line}" for line in check.levels))
            widgets["detail"].configure(text=f"Details: {status_text(check.message)}")
        self.recent_tree.delete(*self.recent_tree.get_children())
        for row in data.recent:
            self.recent_tree.insert("", tk.END, values=(row["timestamp"], row["claimed_user_id"], row["decision"]))
        self.recent_empty.configure(text="" if data.recent else "No authentication attempts yet.")
        if data.recent:
            self.recent_empty.pack_forget()
        else:
            self.recent_empty.pack(anchor=tk.W, before=self.recent_tree)

    # ------------------------------------------------- register and enroll
    def _build_enroll(self) -> ttk.Frame:
        n = self.ctl.settings.enrollment_samples
        frame = self._page("Register & Enroll",
                           f"Create a user and record {n} voice samples. "
                           "The user is saved only if enrollment succeeds.")
        self.enroll_samples: list[tuple[np.ndarray, int] | None] = [None] * n
        self.enroll_reports: list[dict[str, Any] | None] = [None] * n

        form = ttk.Frame(frame, style="Main.TFrame")
        form.pack(anchor=tk.W, fill=tk.X)
        ttk.Label(form, text="Username").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.reg_user = ttk.Entry(form, width=34)
        self.reg_user.grid(row=0, column=1, sticky=tk.W, padx=10)
        ttk.Label(form, text="3-32 characters: letters, digits, _ . -", style="Muted.TLabel").grid(
            row=0, column=2, sticky=tk.W)
        ttk.Label(form, text="Display name").grid(row=1, column=0, sticky=tk.W, pady=3)
        self.reg_name = ttk.Entry(form, width=34)
        self.reg_name.grid(row=1, column=1, sticky=tk.W, padx=10)
        ttk.Label(form, text="optional, up to 64 characters", style="Muted.TLabel").grid(
            row=1, column=2, sticky=tk.W)
        self.reg_message = ttk.Label(form, text="", style="Muted.TLabel")
        self.reg_message.grid(row=2, column=1, columnspan=2, sticky=tk.W, padx=10, pady=(2, 0))
        for entry in (self.reg_user, self.reg_name):
            entry.bind("<KeyRelease>", lambda _e: self.update_enroll_state())

        ttk.Label(frame, text=f"Voice samples ({self.ctl.settings.record_seconds:g} s each)",
                  style="Section.TLabel").pack(anchor=tk.W, pady=(16, 0))
        ttk.Label(frame, style="Muted.TLabel", text=(
            "Speak naturally for the whole recording, in a quiet room, with the same microphone each time. "
            "You can also load audio files.")).pack(anchor=tk.W, pady=(0, 6))
        samples = ttk.Frame(frame, style="Main.TFrame")
        samples.pack(anchor=tk.W, fill=tk.X)
        samples.columnconfigure(4, weight=1)
        self.sample_buttons: list[dict[str, ttk.Button]] = []
        self.sample_labels: list[ttk.Label] = []
        for i in range(n):
            ttk.Label(samples, text=f"Sample {i + 1}", font=(FONT, 10, "bold")).grid(
                row=i, column=0, sticky=tk.NW, pady=4, padx=(0, 8))
            buttons = {
                "record": ttk.Button(samples, text="Record", width=8, command=lambda i=i: self.record_sample(i)),
                "load": ttk.Button(samples, text="Load file", width=9, command=lambda i=i: self.load_sample(i)),
                "play": ttk.Button(samples, text="Play", width=6, command=lambda i=i: self.play_sample(i)),
            }
            for col, key in enumerate(("record", "load", "play"), start=1):
                buttons[key].grid(row=i, column=col, sticky=tk.NW, padx=2, pady=2)
            self.sample_buttons.append(buttons)
            label = ttk.Label(samples, text="Not recorded yet.", style="Muted.TLabel", wraplength=380,
                              justify=tk.LEFT)
            label.grid(row=i, column=4, sticky=tk.W, padx=(10, 0))
            self.sample_labels.append(label)

        progress = ttk.Frame(frame, style="Main.TFrame")
        progress.pack(anchor=tk.W, fill=tk.X, pady=(10, 0))
        self.enroll_progress = ttk.Progressbar(progress, maximum=n, length=260)
        self.enroll_progress.pack(side=tk.LEFT)
        self.enroll_progress_label = ttk.Label(progress, text="", style="Muted.TLabel")
        self.enroll_progress_label.pack(side=tk.LEFT, padx=10)

        buttons = ttk.Frame(frame, style="Main.TFrame")
        buttons.pack(anchor=tk.W, pady=(10, 0))
        self.enroll_button = ttk.Button(buttons, text="Register and enroll", style="Accent.TButton",
                                        command=self.submit_enrollment)
        self.enroll_button.pack(side=tk.LEFT)
        ttk.Button(buttons, text="Clear", command=self.clear_enrollment).pack(side=tk.LEFT, padx=8)

        self.enroll_result = ttk.Frame(frame, style="Main.TFrame")
        self.enroll_result.pack(anchor=tk.W, fill=tk.X, pady=(12, 0))
        self.update_enroll_state()
        return frame

    def update_enroll_state(self) -> bool:
        """Refresh validation, progress and buttons; True if the form may be submitted."""
        user, name = self.reg_user.get(), self.reg_name.get()
        problem = "Enter a username." if not user.strip() else registration_problem(self.ctl, user, name)
        if problem is None:
            self.reg_message.configure(text="Username is available.", style="OkText.TLabel")
        else:
            self.reg_message.configure(text=problem, style="Muted.TLabel" if not user.strip() else "BadText.TLabel")
        n = len(self.enroll_samples)
        passed = sum(1 for r in self.enroll_reports if r is not None and r.get("ok"))
        self.enroll_progress.configure(value=passed)
        text = f"{passed} of {n} samples passed the quality check"
        if passed < n:
            text += f"; {n - passed} more needed."
        else:
            text += "."
        self.enroll_progress_label.configure(text=text)
        for sample, buttons in zip(self.enroll_samples, self.sample_buttons):
            buttons["play"].state(["!disabled"] if sample is not None else ["disabled"])
        ready = problem is None and passed == n
        self.enroll_button.state(["!disabled"] if ready else ["disabled"])
        return ready

    def _acquire(self, index: int, label: str, source: Callable[[], tuple[np.ndarray, int]]) -> None:
        """Get a sample (recording or file) and its quality report in the background."""
        check = self.ctl.check_sample  # existing quality check; stores nothing

        def work() -> tuple[tuple[np.ndarray, int], dict[str, Any]]:
            sample = source()
            return sample, check(*sample)

        self.run(label, work, lambda r: self._sample_done(index, *r))

    def _sample_done(self, index: int, sample: tuple[np.ndarray, int], report: dict[str, Any]) -> None:
        self.enroll_samples[index] = sample
        self.enroll_reports[index] = report
        self.sample_labels[index].configure(text=quality_text(report),
                                            style="OkText.TLabel" if report.get("ok") else "BadText.TLabel")
        self.update_enroll_state()

    def record_sample(self, index: int) -> None:
        seconds, sr = self.ctl.settings.record_seconds, self.ctl.settings.sample_rate
        recorder = self.make_recorder()
        self._acquire(index, f"Recording sample {index + 1} ({seconds:g} s)... speak now.",
                      lambda: (recorder.record(seconds), sr))

    def load_sample(self, index: int, path: str | None = None) -> None:
        path = path or filedialog.askopenfilename(title="Choose an audio file", filetypes=AUDIO_TYPES)
        if path:
            self._acquire(index, f"Loading {Path(path).name}...", lambda: self.ctl.load_file(path))

    def play_sample(self, index: int) -> None:
        sample = self.enroll_samples[index]
        if sample is None:
            return
        try:
            play(*sample)
        except MicrophoneError as exc:
            messagebox.showerror("Playback", str(exc))

    def submit_enrollment(self) -> None:
        if not self.update_enroll_state():
            messagebox.showwarning("Enrollment", "Enter a valid, unused username and provide "
                                   f"{len(self.enroll_samples)} samples that pass the quality check first.")
            return
        # Read every Tk value here, on the main thread; the worker must not touch Tk.
        user, name = self.reg_user.get().strip(), self.reg_name.get().strip()
        samples = [s for s in self.enroll_samples if s is not None]
        self.run(f"Enrolling {user}...",
                 lambda: self.ctl.enroll(user, name, samples, replace_existing=False), self._enrolled)

    def _enrolled(self, result: EnrollmentResult) -> None:
        if result.success:  # start a fresh form; the result stays visible
            self._reset_enroll_inputs()
        self._show_enroll_result(result)
        self.update_enroll_state()

    def _show_enroll_result(self, result: EnrollmentResult | None) -> None:
        for child in self.enroll_result.winfo_children():
            child.destroy()
        if result is None:
            return
        styles = {"ok": "Good.TLabel", "bad": "Bad.TLabel", "warn": "WarnText.TLabel", "info": "Muted.TLabel"}
        for text, kind in enrollment_result_lines(result):
            ttk.Label(self.enroll_result, text=text, style=styles[kind], wraplength=720,
                      justify=tk.LEFT).pack(anchor=tk.W, pady=1)

    def _reset_enroll_inputs(self) -> None:
        self.reg_user.delete(0, tk.END)
        self.reg_name.delete(0, tk.END)
        self.enroll_samples = [None] * len(self.enroll_samples)
        self.enroll_reports = [None] * len(self.enroll_reports)
        for label in self.sample_labels:
            label.configure(text="Not recorded yet.", style="Muted.TLabel")

    def clear_enrollment(self) -> None:
        self._reset_enroll_inputs()
        self._show_enroll_result(None)
        self.update_enroll_state()

    # -------------------------------------------------------- authenticate
    def _build_authenticate(self) -> ttk.Frame:
        frame = self._page("Authenticate", "Choose your username, record your voice (or load a file), "
                                           "then press Authenticate.")
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W)
        ttk.Label(row, text="User").pack(side=tk.LEFT)
        self.auth_user = ttk.Combobox(row, width=32)  # registered users listed; typing is allowed too
        self.auth_user.pack(side=tk.LEFT, padx=10)

        ttk.Label(frame, text="1. Voice sample", style="Section.TLabel").pack(anchor=tk.W, pady=(16, 4))
        ttk.Label(frame, style="Muted.TLabel", text=(
            f"Press Record, speak naturally for about {self.ctl.settings.record_seconds:g} seconds, then press "
            f"Stop (recording stops by itself after {MAX_ATTEMPT_SECONDS:g} s).")).pack(anchor=tk.W)
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W, pady=(6, 0))
        self.auth_buttons = {
            "record": ttk.Button(row, text="Record", width=10, command=self.start_auth_recording),
            "stop": ttk.Button(row, text="Stop", width=8, command=self.stop_auth_recording),
            "load": ttk.Button(row, text="Load file", width=10, command=self.load_auth_file),
            "play": ttk.Button(row, text="Play", width=7, command=self.play_auth_audio),
        }
        for button in self.auth_buttons.values():
            button.pack(side=tk.LEFT, padx=(0, 6))
        self.auth_attempt_label = ttk.Label(frame, text="No voice sample yet.", style="Muted.TLabel")
        self.auth_attempt_label.pack(anchor=tk.W, pady=(6, 0))
        self.auth_wave = WaveformView(frame, lambda: self.colors)
        self.auth_wave.pack(anchor=tk.W, pady=(6, 0))
        self.auth_quality = ttk.Label(frame, text="", style="Muted.TLabel", wraplength=720, justify=tk.LEFT)
        self.auth_quality.pack(anchor=tk.W, pady=(4, 0))

        ttk.Label(frame, text="2. Authenticate", style="Section.TLabel").pack(anchor=tk.W, pady=(16, 4))
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W)
        self.auth_button = ttk.Button(row, text="Authenticate", style="Accent.TButton",
                                      command=self.authenticate_attempt)
        self.auth_button.pack(side=tk.LEFT)
        self.auth_progress = ttk.Progressbar(row, mode="indeterminate", length=180)
        self.auth_progress_label = ttk.Label(row, text="Checking the voice sample...", style="Muted.TLabel")

        self.auth_decision = ttk.Label(frame, text="", style="BigBad.TLabel")
        self.auth_decision.pack(anchor=tk.W, pady=(14, 0))
        self.auth_message = ttk.Label(frame, text="The result appears here after authentication.",
                                      style="Muted.TLabel")
        self.auth_message.pack(anchor=tk.W)
        self.auth_explanation = ttk.Label(frame, text="", style="Muted.TLabel", wraplength=720, justify=tk.LEFT)
        self.auth_explanation.pack(anchor=tk.W, pady=(4, 0))

        # Diagnostic trace: shown only after a denial because anti-spoofing is NOT READY.
        self.trace_frame = ttk.Frame(frame, style="Card.TFrame", padding=12)
        self.trace_frame.columnconfigure(1, weight=1)
        ttk.Label(self.trace_frame, text=TRACE_LABEL, style="WarnText.TLabel").grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 6))
        self.trace_rows: dict[str, ttk.Label] = {}
        for r, (key, title) in enumerate(TRACE_ROWS, start=1):
            ttk.Label(self.trace_frame, text=title, style="CardTitle.TLabel").grid(
                row=r, column=0, sticky=tk.NW, pady=2, padx=(0, 12))
            value = ttk.Label(self.trace_frame, text="", style="CardText.TLabel", wraplength=560, justify=tk.LEFT)
            value.grid(row=r, column=1, sticky=tk.NW, pady=2)
            self.trace_rows[key] = value
        self.last_trace: PipelineTrace | None = None

        self.operator_var = tk.BooleanVar(value=False)
        self.operator_toggle = ttk.Checkbutton(frame, text="Operator view (detailed results)",
                                               variable=self.operator_var, command=self._toggle_operator)
        self.operator_toggle.pack(anchor=tk.W, pady=(12, 4))
        self.operator_frame = ttk.Frame(frame, style="Card.TFrame", padding=12)
        self.operator_frame.columnconfigure(2, weight=1)
        self.operator_rows: dict[str, tuple[ttk.Label, ttk.Label]] = {}
        for r, (key, title) in enumerate((("antispoof", "Anti-spoofing"), ("speaker", "Speaker verification"),
                                          ("final", "Final decision"), ("reason", "Reason"),
                                          ("info", "Record"))):
            ttk.Label(self.operator_frame, text=title, style="CardTitle.TLabel").grid(
                row=r, column=0, sticky=tk.NW, pady=2, padx=(0, 12))
            state = ttk.Label(self.operator_frame, text="", style="CardMuted.TLabel")
            state.grid(row=r, column=1, sticky=tk.NW, pady=2, padx=(0, 12))
            detail = ttk.Label(self.operator_frame, text="", style="CardText.TLabel", wraplength=470,
                               justify=tk.LEFT)
            detail.grid(row=r, column=2, sticky=tk.NW, pady=2)
            self.operator_rows[key] = (state, detail)
        self.operator_rows["antispoof"][1].configure(text="No attempt yet.")
        self.update_auth_buttons()
        return frame

    def refresh_auth_users(self) -> None:
        try:
            self.auth_user.configure(values=[u.user_id for u in self.ctl.users()])
        except Exception as exc:  # the user can still type a username
            logger.exception("Could not list users")
            self.auth_attempt_label.configure(text=f"Could not list users: {exc}")

    def update_auth_buttons(self) -> None:
        recording, has_audio = self.auth_recorder is not None, self.auth_audio is not None
        enabled = {
            "record": not recording and not self.busy,
            "stop": recording,
            "load": not recording and not self.busy,
            "play": has_audio and not recording,
        }
        for key, on in enabled.items():
            self.auth_buttons[key].state(["!disabled"] if on else ["disabled"])
        self.auth_button.state(["!disabled"] if has_audio and not recording and not self.busy else ["disabled"])

    def start_auth_recording(self) -> None:
        if self.busy or self.auth_recorder is not None:
            messagebox.showinfo("Please wait", "Another operation is still running.")
            return
        recorder = self.make_recorder(max_seconds=MAX_ATTEMPT_SECONDS)
        try:
            recorder.start()
        except MicrophoneError as exc:
            messagebox.showerror("Microphone", str(exc))
            return
        self.auth_recorder = recorder
        self.auth_audio = None
        self.auth_wave.clear("Recording...")
        self.auth_quality.configure(text="")
        self.status_var.set("Recording... speak now, then press Stop.")
        self.update_auth_buttons()
        self._auth_tick()

    def _auth_tick(self) -> None:
        recorder = self.auth_recorder
        if recorder is None:
            return
        elapsed = recorder.elapsed_seconds
        if elapsed >= MAX_ATTEMPT_SECONDS:
            self.stop_auth_recording()
            return
        self.auth_attempt_label.configure(text=f"Recording... {elapsed:.1f} s. Press Stop when you have finished.",
                                          style="BadText.TLabel")
        self.root.after(200, self._auth_tick)

    def stop_auth_recording(self) -> None:
        recorder, self.auth_recorder = self.auth_recorder, None
        if recorder is None:
            return
        audio = recorder.stop()
        sr = self.ctl.settings.sample_rate
        self.status_var.set("Ready.")
        if audio.size == 0:
            self.auth_audio = None
            self.auth_wave.clear("No audio was captured")
            self.auth_attempt_label.configure(text="No audio was captured. Please record again.",
                                              style="BadText.TLabel")
        else:
            self._set_auth_audio((audio, sr), f"recorded, {audio.size / sr:.1f} s")
        self.update_auth_buttons()

    def load_auth_file(self, path: str | None = None) -> None:
        if self.auth_recorder is not None:
            return
        path = path or filedialog.askopenfilename(title="Choose an audio file", filetypes=AUDIO_TYPES)
        if path:
            name = Path(path).name
            self.run(f"Loading {name}...", lambda: self.ctl.load_file(path),
                     lambda s: self._set_auth_audio(s, f"from file {name}, {s[0].size / s[1]:.1f} s"),
                     on_error=self.update_auth_buttons)
            self.update_auth_buttons()

    def _set_auth_audio(self, sample: tuple[np.ndarray, int], description: str) -> None:
        self.auth_audio = sample
        self.auth_attempt_label.configure(text=f"Voice sample ready ({description}).", style="OkText.TLabel")
        self.auth_wave.draw(*sample)
        self.auth_quality.configure(text="Audio quality: checking...", style="Muted.TLabel")
        self.update_auth_buttons()
        self._background(lambda: self.ctl.check_sample(*sample),
                         lambda report: self._show_auth_quality(sample, report))

    def _show_auth_quality(self, sample: tuple[np.ndarray, int], report: dict[str, Any] | Exception) -> None:
        if self.auth_audio is not sample:  # a newer recording replaced this one
            return
        if isinstance(report, Exception):
            self.auth_quality.configure(text=f"Audio quality: could not be checked ({report}).", style="BadText.TLabel")
        elif report.get("ok"):
            self.auth_quality.configure(text="Audio quality: " + quality_text(report), style="OkText.TLabel")
        else:
            self.auth_quality.configure(
                text="Audio quality: " + quality_text(report) + "\nPlease record again: the system will reject "
                     "this recording before any model is used.", style="BadText.TLabel")

    def _background(self, work: Callable[[], Any], done: Callable[[Any], None]) -> None:
        """Run a short read-only ``work`` off the Tk thread; ``done(result or exception)`` on the Tk thread.

        Unlike :meth:`run` it does not block other actions (used for quality feedback only).
        """
        def target() -> None:
            try:
                result: Any = work()
            except Exception as exc:  # shown, never swallowed
                logger.exception("Background check failed")
                result = exc
            self.tasks.put(lambda: done(result))

        threading.Thread(target=target, daemon=True).start()

    def play_auth_audio(self) -> None:
        if self.auth_audio is None:
            return
        try:
            play(*self.auth_audio)
        except MicrophoneError as exc:
            messagebox.showerror("Playback", str(exc))

    def authenticate_attempt(self) -> None:
        if self.auth_recorder is not None:
            messagebox.showwarning("Authentication", "Stop the recording first.")
            return
        if self.auth_audio is None:
            messagebox.showwarning("Authentication", "Record or load a voice sample first.")
            return
        user = self.auth_user.get().strip()  # read on the Tk thread
        if not user:
            messagebox.showwarning("Authentication", "Choose or type a username first.")
            return
        audio, sr = self.auth_audio
        # The decision is made (and logged) first; the diagnostic trace, if any, is added afterwards.
        if self.run(f"Authenticating {user}...", lambda: self.ctl.authenticate_with_trace(user, audio, sr),
                    self._authenticated, on_error=lambda: self._set_processing(False)):
            self._set_processing(True)

    def _set_processing(self, on: bool) -> None:
        if on:
            self.auth_progress.pack(side=tk.LEFT, padx=(12, 6))
            self.auth_progress_label.pack(side=tk.LEFT)
            self.auth_progress.start(12)
            self.auth_decision.configure(text="")
            self.auth_message.configure(text="Please wait...", style="Muted.TLabel")
            self.auth_explanation.configure(text="")
            self._show_trace(None)
        else:
            self.auth_progress.stop()
            self.auth_progress.pack_forget()
            self.auth_progress_label.pack_forget()
            if self.auth_message.cget("text") == "Please wait...":
                self.auth_message.configure(text="Authentication did not complete.", style="Muted.TLabel")
        self.update_auth_buttons()

    def _show_trace(self, trace: PipelineTrace | None) -> None:
        """Show (or hide) the DIAGNOSTIC ONLY card; it never touches the decision widgets."""
        self.last_trace = trace
        if trace is None:
            self.trace_frame.pack_forget()
            return
        for key, value in trace_rows(trace).items():
            self.trace_rows[key].configure(text=value)
        self.trace_frame.pack(anchor=tk.W, fill=tk.X, pady=(10, 0), before=self.operator_toggle)

    def _authenticated(self, outcome: AuthResult | tuple[AuthResult, PipelineTrace | None]) -> None:
        # AppController.authenticate_with_trace returns (result, trace); a bare AuthResult is also accepted.
        result, trace = outcome if isinstance(outcome, tuple) else (outcome, None)
        self.last_auth = result
        self.auth_audio = None  # each attempt needs a fresh sample
        self.auth_attempt_label.configure(text="Record or load a new voice sample for another attempt.",
                                          style="Muted.TLabel")
        try:
            shown = self.ctl.antispoof_display()
            score_name = shown.score_name
            note = " (UNCALIBRATED)" if "UNCALIBRATED" in shown.threshold_text else ""
        except Exception:  # labels only; the decision display never depends on this
            logger.exception("Could not read the anti-spoofing backend label")
            score_name, note = "score", ""
        view = auth_view(result, score_name, note)
        self.auth_decision.configure(text=view.headline, style="BigGood.TLabel" if view.granted else "BigBad.TLabel")
        self.auth_message.configure(text=view.message, style="Muted.TLabel")
        self._set_processing(False)
        self.auth_explanation.configure(text=view.explanation,
                                        style="OkText.TLabel" if view.granted else "WarnText.TLabel")
        self._show_trace(trace)
        rows = self.operator_rows

        def put(key: str, state: str, detail: str) -> None:
            style = ("Ready.TLabel" if state in GOOD_STATES
                     else "CardMuted.TLabel" if state in (NOT_SCORED, "") else "NotReady.TLabel")
            rows[key][0].configure(text=state, style=style)
            rows[key][1].configure(text=detail)

        put("antispoof", view.antispoof, view.antispoof_detail)
        put("speaker", view.speaker, view.speaker_detail)
        put("final", view.final, f"Engine decision: {result.decision}")
        put("reason", "", result.reason)
        logged = f"logged as entry #{result.log_id}" if result.log_id is not None else "NOT logged"
        put("info", "", f"user {result.claimed_user_id}; processing {result.processing_ms:.0f} ms; {logged}")

    def _toggle_operator(self) -> None:
        if self.operator_var.get():
            self.operator_frame.pack(anchor=tk.W, fill=tk.X)
        else:
            self.operator_frame.pack_forget()

    # ------------------------------------------------ anti-spoof diagnostic
    def _build_diagnostic(self) -> ttk.Frame:
        frame = self._page("Anti-spoofing test",
                           "Run the LFCC-GMM anti-spoofing model on one recording and see its score.")
        ttk.Label(frame, text=DIAGNOSTIC_NOTE + " The LLR threshold is UNCALIBRATED, so the label is "
                  "experimental, not a validated detection result.", style="WarnText.TLabel", wraplength=720,
                  justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 8))
        self.diag_info = ttk.Label(frame, text="", style="Muted.TLabel", wraplength=720, justify=tk.LEFT)
        self.diag_info.pack(anchor=tk.W)

        ttk.Label(frame, text="1. Recording", style="Section.TLabel").pack(anchor=tk.W, pady=(14, 4))
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W)
        self.diag_buttons = {
            "record": ttk.Button(row, text=f"Record {self.ctl.settings.record_seconds:g} s", width=12,
                                 command=self.record_diagnostic),
            "load": ttk.Button(row, text="Load file", width=10, command=self.load_diagnostic_file),
            "play": ttk.Button(row, text="Play", width=7, command=self.play_diagnostic),
        }
        for button in self.diag_buttons.values():
            button.pack(side=tk.LEFT, padx=(0, 6))
        self.diag_sample_label = ttk.Label(frame, text="No recording yet.", style="Muted.TLabel")
        self.diag_sample_label.pack(anchor=tk.W, pady=(6, 0))
        self.diag_wave = WaveformView(frame, lambda: self.colors)
        self.diag_wave.pack(anchor=tk.W, pady=(6, 0))

        ttk.Label(frame, text="2. Test", style="Section.TLabel").pack(anchor=tk.W, pady=(14, 4))
        self.diag_run_button = ttk.Button(frame, text="Run anti-spoofing test", style="Accent.TButton",
                                          command=self.run_diagnostic_test)
        self.diag_run_button.pack(anchor=tk.W)
        self.diag_headline = ttk.Label(frame, text="", style="BigBad.TLabel")
        self.diag_headline.pack(anchor=tk.W, pady=(12, 0))
        self.diag_frame = ttk.Frame(frame, style="Card.TFrame", padding=12)
        self.diag_frame.pack(anchor=tk.W, fill=tk.X, pady=(6, 0))
        self.diag_frame.columnconfigure(1, weight=1)
        self.diag_rows: dict[str, ttk.Label] = {}
        for r, (key, title) in enumerate(DIAGNOSTIC_ROWS):
            ttk.Label(self.diag_frame, text=title, style="CardTitle.TLabel").grid(
                row=r, column=0, sticky=tk.NW, pady=2, padx=(0, 12))
            value = ttk.Label(self.diag_frame, text="", style="CardText.TLabel", wraplength=560, justify=tk.LEFT)
            value.grid(row=r, column=1, sticky=tk.NW, pady=2)
            self.diag_rows[key] = value
        self.diag_rows["llr"].configure(text="No test yet.")
        self.refresh_diagnostic_info()
        self.update_diag_buttons()
        return frame

    def refresh_diagnostic_info(self) -> None:
        """Which model and threshold the test uses, and the formal readiness (read only)."""
        try:
            shown = self.ctl.antispoof_display()
            status = self.ctl.status()[0]
            if shown.backend != "lfcc_gmm":
                text = (f"Active anti-spoofing backend: {shown.label}. The test needs the LFCC-GMM backend "
                        "(selected in artifacts/antispoof_backend.json); it cannot run now.")
            else:
                text = (f"Model: {shown.label}. Threshold: {shown.threshold_text}. Formal readiness: "
                        f"{'READY' if status.ready else 'NOT READY'} (authentication stays denied while "
                        "anti-spoofing is NOT READY).")
        except Exception as exc:  # show the problem, never a made-up value
            logger.exception("Could not read the anti-spoofing backend")
            text = f"Anti-spoofing backend unavailable: {exc}"
        self.diag_info.configure(text=text)

    def update_diag_buttons(self) -> None:
        idle = not self.busy and self.auth_recorder is None
        has = self.diag_audio is not None
        for key, on in (("record", idle), ("load", idle), ("play", has)):
            self.diag_buttons[key].state(["!disabled"] if on else ["disabled"])
        self.diag_run_button.state(["!disabled"] if has and idle else ["disabled"])

    def _set_diag_audio(self, sample: tuple[np.ndarray, int], source: str, description: str) -> None:
        self.diag_audio, self.diag_source = sample, source
        self.diag_sample_label.configure(text=f"Recording ready ({description}).", style="OkText.TLabel")
        self.diag_wave.draw(*sample)
        self.update_diag_buttons()

    def record_diagnostic(self) -> None:
        seconds, sr = self.ctl.settings.record_seconds, self.ctl.settings.sample_rate
        recorder = self.make_recorder()
        if self.run(f"Recording {seconds:g} s for the anti-spoofing test... speak now.",
                    lambda: (recorder.record(seconds), sr),
                    lambda s: self._set_diag_audio(s, "microphone recording",
                                                   f"microphone, {s[0].size / s[1]:.1f} s"),
                    on_error=self.update_diag_buttons):
            self.update_diag_buttons()

    def load_diagnostic_file(self, path: str | None = None) -> None:
        path = path or filedialog.askopenfilename(title="Choose an audio file", filetypes=AUDIO_TYPES)
        if not path:
            return
        name = Path(path).name
        if self.run(f"Loading {name}...", lambda: self.ctl.load_diagnostic_file(path),
                    lambda s: self._set_diag_audio(s, name, f"file {name}, {s[0].size / s[1]:.1f} s"),
                    on_error=self.update_diag_buttons):
            self.update_diag_buttons()

    def play_diagnostic(self) -> None:
        if self.diag_audio is None:
            return
        try:
            play(*self.diag_audio)
        except MicrophoneError as exc:
            messagebox.showerror("Playback", str(exc))

    def run_diagnostic_test(self) -> None:
        if self.diag_audio is None:
            messagebox.showwarning("Anti-spoofing test", "Record or load a recording first.")
            return
        (audio, sr), source = self.diag_audio, self.diag_source
        if self.run("Running the anti-spoofing test...", lambda: self.ctl.antispoof_diagnostic(audio, sr, source),
                    self._diagnosed, on_error=self.update_diag_buttons):
            self.diag_headline.configure(text="")
            self.update_diag_buttons()

    def _diagnosed(self, result: DiagnosticResult) -> None:
        self.last_diagnostic = result
        text, good = diagnostic_headline(result)
        self.diag_headline.configure(text=text, style="BigGood.TLabel" if good else "BigBad.TLabel")
        for key, value in diagnostic_rows(result).items():
            self.diag_rows[key].configure(text=value)
        self.update_diag_buttons()

    # -------------------------------------------------- speaker diagnostic
    def _build_speaker_test(self) -> ttk.Frame:
        frame = self._page("Speaker verification test",
                           "Compare one recording with an enrolled user's voice template and see the score.")
        if self.ctl.models.ecapa_active():
            warning = (f" Method: ECAPA-TDNN (experimental). The threshold {self.ctl.models.speaker_threshold_text()} "
                       "comes from a small LibriSpeech experiment and is NOT validated, so MATCH does not prove "
                       "identity.")
        else:
            warning = (f" The threshold {self.ctl.settings.speaker_threshold:g} is UNCALIBRATED (in development "
                       "experiments it accepted almost every impostor), so MATCH does not prove identity.")
        ttk.Label(frame, text=SPEAKER_NOTE + warning, style="WarnText.TLabel", wraplength=720,
                  justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(frame, text="1. Enrolled user", style="Section.TLabel").pack(anchor=tk.W, pady=(6, 4))
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W)
        self.spk_user = ttk.Combobox(row, state="readonly", width=32)
        self.spk_user.pack(side=tk.LEFT)
        self.spk_user.bind("<<ComboboxSelected>>", lambda _e: self.update_spk_buttons())
        self.spk_user_info = ttk.Label(row, text="", style="Muted.TLabel")
        self.spk_user_info.pack(side=tk.LEFT, padx=10)

        ttk.Label(frame, text="2. Test recording", style="Section.TLabel").pack(anchor=tk.W, pady=(14, 4))
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W)
        self.spk_buttons = {
            "record": ttk.Button(row, text=f"Record {self.ctl.settings.record_seconds:g} s", width=12,
                                 command=self.record_speaker_sample),
            "load": ttk.Button(row, text="Load file", width=10, command=self.load_speaker_file),
            "play": ttk.Button(row, text="Play", width=7, command=self.play_speaker_sample),
        }
        for button in self.spk_buttons.values():
            button.pack(side=tk.LEFT, padx=(0, 6))
        self.spk_sample_label = ttk.Label(frame, text="No recording yet.", style="Muted.TLabel")
        self.spk_sample_label.pack(anchor=tk.W, pady=(6, 0))
        self.spk_wave = WaveformView(frame, lambda: self.colors)
        self.spk_wave.pack(anchor=tk.W, pady=(6, 0))

        ttk.Label(frame, text="3. Test", style="Section.TLabel").pack(anchor=tk.W, pady=(14, 4))
        self.spk_run_button = ttk.Button(frame, text="Run speaker test", style="Accent.TButton",
                                         command=self.run_speaker_test)
        self.spk_run_button.pack(anchor=tk.W)
        self.spk_headline = ttk.Label(frame, text="", style="BigBad.TLabel")
        self.spk_headline.pack(anchor=tk.W, pady=(12, 0))
        card = ttk.Frame(frame, style="Card.TFrame", padding=12)
        card.pack(anchor=tk.W, fill=tk.X, pady=(6, 0))
        card.columnconfigure(1, weight=1)
        self.spk_rows: dict[str, ttk.Label] = {}
        for r, (key, title) in enumerate(SPEAKER_ROWS):
            ttk.Label(card, text=title, style="CardTitle.TLabel").grid(row=r, column=0, sticky=tk.NW, pady=2,
                                                                       padx=(0, 12))
            value = ttk.Label(card, text="", style="CardText.TLabel", wraplength=560, justify=tk.LEFT)
            value.grid(row=r, column=1, sticky=tk.NW, pady=2)
            self.spk_rows[key] = value
        self.spk_rows["score"].configure(text="No test yet.")
        self.refresh_speaker_users()
        self.update_spk_buttons()
        return frame

    def refresh_speaker_users(self) -> None:
        try:
            users = self.ctl.enrolled_user_ids()
        except Exception as exc:  # show it; never invent users
            logger.exception("Could not list enrolled users")
            users = []
            self.spk_user_info.configure(text=f"Could not list users: {exc}")
        else:
            self.spk_user_info.configure(text="" if users else "No enrolled users yet: enroll a user first.")
        self.spk_user.configure(values=users)
        if self.spk_user.get() not in users:
            self.spk_user.set(users[0] if users else "")

    def update_spk_buttons(self) -> None:
        idle = not self.busy and self.auth_recorder is None
        has = self.spk_audio is not None
        for key, on in (("record", idle), ("load", idle), ("play", has)):
            self.spk_buttons[key].state(["!disabled"] if on else ["disabled"])
        ready = has and idle and bool(self.spk_user.get())
        self.spk_run_button.state(["!disabled"] if ready else ["disabled"])

    def _set_spk_audio(self, sample: tuple[np.ndarray, int], source: str, description: str) -> None:
        self.spk_audio, self.spk_source = sample, source
        self.spk_sample_label.configure(text=f"Recording ready ({description}).", style="OkText.TLabel")
        self.spk_wave.draw(*sample)
        self.update_spk_buttons()

    def record_speaker_sample(self) -> None:
        seconds, sr = self.ctl.settings.record_seconds, self.ctl.settings.sample_rate
        recorder = self.make_recorder()
        if self.run(f"Recording {seconds:g} s for the speaker test... speak now.",
                    lambda: (recorder.record(seconds), sr),
                    lambda s: self._set_spk_audio(s, "microphone recording", f"microphone, {s[0].size / s[1]:.1f} s"),
                    on_error=self.update_spk_buttons):
            self.update_spk_buttons()

    def load_speaker_file(self, path: str | None = None) -> None:
        path = path or filedialog.askopenfilename(title="Choose an audio file", filetypes=AUDIO_TYPES)
        if not path:
            return
        name = Path(path).name
        if self.run(f"Loading {name}...", lambda: self.ctl.load_diagnostic_file(path),
                    lambda s: self._set_spk_audio(s, name, f"file {name}, {s[0].size / s[1]:.1f} s"),
                    on_error=self.update_spk_buttons):
            self.update_spk_buttons()

    def play_speaker_sample(self) -> None:
        if self.spk_audio is None:
            return
        try:
            play(*self.spk_audio)
        except MicrophoneError as exc:
            messagebox.showerror("Playback", str(exc))

    def run_speaker_test(self) -> None:
        user = self.spk_user.get().strip()  # read on the Tk thread
        if not user:
            messagebox.showwarning("Speaker test", "Choose an enrolled user first.")
            return
        if self.spk_audio is None:
            messagebox.showwarning("Speaker test", "Record or load a recording first.")
            return
        (audio, sr), source = self.spk_audio, self.spk_source
        if self.run(f"Comparing the recording with {user}...",
                    lambda: self.ctl.speaker_diagnostic(user, audio, sr, source), self._speaker_tested,
                    on_error=self.update_spk_buttons):
            self.spk_headline.configure(text="")
            self.update_spk_buttons()

    def _speaker_tested(self, result: SpeakerDiagnosticResult) -> None:
        self.last_speaker = result
        text, good = speaker_headline(result)
        self.spk_headline.configure(text=text, style="BigGood.TLabel" if good else "BigBad.TLabel")
        for key, value in speaker_rows(result).items():
            self.spk_rows[key].configure(text=value)
        self.update_spk_buttons()

    # ---------------------------------------------------- users and history
    def _build_records(self) -> ttk.Frame:
        frame = self._page("Users & History", "Registered users and logged authentication attempts (read-only).")
        ttk.Button(frame, text="Refresh", command=self.refresh_records).place(relx=1.0, y=0, anchor=tk.NE)

        head = ttk.Frame(frame, style="Main.TFrame")
        head.pack(fill=tk.X)
        ttk.Label(head, text="Users", style="Section.TLabel").pack(side=tk.LEFT)
        self.users_count = ttk.Label(head, text="", style="Muted.TLabel")
        self.users_count.pack(side=tk.LEFT, padx=10)
        self.users_message = ttk.Label(frame, text="", style="Muted.TLabel")
        users = ttk.Frame(frame, style="Main.TFrame")
        users.pack(fill=tk.X)
        self.users_tree = _tree(users, (("user", "Username", 120), ("name", "Display name", 130),
                                        ("created", "Registered", 185), ("enrolled", "Enrollment", 100),
                                        ("screening", "Anti-spoofing screening", 175)), height=5)

        head = ttk.Frame(frame, style="Main.TFrame")
        head.pack(fill=tk.X, pady=(16, 4))
        ttk.Label(head, text="Authentication history", style="Section.TLabel").pack(side=tk.LEFT)
        self.history_count = ttk.Label(head, text="", style="Muted.TLabel")
        self.history_count.pack(side=tk.LEFT, padx=10)
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W, pady=(0, 4))
        ttk.Label(row, text="Username").pack(side=tk.LEFT)
        self.history_filter = ttk.Combobox(row, width=28, values=[ALL_USERS])
        self.history_filter.set(ALL_USERS)
        self.history_filter.pack(side=tk.LEFT, padx=8)
        self.history_filter.bind("<<ComboboxSelected>>", lambda _e: self.refresh_history())
        self.history_filter.bind("<Return>", lambda _e: self.refresh_history())
        ttk.Button(row, text="Apply filter", command=self.refresh_history).pack(side=tk.LEFT)
        ttk.Button(row, text="Show all", command=self.show_all_history).pack(side=tk.LEFT, padx=6)
        self.history_message = ttk.Label(frame, text="", style="Muted.TLabel")
        history = ttk.Frame(frame, style="Main.TFrame")
        history.pack(fill=tk.BOTH, expand=True)
        self.history_tree = _tree(history, (("timestamp", "Date and time", 175), ("user", "Username", 100),
                                            ("decision", "Decision", 200), ("reason", "Reason", 900)),
                                  height=8, horizontal_scroll=True)
        return frame

    @staticmethod
    def _show_message(label: ttk.Label, tree: ttk.Treeview, text: str, style: str = "Muted.TLabel") -> None:
        """Show ``text`` above the table (empty state or error), or hide the label when text is empty."""
        if text:
            label.configure(text=text, style=style)
            label.pack(anchor=tk.W, before=tree.master)
        else:
            label.pack_forget()

    def history_user(self) -> str | None:
        value = self.history_filter.get().strip()
        return None if value in ("", ALL_USERS) else value

    def refresh_records(self) -> None:
        """Re-read users and history (read-only); errors are shown, never raised."""
        self.users_tree.delete(*self.users_tree.get_children())
        try:
            rows = user_rows(self.ctl)
        except Exception as exc:
            logger.exception("Could not read users")
            self.users_count.configure(text="")
            self._show_message(self.users_message, self.users_tree, f"Could not read users: {exc}", "BadText.TLabel")
            rows = None
        if rows is not None:
            for row in rows:
                self.users_tree.insert("", tk.END, values=row)
            self.users_count.configure(text=f"{len(rows)} registered")
            self._show_message(self.users_message, self.users_tree, "" if rows else "No registered users yet.")
            self.history_filter.configure(values=[ALL_USERS] + [r[0] for r in rows])
        self.refresh_history()

    def show_all_history(self) -> None:
        self.history_filter.set(ALL_USERS)
        self.refresh_history()

    def refresh_history(self) -> None:
        self.history_tree.delete(*self.history_tree.get_children())
        user = self.history_user()
        try:
            rows = self.ctl.auth_logs(user_id=user, limit=HISTORY_LIMIT)
        except Exception as exc:
            logger.exception("Could not read the authentication history")
            self.history_count.configure(text="")
            self._show_message(self.history_message, self.history_tree,
                               f"Could not read the authentication history: {exc}", "BadText.TLabel")
            return
        for r in rows:
            self.history_tree.insert("", tk.END, values=(r["timestamp"], r["claimed_user_id"], r["decision"],
                                                         r["reason"]))
        scope = f" for '{user}'" if user else ""
        limit = f" (newest {HISTORY_LIMIT})" if len(rows) >= HISTORY_LIMIT else ""
        self.history_count.configure(text=f"{len(rows)} attempt(s){scope}, newest first{limit}")
        self._show_message(self.history_message, self.history_tree,
                           "" if rows else f"No authentication attempts recorded{scope}.")

    # ------------------------------------------------------------- settings
    def _build_settings(self) -> ttk.Frame:
        frame = self._page("Settings", "These choices apply to this session only; nothing is saved.")

        ttk.Label(frame, text="Appearance", style="Section.TLabel").pack(anchor=tk.W, pady=(0, 4))
        self.theme_var = tk.StringVar(value=self.theme)
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W)
        self.theme_buttons: dict[str, ttk.Radiobutton] = {}
        for name, title in (("light", "Light"), ("dark", "Dark")):
            button = ttk.Radiobutton(row, text=title, value=name, variable=self.theme_var,
                                     command=lambda n=name: self.set_theme(n))
            button.pack(side=tk.LEFT, padx=(0, 16))
            self.theme_buttons[name] = button

        ttk.Label(frame, text="Microphone", style="Section.TLabel").pack(anchor=tk.W, pady=(20, 4))
        row = ttk.Frame(frame, style="Main.TFrame")
        row.pack(anchor=tk.W, fill=tk.X)
        self.device_box = ttk.Combobox(row, state="readonly", width=60)
        self.device_box.pack(side=tk.LEFT)
        self.device_box.bind("<<ComboboxSelected>>", lambda _e: self.on_device_selected())
        ttk.Button(row, text="Refresh list", command=self.refresh_devices).pack(side=tk.LEFT, padx=8)
        self.device_info = ttk.Label(frame, text="", style="Muted.TLabel", wraplength=700, justify=tk.LEFT)
        self.device_info.pack(anchor=tk.W, pady=(6, 0))
        self.device_options: list[tuple[str, int | None]] = []

        ttk.Label(frame, text="Decision settings (read-only)", style="Section.TLabel").pack(
            anchor=tk.W, pady=(20, 4))
        s = self.ctl.settings
        try:
            shown = self.ctl.antispoof_display()
            backend, threshold = shown.label, shown.threshold_text
        except Exception as exc:  # show the problem, never a made-up value
            backend, threshold = f"unavailable ({exc})", "n/a"
        ttk.Label(frame, style="Muted.TLabel", justify=tk.LEFT, text=(
            f"Anti-spoofing backend: {backend}\n"
            f"Anti-spoofing threshold: {threshold}\n"
            f"Speaker verification threshold: {self.ctl.models.speaker_threshold_text()}"
            + (" - ECAPA-TDNN, set in artifacts\\speaker_ecapa.json\n" if self.ctl.models.ecapa_active() else "\n") +
            f"Recording length: {s.record_seconds:g} s at {s.sample_rate} Hz; "
            f"enrollment samples: {s.enrollment_samples}\n"
            "Thresholds come from the database (CNN, speaker) or the anti-spoofing backend file "
            "(LFCC-GMM) and cannot be changed here.")).pack(anchor=tk.W)
        self.refresh_devices()
        return frame

    def refresh_devices(self) -> None:
        """List input devices; keep the current choice if it still exists, else use the default."""
        options: list[tuple[str, int | None]] = [(DEFAULT_DEVICE, None)]
        problem = ""
        try:
            options += [(device_label(d), int(d["index"])) for d in list_input_devices()]
        except MicrophoneError as exc:
            problem = str(exc)
        self.device_options = options
        self.device_box.configure(values=[label for label, _ in options])
        indices = [index for _, index in options]
        if self.mic_device not in indices:
            self.mic_device = None
        self.device_box.current(indices.index(self.mic_device))
        if problem:
            self.device_info.configure(text=f"Audio subsystem problem: {problem} "
                                            "Loading audio files still works.")
        elif len(options) == 1:
            self.device_info.configure(text="No microphone found. Loading audio files still works.")
        else:
            self._describe_device()

    def on_device_selected(self) -> None:
        index = self.device_box.current()
        if 0 <= index < len(self.device_options):
            self.mic_device = self.device_options[index][1]
        self._describe_device()

    def _describe_device(self) -> None:
        label = next(lbl for lbl, idx in self.device_options if idx == self.mic_device)
        self.device_info.configure(text=f"Recordings will use: {label}")

    # ------------------------------------------------------------- recording
    def make_recorder(self, max_seconds: float | None = None) -> AudioRecorder:
        """The existing recorder, on the microphone chosen in Settings."""
        if max_seconds is None:
            return AudioRecorder(self.ctl.settings.sample_rate, device=self.mic_device)
        return AudioRecorder(self.ctl.settings.sample_rate, max_seconds=max_seconds, device=self.mic_device)

    def record(self, label: str, done: Callable[[tuple[np.ndarray, int]], None]) -> None:
        seconds, sr = self.ctl.settings.record_seconds, self.ctl.settings.sample_rate
        recorder = self.make_recorder()
        self.run(f"Recording {seconds:.0f} s for {label}... speak now.",
                 lambda: (recorder.record(seconds), sr), done)

    # ------------------------------------------------------- background work
    # Same pattern as MainWindow.run: one task at a time, Tk touched only on the main thread.
    def run(self, label: str, work: Callable[[], Any], done: Callable[[Any], None],
            on_error: Callable[[], None] | None = None) -> bool:
        """Run ``work`` in a thread, then ``done(result)`` (or ``on_error()``) on the Tk thread.

        Returns False, without running anything, while another task or a live recording is running.
        """
        if self.busy or self.auth_recorder is not None:
            messagebox.showinfo("Please wait", "Another operation is still running.")
            return False
        self.busy = True
        self.status_var.set(label)

        def target() -> None:
            try:
                result = work()
                self.tasks.put(lambda: self._finish(done, result, None, on_error))
            except Exception as exc:  # shown to the user, never swallowed
                logger.exception("VoiceID task failed")
                self.tasks.put(lambda exc=exc: self._finish(done, None, exc, on_error))

        threading.Thread(target=target, daemon=True).start()
        return True

    def _finish(self, done: Callable[[Any], None], result: Any, error: Exception | None,
                on_error: Callable[[], None] | None = None) -> None:
        self.busy = False
        if error is not None:
            self.status_var.set("Error.")
            messagebox.showerror("Error", str(error))
            if on_error is not None:
                on_error()
            return
        self.status_var.set("Ready.")
        done(result)

    def _drain(self) -> None:
        while True:
            try:
                self.tasks.get_nowait()()
            except queue.Empty:
                break
        self.root.after(100, self._drain)


def run_voiceid(controller: AppController | None = None) -> int:
    root = tk.Tk()
    ctl = controller or AppController()
    VoiceIDWindow(root, ctl)
    ctl.warm_up_speaker_async()  # ECAPA model loads in the background; the window is usable at once
    try:
        root.mainloop()
    finally:
        ctl.close()
    return 0
