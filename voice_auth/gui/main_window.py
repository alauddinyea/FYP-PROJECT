"""Tkinter desktop window for the Voice Biometric Authentication System.

The window only collects input and displays results. All work goes through
:class:`~voice_auth.gui.controller.AppController`, i.e. the existing
enrollment and fail-closed authentication services. Slow work (recording,
model loading, scoring) runs in a background thread; results are passed back
to the Tk main loop through a queue, so the window never freezes and Tk is
only touched from the main thread.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import tkinter as tk
from collections.abc import Callable
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np

from voice_auth import __version__
from voice_auth.audio.recorder import AudioRecorder, play
from voice_auth.authentication.authentication_service import AuthResult
from voice_auth.gui.controller import AppController

logger = logging.getLogger(__name__)

AUDIO_TYPES = [("Audio files", "*.wav *.flac *.ogg"), ("All files", "*.*")]
QUALITY_KEYS = (("duration_s", "duration", "s"), ("speech_s", "speech", "s"),
                ("level_dbfs", "level", "dBFS"), ("snr_db", "SNR", "dB"))
GREEN, RED, GREY = "#1b7f3b", "#b3261e", "#555555"
REASON_COLUMN_WIDTH = 900
# Words that introduce a developer command in readiness messages, e.g. "; run python -m ...".
_HINT_LEAD = re.compile(r"(?:[;,:]?\s*(?:re-run|run|train it with:?|evaluate on held-out data:?))?\s*$",
                        re.IGNORECASE)


def status_text(message: str) -> str:
    """A readiness message without its command-line hint (display only; the
    message itself, from ``ModelManager``, is unchanged)."""
    if "python -m" not in message:
        return message
    text = _HINT_LEAD.sub("", message.split("python -m", 1)[0]).rstrip(" ;,:")
    return text if not text or text.endswith(".") else text + "."


def quality_text(report: dict[str, Any]) -> str:
    """One-line quality summary plus any errors and warnings."""
    parts = []
    for key, label, unit in QUALITY_KEYS:
        value = report.get(key)
        if value is not None:
            parts.append(f"{label} {value:.1f} {unit}" if isinstance(value, float) else f"{label} {value} {unit}")
    lines = [("OK: " if report.get("ok") else "REJECTED: ") + ", ".join(parts)]
    lines += [f"  error: {e}" for e in report.get("errors", [])]
    lines += [f"  warning: {w}" for w in report.get("warnings", [])]
    return "\n".join(lines)


def result_details(result: AuthResult) -> str:
    """Developer view of an authentication result (decision, reason, scores, timings)."""
    lines = [f"Decision: {result.decision}", f"Reason: {result.reason}"]
    for name, score, threshold, passed in (
        ("Anti-spoofing", result.antispoof_score, result.antispoof_threshold, result.antispoof_passed),
        ("Speaker", result.speaker_score, result.speaker_threshold, result.speaker_passed),
    ):
        if score is None:
            lines.append(f"{name}: not scored")
        else:
            lines.append(f"{name}: score {score:.4f}, threshold {threshold}, passed {passed}")
    if result.timings_ms:
        lines.append("Time: " + ", ".join(f"{k} {v:.1f} ms" for k, v in result.timings_ms.items()))
    if result.log_id is not None:
        lines.append(f"Logged as entry #{result.log_id}")
    return "\n".join(lines)


class MainWindow:
    def __init__(self, root: tk.Tk, controller: AppController) -> None:
        self.root = root
        self.ctl = controller
        self.tasks: queue.Queue[Callable[[], None]] = queue.Queue()
        self.busy = False
        self.enroll_samples: list[tuple[np.ndarray, int] | None] = [None] * controller.settings.enrollment_samples
        self.verify_audio: tuple[np.ndarray, int] | None = None

        root.title(f"Voice Biometric Authentication System v{__version__} (FYP prototype)")
        root.geometry("900x640")
        root.minsize(780, 560)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(root, text=f"Data folder: {controller.home}", foreground=GREY).pack(
            side=tk.TOP, anchor=tk.W, padx=8, pady=(6, 0))
        notebook = ttk.Notebook(root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)
        ttk.Label(root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(
            side=tk.BOTTOM, fill=tk.X)

        self._build_status(notebook)
        self._build_enroll(notebook)
        self._build_verify(notebook)
        self._build_records(notebook)
        self.refresh_status()
        self.refresh_records()
        root.after(100, self._drain)

    # ------------------------------------------------------- background work
    def run(self, label: str, work: Callable[[], Any], done: Callable[[Any], None]) -> None:
        """Run ``work`` in a thread, then ``done(result)`` on the Tk thread."""
        if self.busy:
            messagebox.showinfo("Please wait", "Another operation is still running.")
            return
        self.busy = True
        self.status_var.set(label)

        def target() -> None:
            try:
                result = work()
                self.tasks.put(lambda: self._finish(done, result, None))
            except Exception as exc:  # shown to the user, never swallowed
                logger.exception("GUI task failed")
                self.tasks.put(lambda exc=exc: self._finish(done, None, exc))

        threading.Thread(target=target, daemon=True).start()

    def _finish(self, done: Callable[[Any], None], result: Any, error: Exception | None) -> None:
        self.busy = False
        if error is not None:
            self.status_var.set("Error.")
            messagebox.showerror("Error", str(error))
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

    def record(self, label: str, done: Callable[[tuple[np.ndarray, int]], None]) -> None:
        seconds = self.ctl.settings.record_seconds
        sr = self.ctl.settings.sample_rate
        self.run(f"Recording {seconds:.0f} s for {label}... speak now.",
                 lambda: (AudioRecorder(sr).record(seconds), sr), done)

    def choose_file(self, done: Callable[[tuple[np.ndarray, int]], None]) -> None:
        path = filedialog.askopenfilename(title="Choose an audio file", filetypes=AUDIO_TYPES)
        if path:
            self.run(f"Loading {path}...", lambda: self.ctl.load_file(path), done)

    # ---------------------------------------------------------------- status
    def _build_status(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=12)
        notebook.add(frame, text="System status")
        ttk.Label(frame, text="Model readiness (fail-closed: access is only possible when both are READY)",
                  font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        self.status_rows = ttk.Frame(frame)
        self.status_rows.pack(fill=tk.X, pady=8)
        ttk.Button(frame, text="Refresh", command=self.refresh_status).pack(anchor=tk.W)

    def refresh_status(self) -> None:
        for child in self.status_rows.winfo_children():
            child.destroy()
        for row, check in enumerate(self.ctl.status()):
            state = "READY" if check.ready else "NOT READY"
            ttk.Label(self.status_rows, text=check.title, font=("Segoe UI", 10, "bold")).grid(
                row=2 * row, column=0, sticky=tk.W, pady=(8, 0))
            tk.Label(self.status_rows, text=state, fg=GREEN if check.ready else RED,
                     font=("Segoe UI", 10, "bold")).grid(row=2 * row, column=1, sticky=tk.W, padx=12, pady=(8, 0))
            ttk.Label(self.status_rows, text=f"threshold {check.threshold}").grid(
                row=2 * row, column=2, sticky=tk.W, pady=(8, 0))
            ttk.Label(self.status_rows, text=status_text(check.message), wraplength=820, foreground=GREY).grid(
                row=2 * row + 1, column=0, columnspan=3, sticky=tk.W)

    # ---------------------------------------------------------------- enroll
    def _build_enroll(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=12)
        notebook.add(frame, text="Register & enroll")
        form = ttk.Frame(frame)
        form.pack(fill=tk.X)
        ttk.Label(form, text="User ID").grid(row=0, column=0, sticky=tk.W)
        self.enroll_user = ttk.Entry(form, width=32)
        self.enroll_user.grid(row=0, column=1, sticky=tk.W, padx=6)
        ttk.Label(form, text="3-32 characters: letters, digits, _ . -", foreground=GREY).grid(
            row=0, column=2, sticky=tk.W)
        ttk.Label(form, text="Display name").grid(row=1, column=0, sticky=tk.W, pady=4)
        self.enroll_name = ttk.Entry(form, width=32)
        self.enroll_name.grid(row=1, column=1, sticky=tk.W, padx=6)
        self.enroll_replace = tk.BooleanVar(value=False)
        ttk.Checkbutton(form, text="Re-enroll an existing user", variable=self.enroll_replace).grid(
            row=1, column=2, sticky=tk.W)

        samples = ttk.LabelFrame(frame, text=f"Recordings ({self.ctl.settings.record_seconds:.0f} s each)",
                                 padding=8)
        samples.pack(fill=tk.X, pady=8)
        self.sample_labels: list[ttk.Label] = []
        for i in range(len(self.enroll_samples)):
            ttk.Label(samples, text=f"Sample {i + 1}").grid(row=i, column=0, sticky=tk.NW, pady=3)
            ttk.Button(samples, text="Record", command=lambda i=i: self.record_sample(i)).grid(
                row=i, column=1, sticky=tk.NW, padx=3)
            ttk.Button(samples, text="Load file", command=lambda i=i: self.load_sample(i)).grid(
                row=i, column=2, sticky=tk.NW, padx=3)
            ttk.Button(samples, text="Play", command=lambda i=i: self.play_sample(i)).grid(
                row=i, column=3, sticky=tk.NW, padx=3)
            label = ttk.Label(samples, text="not recorded", foreground=GREY, wraplength=560, justify=tk.LEFT)
            label.grid(row=i, column=4, sticky=tk.W, padx=6)
            self.sample_labels.append(label)

        buttons = ttk.Frame(frame)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="Enroll", command=self.enroll).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Clear", command=self.clear_enroll).pack(side=tk.LEFT, padx=6)
        self.enroll_result = tk.Text(frame, height=9, wrap=tk.WORD, state=tk.DISABLED)
        self.enroll_result.pack(fill=tk.BOTH, expand=True, pady=8)

    def _set_sample(self, index: int, sample: tuple[np.ndarray, int]) -> None:
        self.enroll_samples[index] = sample
        report = self.ctl.check_sample(*sample)
        self.sample_labels[index].configure(text=quality_text(report), foreground=GREEN if report.get("ok") else RED)

    def record_sample(self, index: int) -> None:
        self.record(f"sample {index + 1}", lambda s: self._set_sample(index, s))

    def load_sample(self, index: int) -> None:
        self.choose_file(lambda s: self._set_sample(index, s))

    def play_sample(self, index: int) -> None:
        sample = self.enroll_samples[index]
        if sample is not None:
            play(*sample)

    def clear_enroll(self) -> None:
        self.enroll_samples = [None] * len(self.enroll_samples)
        for label in self.sample_labels:
            label.configure(text="not recorded", foreground=GREY)
        _set_text(self.enroll_result, "")

    def enroll(self) -> None:
        if any(s is None for s in self.enroll_samples):
            messagebox.showwarning("Enrollment", f"Record or load all {len(self.enroll_samples)} samples first.")
            return
        # Read every Tk value here, on the main thread; the worker must not touch Tk.
        user, name = self.enroll_user.get().strip(), self.enroll_name.get().strip()
        replace = self.enroll_replace.get()
        samples = [s for s in self.enroll_samples if s is not None]
        self.run(f"Enrolling {user}...",
                 lambda: self.ctl.enroll(user, name, samples, replace), self._enrolled)

    def _enrolled(self, result: Any) -> None:
        lines = [("SUCCESS: " if result.success else "FAILED: ") + result.message]
        if result.consistency is not None:
            lines.append(f"Sample consistency (mean cosine): {result.consistency:.3f}")
        lines += [f"Warning: {w}" for w in result.warnings]
        for report in result.sample_reports:
            lines.append(f"Sample {report.get('sample')}: " + quality_text(report))
        _set_text(self.enroll_result, "\n".join(lines), RED if not result.success else None)
        self.refresh_records()

    # ---------------------------------------------------------------- verify
    def _build_verify(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=12)
        notebook.add(frame, text="Verify")
        form = ttk.Frame(frame)
        form.pack(fill=tk.X)
        ttk.Label(form, text="Claimed user ID").grid(row=0, column=0, sticky=tk.W)
        self.verify_user = ttk.Combobox(form, width=30)
        self.verify_user.grid(row=0, column=1, sticky=tk.W, padx=6)
        ttk.Button(form, text="Record and verify", command=self.record_verify).grid(row=0, column=2, padx=3)
        ttk.Button(form, text="Verify from file", command=self.file_verify).grid(row=0, column=3, padx=3)
        ttk.Button(form, text="Play attempt", command=self.play_attempt).grid(row=0, column=4, padx=3)

        self.verify_message = tk.Label(frame, text="", font=("Segoe UI", 22, "bold"))
        self.verify_message.pack(pady=(18, 4))
        self.verify_quality = ttk.Label(frame, text="", foreground=GREY, wraplength=820, justify=tk.LEFT)
        self.verify_quality.pack(anchor=tk.W)
        ttk.Label(frame, text="Details (developer view; the person authenticating only sees the message above)",
                  font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(12, 0))
        self.verify_details = tk.Text(frame, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self.verify_details.pack(fill=tk.BOTH, expand=True)

    def _verify_with(self, sample: tuple[np.ndarray, int]) -> None:
        self.verify_audio = sample
        user = self.verify_user.get().strip()
        quality = self.ctl.check_sample(*sample)
        self.verify_quality.configure(text="Attempt audio: " + quality_text(quality))
        self.run(f"Authenticating {user}...", lambda: self.ctl.authenticate(user, *sample), self._verified)

    def record_verify(self) -> None:
        self.record("verification", self._verify_with)

    def file_verify(self) -> None:
        self.choose_file(self._verify_with)

    def play_attempt(self) -> None:
        if self.verify_audio is not None:
            play(*self.verify_audio)

    def _verified(self, result: AuthResult) -> None:
        self.verify_message.configure(text=result.message, fg=GREEN if result.granted else RED)
        _set_text(self.verify_details, result_details(result))
        self.refresh_records()

    # -------------------------------------------------------- users and log
    def _build_records(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=12)
        notebook.add(frame, text="Users & log")
        top = ttk.Frame(frame)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Registered users", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Button(top, text="Delete selected user", command=self.delete_user).pack(side=tk.RIGHT)
        ttk.Button(top, text="Refresh", command=self.refresh_records).pack(side=tk.RIGHT, padx=6)
        self.user_tree = _tree(frame, (("user", "User ID", 180), ("name", "Display name", 200),
                                       ("enrolled", "Enrolled", 80), ("created", "Created", 220)), height=6)
        ttk.Label(frame, text="Authentication log (newest first)", font=("Segoe UI", 10, "bold")).pack(
            anchor=tk.W, pady=(10, 0))
        self.log_tree = _tree(frame, (("time", "Time", 170), ("user", "Claimed user", 120),
                                      ("decision", "Decision", 210), ("ms", "ms", 50),
                                      ("reason", "Reason", REASON_COLUMN_WIDTH)),
                              height=10, horizontal_scroll=True)

    def refresh_records(self) -> None:
        users = self.ctl.users()
        self.user_tree.delete(*self.user_tree.get_children())
        for u in users:
            self.user_tree.insert("", tk.END, values=(u.user_id, u.display_name, "yes" if u.enrolled else "no",
                                                      u.created_at))
        self.verify_user.configure(values=[u.user_id for u in users])
        self.log_tree.delete(*self.log_tree.get_children())
        for r in self.ctl.auth_logs(limit=200):
            ms = "" if r["processing_ms"] is None else f"{r['processing_ms']:.0f}"
            self.log_tree.insert("", tk.END, values=(r["timestamp"], r["claimed_user_id"], r["decision"], ms,
                                                     r["reason"]))

    def delete_user(self) -> None:
        selected = self.user_tree.selection()
        if not selected:
            return
        user = self.user_tree.item(selected[0], "values")[0]
        if messagebox.askyesno("Delete user", f"Delete '{user}', their voice template and their log entries?"):
            self.ctl.delete_user(user)
            self.refresh_records()


def _tree(parent: ttk.Frame, columns: tuple[tuple[str, str, int], ...], height: int,
          horizontal_scroll: bool = False) -> ttk.Treeview:
    tree = ttk.Treeview(parent, columns=[c[0] for c in columns], show="headings", height=height)
    for key, title, width in columns:
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=width if horizontal_scroll else 20,
                    stretch=not horizontal_scroll, anchor=tk.W)
    tree.pack(fill=tk.BOTH, expand=True, pady=(4, 0) if horizontal_scroll else 4)
    if horizontal_scroll:
        scroll = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(xscrollcommand=scroll.set)
        scroll.pack(fill=tk.X, pady=(0, 4))
    return tree


def _set_text(widget: tk.Text, text: str, color: str | None = None) -> None:
    widget.configure(state=tk.NORMAL)
    widget.delete("1.0", tk.END)
    widget.insert("1.0", text)
    widget.configure(state=tk.DISABLED, foreground=color or "black")


def run_gui(controller: AppController | None = None) -> int:
    root = tk.Tk()
    MainWindow(root, controller or AppController())
    root.mainloop()
    return 0
