"""Entry point for the Voice Biometric Authentication System.

Usage (from the project root, with the virtual environment active):

    python app.py                            # open the desktop GUI (same as "gui")
    python app.py voiceid                    # open the VoiceID desktop GUI
    python app.py check                      # environment / device diagnostics
    python app.py init-db                    # create or migrate the database
    python app.py backup-db backups/db.sqlite
    python app.py devices                    # list microphones
    python app.py mic-test --seconds 4       # record and report quality only
    python app.py enroll USER a.wav b.wav c.wav [--name "Full Name"]
    python app.py verify USER attempt.wav    # authenticate (fail-closed; logged)
    python app.py auth-log [--user USER] [--limit 20]
    python app.py users
    python app.py delete-user USER
    python app.py models                     # model readiness / evaluation status
    python app.py antispoof-diagnose a.wav   # LFCC-GMM LLR + label (diagnostic; not logged)
    python app.py speaker-diagnose USER a.wav  # speaker cosine score + MATCH (diagnostic; not logged)
    python app.py record-prompts --out D:\\VOICEID-A01-MIC --speaker S01   # fresh MIC recordings (quality only)

Step 5 of docs/a01_scope.md (change live data; owner approval; verified backup first):

    python app.py register-a01 --calibration DIR --evaluation DIR [--mic DIR] --confirm-owner-approval
    python app.py apply-a01-threshold --calibration DIR --confirm-owner-approval
    python app.py register-sv --run DIR --confirm-owner-approval

Training and evaluation (see docs/training.md):

    python -m voice_auth.training.train_antispoof --asvspoof-root PATH\\TO\\LA
    python -m voice_auth.training.evaluate_antispoof --partition eval
    python -m voice_auth.training.evaluate_speaker --partition dev

Set VOICE_AUTH_HOME to use a separate data folder (database, logs, models).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow C++ info logs

from voice_auth import __version__
from voice_auth.config.settings import app_home, default_db_path, default_log_dir
from voice_auth.utils.logging_config import setup_logging

logger = logging.getLogger("voice_auth.app")

DEPENDENCIES = ["numpy", "librosa", "soundfile", "sounddevice", "tensorflow",
                "sklearn", "pandas", "matplotlib"]


def _db():
    from voice_auth.database.db_manager import DatabaseManager

    db = DatabaseManager(default_db_path())
    db.initialize()
    return db


def _model_manager(db, settings):
    from voice_auth.config.settings import default_artifacts_dir
    from voice_auth.models.model_manager import ModelManager

    manager = ModelManager(db, default_artifacts_dir(), settings)
    manager.ecapa_log_path = default_log_dir() / "ecapa_worker.log"
    if manager.ecapa_active():  # experimental ECAPA selected: optional additive table
        db.ensure_speaker_templates_table()
    return manager


def _enrollment_service(db):
    from voice_auth.authentication.enrollment_service import EnrollmentService
    from voice_auth.models.speaker_verification import MfccStatsEmbedder

    settings = db.load_settings()
    manager = _model_manager(db, settings)
    return EnrollmentService(db, settings, MfccStatsEmbedder(settings),
                             raw_audio_dir=app_home() / "data" / "raw_audio",
                             model_manager=manager, template_embedders=manager.speaker_template_embedders())


def cmd_check(_: argparse.Namespace) -> int:
    print(f"Voice Auth v{__version__} | Python {platform.python_version()} | {platform.platform()}")
    print(f"Data directory: {app_home()}")
    failed = False
    for name in DEPENDENCIES:
        try:
            module = importlib.import_module(name)
            print(f"  [ok]      {name} {getattr(module, '__version__', '')}")
        except Exception as exc:  # broad: report any import failure
            failed = True
            print(f"  [MISSING] {name}: {exc}")
    from voice_auth.audio.recorder import MicrophoneError, list_input_devices

    try:
        devices = list_input_devices()
        print(f"  [ok]      {len(devices)} input device(s) found" if devices
              else "  [warn]    no microphone found (file input still works)")
    except MicrophoneError as exc:
        print(f"  [warn]    audio subsystem: {exc}")
    db = _db()
    print(f"  [ok]      database {db.db_path} ({len(db.list_users())} user(s))")
    return 1 if failed else 0


def cmd_init_db(_: argparse.Namespace) -> int:
    db = _db()
    db.save_settings(db.load_settings())
    print(f"Database initialized at {db.db_path}")
    return 0


def cmd_backup_db(args: argparse.Namespace) -> int:
    dest = _db().backup(Path(args.destination))
    print(f"Backup written to {dest}")
    return 0


def cmd_devices(_: argparse.Namespace) -> int:
    from voice_auth.audio.recorder import list_input_devices

    for d in list_input_devices():
        print(f"[{d['index']}] {d['name']} ({d['default_samplerate']:.0f} Hz)")
    return 0


def cmd_mic_test(args: argparse.Namespace) -> int:
    from voice_auth.audio.preprocessing import preprocess
    from voice_auth.audio.recorder import AudioRecorder

    settings = _db().load_settings()
    print(f"Recording {args.seconds:.1f} s... speak now.")
    audio = AudioRecorder(settings.sample_rate).record(args.seconds)
    result = preprocess(audio, settings.sample_rate, settings)
    _print_quality(result.quality.summary())
    return 0 if result.ok else 2


def cmd_enroll(args: argparse.Namespace) -> int:
    from voice_auth.audio.preprocessing import AudioError, load_audio_file

    db = _db()
    service = _enrollment_service(db)
    samples = []
    for path in args.files:
        try:
            samples.append(load_audio_file(path))
        except AudioError as exc:
            print(f"Error: {exc}")
            return 2
    result = service.enroll(args.user_id, samples, display_name=args.name, replace_existing=args.replace)
    for report in result.sample_reports:
        print(f"Sample {report['sample']}:")
        _print_quality(report)
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print(("SUCCESS: " if result.success else "FAILED: ") + result.message)
    return 0 if result.success else 2


def cmd_verify(args: argparse.Namespace) -> int:
    from voice_auth.audio.preprocessing import AudioError, load_audio_file
    from voice_auth.authentication.authentication_service import AuthenticationService

    db = _db()
    settings = db.load_settings()
    try:
        audio, sr = load_audio_file(args.file)
    except AudioError as exc:
        print(f"Error: {exc}")
        return 2
    result = AuthenticationService(db, settings, _model_manager(db, settings)).authenticate(
        args.user_id, audio, sr)
    print(f"{result.decision}  ({result.message})")
    print(f"Reason (developer view): {result.reason}")
    for name, score, threshold, passed in (
        ("anti-spoofing", result.antispoof_score, result.antispoof_threshold, result.antispoof_passed),
        ("speaker", result.speaker_score, result.speaker_threshold, result.speaker_passed),
    ):
        if score is not None:
            print(f"  {name:<14} score={score:.4f} threshold={threshold} passed={passed}")
    print("  time: " + ", ".join(f"{k}={v:.1f} ms" for k, v in result.timings_ms.items()))
    return 0 if result.granted else 1


def cmd_auth_log(args: argparse.Namespace) -> int:
    rows = _db().get_auth_logs(user_id=args.user, limit=args.limit)
    if not rows:
        print("No authentication attempts logged.")
    for r in rows:
        ms = "" if r["processing_ms"] is None else f" {r['processing_ms']:.0f} ms"
        print(f"{r['timestamp']}  {r['claimed_user_id']:<20} {r['decision']}{ms}  {r['reason']}")
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    db = _db()
    settings = db.load_settings()
    manager = _model_manager(db, settings)
    anti = manager.antispoof_status()
    shown = manager.antispoof_display(anti)
    print(f"Anti-spoofing backend: {shown.label}")
    a01 = anti.metrics.get("a01_readiness") if isinstance(anti.metrics, dict) else None
    if a01:
        print(f"  A01 scope: {a01['summary']}")
    if manager.ecapa_active():
        print("Speaker method: ECAPA-TDNN (artifacts/speaker_ecapa.json)")
    for title, status, threshold in (
        ("Anti-spoofing", anti, shown.threshold_text),
        ("Speaker verification", manager.speaker_status(), manager.speaker_threshold_text()),
    ):
        state = "READY" if status.ready else "NOT READY"
        print(f"{title:<22} {state:<10} threshold={threshold}  {status.message}")
        for key in ("dev", "eval"):
            m = status.metrics.get(key)
            if m and "eer" in m:
                print(f"{'':<22} {key}: EER {m['eer']:.2%} on {m.get('n', '?')} files")
        if "eer" in status.metrics:
            print(f"{'':<22} EER {status.metrics['eer']:.2%} "
                  f"(EER threshold {status.metrics['eer_threshold']:.3f})")
    return 0


def cmd_antispoof_diagnose(args: argparse.Namespace) -> int:
    """LFCC-GMM diagnostic per file: LLR + BONAFIDE/SPOOF at the configured (uncalibrated) threshold."""
    import json

    from voice_auth.gui.controller import AppController
    from voice_auth.models.antispoof_diagnostic import DECISION_RULE, DIAGNOSTIC_NOTE

    ctl = AppController()
    results = [ctl.antispoof_diagnostic_file(path) for path in args.files]
    if args.json:
        print(json.dumps([r.as_dict() for r in results], indent=2))
        return 0 if all(r.scored for r in results) else 2
    print(DIAGNOSTIC_NOTE)
    shown = ctl.antispoof_display()
    print(f"Backend: {shown.label}; threshold {shown.threshold_text}; {DECISION_RULE}.")
    print(f"{'file':34} {'result':10} {'LLR':>9}  {'ms':>7}  details")
    for r in results:
        llr = f"{r.llr:+9.4f}" if r.scored else f"{'-':>9}"
        details = r.error or f"{r.speech_s:.2f} s speech, {r.n_frames} frames, model {r.model}"
        print(f"{r.source[:34]:34} {r.label:10} {llr}  {r.timings_ms.get('total', 0.0):7.1f}  {details}")
    if results:
        state = "READY" if results[0].ready else "NOT READY"
        print(f"Formal anti-spoofing readiness: {state}: {results[0].readiness or '-'}")
    return 0 if all(r.scored for r in results) else 2


def cmd_speaker_diagnose(args: argparse.Namespace) -> int:
    """Cosine score of each file against USER's template (diagnostic; nothing is logged)."""
    import json

    from voice_auth.gui.controller import AppController
    from voice_auth.models.speaker_diagnostic import SPEAKER_NOTE, SPEAKER_RULE

    ctl = AppController()
    results = [ctl.speaker_diagnostic_file(args.user_id, path) for path in args.files]
    if args.json:
        print(json.dumps([r.as_dict() for r in results], indent=2))
        return 0 if all(r.scored for r in results) else 2
    print(SPEAKER_NOTE)
    if ctl.models.ecapa_active():
        print(f"User {args.user_id}; ECAPA-TDNN; threshold {ctl.models.speaker_threshold_text()}; {SPEAKER_RULE}.")
    else:
        print(f"User {args.user_id}; threshold {ctl.settings.speaker_threshold:g} (UNCALIBRATED); {SPEAKER_RULE}.")
    print(f"{'file':34} {'result':10} {'score':>8}  {'ms':>7}  details")
    for r in results:
        score = f"{r.score:+8.4f}" if r.scored else f"{'-':>8}"
        details = r.error or f"method {r.method}, {r.speech_s:.2f} s speech"
        if r.threshold_note:
            details += f"; note: {r.threshold_note}"
        print(f"{r.source[:34]:34} {r.label:10} {score}  {r.timings_ms.get('total', 0.0):7.1f}  {details}")
    if results:
        print(f"Formal speaker-verification readiness: {'READY' if results[0].ready else 'NOT READY'}: "
              f"{results[0].readiness or '-'}")
    return 0 if all(r.scored for r in results) else 2


def cmd_users(_: argparse.Namespace) -> int:
    users = _db().list_users()
    if not users:
        print("No registered users.")
    for u in users:
        print(f"{u.user_id:<32} enrolled={'yes' if u.enrolled else 'no':<4} created={u.created_at}")
    return 0


def cmd_delete_user(args: argparse.Namespace) -> int:
    if not args.yes:
        answer = input(f"Delete user '{args.user_id}' and all their biometric data? [y/N] ")
        if answer.strip().lower() != "y":
            print("Cancelled.")
            return 1
    deleted = _enrollment_service(_db()).delete_user(args.user_id)
    print("Deleted." if deleted else f"User '{args.user_id}' not found.")
    return 0 if deleted else 1


def cmd_gui(_: argparse.Namespace) -> int:
    from voice_auth.gui.main_window import run_gui

    return run_gui()


def cmd_voiceid(_: argparse.Namespace) -> int:
    from voice_auth.gui.voiceid import run_voiceid

    return run_voiceid()


# Public-domain Harvard sentences (IEEE 1969), about 3-5 s each when read aloud.
PROMPTS = (
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
    "The juice of lemons makes fine punch.",
    "The box was thrown beside the parked truck.",
    "Four hours of steady work faced us.",
    "A large size in stockings is hard to sell.",
    "The boy was there when the sun rose.",
)


def cmd_record_prompts(args: argparse.Namespace) -> int:
    """Guided recording of fresh genuine recordings for the A01 MIC set (docs/a01_scope.md section 8).

    Quality check only: no anti-spoofing score is computed or shown. Files are stored OUTSIDE the
    project and the demo home, and a participant sheet row is written for ``a01_scope mic-lock``.
    """
    import csv
    from datetime import date

    from voice_auth.audio.preprocessing import preprocess, save_audio_file
    from voice_auth.audio.recorder import AudioRecorder
    from voice_auth.config.settings import Settings

    out = Path(args.out).resolve()
    project = Path(__file__).resolve().parent
    for forbidden in (project, project.parent / "demo_home"):
        if out == forbidden or forbidden in out.parents:
            print(f"Error: recordings must be stored outside {forbidden} (docs/a01_scope.md section 8).")
            return 2
    if args.count < 1 or args.count > len(PROMPTS):
        print(f"Error: --count must be 1..{len(PROMPTS)}")
        return 2
    answer = "y" if args.consent_recorded else input(
        f"Has speaker {args.speaker} signed the consent form for this recording? [y/N] ")
    if answer.strip().lower() != "y":
        print("Not recorded: consent is required (docs/a01_scope.md section 8).")
        return 1
    settings = Settings()  # 16 kHz pipeline; the demo database is not opened
    speaker_dir = out / args.speaker
    speaker_dir.mkdir(parents=True, exist_ok=True)
    sheet = out / "participants.csv"
    new_sheet = not sheet.exists()
    recorder = AudioRecorder(settings.sample_rate, max_seconds=args.seconds + 1, device=args.device)
    rows = []
    for i, prompt in enumerate(PROMPTS[:args.count], start=1):
        path = speaker_dir / f"U{i:02d}.wav"
        if path.exists():
            print(f"{path} exists; never overwritten. Use a new --out folder or another speaker ID.")
            return 2
        while True:
            input(f"\n[{i}/{args.count}] Press Enter, then read aloud:\n    \"{prompt}\"")
            audio = recorder.record(args.seconds)
            result = preprocess(audio, settings.sample_rate, settings)
            _print_quality(result.quality.summary())
            if result.ok:
                break
            print("Quality check FAILED: this recording will be made again (section 8 allows re-recording "
                  "only for quality failures).")
        save_audio_file(path, audio, settings.sample_rate)
        rows.append({"file": f"{args.speaker}/{path.name}", "speaker": args.speaker,
                     "previously_recorded": "yes" if args.previously_recorded else "no", "consent": "yes",
                     "date": date.today().isoformat(), "microphone": args.microphone, "room": args.room})
        print(f"Saved {path} (quality PASS). No anti-spoofing score is computed here.")
    with open(sheet, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new_sheet:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} recordings for {args.speaker} saved in {speaker_dir}; sheet {sheet}.")
    return 0


def _registration(action: str, args: argparse.Namespace) -> int:
    import json

    from voice_auth.training import registration as reg

    try:
        if action == "a01":
            result = reg.register_a01(app_home(), Path(args.calibration), Path(args.evaluation),
                                      Path(args.mic) if args.mic else None, confirm=args.confirm_owner_approval)
        elif action == "threshold":
            result = reg.apply_a01_threshold(app_home(), Path(args.calibration), confirm=args.confirm_owner_approval)
        elif action == "sv_threshold":
            result = reg.apply_sv_threshold(app_home(), Path(args.calibration), Path(args.run),
                                            confirm=args.confirm_owner_approval)
        else:
            result = reg.register_sv(app_home(), Path(args.run), confirm=args.confirm_owner_approval)
    except reg.RegistrationError as exc:
        print(f"REFUSED: {exc}")
        return 2
    print(json.dumps(result, indent=2))
    return 0


def _print_quality(report: dict) -> None:
    keys = ("duration_s", "speech_s", "level_dbfs", "clipping_ratio", "snr_db", "spectral_flatness")
    print("   " + ", ".join(f"{k}={report.get(k)}" for k in keys if k in report))
    for err in report.get("errors", []):
        print(f"   ERROR: {err}")
    for warn in report.get("warnings", []):
        print(f"   warning: {warn}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Voice Biometric Authentication System (FYP prototype)")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("gui", help="open the desktop GUI (default)").set_defaults(func=cmd_gui)
    sub.add_parser("voiceid", help="open the VoiceID desktop GUI").set_defaults(func=cmd_voiceid)
    sub.add_parser("check", help="environment diagnostics").set_defaults(func=cmd_check)
    sub.add_parser("init-db", help="create/migrate the database").set_defaults(func=cmd_init_db)
    p = sub.add_parser("backup-db", help="back up the database")
    p.add_argument("destination")
    p.set_defaults(func=cmd_backup_db)
    sub.add_parser("devices", help="list input devices").set_defaults(func=cmd_devices)
    p = sub.add_parser("mic-test", help="record and report quality (nothing is stored)")
    p.add_argument("--seconds", type=float, default=4.0)
    p.set_defaults(func=cmd_mic_test)
    p = sub.add_parser("enroll", help="enroll a user from audio files")
    p.add_argument("user_id")
    p.add_argument("files", nargs="+")
    p.add_argument("--name", default="")
    p.add_argument("--replace", action="store_true", help="re-enroll an existing user")
    p.set_defaults(func=cmd_enroll)
    p = sub.add_parser("verify", help="authenticate a user from an audio file (logged)")
    p.add_argument("user_id")
    p.add_argument("file")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("auth-log", help="list logged authentication attempts")
    p.add_argument("--user")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_auth_log)
    sub.add_parser("users", help="list registered users").set_defaults(func=cmd_users)
    sub.add_parser("models", help="show model readiness and evaluation status").set_defaults(func=cmd_models)
    p = sub.add_parser("antispoof-diagnose",
                       help="LFCC-GMM anti-spoofing diagnostic on audio files (not an authentication; not logged)")
    p.add_argument("files", nargs="+")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    p.set_defaults(func=cmd_antispoof_diagnose)
    p = sub.add_parser("speaker-diagnose",
                       help="speaker-verification diagnostic: score files against a user's template (not logged)")
    p.add_argument("user_id")
    p.add_argument("files", nargs="+")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    p.set_defaults(func=cmd_speaker_diagnose)
    p = sub.add_parser("delete-user", help="delete a user and their biometric data")
    p.add_argument("user_id")
    p.add_argument("--yes", action="store_true", help="skip confirmation")
    p.set_defaults(func=cmd_delete_user)
    p = sub.add_parser("record-prompts", help="guided fresh genuine recordings for the A01 MIC set (quality only)")
    p.add_argument("--out", required=True, help="folder OUTSIDE the project and demo home, e.g. D:\\VOICEID-A01-MIC")
    p.add_argument("--speaker", required=True, help="pseudonymous speaker ID, e.g. S01")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--device", type=int, help="input device index (see: app.py devices)")
    p.add_argument("--microphone", default="laptop built-in")
    p.add_argument("--room", default="demo room")
    p.add_argument("--previously-recorded", action="store_true", help="speaker recorded for VoiceID before")
    p.add_argument("--consent-recorded", action="store_true", help="consent already confirmed (skips the prompt)")
    p.set_defaults(func=cmd_record_prompts)
    approval = "only after the project owner approved THIS action (changes live runtime data; backed up first)"
    p = sub.add_parser("register-a01", help=f"Step 5: register the A01 readiness record; {approval}")
    p.add_argument("--calibration", required=True)
    p.add_argument("--evaluation", required=True)
    p.add_argument("--mic")
    p.add_argument("--confirm-owner-approval", action="store_true")
    p.set_defaults(func=lambda a: _registration("a01", a))
    p = sub.add_parser("apply-a01-threshold", help=f"Step 5: set the calibrated LLR threshold; {approval}")
    p.add_argument("--calibration", required=True)
    p.add_argument("--confirm-owner-approval", action="store_true")
    p.set_defaults(func=lambda a: _registration("threshold", a))
    p = sub.add_parser("register-sv", help=f"register a PASSING ECAPA held-out validation; {approval}")
    p.add_argument("--run", required=True)
    p.add_argument("--confirm-owner-approval", action="store_true")
    p.set_defaults(func=lambda a: _registration("sv", a))
    p = sub.add_parser("apply-sv-threshold",
                       help=f"set the CAL-SV ECAPA threshold, only after a PASSING held-out run; {approval}")
    p.add_argument("--calibration", required=True)
    p.add_argument("--run", required=True, help="the passing held-out run at that threshold")
    p.add_argument("--confirm-owner-approval", action="store_true")
    p.set_defaults(func=lambda a: _registration("sv_threshold", a))
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles (cp1252) cannot print e.g. "≥": never crash
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    setup_logging(default_log_dir(), level=logging.WARNING)
    args = build_parser().parse_args(argv)
    if args.command is None:
        args.func = cmd_gui
    try:
        return args.func(args)
    except Exception as exc:  # last-resort handler: report instead of a traceback
        logger.exception("Command failed")
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
