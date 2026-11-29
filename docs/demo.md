# Demonstration runbook (desktop prototype)

This runbook demonstrates the complete prototype honestly. Both checks
(anti-spoofing and speaker verification) are **NOT READY**, so the
fail-closed engine denies **every** attempt. The demonstration shows this as
the intended safety behaviour. Nothing is faked: no result is invented, no
readiness check is bypassed and no threshold is changed.

## 1. What the demonstration shows

| Step | Expected result | Why |
|---|---|---|
| Status screen | Anti-spoofing **NOT READY** (threshold 0.6976), speaker verification **NOT READY** (threshold 0.8) | Anti-spoofing eval EER 30.05% is above the 15% limit; the speaker threshold is not calibrated |
| Register & enroll (live microphone) | **SUCCESS (UNSCREENED)**, with a per-sample quality report and a warning | Anti-spoofing cannot screen enrollment samples while NOT READY |
| Verify: genuine speaker | **Access denied.** Decision `AUTHENTICATION FAILED`, reason "anti-spoofing NOT READY" | Fail-closed: no access unless both checks are READY |
| Verify: another person | **Access denied.** (same decision and reason) | as above |
| Verify: playback of a recording | **Access denied.** (same decision and reason) | as above. **Not** a spoof detection: the anti-spoofing model does not run |
| Verify: unknown user ID | **Access denied.** reason "unknown user" | the person is not told whether the user exists |
| Users & log | every attempt listed with time, decision, processing time and reason | full audit trail |

**Never claim** that the system recognised the speaker or detected the spoof:
no score is computed while a check is NOT READY ("not scored" in the details).

## 2. Data folder (protects the project database)

The demonstration uses a **separate data folder**:
`C:\Users\User\Desktop\FYP-DEMO-HOME\` (copies of the project database and
the active anti-spoofing model `v20261024-155856`). Demo users and logs are
written only there.

**Start the demonstration only with `run_demo.bat`** (section 3). It sets
`VOICE_AUTH_HOME` to the demo folder and refuses to start if the demo folder,
demo database, demo model, virtual environment or `app.py` is missing.
Started any other way without `VOICE_AUTH_HOME`, the application would use
the project's own `data\voice_auth.db`. The window shows its data folder at
the top: check that it says `FYP-DEMO-HOME` before enrolling anyone.

## 3. Preparation

**The day before**

1. Microphone level: Windows **Settings → System → Sound → Input →
   Microphone (Realtek High Definition Audio)**, input volume 100 (add
   +10 dB Microphone Boost under *More sound settings → Recording →
   Properties → Levels* only if needed).
2. Microphone test (Git Bash, from the project folder):

   ```bash
   VOICE_AUTH_HOME='C:/Users/User/Desktop/FYP-DEMO-HOME' .venv/Scripts/python.exe app.py mic-test --seconds 5
   ```

   PowerShell:

   ```powershell
   $env:VOICE_AUTH_HOME = 'C:\Users\User\Desktop\FYP-DEMO-HOME'
   .venv\Scripts\python.exe app.py mic-test --seconds 5
   ```

   Pass: level about -20 to -40 dBFS and no `ERROR` line (a test on
   2026-11-18 gave -35.8 dBFS, SNR 61.1 dB).
3. Run the test suite: `.venv\Scripts\python.exe -m pytest -q`
   (expected: **211 passed**).
4. Do one full rehearsal (section 4), then delete the rehearsal user in
   *Users & log*.

**30 minutes before**

- Plug in power; close other audio applications (the Steam streaming
  microphone devices are virtual and are not used).
- Check the default recording device is the Realtek microphone.
- Start the application (below) and leave it open on *System status*.
- Choose a quiet spot; speak 20-30 cm from the microphone.

**Start the application**

Double-click `C:\Users\User\Desktop\FYP-PROJECT\run_demo.bat`. A console
window prints `Data folder: C:\Users\User\Desktop\FYP-DEMO-HOME`, then the
application window opens (start-up takes a few seconds). Keep the console
window open; closing it closes the application.

If something required is missing, the console shows
`ERROR: required ... was not found` and the application is **not** started.

## 4. Demonstration script (about 10 minutes)

1. **Architecture (1 min).** Two independent checks (anti-spoofing CNN on
   MFCC features; speaker verification with an MFCC-statistics baseline)
   feed one fail-closed decision engine; SQLite stores users, templates and
   the audit log. Point to the data folder line at the top of the window.
2. **System status (1 min).** Both checks NOT READY, with the real reasons.
   Explain the readiness rules: anti-spoofing needs a dev-calibrated
   threshold and an eval EER of at most 15% (it has 30.05%); speaker
   verification needs a calibrated threshold evaluated on separate data.
3. **Register & enroll (2-3 min).** Enter a user ID (3-32 characters:
   letters, digits, `_ . -`) and a display name. Press **Record** for each
   of the 3 samples (4 s each; speak a full sentence). Each sample shows its
   quality (duration, speech, level, SNR); **Play** replays it. Press
   **Enroll**. Show the SUCCESS (UNSCREENED) message and explain why the
   enrollment is marked unscreened.
4. **Verify (3 min).** On *Verify*, choose the user and press **Record and
   verify**:
   - the enrolled person speaks: Access denied;
   - another person speaks: Access denied;
   - optional: play back a recording (e.g. from a phone): Access denied.

   Open the developer details each time: `AUTHENTICATION FAILED`, reason
   "anti-spoofing NOT READY", both checks "not scored", time in ms. Explain
   that the person authenticating only ever sees "Access granted." or
   "Access denied.".
5. **Audit log (1 min).** *Users & log* lists every attempt.
6. **Evidence (2 min).** Show the saved results (section 6) and run the
   tests (211 passed). The granting path is covered by unit tests with test
   stand-ins; say so explicitly. It has **not** been demonstrated with real
   biometric results.

## 5. Questions to expect

- *Why does nobody get access?* By design. A biometric system must not
  grant access with a model that failed its evaluation (anti-spoofing eval
  EER 30.05%) or with an uncalibrated threshold. Every attempt is denied and
  logged.
- *What is needed for READY?* Anti-spoofing: a model with eval EER of at
  most 15% (current held-out-attack experiments are at about 30%; attack A04
  remains unsolved). Speaker verification: dev calibration plus a separate
  evaluation (baseline: dev EER 25.08%; held-out FAR 14.46% / FRR 22.30% at
  a threshold of 0.9714, not applied). A CNN speaker model (Stage B) is
  planned but not started.
- *Was the replayed recording detected as a spoof?* No. The anti-spoofing
  model did not run; the denial is because the system is NOT READY.
- *Is audio stored?* No. Only the voice template (a 38-number vector) and
  quality figures are stored (`store_raw_audio` is off). The log holds
  scores and decisions, never audio.

## 6. Evidence files (existing results, read-only)

| What | Where |
|---|---|
| Active anti-spoofing model, dev and eval metrics, plots | `artifacts\antispoof\v20261024-155856\` (`dev_metrics.json`, `dev_scores.png`, `eval_eval\`, `training_history.png`) |
| Speaker baseline evaluations (dev protocol; held-out train speakers) | `artifacts\speaker_eval\` (three report folders with `metrics.json` and `scores.png`) |
| Experiment history | `docs\training.md`, `docs\iterations.md`, `docs\limitations.md` |

## 7. Troubleshooting

| Problem | Action |
|---|---|
| "Recording is silent or too quiet" | raise the input volume or Microphone Boost (section 3); speak closer |
| "Audio is clipping" | lower the boost one step; speak further away |
| "User 'x' already exists" | tick **Re-enroll an existing user**, or delete the user in *Users & log* |
| "Another operation is still running" | wait for the status bar to show "Ready." |
| Microphone not found | check the device in Windows sound settings, then restart the application |
| Window shows the wrong data folder | close it and start again with `run_demo.bat` |
| `run_demo.bat` reports a missing file | do not start the application another way; check the named path (section 2) |

## 8. After the demonstration

Volunteer voice templates are biometric data. Delete demo users in
*Users & log* (this removes the user, template and log entries) unless they
agreed to keep them.

## 9. Known limitations

- No attempt can be granted: both checks are NOT READY.
- The anti-spoofing model does not run during the demonstration, so spoof
  detection is not demonstrated live.
- The speaker baseline (MFCC statistics) is weak and is not used for any
  decision while NOT READY.
- Recording length is fixed (4 s) and uses the Windows default microphone.
- The log view's Reason column is truncated (widen it, or see the Verify
  details).
- Tested on one PC (Windows 11, Realtek microphone).

## 10. LFCC-GMM integration copy: the Anti-spoof test page

This section applies only to the isolated integration copy
(`D:\FYP-LFCC-INTEGRATION\20261123-221020\project`), where
`artifacts/antispoof_backend.json` selects the LFCC-GMM `heldout_A01` backend
with LLR threshold **0.0 (UNCALIBRATED)**. Formal anti-spoofing readiness is
**NOT READY**, so every authentication is still denied (fail-closed).

1. Start VoiceID with `run_voiceid.bat` from the copy. To keep the copy's own
   demo database untouched, pass another (disposable) demo-home folder:
   `run_voiceid.bat "D:\path\to\demo_home_copy"`. Protected folders
   (FYP-DEMO-HOME, FYP-PROJECT, FYP-PROJECT-backups and their sub-folders) are
   refused.
2. **Dashboard:** "Anti-spoofing: LFCC-GMM heldout_A01 (log-likelihood ratio)",
   **NOT READY**, threshold "LLR 0 (UNCALIBRATED)".
3. **Anti-spoof test:** press **Record 4 s** (or **Load file**), then **Run
   anti-spoofing test**. The page shows the LLR score, the threshold (0,
   UNCALIBRATED), the decision rule (BONAFIDE if LLR ≥ threshold), the model
   version, the formal readiness, the audio/speech duration and the
   processing time. A recording that fails the quality check shows
   **NOT SCORED** with the reason.
4. Say explicitly: this is a **diagnostic**, not an authentication decision;
   nothing is logged; the threshold is uncalibrated; results on a few
   recordings do not measure accuracy (see docs/limitations.md).
5. **Authenticate:** still "Access denied." with reason "anti-spoofing NOT
   READY" — the diagnostic does not change readiness.

Command line (same engine): `python app.py antispoof-diagnose FILE [FILE ...] [--json]`
with `VOICE_AUTH_HOME` set to a disposable demo home.
