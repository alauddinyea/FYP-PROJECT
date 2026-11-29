# Final Architecture

## 1. Authentication pipeline (as implemented)

```
 Recording (GUI: sounddevice, 16 kHz)  or  audio file
        │
        ▼
 AuthenticationService.authenticate(user, audio, sr)            voice_auth/authentication/authentication_service.py
   1. user ID valid? registered? enrolled?             ── no ──► AUTHENTICATION FAILED
   2. READINESS GATE (before any audio processing)
        anti-spoofing READY?  (A01 operational level)   ── no ──► AUTHENTICATION FAILED  "anti-spoofing NOT READY"
        speaker check READY?  (validated threshold)     ── no ──► AUTHENTICATION FAILED  "speaker verification NOT READY"
   3. enrollment anti-spoof screened?                   ── no ──► AUTHENTICATION FAILED  (must re-enroll)
   4. preprocess(): standardise → quality check → VAD → peak normalise
                                                        ── poor ─► AUTHENTICATION FAILED  "poor audio quality" (record again)
   5. LFCC-GMM: LLR = mean log p(x|bona) − log p(x|spoof)
        LLR ≥ T (0.1657)?                  ── no ──► ACCESS DENIED: SPOOF SUSPECTED (speaker check NOT run)
   6. ECAPA-TDNN: cosine(embedding, user template)
        score ≥ 0.4373?                                  ── no ──► ACCESS DENIED: VOICE MISMATCH
   7. both passed ──► ACCESS GRANTED, only if the attempt was written to auth_logs
   any exception / non-finite score / worker failure ──────────► AUTHENTICATION FAILED
```

The person authenticating sees only "Access granted." or "Access denied."; details go to the log and the operator view.

## 2. Readiness (fail-closed)

| Check | READY when | Code |
|---|---|---|
| Anti-spoofing (LFCC-GMM) | Package files match their SHA-256; **and** an `antispoof_lfcc_gmm` record with `scope = "A01"` for this version; **and** the configured LLR threshold equals the dev-calibrated T; **and** D2 ≤ 5%, D3 ≤ 10% (*Dataset A01*); **and** M1 ≤ 5%, M2 ≤ 10%, M3 ≥ 30 recordings / 5 speakers at T (*Operational*) | `models/a01_readiness.py`, `ModelManager._gmm_status` |
| Speaker (ECAPA-TDNN) | Selection file valid; Python, worker script and model files present and matching SHA-256; **and** a `speaker_ecapa_validation` record for this method and threshold, from data other than the calibration data, with FAR ≤ 1%, FRR ≤ 5%, ≥ 20 speakers / 200 genuine trials | `models/a01_readiness.py`, `ModelManager._ecapa_status` |

Limits are constants in code; a record cannot carry its own limits. Invalid selection files never fall back to another model.

## 3. Components

| Layer | Module | Role |
|---|---|---|
| GUI | `gui/voiceid.py` (Tkinter/ttk) | Dashboard, Register & Enroll, Authenticate, Anti-spoof test, Speaker test, Users & History, Settings (microphone, theme). All model work runs in background threads; results return through a queue to the Tk thread |
| Controller | `gui/controller.py` | Builds the services; status rows with validation levels; reads hash-verified evidence for display only |
| Services | `authentication/enrollment_service.py`, `authentication_service.py` | Enrollment (quality + screening + templates in one transaction); the decision engine |
| Models | `models/gmm_antispoof.py`, `ecapa_speaker.py` (+ `ecapa_worker.py`), `model_manager.py`, `a01_readiness.py` | Detectors, embedder (subprocess in `D:\ECAPA-ENV`), registry and readiness |
| Audio | `audio/recorder.py`, `preprocessing.py`, `quality_check.py`; `features/lfcc_extractor.py` | Capture, standardise, quality, VAD, features |
| Data | `database/db_manager.py`, SQLite | users, enrollments, speaker_templates, auth_logs, models, settings |
| Validation | `training/a01_scope.py`, `ecapa_validation.py`, `registration.py`, `calibrate_gmm_dev.py` | Locked-protocol experiments; Step 5 commands |
| Tools | `tools/guarded_run.py`, `a2b_watchdog.ps1`, `run_guarded.ps1` | Eval-partition audit hook; storage watchdog |

## 4. Data model (SQLite, `user_version` 1)

`users(user_id, display_name, …)` → `enrollments(user_ref, embedding (MFCC v1), quality_json {antispoof_screened, …})` → `speaker_templates(enrollment_ref, method, embedding (ECAPA 192-d))`. `auth_logs(claimed_user_id, scores, thresholds, passed flags, decision, reason, processing_ms)` holds no audio and no embeddings. `models(name, version, metrics_json, is_active)` holds the readiness records.

## 5. Runtime configuration (`demo_home\artifacts\`)

| File | Selects |
|---|---|
| `antispoof_backend.json` | `lfcc_gmm`, package path, `llr_threshold` 0.1657 |
| `antispoof_gmm\heldout_A01-v20261119-173556\` | GMM package with `config.json` (file hashes) |
| `speaker_ecapa.json` | ECAPA model, revision, absolute paths, file hashes, threshold 0.4373 |

## 6. Changes made on 2026-11-27

New: `models/a01_readiness.py`, `training/a01_scope.py`, `training/ecapa_validation.py`, `training/registration.py`, `tools/run_guarded.ps1` (+ copies of `guarded_run.py`, `a2b_watchdog.ps1`), 7 test files, `docs/sv_scope.md`, the 9 reports. Modified: `models/model_manager.py` (A01 and ECAPA readiness), `models/speaker_diagnostic.py` and `authentication_service.py` (messages), `gui/controller.py` (levels, evidence), `gui/voiceid.py` (waveform, quality feedback, levels), `app.py` (5 commands), `run_voiceid.bat` (Python resolution), 2 existing tests (ECAPA readiness expectations), `docs/a01_scope.md` (amendment log only). **Unchanged:** the 7 locked scoring-path files (§12 hashes verified), all models, all runtime data.
