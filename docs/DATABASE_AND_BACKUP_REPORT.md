# Database and Backup Report

**Date:** 2026-11-27 · **Live database:** `D:\FYP ALAUDDIN PROJECT NEWEST\demo_home\data\voice_auth.db`

## 1. State of the live database

| Check | Result |
|---|---|
| `PRAGMA integrity_check` | ok |
| `user_version` (schema) | 1. No migration was performed |
| Users | 4: `User_1` (Din, 2026-11-19), `P01_Din`, `P02_Ummi`, `P03_Abi` (2026-11-24). **Unchanged** |
| Enrollments | 4, **all UNSCREENED**. **Unchanged** (re-enrollment waits for the microphone validation; see §5) |
| ECAPA templates | 3 (P01–P03). **Unchanged** |
| Authentication logs | 10, all `AUTHENTICATION FAILED`. **Unchanged** |
| Model registry | `antispoof_cnn` (unchanged) + **`antispoof_lfcc_gmm`** (A01 scope, dataset level; added 2026-11-27 02:16) + **`speaker_ecapa_validation`** (v3, threshold 0.4373; added 02:34) |
| SHA-256 at session start | `6ee61a80c6cdcb042f57765e242bcde6a768790d8c7a6ca1b27b460d6be670bb` |
| SHA-256 now | `30fb01d0d14bef10f4a978aedfe0308771ae197082e36b30add5cd338b6f86b4` (the two registry rows) |

Every registration command checked, inside its own run, that the user, enrollment, template and log row counts were identical before and after, and read the new record back.

## 2. Runtime configuration changes (approved)

| File | Before | After |
|---|---|---|
| `artifacts\antispoof_backend.json` | `llr_threshold` 0.0 (SHA-256 `fa18a9a1…`) | **0.1657** (SHA-256 `a63fda8a…`) |
| `artifacts\speaker_ecapa.json` | `threshold` 0.606 (SHA-256 `90a966a2…`) | **0.4373**, with the source and status text updated |

Model files were not changed (hashes in [MODEL_VALIDATION_REPORT.md](MODEL_VALIDATION_REPORT.md)).

## 3. Backups (all SHA-256 verified; none overwritten)

| Backup | Taken before | Contents (SHA-256) |
|---|---|---|
| `pre_completion_20261127-004215\` | any change this session | `project\` + `demo_home\`, 127 files |
| `step5_register_a01_20261127-021603\` | A01 registration | `voice_auth.db` `6ee61a80…` |
| `step5_apply_a01_threshold_20261127-021605\` | T applied | `antispoof_backend.json` `fa18a9a1…` |
| `step5_apply_sv_threshold_20261127-023442\` | ECAPA threshold applied | `speaker_ecapa.json` `90a966a2…` |
| `step5_register_sv_20261127-023444\` | SV registration | `voice_auth.db` `2d15c762…` |
| `step5_fix_sv_metadata_20261127-024214\` | correction of the description text in `speaker_ecapa.json` (the first version of the command wrote the v2 wording; the threshold value was unaffected) | `speaker_ecapa.json` |

Each folder has `SHA256SUMS.txt` and `SOURCE.txt`. **To undo** a change: close VoiceID, copy the file from the folder back over the live file, and check the hash. Restoring `step5_register_a01_*` returns the database to its session-start state.

Earlier backups (`integration\`, `pre_consolidation_snapshot\`, `pre_demo_20261126-040702\`, `project_b_backups\`) were not touched.

## 4. Experiment outputs and once-only locks

Every run folder under `project\artifacts\experiments\a01_scope\` and `sv_ecapa\` has an `OUTPUT_SHA256.txt`; all verified. Locks (never delete them): `a01_scope\IND_SPOOF_EVALUATION.lock`, `sv_ecapa\HELDOUT_SCORING.lock`, `HELDOUT2_SCORING.lock`, `HELDOUT3_SCORING.lock`. Run logs: `project\artifacts\experiments\run_logs_20261127\` (with `SHA256SUMS.txt`) and `_work\logs\`.

## 5. Still to do (in [MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md))

1. `register-a01 … --mic <step4 run>` after a passing microphone validation (automatic backup).
2. Re-enroll P01–P03 with `app.py enroll … --replace` (replaces their enrollment and template rows; take a backup first: `app.py backup-db <path>`). `User_1` has no stored recordings and must re-enroll live.

## 6. Biometric data handling

Validation tools save trial scores only, never embeddings or audio. `auth_logs` holds no audio or templates (tested). MIC recordings must be stored outside the project and `demo_home` (enforced), and `record-prompts` requires consent. `_work\` contains disposable copies of the database made by tests and the launch test: delete it when it is no longer needed. Do not share or commit any database (`..\BIOMETRIC_DATA.md`).
