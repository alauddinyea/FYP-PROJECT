# ECAPA-TDNN speaker verification (EXPERIMENTAL primary method)

Isolated copy only (`D:\FYP-LFCC-INTEGRATION\20261123-221020`). The original project
(`C:\Users\User\Desktop\FYP-PROJECT`) and `FYP-DEMO-HOME` are not changed.

**Status: experimental.** The ECAPA threshold 0.606 is a reference value from a 10-speaker
LibriSpeech calibration group; on three microphone participants it separated all 27 trials.
That is far too little data to claim production-level security. Anti-spoofing is unchanged
and still NOT READY in the demo data, so live authentication remains denied (fail-closed).

## How it works

```
recording -> preprocess() (16 kHz, quality check, VAD, peak-normalise)        [unchanged]
          -> anti-spoofing (CNN or selected LFCC-GMM, own threshold)           [unchanged]
          -> spoof?  -> ACCESS DENIED: SPOOF SUSPECTED (speaker check not run)
          -> ECAPA embedding (worker process, model loaded once)               [new]
          -> cosine vs the ECAPA template of the user's CURRENT enrollment
          -> score >= ECAPA threshold ? ACCESS GRANTED : ACCESS DENIED: VOICE MISMATCH
```
Access requires both checks to run and pass; every error denies; every attempt is logged in
`auth_logs` (the speaker threshold column holds the ECAPA threshold).

| Part | File |
|---|---|
| Selection file (turns ECAPA on, threshold, file hashes) | `demo_home\artifacts\speaker_ecapa.json` |
| Config, SHA-256 verification, worker client, embedder | `voice_auth/models/ecapa_speaker.py` |
| Worker run by `D:\ECAPA-ENV\Scripts\python.exe -I` (no `voice_auth` imports) | `voice_auth/models/ecapa_worker.py` |
| Readiness, threshold, cached embedder, warm-up | `voice_auth/models/model_manager.py` |
| Additive `speaker_templates` table, atomic save, lookup | `voice_auth/database/db_manager.py` |
| ECAPA template at enrollment | `voice_auth/authentication/enrollment_service.py` |
| ECAPA decision path | `voice_auth/authentication/authentication_service.py` |
| Speaker test page / `speaker-diagnose` | `voice_auth/models/speaker_diagnostic.py` |
| Wiring, background warm-up, status text | `voice_auth/gui/controller.py`, `voice_auth/gui/voiceid.py`, `app.py` |
| Tests | `tests/test_ecapa_integration.py` |

- Model: `speechbrain/spkrec-ecapa-voxceleb`, revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`
  (Apache-2.0), files in `D:\ECAPA-MODELS\spkrec-ecapa-voxceleb`, verified by SHA-256 before use;
  the worker also checks the loaded weights equal `embedding_model.ckpt`. Never trained here.
- Runtime: `D:\ECAPA-ENV` (Python 3.13.13, torch 2.11.0+cpu, torchaudio 2.11.1+cpu, speechbrain 1.1.2).
  VoiceID's own environment is unchanged. The worker runs offline (`HF_HUB_OFFLINE=1`).
- Embedding: 192 values, L2-normalised; template = L2-normalised mean of the 3 enrollment
  embeddings; cosine similarity (identical to the experiments; checked by a test to 1e-4).
- Readiness: EXPERIMENTAL READY when the selection file is valid, the pipeline is 16 kHz and
  every model file matches its SHA-256 (`calibrated=False`, threshold labelled UNVALIDATED).
  Invalid file or altered model -> NOT READY (no MFCC fallback). A worker failure denies that
  attempt; the next request restarts the worker; the error is shown in the status message.
- Users enrolled before ECAPA keep their MFCC enrollment untouched; they are denied with
  "no ... template; the user must re-enroll" until they re-enroll.

## Database change (additive, reversible)

`speaker_templates(id, enrollment_ref -> enrollments(id) ON DELETE CASCADE, method, embedding,
embedding_dim, sample_count, consistency, created_at, UNIQUE(enrollment_ref, method))`, created only
when ECAPA is selected. Existing tables and `PRAGMA user_version` (1) are unchanged, so older code
still opens the database. An enrollment stores the MFCC template (as before, in `enrollments`) and
the ECAPA template in one transaction; replacing or deleting the enrollment deletes its templates.

## Launch

```
D:\FYP-LFCC-INTEGRATION\20261123-221020\project\run_voiceid.bat
```
(uses the copy's `demo_home`; the ECAPA model loads in the background; worker log:
`demo_home\logs\ecapa_worker.log`). Command line, from the project folder:

```
set VOICE_AUTH_HOME=D:\FYP-LFCC-INTEGRATION\20261123-221020\demo_home
C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe app.py models
C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe app.py enroll NEWUSER a.wav b.wav c.wav --name "Name"
C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe app.py speaker-diagnose NEWUSER test.wav
C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe app.py verify NEWUSER test.wav
```

## Turning it off / rollback

1. **Switch back to MFCC v1 (keeps everything):** delete `demo_home\artifacts\speaker_ecapa.json`
   or set `"enabled": false`. The code then behaves exactly as before; the table is ignored.
2. **Remove the table:** with the application closed, run
   `python -c "import sqlite3; c=sqlite3.connect(r'D:\FYP-LFCC-INTEGRATION\20261123-221020\demo_home\data\voice_auth.db'); c.execute('DROP TABLE IF EXISTS speaker_templates'); c.commit()"`.
   MFCC enrollments, users and logs are unaffected.
3. **Full restore:** copy the files from `D:\FYP-LFCC-INTEGRATION\backup_pre_ecapa_20261124-215543\`
   (`project\...` over the project, `demo_home\data\voice_auth.db` over the database), delete
   `voice_auth\models\ecapa_speaker.py`, `ecapa_worker.py`, `tests\test_ecapa_integration.py`,
   `docs\ecapa.md` and `demo_home\artifacts\speaker_ecapa.json`, then verify with
   `sha256sum -c MANIFEST_SHA256.txt` in the backup folder.
