# Architecture

## Layers

```
                 +-------------------------------+
                 |  GUI (Tkinter/ttk, Phase 5)   |   app.py CLI (now)
                 +---------------+---------------+
                                 | calls services only, no business logic
          +----------------------+----------------------+
          |                                             |
+---------v----------+                     +------------v-------------+
| EnrollmentService  |                     | AuthenticationService    |
| (authentication/)  |                     | (fail-closed decision)   |
+---------+----------+                     +---+----------------+-----+
          |                                    |                |
          |   +--------------------------------+                |
          |   |                                                 |
+---------v---v---------+   +------------------------+  +-------v---------------+
| Audio pipeline        |   | Speaker verification   |  | Anti-spoofing CNN     |
| audio/preprocessing   +-->| models/speaker_verif.  |  | models/antispoof (Ph3)|
| audio/quality_check   |   | (separate model)       |  | (separate model)      |
| features/mfcc         |   +------------------------+  +-----------------------+
+-----------------------+
          |
+---------v-------------+
| DatabaseManager       |  SQLite: users, enrollments, models, auth_logs, settings
+-----------------------+
```

Speaker verification and anti-spoofing are independent components with
independent thresholds. Neither may be skipped: if either check is NOT
READY, authentication fails (see "Authentication decision" below).

## Authentication decision (`authentication/authentication_service.py`)

`AuthenticationService.authenticate(user_id, audio, sample_rate)` runs, in order:

1. Validate the claimed user ID; the user must exist and have an enrollment.
2. Both checks must be READY (`ModelManager.antispoof_status()` and
   `speaker_status()`). Otherwise the attempt fails here: no audio is scored
   and no model is loaded.
3. The enrollment must have been anti-spoof screened
   (`quality["antispoof_screened"] is True`); unscreened enrollments, including
   older ones without the flag, must be re-enrolled.
4. Preprocess and quality-check the attempt (same pipeline as enrollment).
5. Anti-spoofing: `ModelManager.load_antispoof()` then `AntiSpoofDetector.predict`;
   passes if `score >= antispoof_threshold`.
6. Speaker verification: the embedder's vector against the stored template
   with `SpeakerVerifier` (cosine); passes if `score >= speaker_threshold`.
   Steps 5 and 6 both run, so both scores are logged.
7. Decision: `ACCESS GRANTED` only if both checks ran and passed;
   `ACCESS DENIED: SPOOF SUSPECTED` if anti-spoofing failed (reported first
   when both fail); `ACCESS DENIED: VOICE MISMATCH` if only the speaker check
   failed; `AUTHENTICATION FAILED` for everything else (a check NOT READY,
   unknown user, no or unscreened enrollment, poor audio, template from another
   method, non-finite score, any exception).

Fail-closed rules: there is a single granting path; thresholds are read
from the settings and never changed; no default or substitute model exists.
Every attempt is logged in `auth_logs` (claimed user, both scores,
thresholds and pass flags, decision, detailed reason, `processing_ms`; never
audio or embeddings; an invalid ID is logged as `<invalid>`), and an attempt
whose log entry cannot be written is not granted. The person authenticating
only sees "Access granted." or "Access denied."; the detailed reason is for
the log (the `app.py verify` command, a developer tool, prints it too).

`processing_ms` runs from receiving the audio to the decision (recording
time excluded). `AuthResult.timings_ms` adds per-stage times (preprocess,
antispoof, speaker, log, total). The anti-spoofing model is cached by
`ModelManager` after its first load; `warm_up()` loads it in advance when it
is READY.

Command line: `python app.py verify USER FILE` (exit code 0 only if access is
granted) and `python app.py auth-log [--user USER] [--limit N]`.

## Enrollment anti-spoofing screening

`EnrollmentService` takes an optional `model_manager`. When anti-spoofing is
READY, every enrollment sample must also pass that check (a rejected sample
counts as invalid, and its report records the score); if the READY model
cannot be loaded, enrollment fails. While anti-spoofing is NOT READY,
enrollment is still permitted but is stored with
`quality["antispoof_screened"] = False`, a warning is returned, and the
authentication engine refuses that enrollment until the user re-enrolls
with screening. `app.py enroll` always passes the application's model manager.

## Audio pipeline (identical for enrollment, training and authentication)

1. Load (file) or record (microphone) → float32
2. Convert to mono; resample to 16 kHz (`soxr_hq`); remove DC offset
3. Quality assessment on the *un-normalized* signal:
   - duration ≤ `max_duration_seconds`
   - RMS level ≥ `min_level_dbfs` (silence / too quiet)
   - voiced duration ≥ `min_speech_seconds` (energy VAD, `vad_top_db`)
   - clipping ratio ≤ `max_clipping_ratio`
   - SNR estimate ≥ `min_snr_db` (90th vs 10th percentile frame energy)
   - spectral flatness of voiced audio ≤ 0.45 (rejects broadband noise)
4. Keep only voiced segments; peak-normalize to 0.95
5. Features: MFCC (20 coefficients, 40 mel bands, 25 ms window, 10 ms hop),
   optionally with Δ and ΔΔ

## Speaker representation (current baseline)

`MfccStatsEmbedder`: mean and standard deviation of MFCC c1–c19 over voiced
frames (38 dimensions), L2-normalized. Enrollment averages the embeddings of
N valid samples (default 3) into one template and records the mean pairwise
cosine similarity as a consistency measure. Verification uses cosine
similarity against `speaker_threshold`. This is a **baseline**: see
[speaker_verification.md](speaker_verification.md) for its limitations and
the ECAPA-TDNN upgrade plan.

The template stores the name of the method that produced it. A template made
by one method cannot be compared with another method's output; the user must
re-enroll.

## Anti-spoofing model

- **Input:** MFCC + Δ + ΔΔ (60 × 400 frames, about 4 s), standardized with
  per-coefficient mean/std from the **training partition only**. No
  per-utterance CMVN is applied, because spectral/channel offsets can be
  spoofing cues. MFCC is the configured (and registered) feature; LFCC, the
  full log-power spectrogram and an LCNN network exist only as dev-only
  experiment options (`train_antispoof --features/--model`), refused unless
  combined with `--no-register` or `--exclude-attacks`, so they never become
  the active model.
- **CNN:** 4 × [Conv 3×3 → BatchNorm (momentum 0.9) → ReLU → MaxPool 2×2]
  (16/32/64/64 filters) → global average pooling → Dropout 0.3 → Dense 64 →
  Dropout → sigmoid. Under 150k parameters, so it trains on a CPU.
- **Output:** P(bona fide). The check passes if `score >= antispoof_threshold`.
- **Training:** binary cross-entropy, Adam, class weights for imbalance,
  early stopping and LR reduction on **dev AUC** (best epoch restored).
  Training uses fixed 4 s crops (centre crop or repetition padding).
- **Collapsed-score safeguard:** after training, dev is scored in inference
  mode. If the 95th−5th percentile spread is below `MIN_SCORE_SPREAD` (0.10),
  the model is saved with `status: "collapsed"`, is not registered and can
  never be loaded. See training.md for the trial that motivated this.
- **Inference:** sliding 4 s windows with 50% overlap; scores are averaged.
  Evaluation uses the same path.
- **Silence:** the shared pipeline removes leading, trailing and internal
  silence before features. This also removes a known ASVspoof 2019 LA
  shortcut (silence duration correlates with the label), so results reflect
  speech content rather than silence length.
- **Artifacts:** `artifacts/antispoof/<version>/{model.keras, config.json}`.
  `config.json` stores the status, feature settings, normalization stats and
  training metadata.
- **Fail-closed loading:** `AntiSpoofDetector.load` refuses to load (raising
  `ModelNotReadyError`) if files are missing or corrupt, the status is not
  `trained` (e.g. `collapsed`), or the current feature settings differ from
  those used in training.
- **Fail-closed readiness (`ModelManager`):**
  - Anti-spoofing is READY only if the model is valid **and** its dev
    `calibration` record (made by `evaluate_antispoof --partition dev
    --apply-threshold` on the live sliding-window path) has a threshold equal
    to the current `antispoof_threshold` **and** it has a full `eval` record
    at that threshold **and** the eval EER is at most
    `MAX_ANTISPOOF_EVAL_EER` (0.15, a provisional project criterion).
    Training/dev-only and `eval_subsetN` results do not count. `load_antispoof()`
    refuses unless the check is READY.
  - Training never sets the threshold (its dev scores use 4 s crops). The
    eval run is refused unless the threshold is the dev calibration, runs once
    per model, and cannot override the threshold.
  - Speaker verification is READY only if a `speaker_threshold` calibration
    record (dev data, written by `evaluate_speaker --register
    --apply-threshold`) has a threshold equal to the current
    `speaker_threshold` **and** a `speaker_baseline` evaluation record (with
    trials) at that threshold was made on different, non-eval data. The
    uncalibrated default threshold has no calibration record, so it is never
    READY. `evaluate_speaker` writes to the database only with `--register`.
  - Changing either threshold makes that check NOT READY until it is
    re-evaluated.
- **Selectable LFCC-GMM backend (`models/gmm_antispoof.py`):** an optional
  `artifacts/antispoof_backend.json` selects two 512-component diagonal GMMs
  over 60-dim LFCC (+Δ, ΔΔ); score = mean frame LLR (bona fide − spoof),
  BONAFIDE if `LLR >= llr_threshold`. Package files are SHA-256 verified.
  Readiness is as strict as for the CNN (registered dev calibration + eval
  record `antispoof_lfcc_gmm` at that threshold, EER ≤ 15%); without it the
  backend is NOT READY and `load_antispoof()` refuses. An invalid selection
  file is NOT READY (no CNN fallback).
- **Anti-spoofing diagnostic (`models/antispoof_diagnostic.py`):**
  `run_diagnostic()` scores one recording with
  `ModelManager.load_antispoof_diagnostic()` (same package, re-verified every
  run) after the application's own `preprocess()` and quality check, and
  returns a `DiagnosticResult` (LLR, label, threshold status, readiness).
  It writes nothing, is not an `AuthResult`, and the authentication engine
  never calls it; used by the VoiceID *Anti-spoof test* page
  (`AppController.antispoof_diagnostic`) and `app.py antispoof-diagnose`.

## Evaluation metrics (`utils/metrics.py`)

Higher score = accept, for both checks. The EER comes from the ROC curve,
taken at the point where FAR and FRR are closest, and is reported together
with its threshold. The classification report gives accuracy, precision,
recall and F1 (positive class = bona fide / target), per-class figures, the
confusion matrix, FAR, FRR and ROC AUC.

## Database (schema v1)

| Table | Purpose |
|---|---|
| `users` | user_id (unique), display name, timestamps |
| `enrollments` | float32 template BLOB, method, sample count, consistency, quality metrics and the anti-spoofing screening flag/model (JSON); `ON DELETE CASCADE` |
| `models` | registered model versions, paths (relative to artifacts/), config & metrics JSON, active flag |
| `auth_logs` | timestamp, claimed user, both scores/thresholds/pass flags, decision, reason, processing time (written by `AuthenticationService` for every attempt) |
| `settings` | key → JSON value |

- Schema version is tracked with `PRAGMA user_version`; a database newer
  than the application is refused.
- Every query is parameterized; a new connection is opened per operation
  (thread-safe for GUI worker threads).
- **Retention:** deleting a user removes the user row, the template
  (cascade), the user's auth-log rows (default `purge_logs=True`) and any
  raw research audio in `data/raw_audio/<user_id>/`.

## Configuration

`voice_auth/config/settings.py` defines defaults and validation. User changes
are stored in the `settings` table. Paths are relative to the project root
or to `VOICE_AUTH_HOME`. There are no hard-coded absolute paths.
