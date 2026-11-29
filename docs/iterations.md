# Development iterations (Spiral model)

Each iteration: objectives → risks → implementation → tests → evaluation → next.

## Iteration 1: Phase 1, project foundation (2026-10-22)

- **Objectives:** project structure, isolated environment, dependency pinning, initial docs.
- **Risks found:**
  - The system Python is 3.14, but TensorFlow 2.21 ships wheels only up to 3.13
    (confirmed against PyPI). **Mitigation:** project venv on Python 3.13.13 via `uv`.
  - librosa resolved to 1.0.0 (new major version), so API compatibility had to be
    verified by tests.
  - The FYP proposal PDF was not in the project folder, so scope comes from
    the master prompt only.
- **Result:** venv with TensorFlow 2.21.0 CPU, librosa 1.0.0, numpy 2.5.4 and
  the rest of `requirements.txt`; `python app.py check` passes.

## Iteration 2: Phase 2, audio, database, enrollment (2026-10-22)

- **Objectives:** recording, preprocessing, quality checks, MFCC, SQLite, enrollment, tests.
- **Implemented:** `audio/` (recorder, preprocessing, quality_check),
  `features/mfcc_extractor.py`, `database/` (schema v1, manager),
  baseline speaker embedder and verifier, `EnrollmentService`, CLI commands.
- **Issue found by testing:** with loud background noise, the energy VAD labels
  the whole recording as speech, so the first SNR estimate (speech frames vs.
  pause frames) could not be computed and a noisy recording passed with only
  a warning. **Fix:** a VAD-independent SNR estimate from frame-energy
  percentiles. The estimate now tracks the injected noise level 1:1
  (49 → 4 dB for −65 → −20 dBFS noise).
- **Result:** 59 automated tests pass. CLI smoke test passed: enroll with a silent
  sample is rejected, enroll succeeds, users, backup, delete, missing file.
- **Not yet verified:** live microphone recording quality with a real voice
  (needs the user, via `python app.py mic-test`).

- **Manual check by the user (2026-10-22):** live microphone test passed
  (speech 3.95 s / 4.00 s, −21.8 dBFS, SNR 20.5 dB, no clipping).

## Iteration 3: Phase 3, machine learning (2026-10-23)

- **Objectives:** anti-spoofing CNN, training/inference/evaluation, metrics,
  speaker-verification evaluation, speaker-model recommendation.
- **Implemented:** `utils/metrics.py`, `models/antispoof_model.py`,
  `models/model_manager.py`, `training/` (asvspoof, feature_pipeline,
  train_antispoof, evaluate_antispoof, evaluate_speaker, plots), the
  `app.py models` command, and 32 new tests.
- **Risks addressed:**
  - Training and inference feature mismatch: shared preprocessing; feature
    settings stored with the model, and loading is refused on a mismatch.
  - Data leakage: normalization from train only; dev for early stopping and
    threshold; eval only in the evaluation script; tuning on eval is refused.
  - Windows multiprocessing: TensorFlow is never imported by worker
    processes (lazy imports); verified with `--workers 3`.
  - ASVspoof silence shortcut: removed by the shared VAD trimming.
- **Findings:**
  - A briefly trained model reached EER 0% on the synthetic task, yet scored
    everything above 0.5, so a fixed 0.5 threshold accepted every spoof. This
    led to `--apply-threshold` (dev EER threshold).
  - The baseline speaker scores are compressed into about 0.89–1.0, so the
    default speaker threshold of 0.80 is meaningless until calibrated. This
    led to the ECAPA-TDNN recommendation (speaker_verification.md).
- **Result:** 91 tests pass. **No training on real data yet** (dataset not
  available).

## Iteration 4: real-data pipeline trial and safeguards (2026-10-23)

- **Objectives:** install the dataset, run a small real-data pipeline trial,
  and fix whatever it reveals before any full training.
- **Dataset:** ASVspoof 2019 LA extracted to `C:\datasets\ASVspoof2019\LA\LA`
  (the zip adds an extra `LA` level). All protocol-listed train/dev/eval
  files are present (see dataset_setup.md).
- **Trial (pipeline test only, not a result):** 3,000 train / 3,000 dev
  files, 3 epochs, `--no-register`. Dev AUC 0.838 (exact), EER 21.4% at
  threshold 0.106. At the default 0.5 every file was classified as spoof
  (F1 0.000). Keras `val_auc` fell from 0.835 to 0.500 over the epochs.
- **Investigation:** labels and metrics were correct. Inference-mode scores
  were squeezed into 0.09–0.14, while training-mode scores spread across 0–1.
  Cause: BatchNorm running statistics barely updated (momentum 0.99, 47
  steps per epoch); in addition, selection on unweighted dev loss favoured
  the collapsed epoch. The train subset collapsed too, so this was not
  overfitting.
- **Changes:**
  1. BatchNorm momentum 0.9.
  2. Early stopping and LR reduction on dev AUC.
  3. Collapsed-score check: inference-mode dev spread (p95 − p5) < 0.10 →
     saved as `collapsed`, not registered, exit code 3.
  4. Fail-closed readiness: anti-spoofing needs a full eval record at the
     configured threshold; speaker verification needs an evaluation record
     at the configured threshold. `load_antispoof()` refuses unless READY.
  5. End-to-end test enlarged (24 files per class, 6 epochs) so its model
     passes the collapse check.
- **Result:** 95 tests pass. Both checks NOT READY. The trial model
  (`v20261023-202533`, old architecture) is unregistered and kept for the record.
- **Safeguard re-trial (2026-10-24, pipeline test only, not a result):** same
  command and subset (3,000 train / 3,000 dev files, 3 epochs, `--no-register`),
  BatchNorm momentum 0.9. Exit code 0; the model was **not** rejected as
  collapsed. Dev AUC 0.869 (exact), EER 19.24% at dev EER threshold 0.9644;
  inference score spread (p95 − p5) 0.48 (first trial ≈ 0.03). Dev `val_auc`
  per epoch 0.835 → 0.869 → 0.708; the best epoch (2) was restored. The
  scores are now skewed high (median 0.91), so at the default 0.5 almost every
  file was accepted as bona fide (accuracy 15%, F1 0.195): the threshold must
  come from dev. Artifact
  `artifacts/antispoof/v20261024-130248/`, unregistered; thresholds unchanged;
  both checks NOT READY. The dev partition also selected the epoch, so these
  numbers are optimistic and must not be reported as results.
- **Threshold calibration fix (2026-10-24):** training calibrated the
  threshold on dev scores from one 4 s crop per file, while eval and live
  use average sliding windows. Eval could also be used to pick a threshold
  (`--threshold`, `--limit`, re-runs). Changes: training no longer sets the
  threshold (`--apply-threshold` refused); `evaluate_antispoof --partition
  dev --apply-threshold` calibrates on the live path and writes a
  `calibration` record; eval is refused unless the threshold is that
  calibration, runs once per model, and accepts no `--threshold`/`--limit`;
  readiness also requires eval EER ≤ 15% (provisional project criterion,
  fixed before any eval result). 103 tests pass; both checks NOT READY.
- **Not yet verified:** that the safeguards produce a non-collapsed, stable
  model on the full train partition.

## Next: Iteration 5, Phase 3 completion and Phase 4

- Full training → dev calibration (`evaluate_antispoof --partition dev
  --apply-threshold`) → one eval run → results log.
- Decision on the ECAPA-TDNN integration (dependencies need approval).
- Phase 4: authentication decision engine (fail-closed on missing or untrained models).
