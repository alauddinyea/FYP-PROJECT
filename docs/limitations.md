# Limitations and known vulnerabilities

This is an academic research prototype. It has **not** been independently
security-audited and must not be used to protect real systems or data.

## Speaker verification

- The current speaker representation (MFCC mean/std + cosine similarity) is a
  **baseline**. It is sensitive to microphone, room acoustics, health and
  spoken content, and it is known to be far weaker than neural speaker
  embeddings (x-vector, ECAPA-TDNN). MFCC similarity alone does **not**
  provide reliable biometric security.
- The default `speaker_threshold` (0.80) is **not calibrated and far too
  permissive** for this baseline. Its cosine scores fall in a narrow band
  (about 0.89–1.0 even for clearly different synthetic voices; see
  speaker_verification.md), so 0.80 would accept almost anyone. Calibrate it
  with `evaluate_speaker` on real multi-speaker data and report FAR/FRR.
  Speaker verification stays NOT READY until the threshold has a dev
  calibration record and an evaluation at that threshold on other data;
  the uncalibrated default can never be READY. Evaluations write to the
  database only with `--register`.
- The readiness rule compares data *sources* by name (for example the ASV dev
  protocol against the train speakers, or two folder names). It cannot tell
  whether two differently named folders contain the same speakers, so
  held-out data must be chosen honestly. The speaker records are also not
  tied to the MFCC feature settings. Re-evaluate after changing them.
- The available speaker data is small: the ASVspoof dev protocol has 10
  target speakers and the train partition 20 held-out speakers, all clean
  studio recordings, so the EER has wide uncertainty and says little about
  live microphones.
- Text-independent: the user may say anything. A fixed passphrase would
  reduce variability but is not part of the current design.

## Anti-spoofing

- **The trained model does not meet the acceptance criterion.** The active
  MFCC CNN (`v20261024-155856`, trained on the full ASVspoof 2019 LA train
  partition) has a dev EER of 12.41% but a full eval EER of 30.05%, above the
  15% maximum, so the check is NOT READY and every authentication attempt is
  denied. Dev-only held-out-attack experiments (not yet written up in
  training.md) show weak
  generalization to attacks absent from training: with A04 (waveform
  concatenation) held out, every feature and network tried (MFCC, LFCC,
  augmented LFCC, LCNN) scored 52–60% EER, worse than chance.
- The unit tests verify the CNN and pipeline on a synthetic, trivially
  separable task. That shows the code learns, not that it detects spoofs.
- The default `antispoof_threshold` (0.5) is not calibrated. Sigmoid outputs
  of a class-weighted CNN are not centred on 0.5; the threshold is set to the
  dev EER threshold measured on the live scoring path
  (`evaluate_antispoof --partition dev --apply-threshold`). The check stays
  NOT READY until a full eval run has been made at that threshold.
- The 15% maximum eval EER is a **provisional project acceptance criterion**,
  chosen relative to the official ASVspoof 2019 LA baselines (about 8–10%), not
  a universal security standard. A model meeting it still accepts roughly one
  spoof in seven at the EER point. The limit is enforced but can be bypassed by
  anyone who edits the source.
- One eval run is allowed per model version, but nothing stops repeated
  retraining until a version passes. That would be indirect tuning on eval;
  the rule is procedural (develop on dev, evaluate only the final candidate).
- The dev EER operating point does not guarantee the same FAR/FRR on eval,
  especially for unseen attacks. Eval FAR at the threshold is reported but not
  gated.
- The collapsed-score limit (`MIN_SCORE_SPREAD` = 0.10) is a heuristic. It
  catches the observed failure (spread ≈ 0.03) but has not been calibrated on a
  full training run, so it could in principle reject a usable model. If so,
  the model is rejected, never accepted.
- Model selection uses Keras' `val_auc`, which is approximate (200 fixed
  thresholds). When epochs tie, the earliest best epoch is kept. Reported EER
  and AUC are exact (scikit-learn).
- Dev is used for model selection, the collapse check and the threshold
  calibration, so dev metrics are optimistic. Only the single eval run is an unbiased test.
- Training uses centre 4 s crops while inference averages sliding windows.
  Dev metrics printed by training (and its model selection) use crops; the
  threshold calibration and the evaluation script use the inference path.
- min t-DCF (the official ASVspoof 2019 metric) is not implemented.
- A CNN trained on ASVspoof 2019 LA learns the artefacts of the TTS/VC
  systems in that dataset. Generalization to newer voice-cloning systems,
  other languages, and real microphones (vs. the dataset's clean studio
  audio) is expected to be limited and will be measured, not claimed.
- The Logical Access subset does not model **replay attacks** (recording
  played through a loudspeaker). Physical Access data would be needed.
- An attacker with access to the model could craft adversarial audio.

### LFCC-GMM backend and its diagnostic (isolated integration copy)

- The selectable LFCC-GMM (`heldout_A01`, spoof GMM trained on A02–A06) has a
  dev EER of 3.14% on the unseen A01 attack but 15.11% over all dev attacks,
  and it does not detect A04 (≈46% EER). No eval-partition result exists.
- Its LLR threshold **0.0 is UNCALIBRATED**. A read-only speaker-separated dev
  analysis (Phase 2) found that the balanced Group 1 threshold (−0.0729) did
  not transfer: Group 2 FAR 10.05% vs 8.45% at 0.0, with only 5 spoof-bearing
  dev speakers per group (95% CI for FAR ≈ 0.6–22%). 0.0 is kept; it is not a
  validated operating point.
- The formal readiness gate stays **NOT READY** (it needs a registered dev
  calibration and an eval record with EER ≤ 15%), so authentication is always
  denied with this backend. This is intended, not a defect.
- The **Anti-spoof test** page and `app.py antispoof-diagnose` show the LLR and
  a BONAFIDE/SPOOF label at the uncalibrated threshold. They are diagnostics:
  not an authentication decision, never logged, never used by the
  authentication engine. A label from a few recordings says nothing about
  general accuracy.
- Diagnostic observations on the developer's microphone (illustration only):
  genuine recordings score lower than ASVspoof studio audio (e.g. one genuine
  recording at −0.17 → SPOOF), A01 replays scored −2.4 to −3.7 (SPOOF), and
  only 1 of 4 modern AI-generated voices was labelled SPOOF (at −0.05).
  Modern TTS is outside the training data; calibration cannot fix this.
- Recordings that fail the quality check (too short, silent, clipped, noisy)
  are not scored, as in authentication. The experiment's offline scorer
  (`gmm_infer`) does not apply the quality gate, so it can score files the
  application rejects; for files that pass, both give the identical LLR.

## Audio quality checks

- Voice activity detection is energy-based (`librosa.effects.split`), not a
  trained VAD. Background speech, music or TV will be treated as speech.
- The SNR estimate (90th vs 10th percentile frame energy) underestimates SNR
  for recordings with no pauses at all, so such recordings may be rejected as noisy.
- The spectral-flatness threshold (0.45) for rejecting broadband noise is a
  heuristic validated only on synthetic signals so far.

## Authentication decision and enrollment

- The decision engine is only as good as its two checks. Its tests (fakes and
  an untrained temporary CNN) prove the decision logic and the fail-closed
  behaviour, not accuracy or security. While either check is NOT READY, as
  now, every attempt is denied by design.
- Enrollments made while anti-spoofing is NOT READY are stored as
  unscreened and can never be used to authenticate; those users must
  re-enroll once the check is READY. Screening uses the same anti-spoofing
  model and threshold, so it inherits that model's weaknesses.
- The under-two-second verification requirement has **not been measured**:
  while the checks are NOT READY the engine stops before any model runs.
  `processing_ms` and the per-stage timings are recorded for every attempt,
  but a timing on a READY model (cold first load and warm) is still needed.
  The first load of TensorFlow and the model may take longer than later
  attempts.
- The person authenticating sees only "Access granted." or "Access denied.",
  but `app.py verify` prints the detailed reason (a developer tool), and the
  log stores it.
- Authentication logs (claimed user IDs, scores, decisions, reasons, times)
  are stored unencrypted in the same SQLite file; they are deleted with the
  user.

## System

- Templates are stored unencrypted in a local SQLite file. Anyone with access
  to the user's Windows account can read or modify them. The database is not
  tamper-proof.
- There is no liveness challenge (random phrase), rate limiting or lockout
  after failed attempts.
- Single-machine, single-user desktop design; no account recovery. The
  desktop GUI is not implemented yet; the system is used through `app.py`.

### Speaker verification diagnostic and S2 (isolated integration copy)

- The *Speaker test* page / `speaker-diagnose` show MATCH / NO MATCH at the uncalibrated
  threshold 0.8, which accepted almost every impostor in development experiments; MATCH
  does not prove identity. They do not run anti-spoofing and are not authentication.
- S2 (`mfcc_stats_s2_v1@…`) is experimental and not active. Its statistics were fitted on
  ASVspoof dev studio speech; on the developer's own microphone recordings it ranked other
  speakers above the genuine speaker. It has no calibrated threshold. Using it would need
  re-enrollment of every user.
