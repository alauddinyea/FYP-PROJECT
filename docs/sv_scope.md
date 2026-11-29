# ECAPA-TDNN speaker verification: validation protocol and acceptance criteria

| | |
|---|---|
| Document status | **LOCKED CRITERIA, version 1.0**, written 2026-11-27 **before any held-out file was scored** |
| Applies to | The ECAPA-TDNN speaker check (`voice_auth/models/ecapa_speaker.py`), `speechbrain/spkrec-ecapa-voxceleb` revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`, selected by `demo_home/artifacts/speaker_ecapa.json` |
| Threshold under test | **0.606** (cosine similarity), exactly as configured in `speaker_ecapa.json`. It is **not re-tuned** in this protocol |
| Change rule | Sections 1–6 must not be edited once the held-out run has started. Changes are appended to section 9 with a date and a reason |
| Written by | Claude (AI assistant), under the project owner's master task of 2026-11-27 ("validate the existing similarity scoring and decision threshold"). The owner may tighten these criteria; any loosening after the result is known must be reported as such |

## 1. What is being validated

- **Score.** Cosine similarity between the L2-normalised ECAPA embedding of the test recording and the user's template. **Higher means more similar.** A test is accepted as the claimed speaker when **score ≥ 0.606**.
- **Template.** L2-normalised mean of the L2-normalised embeddings of 3 enrollment recordings (`EnrollmentService`, `settings.enrollment_samples = 3`).
- **Audio path.** The application's own: `load_audio_file` → `preprocess()` (standardise to 16 kHz mono, quality check, VAD, peak normalisation) → `EcapaEmbedder` (worker process in `D:\ECAPA-ENV`).
- **Origin of 0.606.** The balanced (FAR = FRR) threshold of a 10-speaker LibriSpeech test-clean calibration group (`experiments/speaker/ecapa_sv_20261124-211402`), rounded. On that group genuine and impostor scores did not overlap, so 0.606 lies at the lower edge of the genuine scores.

**Already seen before this document was written** (and therefore not used to decide anything here): the 2026-11-24 calibration group (10 speakers) and validation group (10 speakers, FAR 0/270, FRR 2/30 at 0.606), and the 3-speaker microphone test (27 trials, FAR 0/18, FRR 0/9 at 0.606).

## 2. Data

| Set | Contents | Role |
|---|---|---|
| **HELD-OUT** | LibriSpeech test-clean speakers **1188, 121, 1221, 2094, 2300, 2830, 2961, 3575, 3729, 4077, 4507, 4970, 5639, 672, 7729, 8224, 8230, 8455, 8463, 8555** (20 speakers, 10 F / 10 M) | **Decides V1–V3.** Verified on 2026-11-27 against both earlier trial files: **none of these speakers has ever been scored** by any speaker method in this project |
| **SUPP-ASV** | ASVspoof 2019 LA **train** bona fide (`LA_T_`), 20 speakers (studio, VCTK-derived) | Supplementary, cross-corpus. Reported only; never decides |
| **SUPP-MIC** | The 2026-11-24 microphone result (Din, Ummi, Abi) | Previously examined; cited only |

The ASVspoof evaluation partition is never accessed.

## 3. Selection and trials (fixed before scoring)

1. For each HELD-OUT speaker, list the speaker's `.flac` files in sorted order and run **the application's quality check only** (no embedding is computed).
2. Shuffle the quality-passing files with `numpy.random.default_rng(20261127 + int(speaker_id))`. The first 3 are enrollment, the next 10 are tests. A speaker with fewer than 13 quality-passing files is excluded and reported.
3. **Genuine trials:** each test file against its own speaker's template (20 × 10 = 200).
4. **Impostor trials:** each test file against every other speaker's template (200 × 19 = 3,800). These are zero-effort impostors (natural speech of a different person).
5. SUPP-ASV uses the same design with seed base 20261127 and speaker IDs as listed in the train protocol.

## 4. Acceptance criteria (at the fixed threshold 0.606)

| ID | Criterion | Limit |
|---|---|---|
| V1 | **FAR**: impostor trials accepted | **≤ 1.0%** |
| V2 | **FRR**: genuine trials rejected | **≤ 5.0%** (the same limit as the agreed anti-spoofing FRR) |
| V3 | Data size | **≥ 20 speakers and ≥ 200 genuine trials** after quality selection |

All three must pass. Point estimates decide; confidence intervals are reported, with no limit applied to them.

**Also reported, not pass/fail:** EER and its threshold, ROC AUC, d′, ROC and DET curves, score distributions, confusion matrix, per-speaker FRR and the worst impostor pairs, female/male breakdown, 95% speaker-bootstrap confidence intervals (1,000 resamples, seed 20261127), and every SUPP figure.

## 5. Procedure and safeguards

- Tool: `voice_auth/training/ecapa_validation.py`. HELD-OUT is scored **once** (an exclusive lock file is created before the first embedding and never removed by the tool).
- Inputs are read only. The `speaker_ecapa.json` and the five model files are hashed before and after the run.
- Output: a new folder under `artifacts/experiments/sv_ecapa/` with `OUTPUT_SHA256.txt`. **No embedding is saved** (only trial scores).
- If the run fails a criterion, that is the result. The threshold is not changed and the run is not repeated to make it pass.

## 6. Readiness rule

The speaker check is **READY** only when a registry record `speaker_ecapa_validation` exists for the configured ECAPA method **and** threshold, built from this protocol's HELD-OUT run, with V1–V3 passed. Otherwise it is **NOT READY**, and authentication is denied (fail-closed). Writing that record into the live database is a runtime change and needs the owner's approval.

## 7. Limitations known in advance

- LibriSpeech is read audiobook speech on varied microphones, not this laptop's microphone. A held-out pass validates the threshold on clean read speech; the in-domain microphone evidence is the 3-speaker SUPP-MIC test only.
- 20 speakers give wide confidence intervals, especially for FAR at very low rates.
- Zero-effort impostors only: no mimicry, no replay, no same-family voices (SUPP-MIC showed Din ↔ Abi as the closest pair).

## 8. Interpretation

A pass means: at 0.606, on 20 unseen LibriSpeech speakers, the measured FAR and FRR are within the limits. It does not establish performance for other microphones, languages, or populations.

## 9. Amendment log

| Date | Change | Reason |
|---|---|---|
| 2026-11-27 | Version 1.0 created before scoring | Pre-registration |
| 2026-11-27 | **Result of v1:** HELD-OUT (20 test-clean speakers) at 0.606: V1 PASS (FAR 0/3,800), **V2 FAIL (FRR 24/200 = 12.0%)**, V3 PASS. Threshold 0.606 NOT validated; it was not changed and the set was not re-run | Recorded result |
| 2026-11-27 | **Version 2 (recalibration), written before any v2 data was scored. Approved by the project owner on 2026-11-27 (option A).** (1) **CAL-SV:** all **40** LibriSpeech test-clean speakers (the 20 of 2026-11-24 and the 20 v1 HELD-OUT speakers; all previously examined, so used for calibration only). Per-speaker selection as §3 (quality-passing files, seed 20261127 + speaker ID, 3 enrollment + 10 tests): 400 genuine, 15,600 impostor trials. (2) **Threshold rule:** `compute_eer` threshold on CAL-SV (genuine = 1), `round(T, 4)`. Not adjusted afterwards. (3) **HELD-OUT-2:** **40 speakers of LibriSpeech train-clean-100** (local copy `C:\datasets\LibriSpeech\LibriSpeech\train-clean-100`, checksum-verified 2026-10-30; no file of the project has ever referenced it, so no speaker has been scored). Drawn **before scoring** from the sorted train-clean-100 speaker IDs in `SPEAKERS.TXT`: 20 female and 20 male, `numpy.random.default_rng(20261127).choice` without replacement within each sex. Same per-speaker selection and trial design: 400 genuine, 15,600 impostor. Scored **once** (lock `HELDOUT2_SCORING.lock`). (4) **Criteria V1–V3 unchanged** (FAR ≤ 1.0%, FRR ≤ 5.0%, ≥ 20 speakers and ≥ 200 genuine trials); they apply to HELD-OUT-2 at the CAL-SV threshold. (5) If a criterion fails, the speaker check stays NOT READY; no further recalibration without a new amendment. (6) On a pass, `speaker_ecapa.json` gets the new threshold (verified backup first) and the validation record is registered | v1 showed the threshold was too strict (EER 1.0% at 0.304; max impostor 0.475). The threshold came from a 10-speaker group with no score overlap; 40 speakers determine the EER point far better. A new, never-scored held-out set is needed because v1's set has been examined |
| 2026-11-27 | **Result of v2:** CAL-SV threshold **0.3505** (calibration EER 0.75%). HELD-OUT-2 (40 train-clean-100 speakers, once): **V1 FAIL (FAR 183/15,600 = 1.17%)**, V2 PASS (FRR 0/400), V3 PASS; EER 0.25% at 0.417. Not applied; speaker check stays NOT READY | Recorded result. Cause: the EER-point rule targets FAR = FRR, leaving almost no margin under the 1% FAR limit (calibration FAR was already 0.74%); errors concentrated in same-gender pairs (same-gender FAR 2.4%) |
| 2026-11-27 | **Version 3 (operating-point rule), written after the v2 result and BEFORE HELD-OUT-3 was drawn or scored; within the owner's 2026-11-27 approval.** (1) **CAL-SV3:** the pooled trials of the v2 CAL-SV run (40 test-clean speakers) and the v2 HELD-OUT-2 run (40 train-clean-100 speakers), read from their SHA-verified `trials.csv` (no new embeddings): 800 genuine, 31,200 impostor. Both sets are now examined and are used for calibration only. (2) **Threshold rule (security-first fixed-FAR point):** with n impostor scores and k = floor(0.001 · n), T3 = the smallest value above the (k+1)-th highest impostor score, so that the share of impostor scores ≥ T3 is ≤ 0.1%; then **rounded up** to 4 decimals (rounding can only lower FAR). The rule was chosen after looking at the calibration data (allowed: calibration only); expected about 0.437. (3) **HELD-OUT-3:** 40 further train-clean-100 speakers, never scored: exclude the 40 HELD-OUT-2 speakers, sort the remaining IDs numerically, draw 20 F then 20 M with one `numpy.random.default_rng(20261128)` without replacement. Same per-speaker selection and trial design (400 genuine, 15,600 impostor). Scored **once** (lock `HELDOUT3_SCORING.lock`). (4) **Criteria V1–V3 unchanged.** (5) If a criterion fails, the speaker check stays NOT READY and **no further attempt is made in this work**; all three attempts (v1, v2, v3) are reported | A fixed low-FAR operating point is the usual choice for a security check. The pooled 80-speaker calibration gives FAR 0.10% / FRR 1.4% near 0.437, i.e. margin on both limits. Each attempt uses never-scored speakers, so each validation is independent; reporting all attempts avoids hidden selection |
