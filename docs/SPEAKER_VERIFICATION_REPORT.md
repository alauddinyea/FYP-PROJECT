# Speaker Verification Report — ECAPA-TDNN

**Protocol:** [sv_scope.md](sv_scope.md) (v1 locked before scoring; v2 and v3 in its amendment log, each written before its held-out data was drawn or scored) · **Tool:** `voice_auth/training/ecapa_validation.py` · **Runs:** `project/artifacts/experiments/sv_ecapa/`

**Verdict: VALIDATED at threshold 0.4373 (v3) and registered (live READY since 2026-11-27).** It took three pre-registered attempts, each on never-scored speakers; all three are reported below.

## 1. Implementation verified

| Item | Verified behaviour |
|---|---|
| Model | `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`, pretrained, CPU, worker process in `D:\ECAPA-ENV` (torch 2.11.0+cpu, speechbrain 1.1.2). All 5 model files match `speaker_ecapa.json` |
| Preprocessing | The same `preprocess()` as anti-spoofing (16 kHz mono, quality check, VAD, peak normalisation) |
| Embedding / template | 192-dim L2-normalised embedding; template = L2-normalised mean of the 3 enrollment embeddings (`speaker_templates`) |
| Score | **Cosine similarity; higher = more similar; match when score ≥ threshold** (`SpeakerVerifier.verify`) |
| Order | Runs only after anti-spoofing accepts; a spoof is never compared |
| Privacy | No embedding is written by the validation tools or the logs |

## 2. The three attempts (V1 FAR ≤ 1%, V2 FRR ≤ 5%, V3 ≥ 20 speakers / 200 genuine trials; unchanged throughout)

| | v1 | v2 | **v3 (registered)** |
|---|---|---|---|
| Threshold | 0.606 (inherited, from 10 speakers) | 0.3505 = EER point on 40 test-clean speakers | **0.4373** = fixed-FAR 0.1% point on 80 pooled speakers |
| Held-out set (never scored before) | 20 LibriSpeech test-clean speakers | 40 train-clean-100 speakers (seed 20261127) | **40 further train-clean-100 speakers** (seed 20261128) |
| Trials (genuine / impostor) | 200 / 3,800 | 400 / 15,600 | **400 / 15,600** |
| FAR (impostors accepted) | 0.00% (0) — pass | **1.17% (183) — FAIL** | **0.42% (65) — PASS** |
| FRR (genuine rejected) | **12.0% (24) — FAIL** | 0.00% (0) — pass | **0.75% (3) — PASS** |
| EER on the held-out set | 1.00% at 0.304 | 0.25% at 0.417 | 0.51% at 0.415 |
| Run | `librispeech_heldout_20261127-010410` | `librispeech_train100_heldout_20261127-022328` | `librispeech_train100_heldout3_20261127-023250` |

Every attempt ran once (lock files `HELDOUT_SCORING.lock`, `HELDOUT2_SCORING.lock`, `HELDOUT3_SCORING.lock`). Each held-out set was scored after its threshold and rule were fixed. The two failed runs cannot be registered (`register-sv` refuses them; tested).

**Why v1 and v2 failed.** v1: 0.606 came from a 10-speaker group with no score overlap, and it was far too strict (errors concentrated in four female speakers). v2: the EER-point rule aims for FAR = FRR, so it leaves almost no margin under the 1% FAR limit (calibration FAR was already 0.74%). Same-gender pairs pushed FAR to 1.17%. **v3** used the standard rule for a security check: fix a low FAR on calibration data (0.1%), which gives a 10× margin under V1. On calibration this gave FAR 0.099% and FRR 1.38%.

## 3. v3 details (decides readiness)

| | Value |
|---|---|
| Calibration (CAL-SV3) | Pooled trials of the v2 calibration and v2 held-out runs (80 speakers, 800 genuine / 31,200 impostor), read from SHA-verified files; no new audio. `sv_pooled80_calibration_20261127-023106` |
| Threshold | **0.4373** (smallest value with pooled FAR ≤ 0.1%, rounded up) |
| Held-out speakers | 40 train-clean-100 speakers, 20 F / 20 M, disjoint from every earlier set; 0 excluded by the quality check |
| FAR / FRR | **0.42%** (65 / 15,600) / **0.75%** (3 / 400) |
| Speaker bootstrap 95% CI | FAR 0.05–0.86%; FRR 0.0–2.0%; EER 0.0–1.0% |
| Same-gender / cross-gender FAR | **0.86%** / 0.00% |
| AUC | 0.9998 |
| Genuine min / impostor max | 0.293 / 0.524 (pair 8014 → 1088) |
| False rejections | Speaker 118: 2 of 10; speaker 8014: 1 of 10 |

## 4. Applied to the live system (approved 2026-11-27)

`app.py apply-sv-threshold` set `speaker_ecapa.json` to 0.4373 (backup `backups\step5_apply_sv_threshold_20261127-023442`). `app.py register-sv` registered `speaker_ecapa_validation` (backup `backups\step5_register_sv_20261127-023444`). The description fields were then corrected (backup `step5_fix_sv_metadata_20261127-024214`), because the first version of the command wrote the v2 wording; the threshold value was not affected. `app.py models` reports: **Speaker verification READY, threshold 0.4373 (validated on held-out speakers)**.

## 5. Own-microphone check (supplementary, previously examined; never decisive)

At 0.4373, the 27 trials of 2026-11-24 (Din, Ummi, Abi):
- **genuine 9/9 accepted** (minimum 0.675);
- **impostor 17/18 rejected, 1 ACCEPTED:** Abi's template against "Genuine din 3" scored **0.4396**, only 0.002 above the threshold. Din and Abi were already the closest pair.

This is an in-domain warning that similar voices (possibly relatives) can pass at this threshold. Three speakers cannot estimate a rate. Confirm it in the microphone session ([MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md) §5), and report it in the thesis. The threshold was **not** changed after seeing this, because that would be tuning on examined data.

## 6. Supplementary cross-corpus result

ASVspoof 2019 LA train bona fide (20 speakers) at 0.606: FAR 0.03%, FRR 13.5%, EER 0.50% at 0.487 (`asvspoof_train_bonafide_20261127-010301`). It was not re-run at 0.4373 (cross-corpus figures are context only).

## 7. Limitations

Clean read English speech (LibriSpeech); zero-effort impostors only; 40 held-out speakers; the laptop microphone is represented only by the 3-speaker supplementary set. **Three attempts were needed**: each validation is independent (fresh speakers), but a reader should know the threshold-selection rule was revised twice. The criteria themselves never changed.
