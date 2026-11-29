# Testing

## Automated tests

```powershell
.venv\Scripts\activate
python -m pytest            # whole suite
python -m pytest -k quality # subset by name
```

The suite uses **synthetic signals only** (harmonic "voice-like" tones with
pauses and controllable noise). It needs no microphone, dataset or trained
model, so it runs anywhere.

| File | Covers |
|---|---|
| `tests/test_audio.py` | mono/resample/normalize; quality checks (good, silent, too short, too long, clipping, noisy, moderate noise, white noise); NaN/empty input; file load/save, missing/unsupported/corrupt files; MFCC shapes, deltas, CMVN, fixed-length framing |
| `tests/test_database.py` | schema init/idempotency, newer-schema refusal; user CRUD; SQL-injection-style IDs stored literally; enrollment round-trip and replacement; cascade delete incl. logs; log filters; settings round-trip/validation; model registry; backup; user-ID validation |
| `tests/test_enrollment.py` | successful enrollment; no raw audio by default; insufficient-quality rejection creates no user; invalid/duplicate IDs; re-enrollment; NaN audio; research-mode raw audio storage and deletion; baseline speaker sanity check; verifier threshold and method mismatch |

| `tests/test_metrics.py` | EER (perfect separation, hand-computed example, random ≈ 0.5, single-class error), FAR/FRR, accuracy/precision/recall/F1/confusion matrix, invalid input |
| `tests/test_antispoof.py` | CNN shape/size, BatchNorm momentum 0.9, sliding windows, class weights; score diagnostics detect collapsed scores; training on a synthetic separable task (AUC > 0.9) writes all artifacts, selects on `val_auc` and produces spread-out inference scores (dev and unseen audio); a forced-collapse model is saved as `collapsed`, refused by `load` and NOT READY even if registered; load + predict; batched = single scoring; refusal on settings mismatch, missing/untrained/corrupt model; **anti-spoofing readiness**: NOT READY with no record, dev only, calibration only, `eval_subsetN` only, malformed eval record, eval without a valid dev calibration (missing, from eval, empty, no threshold, other threshold), eval at another threshold, eval EER above 15% (0.20, 0.1501) or missing/NaN, threshold changed later; READY only when dev-calibrated with a full eval at that threshold and EER ≤ 15% (0.15 exactly passes); **speaker readiness**: NOT READY with no record, mismatched threshold, no trials/threshold, threshold changed later; READY only at the evaluated threshold |
| `tests/test_training_pipeline.py` | ASVspoof protocol parsing, missing dataset/audio, bad labels, stratified subsets, feature cache reuse incl. corrupt files; **end-to-end** on a fake LA folder (24 files per class, 6 epochs; must pass the collapsed-score check): training leaves the threshold unchanged → eval refused before calibration → dev `--apply-threshold` on the live path writes the calibration and sets the threshold → full eval at that threshold (per-attack EER) → READY → second eval refused → manual threshold change is NOT READY; `train_antispoof --apply-threshold` refused; `evaluate_antispoof` refuses `--apply-threshold` outside the full dev partition (eval, train, `--limit`, `--threshold`, `--version`) and `--threshold`/`--limit` on eval; clean failure without dataset/model; `evaluate_speaker` on a folder, threshold application, refusal to tune on eval |

The synthetic "spoof" class (voice band-limited to 3 kHz) is deliberately
easy. It shows that the training and inference code works, **not** that the
model detects real spoofing.

The synthetic speaker test is a **sanity check of the code only**. It says
nothing about biometric accuracy on real voices, which must be measured on
real data (Phase 3).

## Results log

| Date | Phase | Result |
|---|---|---|
| 2026-10-22 | 1–2 | 59 passed (Python 3.13.13, Windows 11) |
| 2026-10-23 | 3 | 91 passed in ~22 s (CPU). Multiprocess feature extraction (`--workers 3`) verified manually on a fake dataset. |
| 2026-10-23 | 3 (safeguards) | 95 passed in ~30 s after the BatchNorm, dev-AUC selection, collapsed-score and readiness changes. |
| 2026-10-24 | 3 (calibration) | 103 passed in ~32 s after dev calibration on the live scoring path, eval protection and the 15% eval-EER criterion. |

## Manual checks (Phase 2)

1. `python app.py check`: all dependencies `[ok]`, microphone found.
2. `python app.py mic-test`: speak normally, then confirm the report shows no errors.
   Repeat silently (expect "silent"), and very close/loud (expect "clipping").
3. Enroll from three WAV files, list users, delete the user, and confirm that
   `python app.py users` shows nothing.
