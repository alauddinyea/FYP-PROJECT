# A01 Experiment Report — LFCC-GMM anti-spoofing (locked protocol v1.0)

**Protocol:** [a01_scope.md](a01_scope.md) (criteria locked 2026-11-25; amendment log §13 has 2026-11-27 entries) · **Tool:** `voice_auth/training/a01_scope.py` · **Runs:** `project/artifacts/experiments/a01_scope/`

## 1. Model under test

| Item | Value |
|---|---|
| Model | `heldout_A01-v20261119-173556`: two 512-component diagonal GMMs, 60-dim LFCC (20 + Δ + ΔΔ), 16 kHz, n_fft 512, window 400, hop 160 |
| Bona fide GMM | Train-partition bona fide |
| Spoof GMM | Train-partition **A02–A06 only** (19,000 utterances; `report.json` `folds.heldout_A01`). **A01 never used for training.** Checked by the tool (risk L4) |
| Score | Mean frame LLR = log p(x\|bona fide) − log p(x\|spoof); **bona fide when LLR ≥ T** |
| Scoring path | Application path: `load_audio_file` → `preprocess()` (standardise, quality check, VAD, peak normalisation) → `GmmAntiSpoofDetector`. Every 100th file was also scored with `predict()` (the authentication call): **max difference 0.0** in both runs |
| Package SHA-256 | config `b0322bed…`, bona fide `57067492…`, spoof `cb8fe4f2…`, report `c2b80eb3…`: all equal to the locked §12 values, checked before each run |

**What A01 is.** In ASVspoof 2019 LA, A01 is a **text-to-speech** system (neural waveform vocoder). It is not a physical replay attack. Every claim below is about A01 TTS audio as distributed in the dataset.

## 2. Data splits

| Set | Contents | Files (quality-passing) | Speakers | Role |
|---|---|---|---|---|
| CAL | Dev bona fide + dev A01 (`LA_D_`) | 6,264 (2,215 + 3,237) | 20 bona fide / 10 A01 | Choose T only (development figures) |
| IND-SPOOF | **Train A01** (`LA_T_`), never scored before | 3,800 (3,413) | 20 | D2 (spoof side), D3 |
| IND-BONA-DS | Dev bona fide, same scores as CAL (SHA-verified Step 2 output) | 2,548 (2,215) | 20 | D2 (bona fide side) |
| MIC | ≥ 30 fresh genuine microphone recordings, ≥ 5 speakers | **not recorded** | — | M1–M3 |

Protocol hashes match §12 (train `65a289e4…`, dev `2fedaebf…`). The **evaluation partition was never read**: path guards ran in the main process and the workers, and an audit-hook guard (`tools/guarded_run.py`) ran on every scoring run.

Quality-check exclusions: CAL 812 / 6,264 (bona fide 333, A01 479), IND-SPOOF 387 / 3,800 (10.2%). All were "too little speech detected" (< 1.0 s after VAD).

## 3. Step 2 — calibration (`step2_calibration_20261127-005310`)

| Item | Value |
|---|---|
| Threshold rule (§6) | `compute_eer` threshold on CAL, labels bona fide = 1 / A01 = 0, `round(T, 4)` |
| **T** | **0.1657** (raw 0.165736; expected 0.1657; difference 0.000000 ≤ 0.001) |
| Dev A01 EER | 2.81% · AUC 0.9967 |
| At T: FAR / FRR | 2.81% (91 / 3,237 A01 accepted) / 2.80% (62 / 2,215 bona fide rejected) |
| Consistency | All 6,264 LLRs **identical** (max \|Δ\| 0.0) to the 2026-11-25 app-path run; quality decisions identical |
| Runtime | 129 s, 8 workers |
| Inputs | Unchanged before/after (backend file, DB, model files, protocol) |

These are **development** figures. CAL has been examined many times (risk L6).

## 4. Step 3 — independent A01 evaluation (`step3_ind_spoof_20261127-005644`)

Ran **once** (lock `IND_SPOOF_EVALUATION.lock`, created 2026-11-27T00:56:44). T was read only from the SHA-verified Step 2 output (`threshold.json` SHA-256 `9a4b8157…`).

| Criterion | Value | Limit | Result |
|---|---|---|---|
| D1 dev A01 calibration recorded | T = 0.1657, n = 5,452 | must exist | **PASS** |
| D2 independent A01 EER | **0.13%** (EER threshold −0.468) | ≤ 5% | **PASS** |
| D3 A01 FAR at T | **0.00%** (0 / 3,413) | ≤ 10% | **PASS** |
| → **Dataset A01 READY** (by the locked rule) | | | **YES** |

| Also reported | Value |
|---|---|
| ROC AUC | 0.999996 |
| Confusion at T (rows true spoof / bona fide; columns predicted spoof / bona fide) | [[3,413, 0], [62, 2,153]] |
| Per-speaker FAR (20 speakers) | 0.00% for every speaker |
| Speaker bootstrap 95% CI (1,000, seed 20261125) | EER 0.00–0.24%; FAR at T 0.00–0.00%; FRR at T 1.4–4.5% |
| System level at T (quality failures count as rejections) | FAR 0.00% (0 / 3,800); FRR **15.5%** (395 / 2,548 dev bona fide) |
| LLR medians | Train A01 −4.18; dev A01 −2.85; dev bona fide +1.24 |
| Plots | `ind_roc.png`, `ind_det.png`, `ind_scores.png`, `ind_confusion.png` (and `cal_*` for Step 2) |

## 5. Interpretation and caveats (read with the numbers)

1. **New risk L15 (found after Step 3; recorded in the amendment log).** All 20 IND-SPOOF speakers also appear in the **spoof GMM's training data** as A02–A06 spoofs. The spoof GMM has therefore modelled these speakers' spoofed voices, which pushes their A01 scores down (train A01 median −4.18 vs dev A01 −2.85). D2 and D3 are **optimistic**. The speaker-disjoint estimate is the dev A01 result (EER 2.81%, FAR at T 2.81%). That also meets the limits, but it is calibration data and therefore not independent.
2. L1 (IND-SPOOF speakers' real voices trained the bona fide GMM) was expected to make FAR pessimistic. L15 acts in the opposite direction and evidently dominates.
3. L2: "independent" means new utterances and speakers, **not** a new TTS system.
4. L14: the EER compares train-speaker spoofs with dev-speaker bona fide.
5. System-level FRR (15.5%) is high on ASVspoof because many dev utterances are too short for the application's 1 s speech minimum. Live recordings are longer (the MIC protocol uses ~4–6 s prompts).

## 6. What the dataset result does not cover

A02–A06 (A04 dev EER **46.1%**, essentially undetected), A07–A19, modern TTS/VC, physical replay, and channel effects of the laptop microphone. Those are what M1–M3 and the replay study (`D:\VOICEID-REPLAY-TEST`, gates G1–G4 open) would address.

## 7. Step 4 — microphone validation: NOT DONE (blocker B1)

No fresh genuine recordings exist. The 18 + 13 earlier recordings are excluded by §8/§11 (the tool refuses their hashes). To complete:

```bat
cd /d "D:\FYP ALAUDDIN PROJECT NEWEST\project"
set PY=C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe
rem 1. Per speaker (>= 5 speakers, >= 3 never recorded for VoiceID), after signed consent:
%PY% app.py record-prompts --out D:\VOICEID-A01-MIC --speaker S01 --count 6
rem 2. Lock the manifest (quality check only; no LLR is computed):
%PY% -m voice_auth.training.a01_scope mic-lock --dir D:\VOICEID-A01-MIC --participants D:\VOICEID-A01-MIC\participants.csv
rem 3. Score ONCE at T (M1 FRR <= 5%: at most 1 rejection in 30; M3 >= 30 recordings from >= 5 speakers):
%PY% -m voice_auth.training.a01_scope mic-score --home "D:\FYP ALAUDDIN PROJECT NEWEST\demo_home" ^
     --calibration artifacts\experiments\a01_scope\step2_calibration_20261127-005310 ^
     --manifest artifacts\experiments\a01_scope\step4_mic_manifest_<timestamp>
```

Supplementary context only (previously examined, never decisive): the 18 participant recordings score LLR 0.197–1.678, so all 18 are above T. Of the sprint's 13 genuine files, 7 scored below 0.0 and therefore below T. Microphone FRR is the main risk to M1.

## 8. Run safety log

| Run | Guard | Watchdog | Exit | Inputs unchanged |
|---|---|---|---|---|
| Step 2 | active, no eval path | **did not start** (launcher quoting bug, fixed before Step 3; disclosed) | 0 | yes |
| Step 3 check-only | active | active, no trigger | 0 | — (nothing scored) |
| Step 3 | active, no eval path | active, no trigger | 0 | yes |

Logs: `D:\FYP ALAUDDIN PROJECT NEWEST\_work\logs\step2_calibration-*`, `step3_*`.

## 9. Registration (Step 5, done 2026-11-27 with approval)

The record (`python -m voice_auth.training.a01_scope record --calibration … --evaluation …`) states `scope: "A01"`, the limits, and the hashes of the evidence files. `register-a01` and `apply-a01-threshold` were run on the live `demo_home` (backups `step5_register_a01_20261127-021603`, `step5_apply_a01_threshold_20261127-021605`). The dashboard now shows **Dataset A01: READY / Operational (microphone): NOT READY**, and authentication stays denied until M1–M3 are registered ([MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md)).
