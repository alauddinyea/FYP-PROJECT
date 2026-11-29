# System Test Report

**Date:** 2026-11-27 · **Runner:** pytest 9.1.1, Python 3.13.13 (`C:\Users\User\Desktop\FYP-PROJECT\.venv`), Windows 11 · Temporary files in `D:\FYP ALAUDDIN PROJECT NEWEST\_work\` · Logs: `project\artifacts\experiments\run_logs_20261127\` and `_work\logs\`

## 1. Results

| Run | Result |
|---|---|
| Baseline (before any change) | **560 passed, 1 skipped** (intermittent Tk start), 5 min 17 s |
| Final full suite (live state after Step 5, SV v3 and the phone-MIC import tools; `final_pytest_6.log`) | **652 passed, 0 failed, 0 skipped**, 8 min 50 s |
| Live `demo_home` database, `antispoof_backend.json` and `speaker_ecapa.json`, before vs after every run | **SHA-256 identical** (final run: `30fb01d0…`, `a63fda8a…`, `aa5eedf8…`) |

81 tests were added (24 + 8 + 17 + 4 + 6 + 16, plus 6 net in `test_ecapa_integration.py`). Two existing tests were updated because the ECAPA readiness rule changed deliberately (an unvalidated threshold is now NOT READY).

**Defects found and fixed during testing.** (1) After the approved Step 5 changes, tests that hard-coded the old live values (LLR 0.0, ECAPA 0.606) failed; they now read the configured value or pin it in their temporary copy. (2) Run in a non-default module order, one existing GUI test timed out, and once the process aborted in Tcl. Cause: the cyclic garbage of many destroyed **test** windows was collected inside a GUI background thread, where Tk objects may not be finalised. Fix: an autouse fixture in `tests/conftest.py` collects garbage on the main thread after every test. The application (one window for its lifetime) is not affected. After the fix the failing order passed twice (270 passed, no warnings).

## 2. Coverage of the required areas

| Area | Tests (file) | Real models / data? |
|---|---|---|
| A Registration | `test_enrollment`, `test_gui`, `test_voiceid` (Register & Enroll), `test_scenarios` fixture | Real (scenarios) |
| B Voice enrolment | `test_enrollment`, `test_ecapa_integration` (MFCC + ECAPA templates saved atomically; ECAPA failure rejects the sample), `test_scenarios` (3 participants enrolled **and screened** by the real LFCC-GMM at T) | Real |
| C Audio preprocessing / quality | `test_audio`, `test_a01_scope` (quality pre-check never loads the model), `test_scenarios` #5 | Synthetic + real |
| D LFCC extraction | `test_gmm_antispoof`, `test_gmm_baseline`, `test_gmm_infer` | Synthetic + package |
| E LFCC-GMM scoring | `test_gmm_infer` (reproduces the experiment's scores), `test_gmm_antispoof`; Step 2/3 `predict()` path checks (max difference 0.0) | Real |
| F A01 spoof detection | `test_scenarios` #2/#4 (3 loudspeaker A01 replays + 3 dev A01 files, all rejected as spoof before the speaker check); `test_a01_scope` (24 tool tests) | Real |
| G ECAPA embedding | `test_ecapa_integration` (real model loads with verified weights; 27 microphone trials match the earlier experiment within 1e-4) | Real |
| H Speaker matching | `test_ecapa_integration`, `test_scenarios` #1/#3, `test_ecapa_validation` (8) | Real + synthetic |
| I Authentication decisions | `test_authentication`, `test_end_to_end`, `test_scenarios` | Real |
| J Fail-closed | `test_authentication`, `test_a01_readiness` (17), `test_scenarios` #6–#8, `test_registration` | Real + synthetic |
| K Database | `test_database`, `test_registration` (backup, counts unchanged, journal refusal), `test_scenarios` (no biometric data in `auth_logs`) | Copies of the live DB |
| L GUI integration | `test_voiceid` (88), `test_gui` (27), `test_gui_completion` (6: waveform, levels, real window on a demo_home copy) | demo_home copy |
| M Application launch | Launch test (§4); `test_gui_completion::test_full_window…`; `test_ecapa_integration::test_application_startup_with_ecapa` | demo_home copy |

## 3. Required authentication scenarios (`tests/test_scenarios.py`)

Real LFCC-GMM at T = 0.1657 and real ECAPA at the live threshold (0.4373 in the final run). **Readiness comes from TEST-ONLY records in a pytest temporary database**; these exercise the decision logic and are not validation results.

| # | Scenario | Input | Expected | Result |
|---|---|---|---|---|
| 1 | Genuine user + bona fide | 3 participants × 3 own-microphone recordings | ACCESS GRANTED | **9/9 granted** (LLR ≥ T, cosine ≥ threshold) |
| 2 | Genuine user's identity + A01 spoof | 3 loudspeaker replays of A01 + the 3 A01 files | SPOOF; speaker check not run | **6/6 SPOOF** |
| 3 | Impostor + genuine recording | Every cross pair (6) | VOICE MISMATCH | **6/6 rejected** |
| 4 | Impostor + spoof | A01 replay claimed as P02 | SPOOF | **Rejected** |
| 5 | Poor quality | Silence, clipped, 0.4 s | Denied before any model | **3/3 denied**; no scores computed |
| 6 | Missing model | GMM spoof file deleted; ECAPA model folder missing | NOT READY → denied; enrollment refused | **Pass** |
| 7 | Model not READY | No records; A01 dataset-only record; unvalidated speaker threshold | Denied with the specific reason | **3/3 pass** |
| 8 | Database unavailable | Log write fails on a would-be grant; user lookup fails | Never granted | **Pass** |
| + | Unscreened enrollment while READY | — | Denied (re-enroll) | **Pass** |
| + | Logs contain no embeddings or audio | — | — | **Pass** |

## 4. Launch test

`run_voiceid.bat "<_work\launch_test_home>"` (a copy of demo_home) via a wrapper. After 25 s: the launcher was running, the GUI process was alive, and the **ECAPA worker had started in the background**. Both logs were empty (no warnings or errors). The launcher selected `C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe`. The processes were stopped and the live DB was unchanged. `app.py models` on the copy reported both checks NOT READY, with the reasons. `app.py register-a01` without approval: **REFUSED** (exit 2).

**Not tested:** a supervised live session with the laptop microphone (recording → authenticate in the real window), and launching on another computer.

## 5. Validation runs (not unit tests; see the experiment reports)

| Run | Outcome |
|---|---|
| A01 Step 2 (CAL, 6,264 files) | T = 0.1657 |
| A01 Step 3 (IND-SPOOF, 3,800 files, once) | D2 0.13%, D3 0.00%: pass |
| ECAPA held-out (20 speakers, 4,000 trials, once) | FAR 0.00% pass; FRR 12.0% **fail** |
| ECAPA supplementary (ASVspoof train bona fide) | FAR 0.03%, FRR 13.5% (report only) |

## 6. How to re-run

See [INSTALLATION_AND_LAUNCH_GUIDE.md](INSTALLATION_AND_LAUNCH_GUIDE.md) §6. Tests needing the real ECAPA environment, recordings or dataset skip themselves when those are missing; on this laptop none was skipped in the final run.
