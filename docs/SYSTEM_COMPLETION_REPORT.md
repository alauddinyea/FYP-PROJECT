# VoiceID — System Completion Report

**Date:** 2026-11-27 (updated after the owner's approval of all Step 5 actions) · **Master project:** `D:\FYP ALAUDDIN PROJECT NEWEST` · **Prepared by:** Claude (AI assistant) for the project owner

## 1. Summary

VoiceID is a working, fail-closed desktop voice-authentication system: **LFCC-GMM anti-spoofing (A01 scope)** followed by **ECAPA-TDNN speaker verification**.

| Check | Live state | Remaining |
|---|---|---|
| Speaker verification (ECAPA-TDNN) | **READY**: threshold 0.4373, validated on 40 never-scored speakers (FAR 0.42%, FRR 0.75%), registered | — |
| Anti-spoofing (LFCC-GMM, A01) | **Dataset A01 READY** (registered; T = 0.1657 applied); **operationally NOT READY** | Microphone validation M1–M3 |
| **Authentication** | **Still denied for everyone** (both checks must be READY) | One recording session |

**One blocker remains, and it can only be solved with people:** ≥ 30 fresh genuine recordings from ≥ 5 consenting speakers, recorded and scored once ([MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md)). If M1–M3 pass, one command makes anti-spoofing READY. The users then re-enroll (screened) and the system can grant access. If M1 fails (more than 1 of 30 genuine recordings rejected), that is the result, and it must be reported as such.

## 2. What was done

| Phase | Work | Result |
|---|---|---|
| A. Audit | Full audit; baseline suite | 560 passed, 1 skipped |
| Backups | `pre_completion_20261127-004215` (project + demo_home) and one verified backup before every live change (`backups\step5_*`, 5 folders) | Verified |
| B. LFCC-GMM A01 | Locked protocol Steps 1–3 (`a01_scope.py`) | T = 0.1657; independent A01 EER **0.13%**, FAR **0.00%** (optimistic: risk L15) |
| C. ECAPA-TDNN | Three pre-registered validations on never-scored speakers (`ecapa_validation.py`) | v1 0.606 FAIL (FRR 12%); v2 0.3505 FAIL (FAR 1.17%); **v3 0.4373 PASS** (FAR 0.42%, FRR 0.75%) |
| D. Integration | Two-level A01 readiness; ECAPA requires a passing validation record; Step 5 commands with backups | Fail-closed |
| **Step 5 (approved)** | `register-a01`, `apply-a01-threshold`, `apply-sv-threshold`, `register-sv` executed on the live `demo_home` | See [DATABASE_AND_BACKUP_REPORT.md](DATABASE_AND_BACKUP_REPORT.md) |
| E. GUI | Waveform, background audio-quality feedback, dashboard levels with verified evidence | Real values only |
| F. Database | Users, enrollments, templates and logs unchanged; 2 registry records added | Integrity ok |
| G. Tests | 9 new test files; the real-model scenarios; state-dependent tests updated | See [SYSTEM_TEST_REPORT.md](SYSTEM_TEST_REPORT.md) |
| H. Launch | Launcher resolves Python automatically; launch test passed | — |
| I. Docs | 9 reports + [MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md) | — |

## 3. Definition of done — honest status

| Item | Status | Evidence / reason |
|---|---|---|
| Desktop application launches | **DONE** | Launch test |
| Registration and voice enrolment work | **DONE** | Real-model scenario tests |
| Existing database records preserved | **DONE** | 4 users, 4 enrollments, 3 templates, 10 logs unchanged; 2 registry rows added (approved) |
| LFCC-GMM A01 calibration | **DONE** | T = 0.1657 |
| LFCC-GMM A01 validation | **DONE (dataset level)** | D2/D3 pass; L15 caveat; registered |
| Genuine microphone validation | **NOT DONE** | Needs participants (runbook ready) |
| ECAPA-TDNN speaker verification works | **DONE** | Real-model scenarios |
| Speaker threshold validated | **DONE** | v3 PASS on 40 held-out speakers; registered |
| Both models integrated | **DONE** | Spoof check → speaker check → both must pass |
| Authentication decisions correct | **DONE** | 8 required scenarios with real models |
| Spoofs rejected (validated A01 conditions) | **DONE** | 0/3,413 IND-SPOOF accepted; A01 replays and files rejected |
| Impostors rejected (validated conditions) | **DONE, with a caveat** | Held-out FAR 0.42%; own microphone 17/18 rejected (Din ↔ Abi accepted once, 0.4396) |
| Fail-closed behaviour | **DONE** | Missing model, NOT READY, poor quality, DB failure |
| Automated tests pass | **DONE** | [SYSTEM_TEST_REPORT.md](SYSTEM_TEST_REPORT.md) |
| GUI displays actual results | **DONE** | Engine, registry and hash-verified evidence only |
| Backup and integrity verification | **DONE** | Backups before every change; outputs hashed |
| Documentation | **DONE** | `project/docs/` |
| **Live authentication of a real user** | **NOT YET** | After the microphone session and re-enrollment |

## 4. Things the reader must know

1. **A01 is a TTS attack, not replay.** Physical replay is not validated.
2. **The A01 independent result is optimistic (L15).** The conservative dev A01 figure is 2.81% (EER and FAR).
3. **The speaker threshold needed three attempts.** Criteria were fixed before every run; only the threshold rule changed. All attempts are reported.
4. **Din ↔ Abi:** one impostor trial on the laptop microphone passed the speaker check at 0.4373.
5. No result was tuned on its own test data; every once-only evaluation ran once. The ASVspoof evaluation partition was never accessed, and nothing was committed to Git.

## 5. Next steps

1. Run the microphone session ([MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md) §0–§3).
2. If it passes: re-enroll the users (§4) and run the live check (§5).
3. Re-run the test suite and record the final demonstration.
