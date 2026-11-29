# VoiceID — Voice Biometric Authentication with Anti-Spoofing (FYP)

An offline Windows desktop prototype that authenticates a registered user by voice with **two independent checks, both of which must pass**:

1. **Anti-spoofing: LFCC-GMM**, scoped to **ASVspoof 2019 LA attack A01** (a text-to-speech attack). Is the audio bona fide?
2. **Speaker verification: ECAPA-TDNN** (pretrained SpeechBrain VoxCeleb model). Is it the enrolled person?

If either check fails, is unavailable, or is not READY, access is **denied** (fail-closed).

> **Academic research prototype.** Not security-audited. Validated only for A01 at dataset level; see [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

## Status (2026-11-27)

| | Status |
|---|---|
| Application, GUI, enrollment, decision engine, database | Working; launches; automated tests pass |
| LFCC-GMM A01 dataset validation | **Registered**: T = 0.1657; independent A01 EER 0.13%, FAR 0.00% (optimistic, see risk L15) |
| LFCC-GMM microphone validation (M1–M3) | **Not done**: needs ≥ 30 fresh recordings from ≥ 5 speakers ([runbook](docs/MIC_SESSION_RUNBOOK.md)) |
| ECAPA speaker verification | **READY**: threshold 0.4373 validated on 40 held-out speakers (FAR 0.42%, FRR 0.75%), registered |
| Live authentication | **Unavailable: every attempt is denied** until the microphone validation passes and users re-enroll |

Full picture: [docs/SYSTEM_COMPLETION_REPORT.md](docs/SYSTEM_COMPLETION_REPORT.md).

## Launch

Double-click `run_voiceid.bat` (uses `..\demo_home` as the data folder). Setup, the command line, tests and troubleshooting: [docs/INSTALLATION_AND_LAUNCH_GUIDE.md](docs/INSTALLATION_AND_LAUNCH_GUIDE.md).

## Documentation

| Report | Contents |
|---|---|
| [SYSTEM_COMPLETION_REPORT](docs/SYSTEM_COMPLETION_REPORT.md) | Status, definition-of-done checklist, blockers, next steps |
| [MODEL_VALIDATION_REPORT](docs/MODEL_VALIDATION_REPORT.md) | Model versions, hashes, readiness rules and verdicts |
| [A01_EXPERIMENT_REPORT](docs/A01_EXPERIMENT_REPORT.md) | LFCC-GMM calibration and independent A01 evaluation |
| [SPEAKER_VERIFICATION_REPORT](docs/SPEAKER_VERIFICATION_REPORT.md) | ECAPA validation on held-out speakers; options |
| [SYSTEM_TEST_REPORT](docs/SYSTEM_TEST_REPORT.md) | Test suite, scenarios, launch test |
| [DATABASE_AND_BACKUP_REPORT](docs/DATABASE_AND_BACKUP_REPORT.md) | Database state, backups, Step 5 commands |
| [INSTALLATION_AND_LAUNCH_GUIDE](docs/INSTALLATION_AND_LAUNCH_GUIDE.md) | Setup and launch |
| [FINAL_ARCHITECTURE](docs/FINAL_ARCHITECTURE.md) | Pipeline, readiness, components |
| [KNOWN_LIMITATIONS](docs/KNOWN_LIMITATIONS.md) | What is not covered or not validated |
| [a01_scope.md](docs/a01_scope.md), [sv_scope.md](docs/sv_scope.md) | Locked validation protocols |

Earlier design documents (`architecture.md`, `training.md`, `ecapa.md`, `end_to_end.md`, …) are kept as history. Where they disagree with the reports above, the reports are current.

## Data and privacy

The database holds biometric templates. Do not share, upload or commit it (see `..\BIOMETRIC_DATA.md`). The ASVspoof 2019 evaluation partition is never accessed.
