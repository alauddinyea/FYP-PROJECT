# Installation and Launch Guide

## 1. Folder layout

```
D:\FYP ALAUDDIN PROJECT NEWEST\
├── project\          source code, tests, docs, tools, experiment outputs   <- work here
│   ├── app.py              entry point (CLI + GUI)
│   ├── run_voiceid.bat     launcher for the VoiceID GUI
│   ├── voice_auth\         application package
│   ├── tests\              automated tests (pytest)
│   ├── tools\              guarded_run.py, a2b_watchdog.ps1, run_guarded.ps1
│   ├── docs\               this guide and the reports
│   └── artifacts\experiments\  validation runs (a01_scope, sv_ecapa)
├── demo_home\        RUNTIME DATA: data\voice_auth.db, artifacts\ (model selection + GMM package), logs\
├── backups\          verified backups (never edit)
└── experiments\, archive\, environment\   earlier results and records
```

## 2. External dependencies (must stay where they are)

| Path | Purpose |
|---|---|
| `C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe` | Main Python 3.13.13 environment (TensorFlow 2.21, librosa 1.0, scikit-learn 1.9.1, sounddevice 0.5.6, …; see `environment\ENVIRONMENT.md`) |
| `D:\ECAPA-ENV\Scripts\python.exe` | ECAPA worker environment (torch 2.11.0+cpu, torchaudio 2.11.1+cpu, speechbrain 1.1.2) |
| `D:\ECAPA-MODELS\spkrec-ecapa-voxceleb` | ECAPA model files (hashes in `demo_home\artifacts\speaker_ecapa.json`) |
| `C:\datasets\ASVspoof2019\LA\LA` | Dataset (train/dev only; validation tools and tests only) |
| `D:\datasets\LibriSpeech\test-clean` | Speaker validation data (tools only) |
| `D:\VOICEID-MICROPHONE-TEST`, `D:\FYP-A2B-EXPERIMENTS\mic_tests` | Personal recordings used by tests (not needed to run the app) |

The application itself needs only the first four rows.

## 3. Python environment

**This laptop:** nothing to install. `run_voiceid.bat` picks Python in this order:

1. `%VOICEID_PYTHON%`, if you set it and the file exists;
2. `project\.venv\Scripts\python.exe`, if you create a project-local environment;
3. `C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe` (the existing one).

**Another computer (not tested):** create a project-local environment (needs internet; about 2.5 GB):

```bat
cd /d "<master>\project"
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then create the ECAPA worker environment (torch CPU, torchaudio, speechbrain 1.1.2), copy `D:\ECAPA-MODELS`, and edit the three absolute paths in `demo_home\artifacts\speaker_ecapa.json` (`python`, `model_dir`, `savedir`). The model file hashes are checked on every start, so a wrong copy is refused, not used. **Portability has not been tested on another computer.**

## 4. Launch the GUI

Close any running VoiceID first (only one process should use a database). Then double-click `project\run_voiceid.bat`, or run:

```bat
"D:\FYP ALAUDDIN PROJECT NEWEST\project\run_voiceid.bat"
```

It sets `VOICE_AUTH_HOME` to `..\demo_home` and starts `app.py voiceid`. To use another data folder (for example a disposable copy): `run_voiceid.bat "D:\path\to\copy_of_demo_home"`. The launcher refuses the old protected folders.

> Starting the application rewrites the SQLite header bytes of the database (the data is unchanged), so the file's SHA-256 changes on every start. Use a copy for experiments.

Never run `python app.py` without `VOICE_AUTH_HOME`: it would create a new empty database in `project\data\`.

## 5. Command line (from `project\`, with `VOICE_AUTH_HOME` set)

```bat
set VOICE_AUTH_HOME=D:\FYP ALAUDDIN PROJECT NEWEST\demo_home
set PY=C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe
%PY% app.py models                    rem readiness of both checks (A01 levels, SV validation)
%PY% app.py users
%PY% app.py devices                   rem microphones
%PY% app.py verify P01_Din file.wav   rem one authentication attempt (logged)
%PY% app.py antispoof-diagnose f.wav  rem LLR only, diagnostic (not logged)
%PY% app.py speaker-diagnose P01_Din f.wav
%PY% app.py record-prompts --out D:\VOICEID-A01-MIC --speaker S01   rem fresh MIC recordings (quality only)
```

The Step 5 commands (`register-a01`, `apply-a01-threshold`, `register-sv`) change live data and are described in [DATABASE_AND_BACKUP_REPORT.md](DATABASE_AND_BACKUP_REPORT.md) §5.

## 6. Run the tests

```bat
cd /d "D:\FYP ALAUDDIN PROJECT NEWEST\project"
set PYTHONDONTWRITEBYTECODE=1
%PY% -m pytest -p no:cacheprovider --basetemp="D:\FYP ALAUDDIN PROJECT NEWEST\_work\pytest_tmp" -q
```

Tests never write to `demo_home`: they copy it to temporary folders. Tests that need the real models, recordings or dataset skip themselves if those are missing.

## 7. Validation tools (already run; normally not run again)

`python tools\guarded_run.py voice_auth.training.a01_scope …` and `… voice_auth.training.ecapa_validation …`. The once-only steps refuse to run a second time. Use `tools\run_guarded.ps1` to run with the eval-access guard and the storage watchdog.

## 8. Troubleshooting

| Symptom | Cause / action |
|---|---|
| Launcher: "required … was not found" | A path in §2 is missing; nothing was started |
| Dashboard: both checks NOT READY | Expected at present ([SYSTEM_COMPLETION_REPORT.md](SYSTEM_COMPLETION_REPORT.md) §1) |
| Speaker check: "ECAPA model file … does not match" | Model files changed or were moved; restore `D:\ECAPA-MODELS` |
| "Tk wasn't installed properly" in tests | Intermittent Tcl/Tk start on this machine; the affected GUI test skips itself |
| No microphone listed | Settings → Microphone → Refresh list; or `app.py devices` |
