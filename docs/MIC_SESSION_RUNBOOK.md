# Microphone Session Runbook (the last step before live authentication)

**Purpose:** complete criteria M1–M3 (Part A: phone recordings, primary; Part B: PC microphone, later) of [a01_scope.md](a01_scope.md) §5/§8, then enroll users with anti-spoof screening. Everything else is already done: the A01 dataset level is registered, T = 0.1657 is applied, and the speaker check is READY at 0.4373.

**Time:** about 10 minutes per speaker, plus about 5 minutes of commands at the end.

## Part A — Phone recordings (PRIMARY, protocol v1.1 of 2026-11-27)

Decides M1–M3. Speakers record on their own phones and send the files by WhatsApp.

### A1. Message to send each participant (copy and paste)

> Hi! Could you help with my final-year project (voice login system)? It takes about 5 minutes.
> 1. Sit in a quiet room. Hold your phone about 30 cm from your mouth.
> 2. Open your phone's **Voice Recorder** app (NOT the WhatsApp microphone button). If it has a quality setting, choose the highest.
> 3. Make **6 separate recordings**, one sentence each, read once in your normal voice:
>    1. The birch canoe slid on the smooth planks.
>    2. Glue the sheet to the dark blue background.
>    3. It is easy to tell the depth of a well.
>    4. These days a chicken leg is a rare dish.
>    5. Rice is often served in round bowls.
>    6. The juice of lemons makes fine punch.
> 4. Send the 6 files to me in WhatsApp using **📎 → Document** (not as audio or a voice note).
> 5. Please also send: "I agree that these 6 new recordings of my voice may be used for [your name]'s FYP. They were made today, for this study, and were not edited." (or a photo of the signed consent form).
> Your recordings are used only for this project and will be deleted afterwards.

### A2. On the PC, for each person

1. Give the person a code: **S01, S02, …**. Keep the code ↔ name list on paper or separately, never in the folder.
2. Save the 6 files **unchanged** (do not rename, edit or convert) into `D:\VOICEID-A01-MIC-RAW\S01\`, `…\S02\`, and so on. Save the consent message or photo separately (for example `D:\VOICEID-A01-CONSENT\`).
3. **Do not listen to them to pick good ones.** If the import (A3) says a file FAILED the quality check, ask that person to re-record only that sentence.
4. Delete the files from your phone and the WhatsApp chat once they are on the PC.

You need **≥ 30 recordings from ≥ 5 people, ≥ 3 of them new to VoiceID**. Aim for 6 people.

### A3. Import, lock, score (Command Prompt)

```bat
cd /d "D:\FYP ALAUDDIN PROJECT NEWEST\project"
set PY=C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe
set VOICE_AUTH_HOME=D:\FYP ALAUDDIN PROJECT NEWEST\demo_home
%PY% -m voice_auth.training.a01_scope mic-import --raw D:\VOICEID-A01-MIC-RAW --out D:\VOICEID-A01-MIC
```

- It converts the format only (16 kHz mono WAV; no trimming or editing) and prints the original format and the quality result of each file. **No anti-spoofing score is shown.**
- If it says ".m4a files need ffmpeg", stop and tell the assistant (a decoder will be added and documented).
- If a file FAILS quality: get a re-recording of that sentence, replace that file in the RAW folder, and run the import again with a new `--out` folder (for example `D:\VOICEID-A01-MIC-2`).
- Open `D:\VOICEID-A01-MIC\participants.csv` in Excel or Notepad. For every row, fill **consent** = `yes` (only if you have their consent) and **previously_recorded** = `yes` or `no`, plus the date. Save as CSV.

Then lock, score once, and register exactly as in **steps 2 and 3 below** (`mic-lock` with `--dir D:\VOICEID-A01-MIC --participants D:\VOICEID-A01-MIC\participants.csv`, then `mic-score`, then `register-a01 … --mic`).

---

## Part B — PC microphone recordings (LATER, confirmatory)

Scored once and reported. It does not change readiness by itself (protocol v1.1). Use a separate folder, for example `D:\VOICEID-A01-MIC-PC`, and run `mic-score` with **`--channel pc`** (its own once-only lock). Do **not** run `register-a01 --mic` with the PC result.

## 0. Before the session

- **At least 5 speakers.** At least 3 of them have never been recorded for VoiceID before. People recorded before (Din, Ummi, Abi, Along, Danial, Hariz) may take part, but are flagged with `--previously-recorded`.
- Each speaker signs a consent form (templates: `D:\VOICEID-REPLAY-TEST\`). Use pseudonymous IDs (S01, S02, …), not names.
- Use the **demonstration laptop's microphone and the room where you will demonstrate**. Close VoiceID during the recordings.
- Open a Command Prompt:

```bat
cd /d "D:\FYP ALAUDDIN PROJECT NEWEST\project"
set PY=C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe
set VOICE_AUTH_HOME=D:\FYP ALAUDDIN PROJECT NEWEST\demo_home
%PY% app.py devices
```

**Microphone (checked 2026-11-27):** use `--device 1` (*Microphone (Realtek High Defini…*, MME). It opens at 16 kHz. Device 24 (Realtek WASAPI) cannot record at 16 kHz, and the *Steam Streaming* devices are virtual and must never be used. Use the same device for every speaker, and later in the GUI (Settings → Microphone).

**Rehearsal (not part of the data):** record yourself once into a separate folder to check the set-up, then never use those files:

```bat
%PY% app.py record-prompts --out D:\VOICEID-A01-REHEARSAL --speaker TEST --count 2 --device 1
```

## 1. Record (each speaker, 6 prompts)

```bat
%PY% app.py record-prompts --out D:\VOICEID-A01-MIC --speaker S01 --count 6 --device 1
rem add --previously-recorded for earlier participants
```

Each prompt is read naturally, once. The tool shows **only the quality check**. It never shows an anti-spoofing score, so nobody can pick "good" takes. A recording is repeated **only** if it fails the quality check. Repeat for S02, S03, …, then check that `D:\VOICEID-A01-MIC\participants.csv` lists ≥ 30 files from ≥ 5 speakers.

## 2. Lock, then score once

```bat
%PY% -m voice_auth.training.a01_scope mic-lock --dir D:\VOICEID-A01-MIC --participants D:\VOICEID-A01-MIC\participants.csv
rem note the printed manifest folder: artifacts\experiments\a01_scope\step4_mic_manifest_<time>
%PY% -m voice_auth.training.a01_scope mic-score --home "%VOICE_AUTH_HOME%" ^
     --calibration artifacts\experiments\a01_scope\step2_calibration_20261127-005310 ^
     --manifest artifacts\experiments\a01_scope\step4_mic_manifest_<time> --channel phone
rem Part B (PC microphone, later): same commands on D:\VOICEID-A01-MIC-PC with --channel pc
```

**Pass rule:** with 30 recordings, **at most 1** may be rejected (M1 FRR ≤ 5%). `mic-score` runs only once. If it fails, that is the result: report it, and do not re-record to make it pass.

## 3. If M1–M3 pass: register the microphone validation

```bat
%PY% app.py register-a01 --calibration artifacts\experiments\a01_scope\step2_calibration_20261127-005310 ^
     --evaluation artifacts\experiments\a01_scope\step3_ind_spoof_20261127-005644 ^
     --mic artifacts\experiments\a01_scope\step4_mic_scores_<time> --confirm-owner-approval
%PY% app.py models
```

Both checks should now show **READY**: authentication becomes available.

## 4. Re-enroll the users (now screened)

```bat
%PY% app.py enroll P01_Din "D:\VOICEID-MICROPHONE-TEST\participant_01\Enrollment din 1.wav" "D:\VOICEID-MICROPHONE-TEST\participant_01\Enrollment din 2.wav" "D:\VOICEID-MICROPHONE-TEST\participant_01\Enrollment din 3.wav" --replace
rem same for P02_Ummi (participant_02, "Enrollment Ummi N.wav") and P03_Abi (participant_03, "Enrollment Abi N.wav")
```

The output must say **SCREENED**. `User_1` has no stored source recordings: re-enroll that user live in the GUI (Register & Enroll) or leave them; they cannot authenticate until then. New users enroll in the GUI as normal.

## 5. Live check

Start `run_voiceid.bat` and authenticate each user once with a fresh recording. Then try one deliberate impostor (a different person claiming an account) and one playback (a phone playing a recording).

**Watch for:** Din and Abi have the most similar voices (one impostor trial in the earlier test scored 0.4396, just above 0.4373). Test Din claiming Abi, and the reverse, several times, and report what happens.
