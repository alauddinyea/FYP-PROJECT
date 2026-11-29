# End-to-end authentication: LFCC-GMM anti-spoofing + ECAPA-TDNN speaker verification

Isolated copy only (`D:\FYP-LFCC-INTEGRATION\20261123-221020`). The original project is unchanged.

## The authentication flow (`AuthenticationService.authenticate`)

```
1. user ID entered (Authenticate page)          -> unknown / not enrolled: DENIED
2. voice recorded or loaded
   readiness gate: anti-spoofing READY? speaker READY?   -> NOT READY: DENIED (stops here)
   enrollment anti-spoof SCREENED?                       -> no: DENIED, user must re-enroll
3. preprocessing + quality check                -> poor audio: DENIED
4. LFCC-GMM LLR >= 0.0 (bona fide)?             -> no: ACCESS DENIED: SPOOF SUSPECTED (step 5 not run)
5. ECAPA cosine >= 0.606 vs the user's template -> no: ACCESS DENIED: VOICE MISMATCH
6. both passed                                  -> ACCESS GRANTED
7. every attempt is logged (auth_logs); a grant that cannot be logged is refused
```

Thresholds: LFCC-GMM LLR **0.0** (UNCALIBRATED), ECAPA **0.606** (EXPERIMENTAL, unvalidated).
Neither is changed by the application.

## Current state: anti-spoofing is NOT READY, so every attempt is denied

The LFCC-GMM package verifies, but no dev calibration or evaluation is registered for its
threshold, so the readiness gate denies every attempt before any audio is analysed. This is
intended. It becomes READY only with a genuine registered calibration and an evaluation with
EER ≤ 15%. The users must then **re-enroll**, because enrollments made while anti-spoofing was
NOT READY are UNSCREENED.

## What the Authenticate page shows

| Part | Content |
|---|---|
| Headline | ACCESS GRANTED / ACCESS DENIED |
| Message | "Access granted." / "Access denied." |
| **Explanation** (new) | One plain sentence, e.g. "Authentication is currently disabled: the anti-spoofing check is NOT READY ..." (`voiceid.explanation`) |
| **Diagnostic trace** (new) | Only after a denial **because anti-spoofing is NOT READY**: audio quality, LFCC-GMM LLR and ECAPA score of the same recording, under the heading **DIAGNOSTIC ONLY — NOT USED FOR AUTHENTICATION** |
| Operator view (tick box) | Unchanged technical detail: check states, scores, thresholds, engine reason, log entry |

The trace (`AppController.authenticate_with_trace` → `pipeline_trace`):
- **When it runs:** only AFTER the decision was made and logged.
- **What it uses:** the two existing diagnostics, which write nothing to the database or logs.
- **What it can't do:** it is a separate object that no authentication code reads, so it can never grant access or change the decision. If it fails, it is simply not shown.
- **Spoof wording:** if anti-spoofing labels the recording SPOOF, the trace notes that a READY system would not run the speaker check.

## Launch and demonstrate

```
D:\FYP-LFCC-INTEGRATION\20261123-221020\project\run_voiceid.bat
```
(uses the copy's `demo_home`; the ECAPA model loads in the background, taking a few seconds).
Note: starting the app rewrites the demo database header (`db.initialize()`), as before. Records are not changed.

Demonstration script:
1. **Dashboard:** anti-spoofing NOT READY ("LLR 0 (UNCALIBRATED)"); speaker verification READY (ECAPA, experimental).
2. **Authenticate:**
   1. choose `P01_Din`;
   2. *Load file* → `D:\VOICEID-MICROPHONE-TEST\participant_01\Genuine din 1.wav`;
   3. press *Authenticate*.

   **Expected result:**
   - ACCESS DENIED, with the NOT READY explanation;
   - a diagnostic trace showing quality OK, LLR about +0.61 BONAFIDE and ECAPA about 0.77 MATCH, all labelled DIAGNOSTIC ONLY.
3. Same user, *Load file* → `participant_02\Genuine Ummi 1.wav`.
   **Expected:** still ACCESS DENIED (NOT READY). The trace shows ECAPA about 0.12 NO MATCH: the wrong speaker.
4. Tick **Operator view** to show the engine's reason and the auth-log entry number.
5. **Anti-spoof test** and **Speaker test** pages: the same models on any one recording (diagnostic only).

## Tests

`tests/test_end_to_end.py` runs both real models through `AppController` on the real recordings:
- the NOT READY denial with its trace;
- re-enrollment required after readiness;
- a genuine speaker GRANTED, a wrong speaker VOICE MISMATCH;
- an ASVspoof **dev** A02 spoof SPOOF, with the speaker check not run;
- a dev A04 spoof that anti-spoofing misses (a documented limitation);
- poor-quality audio (silence, clipping, too short) denied;
- all 27 real trials;
- logging;
- a copy of the real demo data staying NOT READY and unchanged.

READY exists there only through a **TEST-ONLY record in a pytest temporary database**. GUI-level tests are in
`tests/test_voiceid.py` (explanation and trace).

## Rollback

Restore the files from `D:\FYP-LFCC-INTEGRATION\backup_pre_e2e_20261125-144415\project\...`,
delete `tests/test_end_to_end.py` and this file, and check with `sha256sum -c MANIFEST_SHA256.txt`
in the backup folder. The database was not changed by this work.
