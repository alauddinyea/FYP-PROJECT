# Known Limitations

## 1. Anti-spoofing scope

1. **A01 only.** The component is validated only against ASVspoof 2019 LA attack A01. It makes **no claim** about anything else. The GUI and the readiness message say: "A01 only. A02–A06 and unknown attacks are not covered."
2. **A01 is TTS, not replay.** In ASVspoof 2019 LA, A01 is a neural-vocoder text-to-speech attack. "A01 replay" (A01 audio played through a loudspeaker) is a *physical* attack. It was **not validated**: only 3 such recordings exist (all rejected, LLR about −2.4 to −3.7), and they were previously examined. The replay study in `D:\VOICEID-REPLAY-TEST` (gates G1–G4) has not started.
3. **A04 is essentially undetected** (dev EER 46.1%; 99.7% accepted at LLR 0.0). Other unseen attacks (A07–A19, modern TTS/voice conversion) were not measured. In an earlier diagnostic, 3 of 4 AI-generated voices were labelled bona fide.
4. **The independent A01 result is optimistic (L15).** The IND-SPOOF speakers' A02–A06 spoofs trained the spoof GMM. The speaker-disjoint estimate (dev A01, used for calibration) is EER 2.8%, FAR at T 2.8%.
5. **Same TTS system (L2), and few A01 speakers** (20 train, 10 dev). The scope was chosen after development results were seen ([a01_scope.md](a01_scope.md) §1).
6. **Microphone channel not validated.** M1–M3 have not been measured. In earlier, previously examined recordings, 7 of 13 sprint genuine files scored below T; the 18 participant files all scored above. Microphone FRR may fail M1.
7. **Short utterances.** Recordings with < 1 s of speech after VAD are rejected (13% of dev bona fide). With quality failures counted, system FRR on ASVspoof bona fide is 15.5%.

## 2. Speaker verification

1. **Similar voices can pass.** At the validated threshold 0.4373, one of 18 own-microphone impostor trials was accepted: Abi's template against Din's recording scored 0.4396. Din and Abi are the most similar pair (possibly relatives). On the held-out set, same-gender FAR was 0.86% (limit 1%) and cross-gender FAR was 0%.
2. **Three attempts were needed** to validate a threshold (v1 0.606 failed FRR; v2 0.3505 failed FAR; v3 0.4373 passed). Each attempt used never-scored speakers and fixed criteria, but the threshold rule was revised twice. All attempts are reported.
3. The validation data is clean read English speech (LibriSpeech, 40 held-out speakers). Laptop-microphone evidence comes from only 3 speakers (27 trials). FAR CI on the held-out set: 0.05–0.86%.
4. Zero-effort impostors only. No mimicry or deliberate imitation.
5. The ECAPA model is a pretrained VoxCeleb model and was not adapted to this microphone or population.

## 3. System and data

1. **No real user can currently be granted access**: anti-spoofing still needs the microphone validation ([MIC_SESSION_RUNBOOK.md](MIC_SESSION_RUNBOOK.md)).
2. **All four existing enrollments are UNSCREENED.** The users must re-enroll once anti-spoofing is READY, which replaces their enrollment records.
3. Starting the application rewrites the database header, so the file hash changes on every start (data unchanged).
4. **Portability not tested.** The application relies on two Python environments and model files at absolute paths on this laptop ([INSTALLATION_AND_LAUNCH_GUIDE.md](INSTALLATION_AND_LAUNCH_GUIDE.md) §2).
5. ECAPA runs on CPU in a separate process. The first attempt after starting waits for the model to load (it warms up in the background at start-up).
6. Single-machine SQLite database. Not designed for concurrent users or network access. No encryption at rest; templates are protected only by file-system permissions.
7. **No liveness challenge.** A fixed or free passphrase is accepted, so a recording of the genuine user played back (replay) is not covered by any validated check (§1.2).
8. The GUI was verified by automated Tk tests and a launch test. A **supervised live session with the real microphone was not performed** in this work.

## 4. Process

1. Step 2's storage watchdog did not start (launcher quoting bug). The eval-access guard was active, and the result is identical to the earlier run.
2. The SV acceptance criteria were written by the AI assistant under the owner's instruction, before any held-out data was scored. The owner approved the recalibration on 2026-11-27.
3. Spent once-only evaluations (never usable as independent data again): train A01 (IND-SPOOF), the 20 test-clean held-out speakers (v1), and 80 train-clean-100 speakers (v2, v3). 171 train-clean-100 speakers remain unused.
