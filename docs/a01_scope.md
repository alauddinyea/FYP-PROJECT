# LFCC-GMM anti-spoofing: A01-only scope, acceptance criteria and methodology

| | |
|---|---|
| Document status | **LOCKED CRITERIA, version 1.0**, written 2026-11-25 before any new independent data was scored |
| Applies to | The LFCC-GMM backend (`voice_auth/models/gmm_antispoof.py`), model `heldout_A01-v20261119-173556` |
| Does not apply to | The CNN anti-spoofing component: its criterion (full-eval EER ≤ 15%, `MAX_ANTISPOOF_EVAL_EER`) is unchanged |
| Change rule | Sections 1–9 must not be edited once Step 2 (section 7) has started. Any change is appended to section 13 with a date and a reason, and is reported in the thesis |

## 1. Scope decision

On 2026-11-25 the project owner formally scoped the LFCC-GMM anti-spoofing component to **ASVspoof 2019 LA attack A01 only** (Option B). The component will claim to detect A01 and nothing else.

Honest context, to be reported with every result:

- **Timing.** The scope was chosen *after* development (dev) results were seen. These include the all-attack dev EER of 15.03%, which fails the documented 15% figure, and A04's EER of 46.10%. The A01 criteria below are therefore protected by two measures: they are written down before any independent data is scored, and the independent tests use only data this model has never scored (section 4).
- **The original all-attack criterion still stands as a result.** A full-evaluation EER ≤ 15% over all attacks was **not met** at the dev stage and was never evaluated. It is reported as a finding. It has been superseded for this component's scope, not hidden.
- **A01 cannot be tested on the eval partition.** The ASVspoof 2019 LA eval partition contains attacks A07–A19 and no A01, so this component cannot be evaluated there. The eval partition is **never accessed** in this work.

## 2. Model

The deployed model is **`heldout_A01-v20261119-173556`**, packaged in `demo_home/artifacts/antispoof_gmm/heldout_A01-v20261119-173556/`.

- Two 512-component diagonal-covariance GMMs over 60-dim LFCC features (20 coefficients + Δ + ΔΔ).
- The bona fide GMM is trained on train-partition bona fide speech.
- The spoof GMM is trained on train-partition **A02–A06 only**, 19,000 utterances (`report.json`: `spoof_training_attacks`). **A01 was never used to train the spoof GMM.**
- Score: the mean frame log-likelihood ratio (LLR), log p(x | bona fide) − log p(x | spoof). The audio is **accepted as bona fide when LLR ≥ threshold**.

The `full` model (spoof GMM trained on A01–A06; dev A01 EER 0.24%) is **a comparison only**. It is never deployed. Its A01 result cannot be checked independently: its train A01 data was used for training, its dev A01 data has been scored, and the eval partition has no A01.

The model files are not retrained or modified. Their SHA-256 hashes are listed in section 12.

## 3. Two readiness levels

| Level | Meaning | Required for authentication |
|---|---|---|
| **Dataset A01 READY** | Criteria D1–D3 (section 5) met on ASVspoof data | No, not on its own |
| **Operationally READY** | Dataset A01 READY **and** microphone criteria M1–M3 met | **Yes.** Authentication is enabled only when operationally READY. If either validation fails, authentication stays disabled (fail-closed) |

The two levels are always reported separately.

## 4. Data and its role

### 4.1 Metadata verification (performed 2026-11-25, protocol text files only, no audio read)

| Check | Result |
|---|---|
| Train protocol `ASVspoof2019.LA.cm.train.trn.txt` | 25,380 rows: 2,580 bona fide, 3,800 each of A01–A06 |
| Dev protocol `ASVspoof2019.LA.cm.dev.trl.txt` | 24,844 rows: 2,548 bona fide, 3,716 each of A01–A06 |
| Train A01 files | **3,800**, all with `LA_T_` IDs and key `spoof`, no duplicate IDs |
| Train A01 speakers | **20** (LA_0079–LA_0098), 186 or 196 files each |
| Train A01 speakers who also have train bona fide | **20 of 20.** See leakage risk L1 |
| Dev speakers / dev A01 speakers | 20 / 10 |
| Train–dev speaker overlap | **0** |
| Train–dev file-ID overlap | **0** |
| Has train A01 ever been scored by any LFCC-GMM? | **No.** No existing score file contains an `LA_T_` ID: the four experiment `dev_scores_*.csv` files, the calibration-run `dev_scores.csv` and the Phase 2 `sample_manifest.csv` were checked |
| Eval protocol or eval audio opened | **No** |

### 4.2 Data sets

| Set | Contents | Role | Status |
|---|---|---|---|
| **CAL** (development calibration) | Dev bona fide (2,548) + dev A01 (3,716); the 20 dev speakers | Choose the threshold (section 6). Development figures only | Previously examined. Allowed for calibration only |
| **IND-SPOOF** (independent spoof) | Train A01 (3,800); 20 train speakers | A01 FAR and the spoof side of the A01 EER | **Never scored.** Independent of this model's spoof GMM and of the threshold |
| **IND-BONA-DS** (bona fide for the dataset EER) | Dev bona fide (as in CAL) | The bona fide side of the A01 EER only. EER does not depend on the threshold, so CAL's use of these files does not bias it. The bona fide GMM never saw dev speakers | Previously examined. Used only for EER |
| **MIC** (fresh genuine microphone recordings) | At least 30 new recordings from at least 5 speakers (section 8) | Bona fide FRR **and** microphone rejection (section 5) | To be recorded. Must never have been scored |
| **SUPP** (supplementary only) | Phase 2 Group 2 dev bona fide/A01; dev FRR; the earlier 18 + 13 microphone recordings (section 11) | Context only | **Previously examined.** Never used for any pass/fail decision |

## 5. Acceptance criteria (fixed before scoring)

All figures are computed on **quality-passing files** (the application's quality check), at the **fixed threshold T** from section 6. The application's decision rule applies: accepted as bona fide when LLR ≥ T.

| ID | Criterion | Data | Limit | Level |
|---|---|---|---|---|
| D1 | Dev A01 calibration recorded (threshold, n, model version, scoring path) | CAL | Must exist; no pass limit | Dataset |
| D2 | **Independent A01 EER** | IND-SPOOF vs IND-BONA-DS | **≤ 5%** | Dataset |
| D3 | **A01 FAR at T** (A01 accepted as bona fide) | IND-SPOOF | **≤ 10%** | Dataset |
| M1 | **Bona fide FRR at T** (genuine rejected) | MIC | **≤ 5%** | Operational |
| M2 | **Genuine microphone rejection at T** | MIC | **≤ 10%** | Operational |
| M3 | MIC set size | MIC | **≥ 30 recordings from ≥ 5 speakers** | Operational |

**M1 and M2 are the same measurement.** Both count the genuine MIC recordings that are rejected at T, using the same recordings, the same threshold and the same rule. So the two numbers are always identical, and **the 5% FRR limit (M1) is the stricter, binding criterion**. M2 is kept because it was agreed separately, and it is reported alongside M1.

With 30 recordings, M1 allows **at most 1 rejection** (1/30 = 3.3%; 2/30 = 6.7% fails). M2 alone would allow 3.

**Also reported, but not pass/fail:**
- AUC, confusion matrices, and FAR/FRR at the dev EER point;
- per-speaker FAR (IND-SPOOF) and per-speaker FRR (MIC);
- 95% speaker-bootstrap confidence intervals (1,000 resamples; seed fixed in the tool);
- quality-check exclusions per set, and system-level figures that count quality failures as rejections;
- the SUPP figures, labelled "previously examined".

No limit is applied to a confidence interval. Point estimates decide the result. A wide interval is reported as a limitation.

## 6. Threshold rule (fixed before scoring)

1. Score CAL through the application path. The chain is `load_audio_file` → `preprocess()` (standardise, quality check, VAD, peak normalisation) → `GmmAntiSpoofDetector`.
2. Keep the quality-passing files with a finite LLR.
3. T = the threshold returned by `voice_auth.utils.metrics.compute_eer` (labels: bona fide = 1, A01 = 0). This is the ROC point where FAR and FRR are closest.
4. Round with Python `round(T, 4)`. The rounded value is the threshold that gets evaluated, registered and configured.
5. **Expected value** from the existing calibration run is about **0.1657**. A re-scored value that differs by more than 0.001 must be investigated before going further.
6. Microphone data, IND-SPOOF and SUPP play **no part** in choosing T. T is not adjusted after any independent result.

Until it is approved and registered, the configured threshold stays **0.0, UNCALIBRATED** (`antispoof_backend.json`).

## 7. Procedure and safeguards

| Step | Action | Safeguards |
|---|---|---|
| 0 | This document; metadata verification; baseline hashes | No audio scored, no runtime data changed |
| 1 | Tools and tests on synthetic data only; full test suite recorded | No real data |
| 2 | CAL calibration → T | New output folder; nothing registered or applied. **Stop for review** |
| 3 | IND-SPOOF evaluation at T (D2, D3) | **Runs once.** T is read only from the Step 2 output and its SHA-256 is checked. Only `LA_T_` A01 and `LA_D_` bona fide IDs are allowed. **Stop for review** |
| 4 | MIC recording, quality pre-check, manifest lock, then scoring at T (M1–M3) | **Scored once.** Every file hash is checked against the locked manifest. **Stop for review** |
| 5 | With separate approval for each action: back up `demo_home`, set T in `antispoof_backend.json`, register the records, integrate readiness and the dashboard, re-enroll users | Full backup verified first. One approval per runtime modification |

**Safeguards that apply to every step:**
- The eval partition is never read. The `is_eval_path` guards run in the main process and in the workers, the file-ID prefix is checked, and only the train/dev protocol file names are used.
- Every run writes to a new folder under `artifacts/experiments/a01_scope/<run>/`, which is never overwritten and includes an `OUTPUT_SHA256.txt`. The protected inputs are hashed before and after the run.
- Python comes from the existing Project B virtual environment, as a read-only runtime. Nothing is installed or changed there, and no Project B file is read as data. All code lives in Project A.
- A failed criterion is a valid result. There is no retraining, re-thresholding, re-running or removal of data to make a criterion pass.

## 8. Fresh microphone recording protocol (MIC)

- **Speakers.** At least 5 consenting speakers, with signed consent recorded in the manifest. *Proposed (plan §1, risk L8), awaiting confirmation:* at least 3 of them have never been recorded for VoiceID before. Previously recorded speakers are flagged per speaker in the manifest.
- **Amount.** At least 6 recordings per speaker and at least 30 in total, each a different prompted sentence of about 4–6 s.
- **Setup.** The demonstration laptop's microphone and room, as used live. WAV, mono, 16 kHz, 16-bit. Files are not edited, trimmed or converted.
- **Quality pre-check.** Before locking, each file is put through the application's quality check only. The tool shows quality and **no LLR**. Only files that fail the quality check may be re-recorded.
- **Lock.** A manifest records file, speaker, previously-recorded flag, date, microphone, room, duration and SHA-256. Its own SHA-256 is recorded in the run log **before scoring**. After the lock, no file is added, removed or replaced.
- **Scoring.** One run at T. Any locked file that fails the quality check at scoring time counts as a rejection.
- **Exclusions.** None of the previously scored recordings (section 11) may be part of MIC.
- **Storage.** Recordings are stored outside the project and outside `demo_home`. They are not enrolled from unless that is separately approved.

## 9. Leakage and overlap risk register

| # | Risk | Direction | Handling |
|---|---|---|---|
| L1 | All 20 IND-SPOOF speakers' real voices trained the bona fide GMM (A01 imitates those same speakers) | Could make A01 look more bona fide, so FAR may be **pessimistic** (plausible, not measured) | Disclose; report per-speaker FAR |
| L2 | IND-SPOOF comes from the same A01 TTS system as CAL | "Independent" means new utterances and speakers, not a new attack system | State it in every report |
| L3 | The train feature cache (`cache/a1_lfcc_var_train.npy`) is in Project B and was built without the quality gate | Wrong path and a rule violation | Never used; all audio is re-scored through the application path |
| L4 | A01 exclusion from the spoof GMM is asserted, not re-derived | — | The tool checks `report.json` (`spoof_training_attacks` = A02–A06, 19,000 utterances) against the package hash before scoring |
| L5 | Pipeline and GMM settings were designed on train/dev with all attacks, including A01 | Small design-level leakage | Disclose; nothing was tuned on A01 specifically |
| L6 | CAL has been examined many times | Not independent | Used only to choose T; all CAL figures labelled "development" |
| L7 | Microphone scores were seen while reviewing the threshold candidate | Risk of selection bias | Section 6 fixes the rule; microphone data is never used to choose T |
| L8 | MIC speakers overlap with previously examined recordings | Speaker overlap | Previous recordings excluded; proposed ≥ 3 new speakers; per-speaker flag |
| L9 | Re-recording or re-running after seeing scores | Selection bias | Quality-only pre-check; manifest lock; once-only runs |
| L10 | Quality-gate exclusions change the denominators | — | Rule fixed in section 5; system-level figures also reported |
| L11 | Eval-partition access | Hard rule | Path, ID-prefix and protocol-name guards in all processes |
| L12 | Phase 2 Group 2 was previously examined | — | SUPP only; never decides a criterion |
| L13 | Few A01 speakers (20 train, 10 dev) | Wide confidence intervals | Speaker bootstrap reported; no limit on the CI |
| L14 | IND-SPOOF (train speakers) and IND-BONA-DS (dev speakers) are disjoint speaker groups from the same corpus | The EER compares different speaker populations | Disclose; same corpus and channel, 0 speaker overlap |

## 10. Limitations: attacks outside the scope

The component makes **no claim** about anything except A01.

| Attack | Dev EER (calibration run 2026-11-25, application path) | Status |
|---|---|---|
| A02 | 0.27% | Not in scope; development figure only |
| A03 | 1.54% | Not in scope; development figure only |
| **A04** | **46.10%** (AUC 0.547; 99.72% accepted at 0.0) | Not in scope; **essentially undetected** |
| A05 | 2.07% | Not in scope; development figure only |
| A06 | 2.84% | Not in scope; development figure only |
| A07–A19, modern TTS/VC, replay | Not measured. In a diagnostic, 3 of 4 AI-generated voices were labelled BONAFIDE | Not covered |

When the component is READY, the dashboard and demonstration must say: **"A01 only. A02–A06 and unknown attacks are not covered."**

## 11. Previously scored recordings (excluded from MIC; supplementary only)

**`D:\VOICEID-MICROPHONE-TEST`**: 18 files from 3 speakers (Din, Ummi, Abi). Scored in `gmm_dev_calibration_20261125-153345/mic_genuine_scores.csv`: LLR 0.197–1.678; 0/18 below 0.0; 0/18 below 0.1657.

| SHA-256 | File |
|---|---|
| b79f042447f2b9546108377c2efabc448aba3cdb2968be4c62ada10a3f98e330 | participant_01/Enrollment din 1.wav |
| e694cf550b29673c2b7576032f59e4b87ec5dbeb57efdbceb9a09528e3c82e09 | participant_01/Enrollment din 2.wav |
| f87b12b64fe1b38fe64948629fdb8e413f7d8f71b8284ad55b22855616fd4381 | participant_01/Enrollment din 3.wav |
| fe3897dc0683177df6d1d123cd8c9cce54ac88d6b934ca20eb24a8f5d4a3e15b | participant_01/Genuine din 1.wav |
| a3a2e000e25828a3d0c9cb9dedfe0e36bc0e492e5fd10df3f48fcd8de6172ac5 | participant_01/Genuine din 2.wav |
| 040a8df2581f3590d6480576da031085c36ed6798a4a4f78b07804e7b81daeef | participant_01/Genuine din 3.wav |
| d6b30388ea7d3a67d91e3e98250ffb754ef914c7935b800baf5bd919ded64fd2 | participant_02/Enrollment Ummi 1.wav |
| 1f61f0d5557dfa40883c9c2f53dcc75330133f13887794b4c0e87dbf2bd69898 | participant_02/Enrollment Ummi 2.wav |
| 2d59d913d11c6370e03c2c6dd663c6c2f0002c65dfd4f5ae569cd1c1507ce014 | participant_02/Enrollment Ummi 3.wav |
| 2c443b6686f69c46767c766de10d90fc524ac8a030f031d90fd8a9c9c5d2d608 | participant_02/Genuine Ummi 1.wav |
| cf8ab3a1d50e9c2f4e20c0d05f37b9a3e367bdb48cdb4e07c4150f7d7b843c1a | participant_02/Genuine Ummi 2.wav |
| 21ac1ad074d6d5d689fe84f84eec95e91f581aa7f332869d81e526b53bc7d75f | participant_02/Genuine Ummi 3.wav |
| 9ae777f8f8ba5fe558593b37028899257bc1bfe945e2c02f2c5cb2f1638bee00 | participant_03/Enrollment Abi 1.wav |
| 85fb77c53405bc1be9bff4723ec2aca4f8d19b8ce898fd6cf5b934613f4d7974 | participant_03/Enrollment Abi 2.wav |
| b5e4d9f1cf20e7a91f4bca9728171ff7ba12aa2313a82886eb1fa9cd00383bed | participant_03/Enrollment Abi 3.wav |
| 90e17d124c03db23416e019ab5a6804447f167e82a360ea7a755c79f7a75c256 | participant_03/Genuine Abi 1.wav |
| 0c612a66dfeb3b98c90a8df680b15bba63a60424efee2d154ffa68a22e18a35a | participant_03/Genuine Abi 2.wav |
| 5480d3810c9e2591080b5cd52ddca17cd3ff715bc02ef159d697a6096fb1c6a0 | participant_03/Genuine Abi 3.wav |

**`D:\FYP-A01-TESTS\genuine`**: 7 genuine and 4 AI-generated files. Scored in `sprint_20261124-021912/diagnostic_results/recordings.csv`.

| SHA-256 | File | Category | LLR |
|---|---|---|---|
| e7f33fc1ba0ba3cdb43faddbc7d4748fc3e6e34d9f5cae150cea4db77a33561f | genuine voice Abi.wav | genuine | +0.870 |
| c2f8f1a3e37c3929d495dcce247b648b216026de069a92ad0888e31cc5c4a8b0 | genuine voice Along.wav | genuine | +0.943 |
| 3c85e649b033c2cafb3902d4475399f7442236758f8cc2b69467e1c08c2fcc46 | genuine voice Danial.wav | genuine | +0.637 |
| 72bb5fba4dce3c6f7260f1bd6cc2dc9e9d049ab753dcbb48ae88abfec0f1c02d | genuine voice Ummi.wav | genuine | −0.171 |
| 3509d229fb794118cd2eaabf5533b090cbd652129200b11b029beff266915169 | genuine_test_01.wav | genuine | −0.682 |
| c9d2cf2df3b0157cae26ba21437db1a0bd667d2cde44779fc60b21b3536667eb | genuine_test_02.wav | genuine | −0.834 |
| b53e275060b565922343d118883c42bbed3db42b51a843d92b5a266d8ebab392 | genuine_test_03.wav | genuine | −0.824 |
| 576b71d2428cab99e49e4348244090a735b8947a654b7ee0109dba7d37b61f18 | ai alauddin voice 1.wav | AI-generated | +0.295 |
| ec428261ed2b93e5336f1e224e576c93f451b4ae3307e48ae27e80f8cd391544 | ai alauddin voice 2.wav | AI-generated | −0.051 |
| 8681b2599e78b0306f8bb82a5b5474aa9632fe74971ced540d4e0a8a06d99ab9 | generated alauddin audio.wav | AI-generated | +0.155 |
| 06f94efee8fc6c1914ec5156b1315157d0879776f45910dbc46b2077f1ba13a6 | generated mira audio.wav | AI-generated | +0.658 |

**Sprint folder `mic_tests`** (its location is not in Project A, so it was not searched and has no hashes). It holds `genuine_test_01`–`05.wav` (+0.533, −1.476, −1.377, +1.190, +1.267), `genuine_test_Hariz.wav` (−0.887), and 3 A01 loudspeaker replays (−2.427, −2.379, −3.736).

**Summary of the sprint's 13 genuine files:** **7 of 13 score below 0.0, and the same 7 are below 0.1657.** The sprint's `FINAL_REPORT.md` §6 table gives 7 BONAFIDE / 6 SPOOF. Its own `recordings.csv` gives 6 / 7. The CSV is the primary record.

Speakers in these earlier recordings: Din, Ummi, Abi, Along, Danial, Hariz, plus two unnamed sets of `genuine_test` files. Any fresh recording from these speakers is flagged "previously recorded".

## 12. Baseline SHA-256 hashes (2026-11-25, before Step 1)

The paths below are relative to `D:\FYP-LFCC-INTEGRATION\`.

**Model package and configuration** (must remain unchanged until Step 5):

| SHA-256 | File |
|---|---|
| b0322bed204e3ce251b73fc141df3234be911895047a5d24298bc6116ed21816 | 20261123-221020/demo_home/artifacts/antispoof_gmm/heldout_A01-v20261119-173556/config.json |
| 57067492f6cea12f74125ed9128cf3895f91033032e1f3232e5516904e8986b0 | …/gmm_bonafide.npz |
| cb8fe4f21475daa91fca45c1a34baeccd3da2bfc03cc0fa4d5733c1133f51e51 | …/gmm_spoof_heldout_A01.npz |
| c2b80eb346ea3d8b700dd4aa774f692ddb6dbc448c81e796af7cbb794aaa5071 | …/report.json (identical to the experiment's `report.json`) |
| fa18a9a162bd6688efa2e928f44bfe9368345e9895d0a0e607cc4114d48e0cf1 | 20261123-221020/demo_home/artifacts/antispoof_backend.json (threshold 0.0) |
| 43c4b4acd786bf3bda3bb0eba32818389cc9b94da25e92a565672e4024b21b16 | 20261123-221020/demo_home/data/voice_auth.db (note: starting the app rewrites the database header; see `docs/end_to_end.md`) |
| d5525cef4deb054f648bbbeee81750d2a7d8ada5a106f6a702594cc2ca1301a8 | 20261123-221020/project/artifacts/experiments/a1_lfcc_gmm/v20261119-173556/gmm_spoof_full.npz (comparison model; not deployed) |

**Dataset protocols** (metadata only):

| SHA-256 | File |
|---|---|
| 65a289e4009400b42bb4f1e47ac60938d93f7f595452d1f220d35defc3de8ab8 | C:\datasets\ASVspoof2019\LA\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt |
| 2fedaebf1ba3ae1a9bb7d3ec916804ac237b4eee063a27fa92e6549f03d129c7 | C:\datasets\ASVspoof2019\LA\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.dev.trl.txt |

**Scoring-path source code** (any change before Step 4 must be disclosed):

| SHA-256 | File (under `20261123-221020/project/`) |
|---|---|
| f5e484cd31f23716451b084fd45f101a23d8396698e2c8aae697c573620cdf92 | voice_auth/models/gmm_antispoof.py |
| 6923a7b56bbe585defe1888af07334c27388167ec2adb8bfbc76065bf256b74c | voice_auth/features/lfcc_extractor.py |
| 3cc8b2bdbdeaa0e2ddd4e7cfc78e0194125b63248b5c0bbb416506771a419a11 | voice_auth/features/mfcc_extractor.py |
| 696d4e9e532ea6c003eedbe27b81e199c277f2841298da2a368c7f8420c0c321 | voice_auth/audio/preprocessing.py |
| 1e05414311e7716964270e899f4c170b057f59104eaf8232bcd5a0ada76d6a93 | voice_auth/audio/quality_check.py |
| a2fe546cbdc61a36ef62e7cf144e26abf18fc9601031c0af0a53ee416ab8dfa1 | voice_auth/config/settings.py |
| 8aa965d2f5d20e37a99157937d6f17c14b2a0e2e22e100f68db8b49dde458fc3 | voice_auth/utils/metrics.py |

**Existing results that are referenced:**

| SHA-256 | File |
|---|---|
| 934dbe195c3981d39b127a1f0ad2bc8307cbaa8e8ff81806189f3314037eb0a8 | 20261123-221020/project/artifacts/experiments/a1_lfcc_gmm/v20261119-173556/dev_scores_heldout_A01.csv |
| c255f06890fda2198ae6e53bea11f85d8575f24e368e3dfe4b3edf570e399eb6 | gmm_dev_calibration_20261125-153345/dev_scores.csv |
| 70c22b4852ddd2c1418582150c3ab21b926215e134dceb097bcd8b26199ae9db | gmm_dev_calibration_20261125-153345/metrics.json |
| d3796df7cd05b708b81a7d17e20e9c4bc9f7ed669fdacb525dd95264b124b416 | gmm_dev_calibration_20261125-153345/mic_genuine_scores.csv |
| a0b700b5ffac1eba16a676e79a022d51c60114af6772fd7771ab0b71705550ca | phase2_calibration_20261124-020335/phase2_summary.json |
| 9a653f09c04bc5e045c04138ddba4b6a806ee91f3b0f854bd90018f7d2a1e1c4 | sprint_20261124-021912/diagnostic_results/recordings.csv |

This document's own SHA-256 cannot be written inside it. It is reported to the project owner at the end of Step 0, and recorded in the Step 1 run log.

## 13. Amendment log

| Date | Change | Reason |
|---|---|---|
| 2026-11-25 | Version 1.0 created (Step 0) | Agreed scope, criteria and methodology recorded before scoring |
| 2026-11-27 | **Procedure only (section 7), criteria unchanged.** Steps 1–3 run consecutively without the intermediate "stop for review"; the review is done on the written Step 2 and Step 3 reports. Step 1 tool: `voice_auth/training/a01_scope.py`, tests `tests/test_a01_scope.py` (synthetic data only; 24 passed). Clarification of IND-BONA-DS: the dev bona fide scores are taken from the SHA-256-verified Step 2 output (`cal_scores.csv`) instead of being scored a second time; they are the same files on the same path, so the result is identical. Sections 1–6, 8 and 9 are unchanged | The project owner's master task of 2026-11-27 instructs that A01 calibration and evaluation be completed without stopping unless there is a genuine blocker |
| 2026-11-27 | **Finding after Step 3, no change to criteria or verdict rule.** New risk **L15**: all 20 IND-SPOOF speakers (train LA_0079–LA_0098) also appear in the spoof GMM's training data (train A02–A06, 19,000 utterances), found from the train protocol after Step 3. Direction: **optimistic** (the spoof GMM has modelled these speakers' spoofed voices; train A01 median LLR −4.18 vs dev A01 −2.85). Step 3 point estimates (A01 EER 0.13%, FAR at T 0.00%) are therefore reported together with the speaker-disjoint development figures (dev A01 EER 2.81%, FAR at T 2.81%, CAL, not independent) | Discovered while explaining the gap between dev A01 and train A01 results; recorded so that no reader takes D2/D3 as a fully speaker-independent estimate |
| 2026-11-27 | **Version 1.1: MIC set changed by the project owner (sections 4.2 and 8); criteria M1–M3, T and the once-only rule unchanged. Written before any MIC recording exists.** **MIC-PHONE (primary, decides M1–M3):** fresh genuine recordings made by each speaker **on their own phone at their own location**, with the phone's voice-recorder app at its highest quality, one take of each of the 6 prompts (`app.py` PROMPTS 1–6, about 4–6 s each), sent to the owner by WhatsApp **as Document files** (not voice notes), with consent recorded (signed form photo or written statement that the recordings are new, unedited and made for this study). Minimum unchanged: ≥ 30 recordings from ≥ 5 speakers, ≥ 3 never recorded for VoiceID. Received files are copied **unchanged** to `D:\VOICEID-A01-MIC-RAW\<speaker>\`. **Conversion only** by `python -m voice_auth.training.a01_scope mic-import`: decode, average channels to mono, resample to 16 kHz with the application's own resampler, write 16-bit PCM WAV; **no trimming, gain change, filtering or denoising**; raw and WAV SHA-256 and the original format are recorded. The owner does not listen to select files; the only pre-check is the application's quality check (no LLR shown); a speaker is asked to re-record only a file that fails it. Then `mic-lock` and `mic-score` (once), as section 7. **Interpretation:** an M1 pass shows that genuine phone recordings from varied devices and rooms, sent by messaging, are accepted at T; it does **not** validate the PC microphone. **MIC-PC (later, confirmatory):** recordings with the PC microphone (`app.py record-prompts`, original section 8 rules: no conversion), scored once at T with M1–M3 computed and **reported**; it does not change readiness by itself; if it fails, the owner decides whether to withdraw operational readiness, and the result is reported either way. New risks: **L16** phone codecs and processing are absent from ASVspoof training and may raise FRR (likely pessimistic). **L17** recording conditions and freshness cannot be verified remotely (trust in participants; direction unknown). | Owner decision 2026-11-27: participants are in different places and cannot come to the PC; PC recordings will follow later |
