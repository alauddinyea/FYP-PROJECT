# Model Validation Report

**Date:** 2026-11-27. One page per model: identity, configuration, the validation performed, and its readiness verdict. Details are in [A01_EXPERIMENT_REPORT.md](A01_EXPERIMENT_REPORT.md) and [SPEAKER_VERIFICATION_REPORT.md](SPEAKER_VERIFICATION_REPORT.md).

## 1. Readiness at a glance (live `demo_home`, 2026-11-27)

| Check | Live status | Why | Evidence |
|---|---|---|---|
| Anti-spoofing: LFCC-GMM `heldout_A01-v20261119-173556` | **NOT READY** (Dataset A01 READY; operationally NOT READY) | A01 record registered and T = 0.1657 applied; no microphone validation (M1–M3) yet | Step 2/3 runs (registered) |
| Speaker verification: ECAPA-TDNN @0f99f2d0 | **READY** | Threshold 0.4373 validated on 40 held-out speakers and registered | v3 held-out run (registered); v1 and v2 failed |
| **Authentication** | **Unavailable: every attempt is denied** | Anti-spoofing is not operationally READY | — |

## 2. LFCC-GMM anti-spoofing

| Item | Value |
|---|---|
| Version | `heldout_A01-v20261119-173556` (trained 2026-11-19; **not retrained or modified**) |
| Files (SHA-256) | `config.json` b0322bed204e3ce251b73fc141df3234be911895047a5d24298bc6116ed21816 · `gmm_bonafide.npz` 57067492f6cea12f74125ed9128cf3895f91033032e1f3232e5516904e8986b0 · `gmm_spoof_heldout_A01.npz` cb8fe4f21475daa91fca45c1a34baeccd3da2bfc03cc0fa4d5733c1133f51e51 · `report.json` c2b80eb346ea3d8b700dd4aa774f692ddb6dbc448c81e796af7cbb794aaa5071 |
| Selection file | `demo_home/artifacts/antispoof_backend.json`, SHA-256 a63fda8a… (`llr_threshold` **0.1657**, applied 2026-11-27 with approval; previous 0.0, file `fa18a9a1…` backed up) |
| Features | 20 LFCC + Δ + ΔΔ = 60 dims; 16 kHz; frame 400 / hop 160 / FFT 512; after VAD and peak normalisation |
| Training data | Bona fide GMM: train bona fide (2,580). Spoof GMM: train A02–A06 (19,000); **A01 excluded** |
| Calibrated threshold | **T = 0.1657** (dev A01 EER point; locked rule §6) |
| Readiness rule | Two levels (`voice_auth/models/a01_readiness.py`): **Dataset A01** = D1 calibration + D2 EER ≤ 5% + D3 FAR ≤ 10% at T; **Operational** = Dataset + M1 FRR ≤ 5% + M2 ≤ 10% + M3 (≥ 30 recordings, ≥ 5 speakers) at T. Only operational readiness allows authentication |
| Results | D1 pass · D2 **0.13%** pass · D3 **0.00%** pass (optimistic, L15) · M1–M3 **not measured** |
| Scope statement (shown in the GUI) | "A01 only. A02–A06 and unknown attacks are not covered." |
| Out of scope (development figures) | Dev EER per attack: A02 0.27%, A03 1.54%, **A04 46.10%**, A05 2.07%, A06 2.84%; all attacks together 15.03% |

## 3. ECAPA-TDNN speaker verification

| Item | Value |
|---|---|
| Version | `speechbrain/spkrec-ecapa-voxceleb` revision 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 (pretrained on VoxCeleb; **not fine-tuned**) |
| Files (SHA-256) | hyperparams.yaml 6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41 · embedding_model.ckpt 0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2 · mean_var_norm_emb.ckpt cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33 · classifier.ckpt fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535 · label_encoder.txt e13c3a167bb4112685670ee896d20e2b565af16b3a4ceeaa8689fa4d22adb8b9 |
| Selection file | `demo_home/artifacts/speaker_ecapa.json` (threshold **0.4373**, applied 2026-11-27 with approval; previous 0.606, file `90a966a2…` backed up) |
| Runtime | `D:\ECAPA-ENV` (Python 3.13.13, torch 2.11.0+cpu, torchaudio 2.11.1+cpu, speechbrain 1.1.2); model directory `D:\ECAPA-MODELS\spkrec-ecapa-voxceleb` |
| Readiness rule | READY only with a registered `speaker_ecapa_validation` record for this method and threshold, from data other than the calibration data, with V1 FAR ≤ 1%, V2 FRR ≤ 5%, V3 ≥ 20 speakers and ≥ 200 genuine trials. **Changed this session**: before, a verified package alone made ECAPA "experimental READY" |
| Held-out results | v1 at 0.606: FRR 12.0% **fail** · v2 at 0.3505: FAR 1.17% **fail** · **v3 at 0.4373: FAR 0.42%, FRR 0.75% PASS** (40 speakers; registered) |

## 4. CNN anti-spoofing (not used)

`antispoof/v20261024-155856/model.keras` (SHA-256 b4984904…) remains registered as `antispoof_cnn`, but the LFCC-GMM backend is selected. Its eval EER of 30.05% fails the 15% criterion. It is kept for comparison only and is never used for decisions.

## 5. What changed and what did not

No model was retrained, replaced or modified (all model file hashes unchanged). With the owner's approval (2026-11-27) and a verified backup each time: two registry records were added (`antispoof_lfcc_gmm` A01 scope; `speaker_ecapa_validation`), the LFCC-GMM threshold was set to 0.1657 and the ECAPA threshold to 0.4373. Every figure above comes from hash-verified run outputs.
