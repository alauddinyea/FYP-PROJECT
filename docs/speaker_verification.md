# Speaker verification: baseline review and upgrade options

## Current baseline (`mfcc_stats_v1`)

Representation: the mean and standard deviation of MFCC c1–c19 over voiced
frames (38 dimensions), L2-normalized, compared by cosine similarity. The
template is the mean of 3 enrollment embeddings.

### Limitations

1. **Compressed score range.** MFCC means are large compared with their
   variation between speakers, so all embeddings point in roughly the same
   direction. On synthetic signals (an illustration, not a measurement):

   | Comparison | Cosine |
   |---|---|
   | same "speaker", same channel | 1.000 |
   | same "speaker", band-limited channel | 0.967 |
   | different "speaker" (close) | 0.932 |
   | different "speaker" (far) | 0.894 |

   The default threshold of 0.80 would accept **all** of these. The threshold
   must be calibrated on real speakers (`evaluate_speaker`) before the check
   means anything.
2. **Channel and content sensitivity.** Changing the microphone or band moves
   the score about as much as changing the speaker. MFCC averages mix
   speaker, channel, room and spoken content.
3. **No learned speaker discrimination.** Nothing in the representation is
   trained to separate speakers. Published comparisons put simple MFCC
   statistics far behind i-vectors and neural embeddings.
4. **No score normalization.** There is no cohort or background model, so
   scores are not comparable across users.
5. **Short utterances.** About 3–4 s of speech gives noisy statistics.

Conclusion: the baseline is useful to demonstrate the pipeline and the
separation between speaker verification and anti-spoofing. It is **not** a
reliable biometric.

A cheap improvement that keeps the baseline: subtract a background mean
embedding estimated from many speakers (dev data) before computing cosine
("centering"), optionally followed by LDA. This spreads the score range, but
it remains far weaker than a neural embedding.

## Recommended upgrade: pretrained ECAPA-TDNN

### Option A (recommended): SpeechBrain `speechbrain/spkrec-ecapa-voxceleb`

| Aspect | Assessment |
|---|---|
| Model | ECAPA-TDNN trained on VoxCeleb1 + VoxCeleb2, AAM-softmax, cosine scoring, 192-dim embeddings |
| Reported accuracy | EER 0.69% on VoxCeleb1-test according to the model card (third-party listings quote 0.80%). This was measured on that benchmark, not under our conditions. We would measure our own. |
| Model licence | Apache-2.0 (Hugging Face model card) |
| Training-data licence | VoxCeleb: CC BY 4.0; video copyright remains with the original owners. Acceptable for academic use with attribution; review before any commercial use. |
| Dependencies | `torch` (CPU), `torchaudio`, `speechbrain`, `huggingface_hub`. This adds a **second deep-learning framework** (PyTorch) alongside TensorFlow, which enlarges the environment by several hundred MB. Exact sizes and Python 3.13 compatibility will be checked before installation. |
| Model download | About 80 MB, one time; afterwards it loads from a local folder, so the app stays offline |
| Input | 16 kHz mono, which matches our pipeline |
| CPU | Inference on a few seconds of audio is expected to be fast on a CPU; to be measured |
| Fit | The proposal names ECAPA-TDNN, it is the most widely used and documented option, and it has the lowest risk of a feature-extraction mismatch |

### Option B: WeSpeaker ResNet34 / ECAPA (ONNX)

| Aspect | Assessment |
|---|---|
| Licence | Code Apache-2.0; pretrained VoxCeleb models follow the dataset licence (CC BY 4.0) according to the WeSpeaker docs. One mirror labels the same weights Apache-2.0, an inconsistency to check on the exact download page. |
| Dependencies | `onnxruntime` only (small; **no PyTorch**) |
| Risk | The ONNX model expects WeSpeaker's Kaldi-style 80-dim filterbank front-end. It has to be reproduced exactly, and a silent mismatch would degrade accuracy without any error. |

### Not recommended

- Training a speaker-embedding network from scratch: this needs VoxCeleb-scale
  data and GPU time, which is outside the FYP scope.
- Cloud speaker-verification APIs: these break the offline and privacy requirement.

### Integration plan (after your approval)

1. Install `torch` (CPU build), `torchaudio` and `speechbrain`, after checking
   their sizes and Python 3.13 wheels.
2. Add a `python app.py download-speaker-model` command that downloads to
   `artifacts/pretrained/` **only when run explicitly**; nothing downloads at app start.
3. Add `EcapaEmbedder` (method `ecapa_speechbrain_v1`) behind the existing
   `SpeakerEmbedder` interface. Existing `mfcc_stats_v1` templates are
   refused and users must re-enroll, because templates from different methods
   cannot be compared.
4. Calibrate the threshold on ASVspoof dev bona fide speech (or your own
   recordings), then report on eval, using the existing `evaluate_speaker` script.
5. Keep `mfcc_stats_v1` selectable as the documented baseline for comparison
   in the report.

Sources: SpeechBrain model card (huggingface.co/speechbrain/spkrec-ecapa-voxceleb),
WeSpeaker pretrained-model docs (github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md),
VoxCeleb licence (mm.kaist.ac.kr/datasets/voxceleb). Checked 2026-10-23.

## Experimental S2 method and speaker diagnostic (isolated integration copy, 2026-11-24)

**Implemented (not active):**

- `StandardizedMfccStatsEmbedder` (`mfcc_stats_s2_v1@<version>`): the v1 embedding
  standardized per dimension, `l2_normalize((v1 - mu) / sd)`, with `mu`/`sd` fitted on
  calibration speakers (research strategy S2). Background package
  `artifacts/speaker_s2/<version>/` (`background.npz` + `config.json` with SHA-256,
  source, speakers and audio settings), verified on every load; eval-fitted packages are
  refused. Written by `python -m voice_auth.training.fit_speaker_background` (dev by default;
  never overwrites). The method name includes the background version, so a template made
  with other statistics or another method is refused and the user must re-enroll.
- `ModelManager.speaker_embedder()` still returns `mfcc_stats_v1` (the active method);
  `speaker_embedder_for(method)` is used only by diagnostics/evaluation.
- Speaker diagnostic: VoiceID page *Speaker test* and `app.py speaker-diagnose USER FILE…`
  compare a recording with an enrolled template (cosine, MATCH if ≥ `speaker_threshold`).
  Not an authentication; no anti-spoofing check; nothing written.

**Measured on ASVspoof 2019 LA bona fide (train/dev only, speaker-disjoint):** S2 EER 9.4 %
(fit dev → eval train) vs 18.5 % for v1; 12.7 % vs 25.1 % on the official dev ASV protocol.
v1 at 0.8 accepts 99.9–100 % of impostors. **On the developer's microphone** (1 speaker,
illustration) neither method separated genuine from impostor recordings, and S2 with
studio statistics ranked impostors above the genuine speaker: in-domain statistics and
calibration are required. No threshold has been calibrated for S2; 0.8 is not meaningful
on its scale.

### Day 2: speaker-separated calibration and validation (experimental; nothing applied)

`python -m voice_auth.training.speaker_calibration` (no database access; new output folder only):
thresholds chosen on ASVspoof 2019 LA **dev** speakers (balanced |FAR − FRR|), frozen, then
validated on the disjoint **train** speakers (5 enrollment draws, speaker bootstrap). Result
(2026-11-24): S2 threshold 0.354 → validation FAR 16.0 % / FRR 4.8 %, EER 9.4 % (95 % CI 7.2–12.2 %);
v1 threshold 0.968 → FAR 21.4 % / FRR 16.4 %, EER 18.5 % (16.4–20.8 %); paired ΔEER −9.1 pp
(−11.6 … −6.5). Within-dataset studio speech only; the threshold did not keep FAR = FRR on the
validation speakers; not a real-world validation. 0.8 and the active method are unchanged.
