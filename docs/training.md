# Training and evaluation

All commands run from the project root with the virtual environment active
(`.venv\Scripts\activate`). Everything runs on the CPU and offline.

## 0. Check status

```powershell
python app.py models
```

Both checks show **NOT READY** until the steps below are complete, and
authentication is refused while either one is not ready. The rules are
fail-closed. Training or development (dev) results alone **never** make a
check ready (see [Readiness rules](#readiness-rules-fail-closed)).

## 1. Get the dataset

Follow [dataset_setup.md](dataset_setup.md) to download and extract ASVspoof 2019 LA.
`--asvspoof-root` must point to the folder that **directly contains**
`ASVspoof2019_LA_train`, `ASVspoof2019_LA_dev`, `ASVspoof2019_LA_eval` and
`ASVspoof2019_LA_cm_protocols`. On this PC, `LA.zip` extracted with an extra
`LA` level, so the root is:

```
C:\datasets\ASVspoof2019\LA\LA
```

Pointing at the parent folder (`C:\datasets\ASVspoof2019\LA`) fails safely with
`Dataset error: Protocol file not found`.

## 2. Train the anti-spoofing CNN

### 2a. Pipeline trial (subset, testing only)

Run this first to check the pipeline on your machine:

```powershell
python -m voice_auth.training.train_antispoof --asvspoof-root "C:\datasets\ASVspoof2019\LA\LA" --limit-train 3000 --limit-dev 3000 --epochs 3 --workers 6 --no-register
```

- `--no-register` keeps the model out of the registry. Authentication stays
  NOT READY.
- It reads **train and dev only**. The eval partition is never touched.
- It writes `artifacts/antispoof/<version>/`, a feature cache in
  `artifacts/cache/` (about 150 MB per 3,000-file subset), and saves the
  dataset path in the app settings.

> **A subset trial is a pipeline test, not a research result.** Its dev
> metrics come from a few thousand files and three epochs. The model may also be
> rejected as *collapsed* (see 2c), which is the expected safe outcome for a
> very short run. Never report subset numbers as results.

**Success:** the script prints the train/dev class counts and feature-extraction
progress, one line per epoch, and then `Trained <version> …`, a `DEV …: EER=…`
line, `Artifacts: …` and `NOTE: trained on a SUBSET`. Exit code 0.

**Safe failures:**

| Output | Meaning | Exit code |
|---|---|---|
| `Dataset error: …` | wrong `--asvspoof-root` or missing files | 2 |
| `REJECTED <version>: Inference scores collapsed …` | model saved as `collapsed` for diagnosis only; not registered, never loadable | 3 |
| a Python traceback | a bug; report it | non-zero |

### 2b. Full training run

```powershell
python -m voice_auth.training.train_antispoof --asvspoof-root "C:\datasets\ASVspoof2019\LA\LA" --workers 6
```

This registers the model. It does **not** change `antispoof_threshold`; the
threshold is calibrated afterwards in step 2d. The model stays **NOT READY**
until steps 2d and 3 are complete.

| Option | Default | Meaning |
|---|---|---|
| `--asvspoof-root` | from settings | folder containing `ASVspoof2019_LA_*`; saved to settings |
| `--epochs` | 20 | maximum epochs (early stopping on **dev AUC**, patience 4) |
| `--batch-size` | 64 | |
| `--patience` | 4 | early-stopping patience in epochs |
| `--workers` | CPU cores − 1 | feature-extraction processes |
| `--limit-train/--limit-dev` | none | stratified subset, for pipeline tests only; recorded in metadata |
| `--apply-threshold` | off | **refused** (exit code 2): training's dev scores use 4 s crops, not the live scoring path. Use step 2d. |
| `--no-register` | off | do not make this model the active one |
| `--seed` | 42 | reproducibility |

### 2c. What happens during training

1. Protocols are parsed and the train and dev partitions loaded (missing files are reported).
2. Features are extracted in parallel and cached in `artifacts/cache/`.
   For the full partitions, the cache needs roughly 2.5 GB of disk space.
   Later runs with the same file list and settings reuse the cache.
3. Normalization statistics are computed on **train only**.
4. The CNN is trained with class weights (train is roughly 9 spoof : 1 bona fide).
   BatchNorm uses momentum 0.9 (see below).
5. **Model selection uses dev AUC.** Early stopping and learning-rate reduction
   monitor `val_auc` (higher is better), and the best epoch's weights are
   restored at the end.
6. **Collapsed-score check.** Dev is scored in inference mode, the same way
   live use does it. If the spread of the scores (95th minus 5th percentile) is
   below `MIN_SCORE_SPREAD = 0.10`, the model is saved with
   `status: "collapsed"` and the reason in `config.json`, is **not registered**,
   and the script exits with code 3. A collapsed model can never be loaded.
7. `artifacts/antispoof/<version>/` receives `model.keras`, `config.json`
   (including `score_diagnostics` and `selection_metric`), `history.csv`,
   `dev_metrics.json`, `training_history.png`, `dev_confusion.png` and
   `dev_scores.png`.
8. Unless `--no-register` is given or the model collapsed, the version is
   registered as the active model. The dev EER threshold printed here comes
   from 4 s crops and is for reference only; the threshold is not changed.

Training time has not been measured yet for a full run. The script reports
the time it took. Interrupting the run (Ctrl+C) leaves no model marked as
trained.

### Why these safeguards exist

The first real subset trial (3,000 train / 3,000 dev files, 3 epochs) showed
the following:

- **BatchNorm running statistics.** BatchNorm normalizes with each batch's
  statistics during training, and with running averages during inference.
  With Keras' default momentum (0.99) and only 47 steps per epoch, those
  averages kept about 60% of their initial values. Inference outputs were
  squeezed into 0.09–0.14, whereas training-mode outputs spread across 0–1.
  Momentum 0.9 lets the averages settle within a few dozen steps.
- **Selection on dev loss favoured the collapsed model.** Dev loss has no
  class weights. A model that outputs about the bona fide share (≈ 0.1) for
  every file gets a low loss, so the collapsed epoch was selected. Dev AUC
  only rewards ranking bona fide above spoof.
- **Fixed thresholds are meaningless for squeezed scores.** At 0.5 every file
  was classified as spoof (F1 = 0). The dev EER threshold was 0.106. The
  collapse check rejects such models instead of trying to fix them with a
  threshold.

### 2d. Calibrate the threshold on dev (live scoring path)

```powershell
python -m voice_auth.training.evaluate_antispoof --partition dev --apply-threshold --workers 6
```

This scores the **full dev partition** of the active model through the same
path as live authentication (full-length features, sliding 4 s windows, mean
probability). It then:

- stores the dev results under `dev_inference` (training's crop-based `dev`
  record is kept), with reports in `artifacts/antispoof/<version>/eval_dev_inference/`;
- writes a `calibration` record (`partition: "dev"`, `scoring:
  "sliding_window_mean"`, the threshold, n and EER);
- sets `antispoof_threshold` to the dev EER threshold (rounded to 4 decimals,
  clamped to 0.001–0.999).

The dev features are not cached, so this takes about as long as feature
extraction for dev. Anti-spoofing stays **NOT READY** ("NOT evaluated").

`--apply-threshold` is **refused** (exit code 2, nothing changed) for any
other partition, with `--limit`, `--threshold` or `--version`.

**Why calibrate on dev, and why on the live path?** A sigmoid output is not
automatically calibrated around 0.5. In a synthetic pipeline test, a briefly
trained model separated the classes perfectly (EER 0%) but scored
*everything* above 0.5; the 2026-10-24 subset trial scored most dev files
above 0.5 (dev EER threshold 0.96). Choosing the threshold at the dev EER
point is legitimate because dev is the validation partition. It must be
measured on the scores the application will actually produce: training's
dev scores use one 4 s crop per file, while live use averages sliding
windows, and the two score distributions differ. Eval is never used to choose
or change a threshold.

## 3. Evaluate on the eval partition (once per model)

Run this only **after** the dev calibration (step 2d):

```powershell
python -m voice_auth.training.evaluate_antispoof --partition eval --workers 6
```

The script **refuses** (exit code 2, nothing written) if:

- the configured `antispoof_threshold` is not the model's dev calibration
  (not calibrated yet, or changed by hand afterwards);
- the model already has an eval result (eval runs **once per model version**);
- `--threshold` or `--limit` is given (eval is always full, at the
  dev-calibrated threshold).

It never sets or changes the threshold. The EER threshold it prints is a
reported statistic only.

This scores each file through the same inference path as live
authentication: full-length features, sliding 4 s windows, and the mean
probability. The configured threshold is recorded with the results. Output
goes to `artifacts/antispoof/<version>/eval_eval/`:

- `metrics.json`: EER and the threshold at which it occurs, ROC AUC; at the
  configured threshold, accuracy, precision, recall, F1, confusion matrix,
  FAR (spoof accepted) and FRR (bona fide rejected); EER per attack
  system (A07–A19); mean model inference time
- `scores.csv`: one score per file, for your own analysis
- `confusion.png` and `scores.png`

### Acceptance criterion: maximum eval EER 15%

An eval run that completes does **not** by itself make the model ready. The
full-eval EER must be **at most 15% (inclusive)**
(`MAX_ANTISPOOF_EVAL_EER = 0.15` in `model_manager.py`). Otherwise the check
stays NOT READY with "Eval EER … exceeds the maximum acceptable 15%".

This is a **provisional project acceptance criterion, not a universal security
standard.** It was fixed on 2026-10-24, before any eval result existed. The
reasoning:

- The official ASVspoof 2019 LA baselines reach roughly 8–10% EER on eval
  (LFCC-GMM ≈ 8.1%, CQCC-GMM ≈ 9.6%; Todisco et al., Interspeech 2019; check
  the figures against the paper before citing them).
- This is a small MFCC CNN trained on a CPU, and eval contains attacks unseen
  in training, so some margin above the baselines is allowed.
- At 15% EER about one spoof in seven is accepted at the EER point. Looser
  than that is hard to defend as a security check.

Do not change the limit after seeing an eval result. A model that fails it is
a valid finding to report; it stays NOT READY and authentication stays
unavailable. Retraining until a model passes would be indirect tuning on
eval: develop on dev, and evaluate only the final candidate.

### Which numbers go in the report

| Partition | Role | Report as |
|---|---|---|
| train | weights, normalization statistics | not reported |
| dev | model selection (AUC), collapse check, threshold calibration (live scoring path) | "development results" (optimistic) |
| eval | untouched until final evaluation; contains unseen attacks | **test results** (one run per model version) |

The main ASVspoof 2019 metric is min t-DCF, which needs the ASV scores
provided with the challenge. This project reports EER and classification
metrics; t-DCF is not implemented.

## 4. Evaluate and calibrate speaker verification

**Database writes are opt-in.** Without `--register`, an evaluation only
writes its report to `artifacts/speaker_eval/<run>/`; the database is opened
read-only (never created or modified), nothing is registered and no setting
changes. The ASVspoof **eval** partitions (both the CM partition and the
official ASV protocol) are never read by this script: `--partition eval` and
`--asv-protocol eval` are refused before any file is opened.

Report only (no database change), on the official ASVspoof 2019 LA dev
speaker-verification protocol, or on the train speakers (none of whom appear
in dev):

```powershell
python -m voice_auth.training.evaluate_speaker --asv-protocol dev [--include-spoof] [--enroll-all]
python -m voice_auth.training.evaluate_speaker --partition train --tests-per-speaker 50 --threshold T
```

`--asv-protocol dev` builds each target speaker's template from
`enrollment_samples` files of the official enrollment list (all of them with
`--enroll-all`), scores the official target/non-target trials, reports the
EER per gender, and with `--include-spoof` also reports how many spoof trials
the speaker check alone would accept.

Calibration and evaluation for readiness (these change the database):

```powershell
python -m voice_auth.training.evaluate_speaker --asv-protocol dev --register --apply-threshold
python -m voice_auth.training.evaluate_speaker --partition train --register
```

The first command records the run as the **calibration** (`speaker_threshold`
record) and saves its EER threshold into the settings. The second evaluates
the new threshold on held-out speakers and records that **evaluation**
(`speaker_baseline` record). `--apply-threshold` needs `--register`, cannot be
combined with `--threshold`, and is refused on the train partition (the
held-out speakers).

Using your own recordings (`ROOT\<speaker_id>\*.wav`, at least 4 utterances
per speaker and at least 2 speakers, collected with consent):

```powershell
python -m voice_auth.training.evaluate_speaker --folder C:\recordings\volunteers
```

This reports EER, the threshold at the EER, and FAR/FRR at the configured
threshold, writing results to `artifacts/speaker_eval/<run>/`. The protocol
mirrors live enrollment: 3 utterances form the template, and other
utterances are used as target and impostor trials.

## Readiness rules (fail-closed)

`python app.py models` and the authentication code use the same rules
(`voice_auth/models/model_manager.py`):

| Check | READY only if | NOT READY examples |
|---|---|---|
| Anti-spoofing | the active model is valid (files present, `status: "trained"`, not collapsed, feature settings unchanged) **and** it has a dev `calibration` record whose threshold equals the current `antispoof_threshold` **and** a full `eval` record at that threshold **and** that eval EER is ≤ 15% | not trained; subset trial with `--no-register`; training/dev results only; not calibrated; calibration from another partition; threshold changed after calibration or evaluation; `eval_subsetN` only; evaluated at a different threshold; eval EER above 15% or missing; collapsed model |
| Speaker verification | a `speaker_threshold` calibration record (not from eval data) whose threshold equals the current `speaker_threshold` **and** a `speaker_baseline` evaluation record with trials at that threshold, made on **different** data than the calibration (and not on an eval partition) | the uncalibrated default 0.80, even if evaluated (`--register` without calibration); calibrated but not evaluated; evaluated on the calibration data; evaluated at another threshold; threshold changed after calibration or evaluation |

`ModelManager.load_antispoof()` also refuses to load a model that is not
READY. Changing a threshold later (for example in the future Settings screen)
makes the check NOT READY again until it is re-evaluated at the new value.

### Correct order

1. Pipeline trial on a subset with `--no-register` (2a). Both checks stay NOT READY.
2. Full training (2b): registered, threshold unchanged. NOT READY ("NOT calibrated").
3. Dev calibration on the live scoring path (2d): threshold set from dev. NOT READY ("NOT evaluated").
4. One full eval run for that model version (3). Anti-spoofing becomes READY only if the eval EER is ≤ 15%.
5. Speaker calibration on dev, then evaluation on the held-out train speakers, both with `--register` (4). Speaker verification becomes READY.

Do not re-run eval to pick the best result. Evaluate once per model version
and report that run.

## 5. Results log

Fill this in from the script outputs. **No research results have been produced
on real data yet.** The subset trials below are pipeline tests only (see
[iterations.md](iterations.md)).

| Date | Model | Partition | EER | AUC | Acc @ thr | Notes |
|---|---|---|---|---|---|---|
| | | dev | | | | |
| | | eval | | | | |

### Pipeline-test log (subset runs, NOT results)

These runs check that the pipeline and safeguards work. They use small
subsets and three epochs, and dev also selected the epoch, so the numbers are
optimistic. **They are not final evaluation results and must not be reported
as such.** None of these models was registered or evaluated on eval.

| Date | Model | Subset (train / dev) | Epochs | Exit | Dev AUC | Dev EER @ thr | Spread (p95 − p5) | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-10-23 | `v20261023-202533` | 3,000 / 3,000 | 3 | 0 | 0.838 | 21.4% @ 0.106 | ≈ 0.03 | Old architecture (BatchNorm momentum 0.99, loss-based selection, no collapse check). Scores collapsed into 0.09–0.14; F1 0 at 0.5. Led to the safeguards. |
| 2026-10-24 | `v20261024-130248` | 3,000 / 3,000 | 3 | 0 | 0.869 | 19.24% @ 0.9644 | 0.48 | BatchNorm momentum 0.9, dev-AUC selection (best epoch 2 restored). Passed the collapse check. Scores skewed high: acc 15%, F1 0.195 at 0.5, so the threshold must come from dev. |

Artifacts: `artifacts/antispoof/<model>/`. Both checks stayed NOT READY and
both thresholds were unchanged after each run.
