# Dataset setup

Datasets are **not** downloaded automatically. Store them outside the
repository, because they are large and must not be committed.

## ASVspoof 2019 – Logical Access (anti-spoofing)

- Source: Edinburgh DataShare, "ASVspoof 2019: The 3rd Automatic Speaker
  Verification Spoofing and Countermeasures Challenge database",
  <https://datashare.ed.ac.uk/handle/10283/3336>
- Citation/DOI: copy it exactly from the DataShare page ("Citation" section).
- Licence: the 2019 release announcement states the Open Data Commons
  Attribution License (ODC-By). Confirm it on the DataShare page and cite the
  dataset and the ASVspoof 2019 evaluation plan in your report.
- Download `LA.zip` (several GB; the DataShare file list shows the exact
  size) and extract it **outside the project**. On this PC (C: drive only) it
  was extracted into `C:\datasets\ASVspoof2019\LA`. The zip contains its own
  top-level `LA` folder, so the dataset root is
  **`C:\datasets\ASVspoof2019\LA\LA`**.
- Free space needed: the zip + the extracted files (FLAC is already
  compressed, so similar size again) + ~2.5 GB feature cache. Have at least
  25 GB free; the zip can be deleted after a verified extraction.
- The eval partition must never be used for training or tuning (the official
  challenge rules prohibit it as well).

Expected layout (verify after extracting). The **dataset root** is the folder
that directly contains the `ASVspoof2019_LA_*` folders:

```
C:\datasets\ASVspoof2019\LA\LA\          <- pass this as --asvspoof-root
  ASVspoof2019_LA_train\flac\LA_T_*.flac
  ASVspoof2019_LA_dev\flac\LA_D_*.flac
  ASVspoof2019_LA_eval\flac\LA_E_*.flac
  ASVspoof2019_LA_cm_protocols\
      ASVspoof2019.LA.cm.train.trn.txt
      ASVspoof2019.LA.cm.dev.trl.txt
      ASVspoof2019.LA.cm.eval.trl.txt
  ASVspoof2019_LA_asv_protocols\   (speaker-verification protocols; not used by training)
  ASVspoof2019_LA_asv_scores\      (not used)
  README.LA.txt
```

Passing the parent folder (`C:\datasets\ASVspoof2019\LA`) fails safely with
`Dataset error: Protocol file not found`.

Verified on this PC (2026-10-23), every file listed in the anti-spoofing protocols was present:

| Partition | Protocol rows | Bona fide | Spoof | Attacks |
|---|---|---|---|---|
| train | 25,380 | 2,580 | 22,800 | A01–A06 |
| dev | 24,844 | 2,548 | 22,296 | A01–A06 |
| eval | 71,237 | 7,355 | 63,882 | A07–A19 |

The dev and eval `flac` folders also contain 142 and 696 extra files
(`LA_D_A…`, `LA_E_A…`). These are enrollment utterances for the ASV
protocols. They are not listed in the anti-spoofing protocols, so training
ignores them.

Each protocol line is `SPEAKER_ID FILE_ID - SYSTEM_ID KEY`, where KEY is
`bonafide` or `spoof`. Train/dev spoofs come from attack systems A01–A06; the
eval partition contains attacks A07–A19, most of which are **unseen** during
training. Eval results therefore measure generalization and are expected to
be worse than dev results.

**Configure:** pass `--asvspoof-root "C:\datasets\ASVspoof2019\LA\LA"` to the
training script once; the path is saved in settings. A Settings screen will be added in
Phase 5. The scripts print the actual number of bona fide and spoof files
found in each partition, and any missing files.

**Disk space:** besides the dataset itself, the training feature cache
(`artifacts/cache/`) needs about 2.5 GB for the full train and dev partitions.
You can delete it at any time; it is rebuilt when needed.

Training and evaluation commands: see [training.md](training.md).

### Partition usage (no data leakage)

| Partition | Used for |
|---|---|
| train | fitting CNN weights, normalization statistics |
| dev | model selection (AUC), collapsed-score check, threshold selection |
| eval | final reported metrics only, evaluated once per model version at the dev-chosen threshold |

## Speaker verification data

An anti-spoofing dataset alone does not show that the system recognizes
speakers reliably. Options for evaluating speaker verification (FAR/FRR/EER):

1. **Bona fide ASVspoof 2019 LA speech** (VCTK-derived, ~100 speakers): trials
   can be built from multiple utterances per speaker. ASVspoof 2019 also
   ships ASV enrollment/trial protocols; their exact use will be confirmed
   when the dataset is available.
2. **VoxCeleb1** test set (standard speaker-verification benchmark, requires
   registration): stronger, more realistic evaluation.
3. **Own recordings** of volunteers, collected with consent. Keep the volunteer
   count and recording conditions documented.

A pretrained speaker-embedding network (e.g. ECAPA-TDNN trained on VoxCeleb)
would substantially improve verification, but it adds a dependency and a
licence to review. This decision is deferred to Phase 3 and needs your approval.
