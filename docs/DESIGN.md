# ExpertSplit design note (input for the HLD and LLD)

## 1. High-level design

```
                 Google Drive (raw archives)
                          │  Colab notebook, streaming
                          ▼
 ┌──────────────── Data preparation (expertsplit/prep) ────────────────┐
 │ chaksu.py   Train.zip/Test.zip → photos + 5 expert label PNGs        │
 │ papila.py   PAPILA.zip → photos + 2 expert label PNGs                │
 │ grape.py    CFPs/json/ROI + VF sheet → photos, labels, VF table      │
 └───────────────┬─────────────────────────────────────────────────────┘
                 │ data/ (manifests CSV + 1280 px JPEG + label PNG), ~1 GB
                 ▼
 ┌──────── Training (laptop GPU) ────────┐     ┌──── Disc locator ────┐
 │ data.py → model.py → losses.py        │     │ locate.py            │
 │ train.py (official or leave-one-cam)  │     └─────────┬────────────┘
 └───────────────┬───────────────────────┘               │ disc centre
                 │ best.pt                                │
                 ▼                                        ▼
 ┌──────── Prediction + calibration ─────┐     ┌──── Demo app (MVP) ────────────┐
 │ predict.py → preds.csv (+features)    │────▶│ app.py → inference.Pipeline    │
 │ calibrate.py / conformal.py           │ cal │ photo → crop → 5 heads → band  │
 │   → calibration.json, coverage tables │json │ → interval → outcome           │
 │ run_loco.py (per held-out camera)     │     │ (+ RecordCheck preview)        │
 └───────────────┬───────────────────────┘     └────────────────────────────────┘
                 │ preds on GRAPE
                 ▼
 ┌──────── RecordCheck (Sprint 2) ───────┐
 │ recordcheck.py: CDR band → VF range,  │
 │ conformal p-value, swap evaluation    │
 └───────────────────────────────────────┘
```

Components and responsibilities:

| Component | Responsibility | Runs on |
|---|---|---|
| Data preparation | Read raw archives without full extraction; crop/resize; write manifests | Colab (or any PC) |
| Data loader | Disc-centred crops, all experts' masks, augmentation, patient splits | Laptop |
| Segmentation model | Shared encoder, five expert heads, margin/quantile heads | Laptop GPU |
| CDR layer + losses | Differentiable CDR, range-coverage training | Laptop GPU |
| Calibration | Conformal widening, per-camera and weighted variants, metrics | Laptop CPU |
| Disc locator | Find the disc on a whole photo | Laptop GPU |
| Demo app | Upload → result screen | Laptop (browser) |
| RecordCheck | Photo vs visual-field compatibility test | Laptop CPU |

## 2. Data contracts

**Manifest CSV** (`data/manifest_chaksu_train.csv`, `_test`, `manifest_papila.csv`, `manifest_grape.csv`),
one row per photo:

| Column | Meaning |
|---|---|
| uid | unique id, e.g. `train_Remidio_img_3709` |
| dataset, official_split, camera | source, train/test/external/grape, camera name |
| patient_id, eye | grouping for splits; OD/OS where known |
| img_path | 1280×1280 JPEG (field-of-view square) |
| fov_box | JSON {x0, y0, side, orig_w, orig_h}: how the original maps to 1280 px |
| label_e1..e5 | 1280×1280 PNG per expert: bit0 disc, bit1 cup ("" if absent) |
| cdr_e1..e5, cdr_min, cdr_max, cdr_mean | vertical CDR per expert from full-resolution masks |
| disc_cx, disc_cy, disc_diam | disc centre/diameter (1280 px) from the union of experts |
| pred_cx, pred_cy | disc centre from the locator (added by `locate predict`) |
| decision_e1..e5, decision_majority | experts' glaucoma decisions (Chákṣu), diagnosis (PAPILA) |
| vf_ms, visit, age, … | GRAPE only: visual-field mean sensitivity (dB) and clinical fields |

**Predictions CSV** (`predict.py`): uid, camera, role (train/val/calib/test/external), pred_e1..e5
(hard CDR per head), soft_e1..e5, m_lo, m_hi, q_lo, q_hi, y_e1..e5, y_min, y_max, optional ens_*.
Encoder features in `<preds>.feat.npy` (N×512).

**Calibration JSON** (`calibrate --export`): method, alpha, delta, n_calib, q_global, q_camera{}.

## 3. Low-level design

### 3.1 prep/common.py
* `find_fov(img) → FovBox`: threshold max(R,G,B) > 20 on a 512 px copy, bounding square of rows/columns
  with >2% FOV pixels.
* `crop_square(img, box, out, resample)`: crop with zero padding, resize to out×out.
* `encode_label(disc, cup)`, `decode_label(lab)`; `vertical_cdr(disc, cup)`.

### 3.2 prep/chaksu.py
* `classify(member) → image | mask(expert, disc/cup) | decision | None` from the path.
* Pass 1: every photo → `process_image` → JPEG, keep FovBox. Pass 2: masks grouped per photo
  → binarise → CDR at full resolution → crop/resize → label PNG → manifest row.
* Memory: one photo's ten masks at a time.

### 3.3 data.py — `DiscCropDataset.__getitem__(i)`
returns `image` (3×S×S, ImageNet-normalised), `labels` (5×2×S×S), `valid` (5). Crop side =
0.40×1280, centred on `disc_cx/cy` (or `pred_cx/cy`), jitter ±12%, scale 0.85–1.15, rotation ±10°,
horizontal flip, brightness/contrast/saturation 0.75–1.25.

### 3.4 model.py — `ExpertSplitNet.forward(x) → dict`
p_disc (B×5×S×S), p_cup (B×5×S×S), cdr (B×5, soft), feat (B×512), margin (B×2, ≥0, variants C/D),
quantiles (B×2, variant E). Encoder ResNet-18/34; decoder channels 256-128-64-32; heads 32→16→2.

### 3.5 cdr.py
`soft_vcdr(p_disc, p_cup, τ)`, `hard_vcdr(m_disc, m_cup)` (first-to-last row extent ratio).

### 3.6 losses.py — `total_loss(out, labels, valid, cfg) → (loss, logs)`
Dice+BCE per valid expert; |CDR error|; coverage = s·softplus((L−y_min)/s) + s·softplus((y_max−U)/s)
+ w·(U−L); pinball(τ=0.1 / 0.9) for the quantile head.

### 3.7 conformal.py
`base_band(df, method)`, `range_scores`, `conformal_quantile`, `weighted_quantile`,
`domain_weights` (PCA-16 + logistic regression, weights clipped to [1/20, 20]),
`calibrate(cal, test, method, alpha, mode)`, `metrics(test, lo, hi)`.

### 3.8 inference.py — `Pipeline(ckpt, locator, calibration)(photo, camera, centre) → Result`
Result fields: ok, message, crop, p_disc, p_cup, head_cdr[5], band, interval, outcome, centre_source,
disc_found, seconds. Outcome rule with threshold 0.6 (refer / no referral / borderline / unusable).

### 3.9 recordcheck.py — `RecordCheckModel`
fit(X_train, y_train, X_cal, y_cal) with gradient-boosted quantile regressors (α/2, 1−α/2, 0.5);
`interval(X)`, `pvalue(X, y)`, `check(head_cdr, interval, age, ms)`. Features: CDR mean, interval
ends, interval width (ablation: off), age.

## 4. Interfaces (command line)

| Command | Input | Output |
|---|---|---|
| `python -m expertsplit.prep.chaksu --zip Z --split S --out data` | Chákṣu zip | images, labels, manifest |
| `python -m expertsplit.prep.papila --src P --out data` | PAPILA zip/folder | same |
| `python -m expertsplit.prep.grape --cfp … --json … --roi … --xlsx … --out data` | GRAPE folders | same + VF table |
| `python -m expertsplit.train --data data --fold official --variant D --out runs/X` | data/ | best.pt, log.csv, splits |
| `python -m expertsplit.predict --ckpt … --out preds.csv` | best.pt, data/ | predictions + features |
| `python -m expertsplit.calibrate --preds preds.csv --export cal.json` | predictions | coverage table, calibration |
| `python -m expertsplit.run_loco --data data --variant D --out runs/loco_D` | data/ | per-camera results, summary.csv |
| `python -m expertsplit.locate train/predict` | data/ | locator weights, pred_cx/cy |
| `python -m expertsplit.recordcheck --preds … --out …` | GRAPE predictions | results.json, model.joblib |
| `python website/start_review.py` (`expertsplit/webserver.py`) | weights, calibration | Review 1 website with the web demo built in |

## 5. Non-functional notes
* Memory: 512 px, batch 4, AMP fits 4 GB; fall back to 384 px or ResNet-18.
* Reproducibility: seeds fixed; splits saved per run; config.json per run.
* Privacy: datasets are de-identified public research data; the app keeps uploads in memory only.
* Safety: research prototype, shows a not-a-medical-device notice.
