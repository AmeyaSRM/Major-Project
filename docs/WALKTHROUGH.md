# ExpertSplit: what we built, step by step

Each step below is one commit in the repository history (`git log --oneline`), so you can open the
commit and the explanation side by side. Each step says what it does, why, the key idea, and
questions the panel may ask.

---

## Step 1. Data audit

**What.** We checked the Google Drive folder *Major Project 27* against the plan:

| Dataset | File(s) in Drive | Size | Used for |
|---|---|---|---|
| Chákṣu train | `Train.zip` | 8.63 GB | five-expert disc/cup masks, three cameras |
| Chákṣu test | `Test.zip` | 2.70 GB | official test split |
| PAPILA | `PAPILA.zip` + extracted folder (v1.1) | 591 MB | external check, two experts |
| GRAPE | `CFPs.rar`, `json.rar`, `ROI images.rar`, `VF and clinical information.xlsx` | 150 MB | visual fields for RecordCheck |

Nothing was missing. Two surprises: GRAPE is RAR, not ZIP, and Chákṣu unzips to about 230 GB.

**What we learned from real samples.** Chákṣu expert masks live at
`3.0_Doctors_Annotations_Binary_OD_OC/Expert k/<Camera>/{Disc,Cup}/<image>`, black/white, same size
as the photo. Remidio photos are TIFF and their masks carry a `-1` suffix. PAPILA stores each
expert's outline as a list of x y points. GRAPE's sheet has 631 visits with a photo, each with 61
visual-field thresholds (−1 marks the blind spot).

**Panel may ask:** *Why three datasets?* Chákṣu is the only one with five experts per photo, which the
method needs. PAPILA (two experts, different camera, other country) is an external check. GRAPE is
the only public set pairing photos with visual fields, which RecordCheck needs.

---

## Step 2. Preprocessing without unzipping (`expertsplit/prep/`)

**What.** `chaksu.py` opens the zip and reads one member at a time into memory: photos first, then
the ten masks of each photo. Each photo is cropped to a square around its circular field of view
and resized to 1280 px. Each mask gets exactly the same crop and is resized with nearest-neighbour
so it stays black/white. Both experts' disc and cup go into one 8-bit PNG (bit 0 = disc, bit 1 = cup).
Folders we don't need (overlays, fused masks) are never decompressed.

**Why.** 230 GB doesn't fit on the laptop. Training uses 512 px crops, so full-size originals are
wasted. Result: about 0.2 MB per photo including five experts' masks.

**Key detail.** Each expert's CDR is measured on the **original** full-size mask before resizing, so
the ground truth isn't blurred by our preprocessing. Vertical CDR = (first-to-last row of the cup) /
(first-to-last row of the disc).

**Output.** `manifest_*.csv`: one row per photo with camera, split, paths, five CDRs, their min/max,
disc centre, and the experts' glaucoma decisions.

**Panel may ask:** *Why 1280 and 512?* The disc is about 15% of the field of view; a crop of 40% of
1280 px is exactly 512 px, so the model sees the disc at native resolution with no upsampling.

---

## Step 3. Data loader (`expertsplit/data.py`)

**What.** For each photo, crop a square around the disc centre, resize to 512, and return the image
plus a tensor of shape (5 experts, 2 classes, 512, 512) and a "valid" flag per expert.
Training adds small random shifts, scale, ±10° rotation, left-right flips and colour changes.

**Why no up-down flip.** CDR is measured vertically, and the disc is not symmetric top-to-bottom
(the ISNT rule), so a vertical flip would teach the wrong anatomy.

**Splits.** Always by patient (`patient_split`), so the same person is never in training and testing.
Leave-one-camera-out (`fold loco:<camera>`) trains on two cameras and tests on the third.

---

## Step 4. Model (`expertsplit/model.py`)

**What.** A U-Net with a ResNet-34 encoder (ImageNet weights) shared by all experts. The decoder
goes up to half resolution, then **five small heads**, one per expert, each outputting a disc logit
`a` and a cup logit `b`:

    p_disc = sigmoid(a),   p_cup = p_disc × sigmoid(b)

The product keeps the cup inside the disc, so CDR can never exceed 1.

**Size.** 24.5 M parameters; fits 512 px, batch 4, mixed precision on a 4 GB RTX 3050.

**Panel may ask:** *Isn't multi-head segmentation already published?* Yes (rater-specific heads,
FiLM-conditioned decoders, nested cup). We use them as engineering and don't claim them. Our
contribution is what we do with the five outputs (Steps 5–7).

---

## Step 5. Differentiable CDR layer (`expertsplit/cdr.py`)

**What.** CDR from soft probabilities so the loss can push on it directly:

    row_i  = max over columns of p(i, ·)              (is row i inside the structure?)
    height = Σ_i sigmoid((row_i − 0.5) / τ)            τ = 0.05
    CDR    = height_cup / (height_disc + 1)

As τ → 0 this is exactly the hard vertical CDR. A unit test checks a 200-row disc with an 80-row
cup gives 0.40 hard and 0.398 soft.

**Why.** Training only on Dice optimises pixels; a few wrong rows at the top of the cup barely change
Dice but change CDR a lot. Putting CDR in the loss targets the number clinicians use.

---

## Step 6. Losses (`expertsplit/losses.py`) and the five variants

For image *x*, head CDRs h₁…h₅, expert CDRs y₁…y₅:

* **Segmentation:** BCE + Dice for each head against its own expert (only where that expert exists).
* **CDR loss (B, D):** mean |hₑ − yₑ|.
* **Range-coverage loss (C, D):** band [L, U] = [min h − m_lo, max h + m_hi], where (m_lo, m_hi) come
  from a small margin head. With s = 0.02,

      L_cov = s·softplus((L − y_min)/s) + s·softplus((y_max − U)/s) + 0.1·(U − L)

  The first two terms penalise the experts' range sticking out of the band; the last keeps it narrow.
* **Pinball loss (E):** a quantile head predicts y_min and y_max directly.

| Variant | What it tests |
|---|---|
| A | five heads, Dice only (plain baseline) |
| B | + CDR loss |
| C | + coverage loss |
| D | B + C, the full method |
| E | quantile head instead (simpler alternative) |

The first 5 epochs use segmentation only, so the CDR terms start from sensible masks.

---

## Step 7. Conformal calibration (`expertsplit/conformal.py`, `calibrate.py`)

**What.** On calibration images the model never trained on, score how far the experts' range sticks
out of the band, scaled by how much the heads disagree:

    r = max(L − y_min, y_max − U) / (spread + δ),   spread = max h − min h,   δ = 0.02

Take q = the ⌈(n+1)(1−α)⌉-th smallest score (α = 0.1). The final interval is

    [L − q(spread+δ),  U + q(spread+δ)]

and for new eyes from the same population it contains the **whole** five-expert range with
probability at least 90%. Wide intervals mean "the experts would disagree here".

**Under camera shift.** *Mondrian* uses a separate q per camera (needs a few labelled target images);
*weighted* conformal reweights calibration scores by a camera classifier on encoder features (needs
no labels). Tests in `tests/test_conformal.py` check that coverage lands at 88–92% on synthetic data
and that Mondrian repairs coverage after a shift.

**Metrics.** Coverage, mean width, coverage in the most-disagreed-on third, bootstrap 95% CIs by
patient, borderline (review) rate.

---

## Step 8. Training, prediction and leave-one-camera-out (`train.py`, `predict.py`, `run_loco.py`, `locate.py`)

* `train.py`: AdamW, cosine schedule, mixed precision, gradient accumulation, early stopping on
  validation loss. Splits are saved next to the checkpoint so every number is reproducible.
* `predict.py`: per-head CDRs from thresholded masks, with flip test-time augmentation; options for
  MC-dropout and deep-ensemble baselines.
* `run_loco.py`: for each camera, train on the other two, calibrate, test on the held-out one.
* `locate.py`: a small ResNet-18 U-Net that finds the disc on the whole photo, so test-time crops need
  no labels. The app falls back to a brightness-based finder if no locator is trained.

---

## Step 9. Demo in the Review 1 website (`website/`, `expertsplit/webserver.py`, `expertsplit/inference.py`) — Review 1 MVP

Flow: upload photo → field-of-view crop → find disc → 512 crop → five heads → per-head CDR → band →
calibrated interval → outcome:

* **refer** if the whole interval is at or above CDR 0.6,
* **no referral** if the whole interval is below 0.6,
* **borderline: review** if it straddles 0.6,
* **unusable** if the photo is blank or no disc is found.

The screen shows the five heads' outlines on the crop, the band, the calibrated interval and the
per-head CDRs. RecordCheck appears as a preview behind a checkbox.

---

## Step 10. RecordCheck (`expertsplit/recordcheck.py`) — Sprint 2

From the photo's CDR band and age, gradient-boosted quantile regression predicts a range for the
visual-field mean sensitivity, conformalised on held-out patients. A recorded field outside the
range gets a small p-value: p = (1 + #{calibration scores ≥ score}) / (n + 1). We test on
patient-separated GRAPE with synthetic wrong-patient, wrong-eye and severity-matched swaps, and
report detection by severity gap. Benjamini–Hochberg controls false alarms across a batch.
The `--no-width` run is the key ablation: does the CDR interval width help?

**Be upfront:** swaps are simulated, GRAPE is one centre with 144 patients, and swaps between eyes
of similar severity will be near chance.

---

## Step 11. Training on Colab, evaluation and the results report

`notebooks/ExpertSplit_Colab.ipynb` (the master notebook) runs the whole experiment, from data
preparation to the results report, on a free T4 GPU. Each step is a function in `expertsplit/steps.py`
that checks Drive first: finished results are loaded, and only missing work is trained. Training saves
to Drive after every epoch, so a disconnect only costs the current epoch (`--resume`). The long steps
also have their own short notebooks in `notebooks/steps/` (locator, each model, each camera test), and
`notebooks/steps/9_review_viewer` shows the data, training curves, results and the model on test
photos without training anything. `evaluate.py` gives Dice per
head against its own expert and per-expert CDR error; it also checks whether the five heads disagree
where the five experts disagree (Spearman correlation of the two spreads). `summarize.py` puts all
tables in `results_summary.md`.

**Be ready to explain:** predictions and calibration use the locator's crops (`--centre pred`), the
same as the demo, so locator misses count against coverage. Dice is reported on crops centred on the
experts' disc, which is the usual way segmentation papers report it.

**Is the resizing acceptable to reviewers?** Yes, if it is reported. Each photo's field of view is
resized to 1280 px and the model sees a 512 px disc crop at that native scale, so the disc spans about
190 px; one pixel is about 0.005 in CDR, well below the 0.05–0.15 disagreement between experts. The
ground-truth CDRs are measured on the original full-resolution masks before any resizing, so the
targets are exact. Most optic disc/cup papers train at 256–800 px. Report the resolution, the JPEG
quality (92) and the crop size in the method section.

## Step 12. Tests

`python -m pytest -q tests` runs 10 automated tests on synthetic photos whose true CDRs are known,
covering data streaming, CDR accuracy, mask alignment, output size, PAPILA contours, the full
train → predict → calibrate → app chain, unusable photos and conformal coverage. See
`docs/functional_test_cases.md`.
