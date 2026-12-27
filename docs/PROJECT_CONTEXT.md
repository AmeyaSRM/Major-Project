# ExpertSplit: project context, decisions and next steps

Last updated 27 December 2026 (afternoon, after the last training runs). This file keeps track of where the project stands, what was decided
and why, and what's left, so anyone picking it up (or me after a break) knows the whole story.
The how-to for running things is in the [README](../README.md), and the rules and status of every step are in [BLUEPRINT.md](BLUEPRINT.md); this file is the why and the plan.

---

## 1. What the project is

Glaucoma screening from a fundus photo usually comes down to the vertical cup-to-disc ratio (CDR).
The catch is that eye doctors don't agree on it: on the Chákṣu dataset, five experts marked the same
photos and their CDRs often differ by 0.05 to 0.15, sometimes more. A model trained on one "true"
answer hides that.

ExpertSplit gives a **CDR range that covers what all five experts would say**, and calibrates it so
that the range really contains every expert's CDR on 90% of photos (split-conformal prediction). The
screening decision is then made on that range:

* **refer** if the whole range is at or above 0.6,
* **no referral** if the whole range is below 0.6,
* **borderline: review** if it crosses 0.6,
* **unusable** if the photo is blank or no optic disc is found.

How it works, in short:

1. A disc locator (ResNet-18 U-Net) finds the optic disc on the whole photo.
2. A 512 × 512 crop around the disc goes into the main network, a ResNet-34 U-Net with **five
   output heads**, one per Chákṣu expert. Each head draws a disc and a cup the way its expert would.
3. Each head's outline gives a CDR. The lowest and highest, plus a small learned margin, make the band.
4. The band is widened by the conformal calibration factor so it covers all five experts 90% of the time.

The full model (variant **D**) is trained with Dice loss plus a differentiable CDR loss and a
range-coverage loss. The baseline (variant **A**) has the same network trained with Dice loss only.

Later (Sprint 2) there's a second part, **RecordCheck**: using the GRAPE dataset's visual-field tests
to flag when a fundus photo and a visual-field report look like they belong to different eyes.

## 2. Data

| Dataset | What we use it for | Photos after preparation |
|---|---|---|
| Chákṣu (3 cameras: Bosch, Forus, Remidio; 5 experts) | training, calibration, testing, camera test | 1,009 train + 336 test |
| PAPILA (another hospital, 2 experts) | external test the model never trains on | 488 |
| GRAPE (follow-up visits with visual fields) | RecordCheck (Sprint 2) | 631 photos with a visual field |

The raw zips are huge (Chákṣu alone would be about 230 GB unzipped), so we built a small copy once:
every photo cropped to its round field of view and resized to 1280 px, and every expert mask given
exactly the same crop. That's `expertsplit-data.zip` in Drive, about 450 MB. The reference CDRs are
measured on the original full-size masks before any resizing, so they're exact. At 1280 px one pixel
is about 0.005 CDR, far below the disagreement between experts, so this is fine for a paper as long
as the method section says so.

**Broken annotations.** 68 of the 6,725 Chákṣu expert annotations (1%) give a CDR above 1, which is
impossible (the cup can't be taller than the disc); most likely those cup masks were saved inverted.
They come mostly from experts 1 and 5, and 14% of Bosch photos have one. Since 27 Dec they're left
out of the reference range in evaluation and calibration. This mattered a lot: those photos could
never be "covered", and they were the main reason coverage looked like 86.6% instead of 90%. The
models trained so far still saw these masks in training; retraining without them is in the Sprint 2 plan.

Splits: the official Chákṣu train/test split is kept. Inside the training part we split by photo into
train (706), validation (101) and calibration (202). Chákṣu has no patient IDs, so both eyes of one
person could land on different sides; that goes in the limitations.

## 3. What has been built

All code is on GitHub (`AmeyaSRM/Major-Project`). The main pieces:

* **Data preparation** (`expertsplit/prep/`): reads the zips one file at a time, never unzipping
  Chákṣu in full.
* **Model and training** (`model.py`, `losses.py`, `train.py`): five-head U-Net, the CDR layer and
  losses, saves after every epoch and continues after a disconnect.
* **Evaluation and calibration** (`evaluate.py`, `predict.py`, `conformal.py`, `calibrate.py`):
  Dice, CDR error, global, per-camera and weighted conformal calibration, bootstrap confidence intervals.
* **Camera test** (`run_loco.py`): train on two cameras, test on the third.
* **Disc locator** (`locate.py`), **results report** (`summarize.py`), **RecordCheck** (`recordcheck.py`).
* **Demo web app** (`app/app.py`, Streamlit) built on `inference.py`.
* **Colab notebooks**: a master notebook and 14 small step notebooks (section 4).
* **Review viewer** (`viewer.py`, notebook 9): pictures and tables of everything for the panel.
* **Tests** (`tests/`): 13 automatic tests on made-up photos.
* **Review 1 documents** in `docs/review1/`.

## 4. Decisions we made, and why

| When | Decision | Why |
|---|---|---|
| 21 Dec | Shrink the datasets instead of training on the raw files | 230 GB doesn't fit Colab or Drive; the shrunk copy keeps all five experts, cameras and splits |
| 22 Dec | Train on Colab's free T4, save every epoch to Drive | No local GPU big enough; free sessions disconnect |
| 25 Dec | One notebook for everything, new work added at the bottom | To keep one clear record instead of many scattered notebooks |
| 27 Dec | Replaced by one **master notebook** plus small **step notebooks** | The single long run kept getting cut off; short notebooks finish in one session |
| 27 Dec | **Nothing trains twice**: every step checks Drive first | Reconnecting kept redoing finished work; now finished = load, half done = continue, missing = train |
| 27 Dec | **Only training uses the T4** | Free GPU time is limited; prediction, evaluation, calibration, reports and the viewer run on the CPU |
| 27 Dec | Camera test: both models get the same 60 epochs | Cutting the baseline to 40 epochs to save GPU time was tried and dropped: a smaller budget for the baseline would make the comparison unfair |
| 27 Dec | Carbon rows labelled `t4-one-epoch` or `cpu-test-48-photos` | A CPU test on 48 photos only shows the tool works; the T4 epoch is the figure to report |
| 27 Dec | Expert CDRs above 1 left out of the reference | They're broken masks (section 2) |
| 27 Dec | Demo uses a camera's own calibration only with at least 50 calibration photos | Bosch had 18, which gave a meaningless huge band; with fewer it uses the shared calibration |

## 5. What's trained and saved in Drive (`Major Project 27/ExpertSplit/`)

| Item | State on 27 Dec (afternoon) |
|---|---|
| `expertsplit-data.zip` | done |
| `runs/locator/` and `centres.csv` | done (centre error about 0.01 disc diameters) |
| `runs/D_official/` (full model) | trained 60 epochs, evaluated, calibrated, PAPILA checked |
| `runs/A_official/` (baseline) | trained 60 epochs, evaluated, calibrated, PAPILA checked |
| `runs/loco_D/` Bosch, Forus, Remidio | all three done |
| `runs/loco_A/` | not started (paper only, about 3 hours on a T4) |
| `runs/carbon/` | CPU test row only; the T4 row (about 2 minutes) is still to do |
| `runs/results_summary.md` | written; run the report again once to pick up the fixed width column |

All the trained models in Drive are good and are kept. The result tables refresh by themselves on the
next CPU run of the master notebook (seconds, no training).

## 6. Results (Chákṣu official test set, 336 photos)

| | Full model D | Baseline A |
|---|---|---|
| Coverage of the full five-expert range (target 90%) | **90.5%** (95% CI 86.9 to 93.8) | 89.0% |
| Average interval width (CDR) | 0.365 | 0.350 |
| Coverage before calibration | 77.4% | 0.6% |
| Heads' spread follows the experts' disagreement (Spearman rho) | **0.39** | 0.24 |
| Disc / cup Dice | 0.965 / 0.873 | 0.966 / 0.874 |
| CDR error vs the experts' average | 0.031 | 0.031 |
| PAPILA coverage (other hospital) | 69.3% | 68.0% |

Full model, more detail:

* By camera: Remidio 91.3%, Bosch 90.2%, Forus 83.9%.
* Middle-three-experts range instead of all five: 91.7% coverage at width 0.247.
* **Camera test** (trained on two cameras, calibrated on photos of those two, tested on the third):

  | Camera left out | Coverage | Width | With 20 patients of the new camera for recalibration |
  |---|---|---|---|
  | Bosch | 84.0% | 0.39 | 81.6%, width 0.35 |
  | Forus | 73.6% | 0.37 | 88.7%, width 0.68 |
  | Remidio | 98.6% | 0.61 | 96.7%, width 0.49 |

  The Remidio result is high only because the interval is very wide: with Remidio left out, there are
  just 54 calibration photos (from Bosch and Forus), and they gave a large widening factor. Two of the
  1,074 Remidio photos had no disc found; they count as misses and are left out of the width.
* **PAPILA:** 69.3% coverage, width 0.48. 41 of 488 photos had no disc found (no interval, counted as
  misses); on the photos that did get an interval, coverage is 75.6%. The model reads PAPILA CDRs about
  0.1 higher than its two experts.
* **Demo outcomes:** 329 of 336 test photos come out borderline, 7 no referral, none refer.

### Which claims hold, and how to word them

| Claim | Holds? | How to say it |
|---|---|---|
| A calibrated CDR range that covers all five experts on 90% of photos | **Yes** (90.5%, CI 86.9 to 93.8) | "On the Chákṣu test set, the calibrated range contained every expert's CDR on 90.5% of photos, matching the 90% target." |
| Five expert heads capture where doctors disagree | **Yes**, moderately | "The spread of the five heads correlates with the spread of the five experts (rho 0.39, against 0.24 for the Dice-only baseline)." |
| Training for the range (CDR + coverage losses) makes the band meaningful by itself | **Yes** | "Before any calibration, the full model's band already covered 77% of photos; the baseline's covered under 1%." |
| The range-coverage loss gives narrower intervals than the baseline | **No** | Drop the "10% narrower" claim. Say: "After calibration both reach about 90% at similar width (0.365 vs 0.350)." |
| It holds on a camera it never saw | **Partly** | "Coverage drops on an unseen camera (84% Bosch, 74% Forus); recalibrating with 20 patients of the new camera restores it but widens the interval. Camera shift is the main open problem." |
| It holds on another hospital (PAPILA) | **No, not yet** | "On PAPILA coverage was 69%, mainly from missed discs and a systematic overestimate; this is Sprint 2 work." |
| It supports referral decisions | **Not yet** | "A range that covers five experts is about 0.37 wide, so most photos are flagged for review rather than decided automatically." |

The novelty is the method and framing: predicting each expert separately, turning the heads into a
range, and calibrating it to cover the whole expert range rather than one consensus answer. The
results support that core idea for Review 1 (TRL 3: works end to end and is tested on real data).
What they don't support yet is a width advantage from the new losses or robustness to new cameras
and hospitals; those are exactly the Sprint 2 experiments, so say so plainly rather than overclaim.

### Review 1 status

Done:

* Data preparation, splits, the five-head model, the disc locator, CDR band, calibration and referral
  rule (US02 to US10), with 13 automatic tests.
* Both models trained and evaluated; the full model's camera test for all three cameras; PAPILA check.
* The demo app, the review viewer, the master and step notebooks, all on GitHub.
* The Review 1 documents drafted (`docs/review1/`).

Still to do before 9 January:

* T4: the carbon notebook once (about 2 minutes) for the T4 row (US11).
* CPU: the master notebook once more, to refresh the tables and the report.
* Laptop: set up, download the three demo files, run the app, do the manual test cases (TC12 to TC23).
* Screenshots, then fill the documents: results, test results, carbon row, TRL level, names, register
  numbers, signatures, Planner and OneNote.
* Update the Review 1 documents' notebook references to the master and step notebooks.

In short: the technical work for Review 1 is done; what's left is the laptop demo, the test-case
sheet, screenshots and filling in the documents.

## 7. Next steps for Review 1 (9 January 2027)

### 7.1 Colab (about 2 minutes of T4 time left)

Open each notebook from GitHub (File > Open notebook > GitHub > `AmeyaSRM/Major-Project`) and choose the
runtime before Run all.

1. ~~`notebooks/steps/6_camera_test_D_Remidio`~~ done on 27 Dec.
2. `notebooks/steps/8_carbon_measurement`, **T4 GPU**, about 2 minutes. This gives the carbon row to
   report (the CPU run only made a test row).
3. `notebooks/ExpertSplit_Colab.ipynb` (master), **CPU**. It refreshes the result tables, writes
   `results_summary.md`, and shows all the pictures. The upload box at the end only opens when you set
   `TRY_UPLOAD = True` and run that cell, so Run all doesn't stop there any more.
4. `notebooks/steps/9_review_viewer`, **CPU**, whenever you want to look at the results again.

If any notebook says "No GPU in this session, and this notebook trains a model", the free T4 time is
used up for now; try again later. Nothing is lost.

### 7.2 Laptop set-up for the demo (Windows, RTX 3050)

Once, in PowerShell (full details in README section 5):

```
git clone https://github.com/AmeyaSRM/Major-Project.git
cd Major-Project
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Then download these three files from `Major Project 27/ExpertSplit/runs/` in Drive into the same
folders inside `Major-Project`:

```
runs/D_official/best.pt
runs/D_official/calibration.json     (download it after step 3 above, so it's the remade one)
runs/locator/best.pt
```

Start the app:

```
.venv\Scripts\activate
streamlit run app/app.py -- --ckpt runs/D_official/best.pt --locator runs/locator/best.pt --calibration runs/D_official/calibration.json
```

A browser tab opens with the upload page. Before the review, `git pull` once to get the latest code.
If the laptop can't run it on the day, the master notebook's Part 9 does the same thing in Colab with
an upload box, on the CPU.

### 7.3 Test cases to run in the app (fill in `07_Functional_Test_Cases.xlsx`)

| Test | What to do |
|---|---|
| TC12 Upload a valid photo | Upload a Chákṣu test photo; outlines of five heads, band, interval and outcome appear |
| TC13 Unsupported file | Try a .pdf or .txt; the uploader refuses it |
| TC14 Prototype notice | Check the "not a medical device" notice is shown |
| TC15 Per-head Dice | Copy disc and cup Dice from `results_summary.md` (target 0.90 and 0.75) |
| TC16 to TC18 Referral outcomes | See 7.4 |
| TC19 Manual disc centre | Tick "Place the disc centre by hand", move the sliders, the crop follows |
| TC20 Disc locator | From the locator's saved centre error (about 0.01 disc diameters) |
| TC21 Response time | Upload 10 photos; the time is shown under each result (target under 5 s) |
| TC22 Nothing stored | After uploading, check no image or result was written to the project folders |
| TC23 CodeCarbon log | The T4 row from `runs/carbon/carbon_logs/emissions.csv` |

### 7.4 Showing the three outcomes

* **Borderline: review**: almost any Chákṣu test photo.
* **No referral**: these seven test photos give it with the remade calibration: `test_Forus_107`,
  `test_Forus_118`, `test_Remidio_img_3800`, `test_Remidio_img_3887`, `test_Remidio_img_3912`,
  `test_Remidio_img_4111`, `test_Remidio_img_4464`. To see them in Colab, run
  `viewer.show_predictions(p, pipe, uids=['test_Forus_107', 'test_Forus_118'])` in the master notebook
  or the viewer. For the app, the photos are inside `expertsplit-data.zip` under `data/chaksu/`.
* **Refer**: no test photo reaches it, because the interval never sits wholly above 0.6. Record TC16
  honestly as "not reached on the test set" and explain why (section 6), or show it with a clearly
  glaucomatous photo if you have one. Don't edit the threshold to force it.

### 7.5 Screenshots to take

* The app: upload page with the prototype notice; one result (outlines, band, interval, outcome);
  a "no referral" result; the manual disc-centre sliders; the time under a result.
* The viewer: experts' outlines on training photos, training curves, results table, intervals against
  the experts, the model next to the experts on test photos.
* Colab: the status table at the top of the master notebook (everything "finished").
* Drive: the `ExpertSplit/runs` folder. GitHub: the repository page and the commit history.
* MS Planner board and one opened card; OneNote daily scrum page.

### 7.6 What to fill into the Review 1 documents

| Document | What to add |
|---|---|
| 00 Sprint 1 report | Screenshots where marked; the results from section 6 |
| 01 / 02 backlogs | Enter the cards in Planner; mark US02 to US11 done if their checks pass |
| 03 Daily scrum | Your stand-ups; OneNote screenshot |
| 06 UI design | App screenshots |
| 07 Test cases | Actual output and Pass/Fail for TC12 to TC23 (7.3) |
| 09 TRL declaration | Level (TRL 3: the method works end to end and is tested on real data) and signatures |
| 12 Research article | Replace the PLANNED results with the numbers in `results_summary.md`; add the broken-annotation cleaning to the method section |
| 13 Carbon log | The T4 row from `emissions.csv` |
| 14 Presentation | Team names, screenshots, the results table, the honest points from section 6 |
| All | Names, register numbers, supervisor, signatures |

Note: the Review 1 documents were written when everything ran from one notebook with Parts 0 to 10.
The part numbers in them now point to the master notebook; the step notebooks are new.

### 7.7 Suggested demo order in the review (about 5 minutes)

1. The problem: five doctors, five different CDRs on the same photo (viewer, experts' outlines).
2. The idea: five heads, a range, calibrated to cover all five (one slide).
3. Live demo: upload a photo in the app, show the outlines, the interval and the outcome.
4. Evidence: training curves, results table (90.5% coverage), intervals against the experts.
5. Honest limits: wide intervals so most photos are borderline, new camera and new hospital drop
   coverage, 1% broken annotations found and handled. These lead into Sprint 2.

## 8. After Review 1

From the product backlog (`docs/review1/01_Product_Backlog.xlsx`):

**Sprint 2 (11 Jan to March 2027, Review 2, target TRL 4)**

* US12 Range-coverage training: the full ablation, variants A to E on the same split and seed.
* US13 Uncertainty baselines: softmax entropy, MC dropout and a deep ensemble.
* US14 Expert-disagreement endpoint: does a wide interval pick out photos where the experts split?
* US15 Unseen-camera evaluation: all three camera tests for both models, with counts.
* US16 PAPILA external test, keeping both eyes of a patient together.
* US17 Image classifier as a second opinion.
* US18 to US20 RecordCheck: link GRAPE photos and visual fields, a synthetic swap benchmark, and the
  structure-to-function pairing check.

Also planned for Sprint 2, from what we found:

* Retrain D and A without the broken annotations (about 70 minutes each on a T4), then redo the
  camera tests (about 6 hours on a T4 in total, one notebook at a time).
* Camera test with too few calibration photos (Remidio left out: 54) gives very wide intervals; try
  calibrating with a small number of the new camera's photos, or the weighted method with a cap.
* The baseline's three camera tests (about 3 hours on a T4).
* Why coverage drops on Forus and on PAPILA (camera colour, disc size), and whether the weighted
  calibration helps once it has enough photos.
* PAPILA: the 41 photos where no disc was found, and the CDR read about 0.1 too high.
* GRAPE: its saved disc centres don't match the locator's (about 3.7 disc diameters apart), which
  needs checking before RecordCheck uses the crops.
* Narrower intervals, so fewer photos come out borderline (for example the middle-three-experts
  range, or a learned scale per photo), compared on the same coverage.

**Sprint 3 (March to April 2027, Review 3, target TRL 5 to 6)**

* US21 RecordCheck panel in the app.
* US22 Review queue and result storage; US23 batch screening and PDF summary; US24 offline package.
* US25 Ablations, error analysis and release; US26 paper submission (MIUA 2027 or a MICCAI 2027
  workshop), project report and viva.

## 9. Where things are

| What | Where |
|---|---|
| Code, notebooks, docs | GitHub `AmeyaSRM/Major-Project` |
| How to run everything | [README](../README.md) |
| How the method works, step by step | [WALKTHROUGH.md](WALKTHROUGH.md) |
| Design (HLD/LLD) | [DESIGN.md](DESIGN.md) |
| Review 1 documents | [review1/](review1/) and Drive `Major Project 27/Review 1 Documents` |
| Raw datasets, trained models, results | Drive `Major Project 27/` and `Major Project 27/ExpertSplit/runs/` |
