# ExpertSplit

Glaucoma screening from fundus (retina) photographs. Instead of a single cup-to-disc ratio (CDR),
ExpertSplit gives a **CDR band that covers what five eye specialists would measure** on the same
photo, calibrated so it holds for 90% of eyes, and turns it into a referral decision.

* **Five expert heads.** One shared network outlines the optic disc and cup the way each of the five
  Chákṣu annotators would.
* **Trained for the band, not just the pixels.** A differentiable vertical-CDR layer and a
  range-coverage loss train the band directly.
* **Calibrated.** Split-conformal prediction widens the band so the whole expert range falls inside
  it for 90% of eyes; a leave-one-camera-out test checks this on a camera the model never saw.
* **Website with the demo built in.** An interactive Review 1 site (problem, data, method, results)
  whose Live demo section grades a photo on the spot: drop a photo, see the five heads' disc and cup
  outlines, the CDR band, the calibrated interval and the outcome (refer, borderline, no referral,
  unusable), in under a second per photo on a laptop GPU. In `website/`, started with one command.
* **RecordCheck (Sprint 2).** Uses GRAPE visual-field tests to flag a photo and a field test that look
  like they belong to different eyes.

This is a research prototype for an academic project, not a medical device.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Google Drive setup](#2-google-drive-setup)
3. [Run it in Colab](#3-run-it-in-colab)
4. [What you get in Drive](#4-what-you-get-in-drive)
5. [Run the demo on your laptop](#5-run-the-demo-on-your-laptop)
6. [Review 1 website and presenting on review day](#6-review-1-website-and-presenting-on-review-day)
7. [Tests](#7-tests)
8. [Carbon measurement](#8-carbon-measurement)
9. [Running steps by hand (command reference)](#9-running-steps-by-hand-command-reference)
10. [Making changes](#10-making-changes)
11. [Troubleshooting](#11-troubleshooting)
12. [Data notes](#12-data-notes)

**Blueprint (start here): how the project is organised, the working rules, the status of every notebook and how to add a new step:** [docs/BLUEPRINT.md](docs/BLUEPRINT.md).
Project context, decisions, current results and the detailed Review 1 checklist: [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md).
Step-by-step explanation of how it works (for the review panel): [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).
Design (HLD/LLD): [docs/DESIGN.md](docs/DESIGN.md). Test cases: [docs/functional_test_cases.md](docs/functional_test_cases.md).
Data audit: [docs/data_audit.md](docs/data_audit.md). Review 1 documents (backlogs, architecture, test cases, TRL, slides): [docs/review1/](docs/review1/).

### Status and results (27 December 2026)

All training for Review 1 is done: the disc locator, the full model (D), the Dice-only baseline (A)
and the full model's camera test for all three cameras. The demo runs on the laptop (Windows,
RTX 3050, conda environment `expertsplit`): on 27 December it found the disc, drew the five heads'
outlines and gave a calibrated interval in about 0.8 seconds per photo, against a 5-second target.
The demo is now built into the Review 1 website (`python website/start_review.py`, section 6).

Still to do before 9 January: one carbon run on a T4 (about 2 minutes; Drive has only the CPU test
row so far), the manual test cases in the app (TC12 to TC23), screenshots, and filling in the Review 1
documents. The baseline's camera tests (about 3 hours on a T4) are for the paper only.

Chákṣu official test set (336 photos), calibrated to cover all five experts on 90% of photos:

| | Full model D | Baseline A |
|---|---|---|
| Coverage of the five-expert range | **90.5%** [86.9, 93.8] | 89.0% [85.4, 92.3] |
| Mean interval width (CDR) | 0.365 | 0.350 |
| Head spread vs expert spread (Spearman rho) | **0.39** | 0.24 |
| Disc / cup Dice | 0.965 / 0.873 | 0.966 / 0.874 |
| CDR error vs the experts' average | 0.031 | 0.031 |
| PAPILA (other hospital): coverage, width, photos with no disc found | 69.3%, 0.477, 41 of 488 | 68.0%, 0.453, 37 of 488 |

Camera test, full model (trained on two cameras, tested on the third, global calibration):
Bosch 84.0% at width 0.390, Forus 73.6% at 0.368, Remidio 98.6% at 0.611 (2 photos with no disc found;
the interval is wide because only 54 calibration photos come from the other two cameras).
What these numbers do and don't show is in [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md), section 6.

---

## 1. Repository layout

```
notebooks/ExpertSplit_Colab.ipynb   master notebook: runs every step in order, loads whatever is already
                                    in Drive, trains only what's missing, then shows the results
notebooks/steps/                    one small notebook per long step (locator, each model, each camera test,
                                    report, carbon, review viewer), for shorter separate sessions
expertsplit/steps.py                the steps the notebooks call; each checks Drive before doing any work
expertsplit/viewer.py               pictures and tables for the review (photos with expert outlines,
                                    training curves, results, intervals, the model on test photos)
expertsplit/prep/chaksu.py          Chákṣu zips -> 1280 px photos + five expert label PNGs (streamed)
expertsplit/prep/papila.py          PAPILA (two experts, contour files) -> same format
expertsplit/prep/grape.py           GRAPE photos, outlines, visual fields -> same format + VF table
expertsplit/prep/common.py          field-of-view crop, resize, label encoding, vertical CDR
expertsplit/data.py                 disc-centred 512 px crops with all experts' masks; patient splits
expertsplit/model.py                ResNet U-Net, five expert heads, margin/quantile heads (variants A-E)
expertsplit/cdr.py                  differentiable and exact vertical CDR
expertsplit/losses.py               Dice+BCE per expert, CDR loss, range-coverage loss, pinball loss
expertsplit/train.py                training (official split or leave-one-camera-out), resumable
expertsplit/evaluate.py             Dice per head, CDR error, head spread vs expert spread
expertsplit/predict.py              per-head CDRs for every photo (+ encoder features)
expertsplit/conformal.py            split / per-camera / weighted conformal, metrics, bootstrap CIs
expertsplit/calibrate.py            compares all interval methods; exports calibration.json
expertsplit/run_loco.py             train + predict + calibrate for each held-out camera
expertsplit/locate.py               optic-disc locator (label-free crops for the demo)
expertsplit/summarize.py            results_summary.md for the paper and test cases
expertsplit/inference.py            one photo -> result (used by the app)
expertsplit/recordcheck.py          GRAPE photo/visual-field compatibility check (Sprint 2)
app/app.py                          older Streamlit demo (same pipeline; the website replaces it)
website/                            the Review 1 website; python website/start_review.py serves it
                                    with the photo grading built in
expertsplit/webserver.py            the website's server: serves website/ and grades uploaded photos
tools/carbon_test_run.py            CodeCarbon measurement
tests/                              automated tests on synthetic photos (no patient data needed)
docs/                               walkthrough, design, test cases, data audit
```

## 2. Google Drive setup

Keep the raw datasets in one folder at the top of *My Drive* called **`Major Project 27`**:

| File | Dataset |
|---|---|
| `Train.zip`, `Test.zip` | Chákṣu |
| `PAPILA.zip` | PAPILA |
| `CFPs.rar`, `json.rar`, `ROI images.rar`, `VF and clinical information.xlsx` | GRAPE |

The notebooks create `Major Project 27/ExpertSplit/` and write everything there.

**Running it from another Google account** (for example a friend helping with training): every
notebook has the same first code cell, and only its two lines marked `specific to my ...` need
changing:

```python
DRIVE_FOLDER = '/content/drive/MyDrive/Major Project 27'    # specific to my Drive: folder with the raw datasets
REPO = 'https://github.com/AmeyaSRM/Major-Project.git'       # specific to my GitHub: where the code is
```

If the folder is shared with them, they can right-click it in Drive > Organise > Add shortcut to
*My Drive*; then the same `DRIVE_FOLDER` line works unchanged and their results land in the same
`runs/` folder.

## 3. Run it in Colab

### Nothing is ever trained twice

Every step first looks in `Major Project 27/ExpertSplit/runs/`:

* **finished** (its `done.txt` or result file is there): it is loaded or skipped, nothing is trained;
* **partly done** (Colab disconnected or the GPU time ran out): training continues from the last
  saved epoch, because every epoch is saved to Drive;
* **not started**: only then is it trained.

So after a disconnect, just open the same notebook again and Run all. The things that take long, and
are each done only once, are:

| Step | Saved in Drive | Needs | Time |
|---|---|---|---|
| Small dataset | `expertsplit-data.zip` | CPU | about 1 hour (done) |
| Disc locator | `runs/locator/best.pt` | T4 | about 30 minutes (done) |
| Disc centres for every photo | `runs/locator/centres.csv` | CPU or T4 | about 15 minutes on the CPU |
| Full model D | `runs/D_official/best.pt` | T4 | about 70 minutes (done) |
| Baseline A | `runs/A_official/best.pt` | T4 | about 70 minutes (done) |
| Evaluation, predictions, calibration | `runs/<model>_official/*.json, *.csv` | CPU or T4 | 5 minutes on a T4, about 2 hours on the CPU (done) |
| Camera test, full model D (60 epochs) | `runs/loco_D/<camera>/` | T4 | Bosch and Forus about 75 minutes each, Remidio about 25 minutes (all done) |
| Camera test, baseline A (60 epochs) | `runs/loco_A/<camera>/` | T4 | Bosch and Forus about 75 minutes each, Remidio about 25 minutes (paper only) |
| Carbon measurement | `runs/carbon/carbon_logs/emissions.csv` | T4 for the real figure | about 2 minutes (a CPU test run also works) |
| Results report, review viewer, demo | read only | CPU | a few minutes |

### Saving free GPU time

Colab's free T4 time is limited, so **only training uses the GPU**. Without a GPU one training epoch
takes about 17 minutes instead of about one, so the notebooks that train (3, 4 and the six camera
tests) stop straight away when Colab gives no GPU. Everything else, including the master notebook,
runs on a normal CPU session (Runtime > Change runtime type > CPU): it loads what's finished, runs
predictions and reports on the CPU, and skips any training that's still missing.

With what's already in Drive, the only T4 time still needed is:

* **for Review 1:** nothing more for training (all done on 27 Dec);
* **for the paper:** the baseline's three camera tests, about 3 hours in total, each inside one
  free session (the longest is about 75 minutes, and training continues after a disconnect);
* **for the carbon log:** one T4 epoch, about 2 minutes.

Both models get the same 60 epochs in the camera test, as in the main training, so the comparison is
fair. The carbon step also runs on the CPU, but that row (labelled `cpu-test-48-photos`) only shows the
measurement works; the T4 row (`t4-one-epoch`) is the figure to report.

### Which notebook to open

Open any notebook straight from GitHub: in Colab, File > Open notebook > GitHub > `AmeyaSRM/Major-Project`,
or use the *Open in Colab* button at the top of each notebook. Pick the runtime (Runtime > Change
runtime type): **T4 GPU** for notebooks 3, 4 and the camera tests, **CPU** for all the others. Then
Runtime > **Run all**.

| Notebook | When to use it |
|---|---|
| `notebooks/ExpertSplit_Colab.ipynb` | The master notebook. Runs every step in order and finishes by loading the trained model and showing the results. Runs on the CPU; once everything is trained, a Run all takes a few minutes and is what to open for the review demo. By default it runs only the full model's camera test (`CAMERA_TEST_MODELS = ['D']`) |
| `notebooks/steps/1_build_dataset` | Only if the dataset zip has to be rebuilt (already done) |
| `notebooks/steps/2_disc_locator` | Disc locator and disc centres |
| `notebooks/steps/3_train_full_model_D` | Full model |
| `notebooks/steps/4_train_baseline_A` | Baseline |
| `notebooks/steps/5_evaluate_models` | Test scores, calibration, PAPILA check (after 2, 3 and 4) |
| `notebooks/steps/6_camera_test_<D or A>_<camera>` | Six notebooks, one leave-one-camera-out training each (after 2) |
| `notebooks/steps/7_results_report` | All numbers in `runs/results_summary.md` (no GPU) |
| `notebooks/steps/8_carbon_measurement` | CO₂ of one training epoch |
| `notebooks/steps/9_review_viewer` | Everything for the review panel, see below (no GPU) |

Order: 1, 2, then 3 and 4 in any order, 5, then the six camera tests in any order, then 7. Each step
notebook is short enough to finish in one Colab session, so a disconnect costs at most one epoch.
They can also run at the same time in separate sessions, since they save to different folders. On a
free account Colab usually allows only one GPU session at a time, so in practice that means one
after another, or one on your account and one on a friend's (with the shared folder as above).

Every cell has a short explanation above it saying what it does and how long it takes.

### What the review viewer shows

`notebooks/steps/9_review_viewer` (also the end of the master notebook) reads Drive only and shows:

* a status table: which steps are finished, partly done or not started;
* how many photos each dataset, camera and split has;
* training photos with what each of the five experts marked (disc and cup outlines, one colour per expert);
* the training curves of every model (validation loss and CDR error per epoch);
* the results tables: Dice, CDR error, coverage and interval width, PAPILA, the camera test;
* test photos with the expert range next to the model's 90% interval;
* the trained model run on test photos it never saw, next to the experts' outlines;
* an upload box to grade any photo live.

## 4. What you get in Drive

```
Major Project 27/ExpertSplit/
  expertsplit-data.zip            the small dataset (about 0.4 GB)
  runs/locator/best.pt            disc locator
  runs/locator/centres.csv        disc centre of every photo (found once by the locator)
  runs/D_official/best.pt         full model           <- demo
  runs/D_official/calibration.json 90% calibration     <- demo
  runs/D_official/eval_test.json  Dice and CDR error on the Chákṣu test split
  runs/D_official/preds*.csv      per-photo predictions; *.conformal.csv = coverage tables
  runs/A_official/...             Dice-only baseline, same files
  runs/loco_D/, runs/loco_A/      leave-one-camera-out, summary.csv per variant
  runs/results_summary.md         all tables in one place (paper, test cases)
  runs/carbon/carbon_logs/emissions.csv  carbon measurement
```

## 5. Run the demo on your laptop

**One-time setup (Windows, NVIDIA GPU such as an RTX 3050).** Install Git and either Anaconda or
Miniconda (what this laptop uses) or Python 3.11 from python.org. Then in PowerShell, one line at a time:

```
git clone https://github.com/AmeyaSRM/Major-Project.git
cd Major-Project
conda create -n expertsplit python=3.11 -y
conda activate expertsplit
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The last line should print `True`. If it prints `False`, the demo still works on the CPU, more slowly.

* If `conda activate` gives an error in PowerShell, run `conda init powershell` once, then close and
  reopen PowerShell.
* Use `python -m pip`, not plain `pip`: plain `pip` breaks when the Windows user folder has a space in
  its name.
* Keep each command on one line when you paste it. If PowerShell splits the torch line before the web
  address, run it as two lines: `$u = "https://download.pytorch.org/whl/cu124"` and then
  `python -m pip install torch torchvision --index-url $u`.
* Without conda: `py -3.11 -m venv .venv`, then `.venv\Scripts\activate`, and the same `python -m pip`
  lines. Use `.venv\Scripts\activate` wherever this README says `conda activate expertsplit`.

**Get the trained files.** From `Major Project 27/ExpertSplit/runs/` in Drive, download these three
files and put them in the same folders inside `Major-Project` (make the folders with
`mkdir runs\D_official` and `mkdir runs\locator`; both models are called `best.pt`, so keep them apart):

```
runs/D_official/best.pt
runs/D_official/calibration.json
runs/locator/best.pt
```

**Start the demo.** The demo is part of the Review 1 website:

```
cd Major-Project
conda activate expertsplit
python website/start_review.py
```

The model loads (up to a minute the first time while PyTorch starts), the website opens at
http://localhost:8000, and the PowerShell window says "Model ready on the GPU". The script looks for
the three files in exactly the folders above; to use others, add `--ckpt`, `--locator` or
`--calibration`.

In the website's **Live demo** section, drop a fundus photo on the box (or press "Choose a photo").
You'll see the photo with the gold crop box around the disc, the crop with the five heads' disc (green)
and cup (blue) outlines, the outcome, the CDR band, the calibrated interval, the head spread, the
analysis time, each head's CDR and a chart against the 0.6 referral line. If the disc finder misses,
**click on the disc in the photo** to place its centre by hand; "Find the disc again" goes back to the
automatic finder. The camera box switches to that camera's own calibration (used only when the camera
had at least 50 calibration photos). Nothing is saved: the photo stays in memory for that one request.

**Which photos to use.** Use clean photos: the Chákṣu test photos in `data/chaksu/` inside
`expertsplit-data.zip`, or PAPILA's plain photos. Don't use PAPILA's images with "cont" in the name:
they already have expert outlines drawn on them. Almost every Chákṣu test photo comes out
"borderline: review"; `test_Forus_107`, `test_Forus_118` and `test_Remidio_img_3800` come out
"no referral"; no test photo reaches "refer" (see [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md), section 7.4).

Outcome rule: **refer** if the whole interval is at or above CDR 0.6, **no referral** if it is all
below 0.6, **borderline: review** if it crosses 0.6, **unusable** if the photo is blank or no disc is found.

**Later updates.** In the `Major-Project` folder: `conda activate expertsplit`, then `git pull`. If a
model was retrained, download its new `best.pt` and `calibration.json` into the same folders. The setup
above is done only once.

## 6. Review 1 website and presenting on review day

`website/` is the interactive presentation site for Review 1, with the photo grading built in, so
nothing runs in a separate app. It has 13 sections: the problem (a cup-to-disc ratio slider), expert
disagreement (five experts' cup outlines you can switch on and off), objectives, data and splits, the
method in six clickable steps with the model diagram, the referral rule (set five head CDRs and the
widening factor and see the outcome), calibration (a coverage simulation), the results with charts
(Chákṣu test, unseen camera, PAPILA, which claims hold), the **live demo** (section 5 above), the
Sprint 1 deliverables, limits and the roadmap, and a closing slide. It needs no internet.

**On review day:**

1. Before the panel arrives, open PowerShell and run, one line at a time:
   ```
   cd Major-Project
   conda activate expertsplit
   python website/start_review.py
   ```
2. Wait for "Model ready on the GPU" in PowerShell. The website is already open at
   http://localhost:8000. Leave the PowerShell window open (minimise it).
3. Go to **Live demo** and drop one photo once, so the model is warmed up. Keep 3 or 4 clean test
   photos (including `test_Forus_107`) in a folder on the desktop.
4. Go back to the start, press **F** for full screen and **P** for present mode. Move with **→** / **←**
   (or Page Down / Page Up, which most clickers send); **Esc** leaves present mode.
5. At **Live demo**, follow the "Demo order" list under the demo (tick each step as you go).
6. Afterwards, press Ctrl+C in PowerShell to stop.

**If something goes wrong:** if the dot in Live demo is red, read its message (usually the model files
are not in `runs/`, or PowerShell was closed); run the command again. If port 8000 is busy, use
`python website/start_review.py --port 8080`. Double-clicking `website/index.html` opens the site
without the server: everything works except the live grading. Keep screenshots of a graded photo in
the slides as a backup.

**Changing it.** All numbers on the Results section are in `website/data.js`; all colours and fonts
are in `website/theme.css` (one place to change the look). The other files are `index.html` (the text
of each section), `style.css` (layout), `app.js` (the interactive parts) and
`expertsplit/webserver.py` (the grading).

## 7. Tests

```
python -m pytest -q tests
```

Fourteen automated tests run on synthetic photos with known CDRs (no patient data needed): zip streaming,
CDR accuracy, mask alignment, output size, PAPILA contours, the full train → predict → calibrate →
app chain, the website grading an uploaded photo without saving anything, unusable photos, resuming an interrupted training (also from a CPU checkpoint on a GPU), conformal coverage, and leaving impossible expert CDRs out of the reference. The master notebook runs them too (Part 2).
The manual demo checks are listed in [docs/functional_test_cases.md](docs/functional_test_cases.md).

## 8. Carbon measurement

The master notebook does this in Part 8 (or `notebooks/steps/8_carbon_measurement`). To measure on your laptop instead:

```
pip install codecarbon
python tools/carbon_test_run.py                       # one-minute GPU/CPU test workload
python tools/carbon_test_run.py --train "python -m expertsplit.train --data data --fold official --variant D --epochs 1 --bs 4 --amp --out runs/carbon_test"
```

Results go to `carbon_logs/emissions.csv` (duration, energy, kg CO₂-eq).

## 9. Running steps by hand (command reference)

Everything the notebooks do can be run from a terminal in the repository folder. With the small
dataset unpacked to `data/`:

```
# data preparation (only if you have the raw zips locally)
python -m expertsplit.prep.chaksu --zip Train.zip --list
python -m expertsplit.prep.chaksu --zip Train.zip --split train --out data
python -m expertsplit.prep.chaksu --zip Test.zip  --split test  --out data
python -m expertsplit.prep.papila --src PAPILA.zip --out data
python -m expertsplit.prep.grape  --cfp grape --json grape --roi grape --xlsx "VF and clinical information.xlsx" --out data

# locator, training (add --resume to continue after an interruption)
python -m expertsplit.locate train   --data data --out runs/locator --epochs 30 --amp --pretrained
python -m expertsplit.locate predict --data data --ckpt runs/locator/best.pt
python -m expertsplit.train --data data --fold official --variant D --epochs 60 --bs 4 --amp --pretrained --out runs/D_official

# evaluation and calibration
python -m expertsplit.evaluate  --ckpt runs/D_official/best.pt --data data --role test --out runs/D_official/eval_test.json
python -m expertsplit.predict   --ckpt runs/D_official/best.pt --data data --centre pred --tta --out runs/D_official/preds.csv
python -m expertsplit.calibrate --preds runs/D_official/preds.csv --modes none global --export runs/D_official/calibration.json
python -m expertsplit.predict   --ckpt runs/D_official/best.pt --data data --manifests manifest_papila.csv --centre pred --out runs/D_official/preds_papila.csv
python -m expertsplit.calibrate --preds runs/D_official/preds.csv --test-preds runs/D_official/preds_papila.csv --modes global weighted

# leave-one-camera-out, summary, RecordCheck
python -m expertsplit.run_loco --data data --variant D --centre pred --epochs 60 --bs 4 --amp --pretrained --out runs/loco_D
python -m expertsplit.summarize --runs runs --out runs/results_summary.md
python -m expertsplit.recordcheck --preds runs/D_official/preds_grape.csv --data data --calibration runs/D_official/calibration.json --out runs/recordcheck
```

Model variants (`--variant`): **A** five heads, Dice only; **B** + CDR loss; **C** + range-coverage
loss; **D** B + C (full method); **E** quantile head. Other baselines: deep ensemble with
`predict --extra-ckpt <more checkpoints>`, MC dropout with `predict --mc 20`, trimmed expert range
with `calibrate --trim`.

On a 4 GB GPU, if you see "CUDA out of memory", add `--size 384`, or `--bs 2 --accum 4`, or
`--encoder resnet18`. On Windows, if the data loader hangs, add `--workers 0`.

## 10. Making changes

* A new step follows the recipe in [docs/BLUEPRINT.md](docs/BLUEPRINT.md) section 8: a function in
  `expertsplit/steps.py` that checks Drive first, its own notebook in `notebooks/steps/`, a Part in the
  master notebook, and a line in the master notebook's *Notebook history* table.
* Code changes go in the existing modules; commit each change with a message that says what it does,
  and push to this repository. The notebooks always pull the latest code from GitHub when they start.
* Run `python -m pytest -q tests` before pushing.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| Notebook says "No GPU in this session, and this notebook trains a model" | Runtime > Change runtime type > T4 GPU. If T4 is already chosen, the free GPU time is used up for now; try again later. Notebooks that don't train run fine on the CPU |
| Building the dataset stops with "Not saving: … missing" | A dataset step didn't finish; run `1_build_dataset` again |
| Colab disconnected mid-training | Open the same notebook again and Run all; training resumes from the last saved epoch |
| A step keeps getting cut off | Run it from its own notebook in `notebooks/steps/` instead of the master notebook |
| `FileNotFoundError` for the Drive folder | Check the folder name and location, and the `DRIVE_FOLDER` line |
| Demo says weights not found | Check the three downloaded files are in `runs/...` exactly as listed |
| Demo crop misses the disc | Click on the disc in the photo to place its centre by hand |
| `pip` fails with "Fatal error in launcher" on Windows | Use `python -m pip ...` (plain `pip` breaks when the user folder name has a space) |
| A pasted command breaks across two lines, or Windows asks "How do you want to open this file?" | Press Esc, stop with Ctrl+C, and run the short command `python website/start_review.py` |
| Live demo says the model is loading for a long time | The first start loads PyTorch and takes up to a couple of minutes; if it doesn't finish, check the PowerShell window for red error text |
| Live demo says "this page was opened as a file" or "Can't reach the server" | Start it with `python website/start_review.py` and use the tab it opens (http://localhost:8000) |
| Port 8000 already in use | `python website/start_review.py --port 8080` |

## 12. Data notes

* Chákṣu is streamed from its zips: photos are cropped to the field of view and resized to 1280 px;
  masks get the same crop with nearest-neighbour resizing. Each expert's reference CDR is measured
  on the original full-resolution mask before any resizing. The model sees a 512 px crop around the
  disc (0.4 × the field of view) at native scale, so one pixel is about 0.005 of CDR.
* 68 of the 6,725 Chákṣu expert annotations (1%) give a vertical CDR above 1, meaning the cup mask
  is taller than the disc mask (most likely a cup mask saved inverted). Most come from experts 1 and 5,
  and 14% of Bosch photos have one. These are left out of the reference range in evaluation and
  calibration (`conformal.clean_reference`), and the result files say `reference: cleaned`. The models
  trained so far still saw them in training; retraining with them removed is planned for Sprint 2.
* The Chákṣu files carry no patient IDs, so each photo is treated as its own patient when splitting;
  both eyes of one person could end up on different sides of a split. Report this as a limitation.
* PAPILA in Drive is v1.1 (GitHub archive at commit 17f8fa7); figshare has v2.
* GRAPE's "MD" column is a progression flag, so RecordCheck uses mean sensitivity (dB) over the 61
  visual-field points.
* Chákṣu and PAPILA list no dataset licence on figshare; check reuse terms before publishing data or
  derived files. GRAPE is CC0. The repository contains code only, no patient data.
