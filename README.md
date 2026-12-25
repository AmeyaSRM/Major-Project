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
* **Demo.** A web app: upload a photo, see the disc and cup outlines, the CDR band and the outcome
  (refer, borderline, no referral, unusable).
* **RecordCheck (Sprint 2).** Uses GRAPE visual-field tests to flag a photo and a field test that look
  like they belong to different eyes.

This is a research prototype for an academic project, not a medical device.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Google Drive setup](#2-google-drive-setup)
3. [Run everything in Colab (one notebook)](#3-run-everything-in-colab-one-notebook)
4. [What you get in Drive](#4-what-you-get-in-drive)
5. [Run the demo on your laptop](#5-run-the-demo-on-your-laptop)
6. [Tests](#6-tests)
7. [Carbon measurement](#7-carbon-measurement)
8. [Running steps by hand (command reference)](#8-running-steps-by-hand-command-reference)
9. [Making changes](#9-making-changes)
10. [Troubleshooting](#10-troubleshooting)
11. [Data notes](#11-data-notes)

Step-by-step explanation of how it works (for the review panel): [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).
Design (HLD/LLD): [docs/DESIGN.md](docs/DESIGN.md). Test cases: [docs/functional_test_cases.md](docs/functional_test_cases.md).
Data audit: [docs/data_audit.md](docs/data_audit.md). Review 1 documents (backlogs, architecture, test cases, TRL, slides): [docs/review1/](docs/review1/).

---

## 1. Repository layout

```
notebooks/ExpertSplit_Colab.ipynb   THE notebook: data prep, training, evaluation, calibration,
                                    camera test, results, carbon, RecordCheck preview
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
app/app.py                          Streamlit demo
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

The notebook creates `Major Project 27/ExpertSplit/` and writes everything there. If your folder is
somewhere else, change `MP` in the first code cell of the notebook.

## 3. Run everything in Colab (one notebook)

1. Open the notebook straight from GitHub:
   https://colab.research.google.com/github/AmeyaSRM/Major-Project/blob/main/notebooks/ExpertSplit_Colab.ipynb
   (or File > Open notebook > GitHub > `AmeyaSRM/Major-Project`). Save a copy to Drive if you want
   your outputs kept with it: File > Save a copy in Drive.
2. **Runtime > Change runtime type > T4 GPU.**
3. **Runtime > Run all.** Allow Drive access when asked.

The first code cell holds the settings:

| Setting | Default | Meaning |
|---|---|---|
| `MP` | `/content/drive/MyDrive/Major Project 27` | Drive folder with the raw datasets |
| `REBUILD_DATA` | `False` | rebuild the small dataset even if it already exists |
| `RUN_LOCO` | `True` | run the leave-one-camera-out test (the longest part) |
| `RUN_CARBON` | `True` | measure one training epoch with CodeCarbon |
| `RUN_RECORDCHECK` | `False` | RecordCheck preview on GRAPE |
| `EPOCHS` | `60` | training epochs (early stopping usually ends sooner) |

What runs, in order:

| Part | Step | Skipped automatically when |
|---|---|---|
| 0 | Mount Drive, fresh copy of this repository, GPU check | — |
| 1 | Build the small dataset from the raw zips (streams them; never unzips Chákṣu at full size) | `expertsplit-data.zip` is already in Drive |
| 2 | Unpack the small dataset; run the tests | already unpacked in this session |
| 3 | Train the disc locator | already trained |
| 4 | Train the full model (D) and the Dice-only baseline (A) | already finished |
| 5 | Evaluate, calibrate, check PAPILA | — |
| 6 | Leave-one-camera-out for D and A | cameras already finished |
| 7 | Write `results_summary.md` | — |
| 8 | Carbon measurement | `RUN_CARBON = False` |
| 9 | Check the three files the laptop demo needs | — |
| 10 | RecordCheck preview | `RUN_RECORDCHECK = False` |

**If Colab disconnects** (free sessions do): reconnect, choose the T4 GPU again if needed, and
Run all. Finished parts are skipped and training continues from the last saved epoch
(checkpoints are written to Drive after every epoch).

## 4. What you get in Drive

```
Major Project 27/ExpertSplit/
  expertsplit-data.zip            the small dataset (about 0.4 GB)
  runs/locator/best.pt            disc locator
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

**One-time setup (Windows, NVIDIA GPU such as an RTX 3050).** Install Python 3.11 from python.org
(tick "Add python.exe to PATH") and Git. Then in PowerShell:

```
git clone https://github.com/AmeyaSRM/Major-Project.git
cd Major-Project
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

(No NVIDIA GPU? Use `pip install torch torchvision` instead; the demo also runs on CPU, more slowly.)

**Get the trained files.** From `Major Project 27/ExpertSplit/runs/` in Drive, download these into
the same folders inside `Major-Project`:

```
runs/D_official/best.pt
runs/D_official/calibration.json
runs/locator/best.pt
```

**Start the demo.**

```
.venv\Scripts\activate
streamlit run app/app.py -- --ckpt runs/D_official/best.pt --locator runs/locator/best.pt --calibration runs/D_official/calibration.json
```

A browser tab opens. Upload a fundus photo (for example one from the Chákṣu test split or PAPILA).
You'll see the five heads' disc (green) and cup (blue) outlines, the CDR band, the calibrated
interval and the outcome. "Place the disc centre by hand" in the sidebar is there for photos where
the automatic disc finder misses. The RecordCheck preview sits behind a sidebar checkbox.

Outcome rule: **refer** if the whole interval is at or above CDR 0.6, **no referral** if it is all
below 0.6, **borderline: review** if it crosses 0.6, **unusable** if the photo is blank or no disc is found.

To update the code later: `git pull` in the `Major-Project` folder.

## 6. Tests

```
python -m pytest -q tests
```

Ten automated tests run on synthetic photos with known CDRs (no patient data needed): zip streaming,
CDR accuracy, mask alignment, output size, PAPILA contours, the full train → predict → calibrate →
app chain, unusable photos, and conformal coverage. The notebook runs them too (Part 2).
The manual demo checks are listed in [docs/functional_test_cases.md](docs/functional_test_cases.md).

## 7. Carbon measurement

The notebook does this in Part 8. To measure on your laptop instead:

```
pip install codecarbon
python tools/carbon_test_run.py                       # one-minute GPU/CPU test workload
python tools/carbon_test_run.py --train "python -m expertsplit.train --data data --fold official --variant D --epochs 1 --bs 4 --amp --out runs/carbon_test"
```

Results go to `carbon_logs/emissions.csv` (duration, energy, kg CO₂-eq).

## 8. Running steps by hand (command reference)

Everything the notebook does can be run from a terminal in the repository folder. With the small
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

## 9. Making changes

* New experiments go in **the same notebook**, as a new Part at the bottom, and get a line in its
  *Notebook history* table. Don't start a separate notebook.
* Code changes go in the existing modules; commit each change with a message that says what it does,
  and push to this repository. The notebook always pulls the latest code from GitHub when it starts.
* Run `python -m pytest -q tests` before pushing.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| Notebook says "No GPU" | Runtime > Change runtime type > T4 GPU, then Run all |
| Part 1 stops with "Not saving: … missing" | A dataset step didn't finish; run Part 1 again from its first cell |
| Colab disconnected mid-training | Reconnect and Run all; training resumes |
| `FileNotFoundError` for the Drive folder | Check the folder name/location and the `MP` setting |
| Demo says weights not found | Check the three downloaded files are in `runs/...` exactly as listed |
| Demo crop misses the disc | Tick "Place the disc centre by hand" and move the sliders |

## 11. Data notes

* Chákṣu is streamed from its zips: photos are cropped to the field of view and resized to 1280 px;
  masks get the same crop with nearest-neighbour resizing. Each expert's reference CDR is measured
  on the original full-resolution mask before any resizing. The model sees a 512 px crop around the
  disc (0.4 × the field of view) at native scale, so one pixel is about 0.005 of CDR.
* The Chákṣu files carry no patient IDs, so each photo is treated as its own patient when splitting;
  both eyes of one person could end up on different sides of a split. Report this as a limitation.
* PAPILA in Drive is v1.1 (GitHub archive at commit 17f8fa7); figshare has v2.
* GRAPE's "MD" column is a progression flag, so RecordCheck uses mean sensitivity (dB) over the 61
  visual-field points.
* Chákṣu and PAPILA list no dataset licence on figshare; check reuse terms before publishing data or
  derived files. GRAPE is CC0. The repository contains code only, no patient data.
