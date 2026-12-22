# ExpertSplit

Glaucoma screening from fundus photographs that reports a **cup-to-disc ratio (CDR) band**
covering what five ophthalmologists would measure, instead of a single number.

* Five expert heads on one shared network segment the optic disc and cup the way each of the
  five Chákṣu annotators would.
* A differentiable vertical-CDR layer and a range-coverage loss train the band directly.
* Split-conformal calibration widens the band so it contains the whole expert range for 90% of
  eyes, and leave-one-camera-out runs test whether that holds on an unseen camera.
* RecordCheck (Sprint 2) uses GRAPE visual fields to flag photo/field pairs that look mismatched.
* A Streamlit web app is the Review 1 demo: upload a photo, see disc and cup, CDR band, referral.

Step-by-step explanation: [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md). Design (HLD/LLD input):
[docs/DESIGN.md](docs/DESIGN.md). Test cases: [docs/functional_test_cases.md](docs/functional_test_cases.md).

## Repository layout

```
expertsplit/prep/   chaksu.py, papila.py, grape.py   raw archives -> small training files + manifests
expertsplit/data.py        disc-centred crops with all experts' masks, patient-level splits
expertsplit/model.py       ResNet U-Net, five expert heads, margin and quantile heads (variants A-E)
expertsplit/cdr.py         differentiable and exact vertical CDR
expertsplit/losses.py      Dice+BCE per expert, CDR loss, range-coverage loss, pinball loss
expertsplit/train.py       training (official split or leave-one-camera-out)
expertsplit/predict.py     per-head CDRs for every image, plus encoder features
expertsplit/conformal.py   split / Mondrian / weighted conformal, metrics with bootstrap CIs
expertsplit/calibrate.py   compares all interval methods on a predictions file
expertsplit/evaluate.py    Dice per expert head, CDR error, head spread vs expert spread
expertsplit/summarize.py   one results report for the paper
expertsplit/run_loco.py    train + predict + calibrate for each held-out camera
expertsplit/locate.py      optic-disc locator for label-free crops
expertsplit/inference.py   one photo -> result (used by the app)
expertsplit/recordcheck.py GRAPE structure-to-function check (conformal p-values, swap tests)
app/app.py                 Streamlit demo
notebooks/colab_prepare_data.ipynb   builds the small dataset in Colab from Google Drive
notebooks/colab_train.ipynb          trains and evaluates everything on a Colab T4 GPU
tests/                     automated functional tests on synthetic data (no patient data needed)
```

## 1. Prepare the data (Google Colab, nothing big on the laptop)

The raw archives stay in Google Drive (`Major Project 27`). Open
`notebooks/colab_prepare_data.ipynb` in Colab and run all cells. It streams each archive one file
at a time, never unzips Chákṣu at full size (about 230 GB), and saves
`Major Project 27/ExpertSplit/expertsplit-data.zip` (well under 2 GB). Download that one zip and
unzip it inside this folder so you have `data/manifest_chaksu_train.csv` and so on.

The same scripts also run locally if you ever have the zips on disk:

```
python -m expertsplit.prep.chaksu --zip Train.zip --list
python -m expertsplit.prep.chaksu --zip Train.zip --split train --out data
python -m expertsplit.prep.chaksu --zip Test.zip  --split test  --out data
python -m expertsplit.prep.papila --src PAPILA.zip --out data
python -m expertsplit.prep.grape  --cfp grape/CFPs --json grape/json --roi "grape/ROI images" --xlsx "VF and clinical information.xlsx" --out data
```

## 2. Set up the laptop (Windows, RTX 3050 4 GB)

Install Python 3.11 (python.org, tick "Add to PATH") and an up-to-date NVIDIA driver. In PowerShell:

```
cd path\to\expertsplit
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q tests
```

The last line should print `True NVIDIA GeForce RTX 3050 ...`, and the tests should all pass.

## 3. Train

**Easiest: Google Colab (free T4 GPU).** Open `notebooks/colab_train.ipynb` in Colab, choose a T4 GPU
runtime and Run all. It trains the locator, variants D and A, evaluates, calibrates, checks PAPILA,
runs leave-one-camera-out and writes `runs/results_summary.md`, all saved to
`Major Project 27/ExpertSplit/runs/`. If Colab disconnects, Run all again: it picks up where it stopped.

**Or on the laptop.** Try a short run first to check memory and speed:

```
python -m expertsplit.train --data data --fold official --variant D --epochs 2 --bs 4 --amp --pretrained --out runs/try
```

Then the real runs (the disc locator, the full model, and the Dice-only baseline):

```
python -m expertsplit.locate train --data data --out runs/locator --epochs 30 --amp --pretrained
python -m expertsplit.locate predict --data data --ckpt runs/locator/best.pt
python -m expertsplit.train --data data --fold official --variant D --epochs 60 --bs 4 --amp --pretrained --out runs/D_official
python -m expertsplit.train --data data --fold official --variant A --epochs 60 --bs 4 --amp --pretrained --out runs/A_official
```

If you get "CUDA out of memory": add `--size 384`, or `--bs 2 --accum 4`, or `--encoder resnet18`.
On Windows, if the data loader hangs, add `--workers 0`.

## 4. Evaluate, predict and calibrate

```
python -m expertsplit.evaluate --ckpt runs/D_official/best.pt --data data --role test --out runs/D_official/eval_test.json
```

```
python -m expertsplit.predict --ckpt runs/D_official/best.pt --data data --tta --out runs/D_official/preds.csv
python -m expertsplit.calibrate --preds runs/D_official/preds.csv --modes none global --export runs/D_official/calibration.json
python -m expertsplit.predict --ckpt runs/D_official/best.pt --data data --manifests manifest_papila.csv --centre pred --out runs/D_official/preds_papila.csv
python -m expertsplit.calibrate --preds runs/D_official/preds.csv --test-preds runs/D_official/preds_papila.csv --modes global weighted
python -m expertsplit.summarize --runs runs --out runs/results_summary.md
```

Add `--resume` to any `train` command to continue after an interruption.

`calibrate` prints, for every method, the share of test eyes whose whole expert range falls
inside the interval (target 0.90), the mean width, coverage on the most-disagreed-on third,
and bootstrap 95% confidence intervals.

## 5. Run the demo

```
streamlit run app/app.py -- --ckpt runs/D_official/best.pt --locator runs/locator/best.pt --calibration runs/D_official/calibration.json
```

A browser tab opens. Upload any fundus photo (for example one from Chákṣu Test or PAPILA).

## 6. Research experiments (after Review 1)

```
python -m expertsplit.run_loco --data data --variant D --epochs 60 --bs 4 --amp --pretrained --out runs/loco_D
python -m expertsplit.run_loco --data data --variant A --epochs 60 --bs 4 --amp --pretrained --out runs/loco_A
python -m expertsplit.calibrate --preds runs/D_official/preds.csv --trim           # outlier-expert check
python -m expertsplit.predict --ckpt runs/D_official/best.pt --data data --manifests manifest_grape.csv --out runs/D_official/preds_grape.csv
python -m expertsplit.recordcheck --preds runs/D_official/preds_grape.csv --data data --calibration runs/D_official/calibration.json --out runs/recordcheck
python -m expertsplit.recordcheck --preds runs/D_official/preds_grape.csv --data data --calibration runs/D_official/calibration.json --no-width --out runs/recordcheck_nowidth
```

Baselines: variant A (Dice only), B (+CDR loss), C (+coverage loss), D (full), E (quantile
head); deep ensemble with `predict --extra-ckpt` over several seeds; MC dropout with `predict --mc 20`.

## Data notes

* Chákṣu and PAPILA list no dataset licence on figshare; check reuse terms before publishing
  data or derived files. GRAPE is CC0.
* PAPILA folder in Drive is v1.1 (GitHub archive at commit 17f8fa7); figshare has v2.
* The Chákṣu files we read carry no patient IDs, so each photo is treated as its own patient when splitting. If both eyes of one person are in the data, they could land on different sides of a split; say so when reporting.
* GRAPE's "MD" column is a progression flag, so RecordCheck uses mean sensitivity (dB) over the
  61 field points instead.
* This is a research prototype and not a medical device.
