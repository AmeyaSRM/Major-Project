# ExpertSplit blueprint: how this project is organised and run

This is the rulebook for the project from now on: where everything lives, the rules every change
follows, what each notebook does and where it stands, and how to add new work so it fits the same
pattern. If something in the project changes, this file changes with it.

The other documents, so nothing is written twice:

| File | What it's for |
|---|---|
| [README.md](../README.md) | How to run everything (set-up, notebooks, demo, commands) |
| **docs/BLUEPRINT.md** (this file) | Structure, rules, status of every step, the plan, how to add new steps |
| [docs/PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | The story so far: decisions and why, results, the detailed Review 1 checklist |
| [docs/WALKTHROUGH.md](WALKTHROUGH.md) | How the method works, step by step, for the review panel |
| [docs/DESIGN.md](DESIGN.md) | Design (HLD/LLD) |
| [docs/functional_test_cases.md](functional_test_cases.md), [docs/data_audit.md](data_audit.md) | Test cases, data audit |
| [docs/review1/](review1/) | The Review 1 documents |

Status in this file is as of **27 December 2026, afternoon** (after the last training runs).

---

## 1. Working rules

1. **Every step has its own small notebook** in `notebooks/steps/`, short enough to finish in one
   Colab session, **and a section in the master notebook** `notebooks/ExpertSplit_Colab.ipynb`.
2. **Nothing trains twice.** Every step checks Drive before doing anything:
   - finished (its `done.txt` or result file is there): load it, train nothing;
   - half done (a session was cut off): continue from the last saved epoch;
   - not started: only then train or compute it.
   Training saves to Drive after every epoch.
3. **Only training uses the T4.** Free GPU time is limited, so training notebooks are the only ones
   that ask for a GPU, and they stop straight away without one. Prediction, evaluation, calibration,
   reports, the viewer and the demo all run on a CPU session.
4. **The master notebook is for loading and the demo.** It runs every step in order, but in practice
   everything is already trained by the step notebooks, so the master just loads, remakes any result
   tables that are out of date, and shows the results. It runs on the CPU.
5. **Only lines marked `specific to my` depend on my set-up** (Drive folder, GitHub link). Anyone else
   changes just those lines.
6. **Every change goes to GitHub.** Code, notebooks and docs are committed with a message that says
   what changed, and pushed to `main`. The notebooks always download the latest code from GitHub
   when they start, so a change only reaches Colab once it's pushed.
7. **Docs are kept current.** Any change that affects how things run updates the README; any new step,
   status change or decision updates this file (sections 4 and 5) and, if it's a decision or a new
   result, `PROJECT_CONTEXT.md`. Each notebook change also gets a line in the master notebook's
   *Notebook history* table.
8. **Fair comparisons.** Models that are compared get the same data, split, seed and training budget
   (same epochs). If GPU time is short, run fewer experiments, not shorter ones.
9. **Run the tests before pushing:** `python -m pytest -q tests` (13 tests, about 40 seconds on a CPU).
10. **No patient data in the repository.** Datasets and trained models stay in Drive; GitHub has code
    and docs only.

## 2. Repository structure

```
Major-Project/
  README.md                       how to run everything
  requirements.txt                Python packages (PyTorch is installed separately, see README)
  notebooks/
    ExpertSplit_Colab.ipynb       master notebook: every step in order, then loads the model and shows the results
    steps/                        one small notebook per step (section 4)
  expertsplit/                    the project's Python package
    steps.py                      every step as a function; each checks Drive first (rule 2)
    viewer.py                     pictures and tables for the review (no GPU)
    prep/chaksu.py                Chakshu zips -> 1280 px photos + five expert label PNGs, read one file at a time
    prep/papila.py                PAPILA contour files -> same format
    prep/grape.py                 GRAPE photos, outlines and visual fields -> same format + visual-field table
    prep/common.py                field-of-view crop, resizing, label encoding, vertical CDR
    data.py                       512 px disc crops with every expert's mask; splits
    model.py                      ResNet U-Net with five expert heads, margin and quantile heads (variants A to E)
    cdr.py                        exact and differentiable vertical CDR
    losses.py                     Dice + BCE per expert, CDR loss, range-coverage loss, pinball loss
    train.py                      training (official split or one camera left out), saves every epoch, resumes
    locate.py                     disc locator (finds the disc on the whole photo)
    predict.py                    each head's CDR for every photo (+ features for weighted calibration)
    evaluate.py                   Dice per head, CDR error, heads' spread vs experts' spread
    conformal.py                  conformal calibration (global, per camera, weighted), metrics, bootstrap CIs,
                                  and leaving impossible expert CDRs out of the reference
    calibrate.py                  compares interval methods; exports calibration.json for the demo
    run_loco.py                   camera test: train, predict and calibrate with one camera left out
    summarize.py                  results_summary.md for the paper and test cases
    inference.py                  one photo -> result (used by the app and the viewer)
    recordcheck.py                GRAPE photo / visual-field pairing check (Sprint 2)
  website/                        Review 1 website with the demo built in (python website/start_review.py)
  app/app.py                      older Streamlit demo (same pipeline)
  tools/carbon_test_run.py        CodeCarbon measurement
  tests/                          13 automatic tests on made-up photos
  docs/                           this file and the other docs (see the table above)
    review1/                      Review 1 documents, diagrams and UI wireframes
```

## 3. Google Drive structure

```
My Drive/Major Project 27/                       raw datasets (never changed)
  Train.zip, Test.zip                            Chakshu
  PAPILA.zip                                     PAPILA
  CFPs.rar, json.rar, ROI images.rar,
  VF and clinical information.xlsx               GRAPE
  ExpertSplit/                                   everything the project produces
    expertsplit-data.zip                         the small dataset (about 450 MB)
    runs/
      locator/            best.pt, done.txt, centres.csv (disc centre of every photo)
      D_official/         full model: best.pt, last.pt, log.csv, done.txt, config.json, split_*.csv,
                          eval_test.json, preds.csv, calibration.json, preds.conformal.csv,
                          preds.trim.conformal.csv, preds_papila.csv, preds_papila.conformal.csv
      A_official/         baseline, same files
      loco_D/<camera>/    camera test of the full model, one folder per left-out camera, + summary.csv
      loco_A/<camera>/    camera test of the baseline
      carbon/carbon_logs/emissions.csv
      results_summary.md  every number in one place
      recordcheck/        Sprint 2
  Review 1 Documents/                            the Review 1 files (one current copy each)
```

What the marker files mean: `done.txt` = training finished; `last.pt` = the latest epoch, used to
resume; `best.pt` = the best epoch, used for everything after training. Result files made with the
cleaned expert reference say `reference: cleaned`; older ones are remade automatically (CPU, no training).

For the laptop demo only three files are needed: `runs/D_official/best.pt`,
`runs/D_official/calibration.json` and `runs/locator/best.pt`.

## 4. Notebooks, status and run order

Open each notebook from GitHub (Colab > File > Open notebook > GitHub > `AmeyaSRM/Major-Project`) and
pick the runtime first (Runtime > Change runtime type).

| # | Notebook | What it does | Runtime | Time | Needs | Status (27 Dec) |
|---|---|---|---|---|---|---|
| 1 | `steps/1_build_dataset` | Builds the small dataset from the raw zips | CPU | about 1 hour | raw zips | **done** |
| 2 | `steps/2_disc_locator` | Trains the disc locator; finds the disc in every photo | T4 to train, CPU for centres | 30 min / 15 min | 1 | **done**; `centres.csv` is made by the next notebook that needs it |
| 3 | `steps/3_train_full_model_D` | Trains the full model (60 epochs) | T4 | about 70 min | 1 | **done** |
| 4 | `steps/4_train_baseline_A` | Trains the Dice-only baseline (60 epochs) | T4 | about 70 min | 1 | **done** |
| 5 | `steps/5_evaluate_models` | Test scores, predictions, calibration, PAPILA | CPU | 10 to 20 min per model on the CPU | 2, 3, 4 | **done** (its tables refresh by themselves at the next CPU run, in seconds) |
| 6 | `steps/6_camera_test_D_Bosch` | Camera test, full model, Bosch left out | T4 | about 75 min | 2 | **done** |
| 6 | `steps/6_camera_test_D_Forus` | Camera test, full model, Forus left out | T4 | about 75 min | 2 | **done** |
| 6 | `steps/6_camera_test_D_Remidio` | Camera test, full model, Remidio left out | T4 | about 25 min | 2 | **done** (27 Dec) |
| 6 | `steps/6_camera_test_A_Bosch` | Camera test, baseline, Bosch left out | T4 | about 75 min | 2 | to do, **paper only** |
| 6 | `steps/6_camera_test_A_Forus` | Camera test, baseline, Forus left out | T4 | about 75 min | 2 | to do, **paper only** |
| 6 | `steps/6_camera_test_A_Remidio` | Camera test, baseline, Remidio left out | T4 | about 25 min | 2 | to do, **paper only** |
| 7 | `steps/7_results_report` | Writes `results_summary.md` | CPU | under a minute | any | **done** (27 Dec, every width filled in) |
| 8 | `steps/8_carbon_measurement` | CO₂ of one training epoch | T4 (CPU only as a test) | about 2 min | 1 | CPU test row done; **the T4 row is still to do** |
| 9 | `steps/9_review_viewer` | Data, curves, results, the model on test photos | CPU | a few minutes | any | ready, run any time |
| – | `ExpertSplit_Colab.ipynb` (master) | Everything in order, then the demo and the viewer | CPU | a few minutes once trained | – | ready |

**Run order from here (Review 1):**

1. T4: `8_carbon_measurement` (about 2 minutes), for the carbon figure to report.
2. CPU: `9_review_viewer` (or the master notebook) for the figures and screenshots. The results report
   is already done. The upload box at the end only opens if you set `TRY_UPLOAD = True`.
3. Download the three demo files for the laptop (`calibration.json` was remade on 27 Dec).
4. Laptop: the demo and the manual test cases (section 6).

**Run order for a full rebuild from nothing** (for example on a new account): 1 → 2 → 3 and 4 in any
order → 5 → the six camera tests in any order → 7 → 8 → 9. The camera tests and notebooks 3 and 4
don't depend on each other, so they can run in separate sessions; on a free account Colab usually
allows one GPU session at a time, so in practice one after another (or one on a friend's account
using the shared folder, see the README).

T4 time still needed: about 2 minutes for Review 1 (carbon), plus about 3 hours for the baseline's
camera test (paper only).

## 5. Current results in one line each

(Chákṣu official test set, 336 photos, unless said otherwise; details, caveats and how to word them
in PROJECT_CONTEXT.md section 6.)

* Full model: covers all five experts on **90.5%** of photos (target 90%), interval width 0.365.
* Baseline: 89.0%, width 0.350. The full model is not narrower. Its band covers 77% before calibration
  (the baseline's almost none), and its heads follow the doctors' disagreement better (rho 0.39 vs 0.24).
* Segmentation: disc Dice 0.965, cup Dice 0.873. CDR error against the experts' average: 0.031.
* Camera left out (global calibration): Bosch 84.0% (width 0.39), Forus 73.6% (0.37), Remidio 98.6%
  but very wide (0.61), because only 54 calibration photos from the other two cameras were available.
* PAPILA (other hospital): 69.3% (41 of 488 photos had no disc found; 75.6% of the rest), width 0.48.
  Baseline: 68.0%, width 0.45, 37 photos with no disc found.
* Demo outcomes on the test set: 329 borderline, 7 no referral, 0 refer.

## 6. Review 1 checklist (9 January 2027)

Full details, commands and the list of "no referral" photos are in PROJECT_CONTEXT.md section 7.

- [x] T4: `6_camera_test_D_Remidio`
- [ ] T4: `8_carbon_measurement` (the CPU test row exists; the T4 row is the one to report)
- [x] CPU: results report with the final numbers
- [ ] CPU: review viewer (`9_review_viewer`) for the figures and screenshots
- [ ] Laptop set-up (README section 5), download the three demo files, `git pull`
- [ ] Run the website with the demo: `python website/start_review.py`
- [ ] Manual test cases TC12 to TC23 in `07_Functional_Test_Cases.xlsx` (TC16 "refer" isn't reached
      on the test set: record that honestly)
- [ ] Screenshots: app (upload, result, no-referral result, manual centre, timing), viewer
      (experts' outlines, curves, results table, intervals, predictions), master status table, Drive
      `runs` folder, GitHub page and commits, Planner board, OneNote
- [ ] Fill the documents: results into the Sprint 1 report, paper and slides; carbon T4 row; test
      results; UI screenshots; TRL level; names, register numbers and signatures
- [ ] Update the Review 1 documents' notebook references (they still describe the old single notebook)
- [ ] Demo order: the problem (viewer, experts' outlines) → the idea → live app → results → honest limits

## 7. After Review 1

From the product backlog (`docs/review1/01_Product_Backlog.xlsx`), with the notebook each piece
should get (following rule 1):

**Sprint 2 (11 Jan to March 2027, Review 2, target TRL 4)**

| Work | Backlog | Planned notebook | Needs |
|---|---|---|---|
| Retrain D and A with the broken annotations removed | from our findings | `10_retrain_clean_D`, `10_retrain_clean_A` | T4, about 70 min each |
| Range-coverage ablation, variants B, C, E | US12 | `11_train_variant_B`, `_C`, `_E` | T4, about 70 min each |
| Uncertainty baselines: MC dropout, deep ensemble, entropy | US13 | `12_uncertainty_baselines` (ensemble members as separate training notebooks) | T4 for training, CPU for scoring |
| Expert-disagreement endpoint | US14 | `13_disagreement_endpoint` | CPU |
| Camera test for every model | US15 | the `6_camera_test_*` pattern | T4 |
| PAPILA external test, both eyes kept together | US16 | part of notebook 5 | CPU |
| Image classifier second opinion | US17 | `14_train_classifier` | T4 |
| RecordCheck: GRAPE pairs, swap benchmark, pairing check | US18 to US20 | `15_recordcheck` (preview is master Part 10 now) | CPU |

Also from what we found: why coverage drops on Forus and PAPILA, the 41 PAPILA photos with no disc
found, GRAPE's disc centres not matching the locator's, and narrower intervals at the same coverage.

**Sprint 3 (March to April 2027, Review 3, target TRL 5 to 6)**

* US21 RecordCheck panel in the app; US22 review queue and result storage; US23 batch screening and
  PDF summary; US24 offline package and profiling.
* US25 ablation tables, error analysis and release; US26 paper (MIUA 2027 or a MICCAI 2027
  workshop), project report and viva.

## 8. How to add a new step

Follow this recipe for any new piece of work, so it fits the rules above.

1. **Code.** Put the actual logic in a module in `expertsplit/` (a new file, or a function in an
   existing one). It should take `--data` and `--out` arguments like the others, and training code
   must save every epoch and support `--resume`.
2. **Step function.** Add a method to `Project` in `expertsplit/steps.py` that:
   - checks Drive for its finished output first and returns early if it's there;
   - calls `self._can_train(...)` before any training, so it's skipped without a GPU;
   - writes its outputs under `self.runs/<step name>/`.
   Use `train_model` or `camera_test` as the example.
3. **Step notebook.** Copy the closest notebook in `notebooks/steps/` (for example
   `3_train_full_model_D.ipynb` for training, `7_results_report.ipynb` for CPU work), give it the
   next number, change the title, the explanation above each cell and the last cell to call the new
   step. Keep the settings cell with the two `specific to my` lines unchanged. Training notebooks keep
   `p.check_gpu()`; CPU notebooks use `p.check_gpu(allow_cpu=True)`.
4. **Master notebook.** Add a Part for it at the right place, with an explanation cell above the code
   cell, and a line in the *Notebook history* table at the bottom.
5. **Results.** If it produces numbers for the paper, add them to `summarize.py` and, if they're worth
   showing, to `viewer.py`. Add its row to `Project.status()`.
6. **Test.** Add a test in `tests/` if the logic can be checked on made-up data, then run
   `python -m pytest -q tests`.
7. **Docs.** Add the notebook to section 4 of this file (with its status), the README tables, and if
   it's a decision or a result, `PROJECT_CONTEXT.md`.
8. **Push.** Commit with a message that says what changed, `git pull`, then `git push`.

## 9. Git habits

* Work on `main`; pull before you start and before you push.
* One change per commit, with a plain message ("Camera test: same 60 epochs for both models").
* If you edit a notebook in Colab, save it back with File > Save a copy in GitHub, then `git pull`
  on the laptop before making other changes.
* Never commit data, trained models or anything with patient information. They stay in Drive.
