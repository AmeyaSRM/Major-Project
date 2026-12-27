"""The project's steps as functions, so the Colab notebooks stay short.

Every step looks in Drive first. If its result is already there it is loaded (or simply
skipped), and only missing work is trained or computed. Training always saves a checkpoint
after every epoch, so a step that was cut off continues from where it stopped.

Used by notebooks/ExpertSplit_Colab.ipynb (the master notebook) and by the small notebooks
in notebooks/steps/. Each notebook makes one `Project` with its Drive folder and then calls
the steps it needs, e.g.

    p = Project(drive_folder='/content/drive/MyDrive/Major Project 27')
    p.check_gpu()
    p.get_data()
    p.train_model('D')
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

CAMERAS = ["Bosch", "Forus", "Remidio"]
MODELS = {"D": "full model (D)", "A": "Dice-only baseline (A)"}
MANIFESTS = {"manifest_chaksu_train.csv": 900, "manifest_chaksu_test.csv": 300,
             "manifest_papila.csv": 400, "manifest_grape.csv": 600}

# training settings used for every model in the paper; changing them means retraining
EPOCHS = 60
# camera test: both models get the same 60 epochs as the main training, so the comparison stays fair
LOCO_EPOCHS = {"D": EPOCHS, "A": EPOCHS}
LOCATOR_EPOCHS = 30
TRAIN_ARGS = "--bs 8 --accum 1 --amp --pretrained --workers 2"
LOCATOR_ARGS = "--bs 8 --amp --pretrained"
LOCO_TARGET_LABELLED = 20     # patients of the left-out camera used for per-camera recalibration
CODE = Path(__file__).resolve().parents[1]     # the cloned repository


def sh(cmd: str) -> None:
    """Run a shell command, print its output as it comes, stop if it fails."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"command failed: {cmd}")


def py(args: str) -> None:
    """Run one of the project's modules with the same Python as the notebook."""
    sh(f'cd "{CODE}" && "{sys.executable}" -m {args}')


def is_old(f: Path) -> bool:
    """True for a result file made with older code: before impossible expert CDRs were left out of the
    reference (conformal.clean_reference), or before photos without an interval were counted separately.
    Such files are remade; it needs no training and runs on the CPU."""
    f = Path(f)
    marked = f.name in ("eval_test.json", "calibration.json") or f.name.endswith(".conformal.csv")
    if not marked or not f.exists():
        return False
    if f.suffix == ".json":
        return "reference" not in json.loads(f.read_text())
    with open(f) as fh:
        head = fh.readline()
    return "reference" not in head or "no_interval" not in head


def epochs_done(run: Path) -> int:
    """How many epochs a training folder has finished, read from its log (0 if none)."""
    log = Path(run) / "log.csv"
    if not log.exists():
        return 0
    lines = [l for l in log.read_text().splitlines()[1:] if l.strip()]
    return len(lines)


class Project:
    def __init__(self, drive_folder: str, work: str = "/content"):
        self.mp = Path(drive_folder)                  # Drive folder with the raw datasets
        self.es = self.mp / "ExpertSplit"             # everything this project saves
        self.runs = self.es / "runs"                  # trained models and results
        self.work = Path(work)                        # fast local disk of the Colab machine
        self.data = self.work / "data"                # unpacked training data (lost when the session ends)
        self.runs.mkdir(parents=True, exist_ok=True)
        self.code = CODE
        self.gpu = None                               # set by check_gpu()

    # ------------------------------------------------------------------ session
    def check_gpu(self, allow_cpu: bool = False) -> bool:
        import torch
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
            self.gpu = True
            return True
        self.gpu = False
        msg = ("No GPU in this session, and this notebook trains a model, which needs one. "
               "Runtime > Change runtime type > T4 GPU. If T4 is already chosen, Colab's free GPU time is "
               "probably used up for now: try again later. Nothing has been changed.")
        if not allow_cpu:
            raise RuntimeError(msg)
        print("No GPU in this session. That's fine for everything except training: finished results load, "
              "predictions and reports run on the CPU, and any model that still needs training is skipped.")
        return False

    def _can_train(self, what: str) -> bool:
        """Training is the only thing that needs the GPU (about 17x slower on the CPU)."""
        if self.gpu is False:
            print(f"Skipped (training needs a GPU): {what}. Run it in a session with a T4 GPU.")
            return False
        return True

    def _cpu_note(self, what: str, minutes: str) -> None:
        if self.gpu is False:
            print(f"Running {what} on the CPU, which takes {minutes}. It is saved to Drive, so it's done only once.")

    # ------------------------------------------------------------------ data
    @property
    def data_zip(self) -> Path:
        return self.es / "expertsplit-data.zip"

    def get_data(self, rebuild: bool = False) -> None:
        """Make the small training dataset available in this session.

        Already unpacked -> nothing to do. Saved in Drive -> unzip it (about a minute).
        Not in Drive yet (or rebuild=True) -> build it from the raw dataset zips (about an hour)."""
        if (self.data / "manifest_chaksu_train.csv").exists() and not rebuild:
            print("Dataset already unpacked in this session:", self.data)
        elif self.data_zip.exists() and not rebuild:
            print(f"Loading the dataset from Drive ({self.data_zip.stat().st_size / 1e6:.0f} MB)")
            sh(f'unzip -q -o "{self.data_zip}" -d "{self.work}"')
        else:
            self.build_dataset()
        self.load_centres()
        for name in MANIFESTS:
            f = self.data / name
            print(f"  {name:28s} {len(pd.read_csv(f, low_memory=False)) if f.exists() else 0:5d} photos")

    def build_dataset(self) -> None:
        """Stream the raw Chakshu, PAPILA and GRAPE archives into the small dataset and save it to Drive."""
        print("Building the dataset from the raw zips in", self.mp)
        print(sorted(os.listdir(self.mp)))
        w = self.work
        sh(f'cp "{self.mp}/Train.zip" "{self.mp}/Test.zip" "{self.mp}/PAPILA.zip" "{w}/"')
        sh(f'rm -rf "{self.data}"')
        py(f'expertsplit.prep.chaksu --zip "{w}/Train.zip" --split train --out "{self.data}"')
        py(f'expertsplit.prep.chaksu --zip "{w}/Test.zip" --split test --out "{self.data}"')
        sh(f'rm -f "{w}/Train.zip" "{w}/Test.zip"')
        py(f'expertsplit.prep.papila --src "{w}/PAPILA.zip" --out "{self.data}"')
        if shutil.which("unrar") is None:
            sh("apt-get -qq install -y unrar > /dev/null")
        (w / "grape").mkdir(exist_ok=True)
        for name in ["CFPs", "json", "ROI images"]:
            sh(f'unrar x -o+ -inul "{self.mp}/{name}.rar" "{w}/grape/"')
        py(f'expertsplit.prep.grape --cfp "{w}/grape" --json "{w}/grape" --roi "{w}/grape" '
           f'--xlsx "{self.mp}/VF and clinical information.xlsx" --out "{self.data}"')
        short = []
        for name, min_rows in MANIFESTS.items():
            f = self.data / name
            n = len(pd.read_csv(f)) if f.exists() else 0
            print(f"{name:30s} {n:5d} rows")
            if n < min_rows:
                short.append(name)
        if short:
            raise RuntimeError(f"Not saving: {short} missing or too short. Run this step again.")
        sh(f'cd "{w}" && rm -f expertsplit-data.zip && zip -qr expertsplit-data.zip data')
        sh(f'cp "{w}/expertsplit-data.zip" "{self.es}/"')
        print("saved to Drive:", self.data_zip)

    # ------------------------------------------------------------------ locator
    @property
    def centres_file(self) -> Path:
        return self.runs / "locator" / "centres.csv"

    def load_centres(self) -> bool:
        """Copy the locator's saved disc centres into this session's manifests (no model needed)."""
        if not self.centres_file.exists() or not self.data.exists():
            return False
        c = pd.read_csv(self.centres_file)
        for man, g in c.groupby("manifest"):
            f = self.data / man
            if not f.exists():
                continue
            df = pd.read_csv(f, low_memory=False).drop(columns=["pred_cx", "pred_cy"], errors="ignore")
            df = df.merge(g[["uid", "pred_cx", "pred_cy"]], on="uid", how="left")
            df.to_csv(f, index=False)
        print("Disc centres loaded from Drive:", self.centres_file)
        return True

    def has_centres(self) -> bool:
        f = self.data / "manifest_chaksu_test.csv"
        return f.exists() and "pred_cx" in pd.read_csv(f, nrows=1).columns

    def locator(self) -> None:
        """Train the disc locator once, then find the disc centre in every photo once."""
        out = self.runs / "locator"
        if (out / "done.txt").exists():
            print("Locator already trained:", (out / "done.txt").read_text().strip())
        elif not self._can_train("training the disc locator"):
            return
        else:
            py(f'expertsplit.locate train --data "{self.data}" --out "{out}" --epochs {LOCATOR_EPOCHS} {LOCATOR_ARGS}')
        if self.has_centres():
            print("Disc centres already in this session's data")
            if not self.centres_file.exists():
                self.save_centres()
            return
        if self.load_centres():
            return
        self._cpu_note("the disc locator on all photos", "about 15 minutes")
        py(f'expertsplit.locate predict --data "{self.data}" --ckpt "{out}/best.pt"')
        self.save_centres()

    def save_centres(self) -> None:
        rows = []
        for man in MANIFESTS:
            f = self.data / man
            if f.exists():
                df = pd.read_csv(f, low_memory=False)
                rows.append(df[["uid", "pred_cx", "pred_cy"]].assign(manifest=man))
        pd.concat(rows).to_csv(self.centres_file, index=False)
        print("Disc centres saved to Drive:", self.centres_file)

    def need_centres(self) -> bool:
        if self.has_centres() or self.load_centres():
            return True
        if (self.runs / "locator" / "done.txt").exists():
            self.locator()
            return self.has_centres()
        print("The disc locator isn't trained yet. Run the locator step (notebook 2) first.")
        return False

    # ------------------------------------------------------------------ main models
    def train_model(self, variant: str) -> None:
        """Train model D or A on the official Chakshu split (60 epochs), or skip if it's finished."""
        out = self.runs / f"{variant}_official"
        if (out / "done.txt").exists():
            print(f"{MODELS[variant]} already trained:", (out / "done.txt").read_text().strip())
            return
        if not self._can_train(f"training the {MODELS[variant]}"):
            return
        n = epochs_done(out)
        print(f"Training the {MODELS[variant]}: {n} of {EPOCHS} epochs done so far")
        py(f'expertsplit.train --data "{self.data}" --fold official --variant {variant} --epochs {EPOCHS} '
           f'{TRAIN_ARGS} --resume --out "{out}"')

    def _once(self, out: Path, args: str, redo: bool) -> None:
        if out.exists() and not redo and not is_old(out):
            print("  already done, loaded from Drive:", out.name)
        else:
            if is_old(out):
                print(f"  remaking {out.name} with the cleaned expert reference")
            py(args)

    def evaluate(self, variant: str, redo: bool = False) -> None:
        """Test-set scores, predictions, calibration and the PAPILA check for one trained model."""
        r = self.runs / f"{variant}_official"
        if not (r / "done.txt").exists():
            print(f"The {MODELS[variant]} isn't trained yet, so it can't be evaluated. Run its training step first.")
            return
        if not self.need_centres():
            return
        ck, d = f'"{r}/best.pt"', f'"{self.data}"'
        print(f"Evaluating the {MODELS[variant]}")
        if not (r / "preds.csv").exists():
            self._cpu_note("the evaluation", "about 2 hours per model (5 minutes on a T4)")
        self._once(r / "eval_test.json", f'expertsplit.evaluate --ckpt {ck} --data {d} --role test '
                   f'--out "{r}/eval_test.json"', redo)
        self._once(r / "preds.csv", f'expertsplit.predict --ckpt {ck} --data {d} --centre pred --tta '
                   f'--out "{r}/preds.csv"', redo)
        self._once(r / "preds_papila.csv", f'expertsplit.predict --ckpt {ck} --data {d} '
                   f'--manifests manifest_papila.csv --centre pred --tta --out "{r}/preds_papila.csv"', redo)
        self.calibrate_saved(variant, redo)

    def _calibration_jobs(self, variant: str) -> list:
        """The calibration files of one model, each with the command that makes it from saved predictions."""
        r = self.runs / f"{variant}_official"
        p = f'expertsplit.calibrate --preds "{r}/preds.csv"'
        return [
            ([r / "calibration.json", r / "preds.conformal.csv"], f'{p} --modes none global --export "{r}/calibration.json"'),
            ([r / "preds.trim.conformal.csv"], f'{p} --modes global --trim'),
            ([r / "preds_papila.conformal.csv"], f'{p} --test-preds "{r}/preds_papila.csv" --modes global weighted'),
        ]

    def calibrate_saved(self, variant: str, redo: bool = False) -> None:
        """Make (or remake, if made with older code) the calibration tables from the saved predictions.
        This needs no model and no GPU, and takes seconds."""
        r = self.runs / f"{variant}_official"
        for outs, args in self._calibration_jobs(variant):
            preds = r / ("preds_papila.csv" if "papila" in outs[0].name else "preds.csv")
            if not preds.exists():
                continue
            old = [o.name for o in outs if is_old(o)]
            if redo or old or not all(o.exists() for o in outs):
                if old:
                    print(f"  remaking {', '.join(old)} with the current code (from the saved predictions)")
                py(args)
            else:
                print("  already done, loaded from Drive:", ", ".join(o.name for o in outs))

    def refresh_tables(self) -> None:
        """Remake any result table that older code wrote, for both models and every camera test.
        Only reads saved predictions, so it runs on the CPU in seconds."""
        for v in MODELS:
            if (self.runs / f"{v}_official" / "preds.csv").exists():
                self.calibrate_saved(v)
            for cam in CAMERAS:
                d = self.runs / f"loco_{v}" / cam
                if is_old(d / "preds.conformal.csv"):
                    print(f"  remaking the camera test table {v} / {cam} with the current code")
                    modes = "none global mondrian" + (" weighted" if (d / "preds.csv.feat.npy").exists() else "")
                    py(f'expertsplit.calibrate --preds "{d}/preds.csv" --modes {modes} '
                       f'--target-labelled {LOCO_TARGET_LABELLED}')

    # ------------------------------------------------------------------ camera test
    def camera_test(self, variant: str, camera: str) -> None:
        """Leave one camera out: train on the other two cameras, test on this one."""
        d = self.runs / f"loco_{variant}" / camera
        n_ep = LOCO_EPOCHS[variant]
        if is_old(d / "preds.conformal.csv"):
            print(f"Camera test {variant} / {camera}: remaking the coverage table with the cleaned expert reference")
            py(f'expertsplit.calibrate --preds "{d}/preds.csv" --modes none global mondrian weighted '
               f'--target-labelled {LOCO_TARGET_LABELLED}')
        elif (d / "preds.conformal.csv").exists():
            print(f"Camera test {variant} / {camera} already finished, results loaded from Drive")
        else:
            if (d / "done.txt").exists():
                print(f"Camera test {variant} / {camera}: training finished, now predicting and calibrating")
                self._cpu_note("the predictions for the left-out camera", "up to an hour")
            else:
                print(f"Camera test {variant} / {camera}: {epochs_done(d)} of {n_ep} epochs done so far")
                if not self._can_train(f"camera test {variant} / {camera}"):
                    return
            if not self.need_centres():
                return
            py(f'expertsplit.run_loco --data "{self.data}" --variant {variant} --cameras {camera} '
               f'--out "{self.runs}/loco_{variant}" --centre pred --target-labelled {LOCO_TARGET_LABELLED} '
               f'--epochs {n_ep} {TRAIN_ARGS}')
        from .run_loco import collect
        collect(self.runs / f"loco_{variant}")

    # ------------------------------------------------------------------ report, carbon, demo
    def report(self) -> str:
        from .run_loco import collect
        self.refresh_tables()
        for v in MODELS:
            if (self.runs / f"loco_{v}").exists():
                collect(self.runs / f"loco_{v}")
        out = self.runs / "results_summary.md"
        py(f'expertsplit.summarize --runs "{self.runs}" --out "{out}"')
        return out.read_text()

    def carbon(self, redo: bool = False) -> None:
        """Measure the energy and CO2 of one training epoch with CodeCarbon (done once)."""
        log = self.runs / "carbon" / "carbon_logs" / "emissions.csv"
        exp = "t4-one-epoch" if self.gpu is not False else "cpu-test-48-photos"
        done = log.exists() and exp in log.read_text()
        if log.exists() and "t4-one-epoch" in log.read_text():
            done = True      # a real T4 epoch is the number to report, so nothing more is needed
        if done and not redo:
            print("Carbon measurement already done:")
            print(log.read_text())
            return
        (self.runs / "carbon").mkdir(parents=True, exist_ok=True)
        tmp = self.work / "carbon_run"
        sh(f'rm -rf "{tmp}"')
        extra = ""
        if self.gpu is False:
            # a whole epoch on the CPU takes about 17 minutes, so measure 48 photos and say so
            extra = " --max-train 48"
            print("No GPU: measuring one short epoch on the CPU (48 training photos). This only shows that the "
                  "measurement works; it is not the cost of training. Run this step once on a T4 for the real "
                  "figure (about 2 minutes), which is the one to report.")
        cmd = (f'cd "{self.code}" && "{sys.executable}" -m expertsplit.train --data "{self.data}" --fold official '
               f'--variant D --epochs 1 --warmup-dice-epochs 0 {TRAIN_ARGS}{extra} --out "{tmp}"')
        sh(f'cd "{self.runs}/carbon" && "{sys.executable}" "{self.code}/tools/carbon_test_run.py" '
           f'--experiment-id {exp} --train \'{cmd}\'')
        print(log.read_text())

    def demo_files(self) -> list[Path]:
        files = [self.runs / "D_official" / "best.pt", self.runs / "D_official" / "calibration.json",
                 self.runs / "locator" / "best.pt"]
        for f in files:
            print(("OK      " if f.exists() else "MISSING ") + str(f))
        return files

    def recordcheck(self) -> None:
        r = self.runs / "D_official"
        if not self.need_centres():
            return
        if not (r / "preds_grape.csv").exists():
            self._cpu_note("the GRAPE predictions", "about 20 minutes")
        self._once(r / "preds_grape.csv", f'expertsplit.predict --ckpt "{r}/best.pt" --data "{self.data}" '
                   f'--manifests manifest_grape.csv --centre pred --out "{r}/preds_grape.csv"', False)
        if not (r / "preds_grape.csv").exists():
            return
        py(f'expertsplit.recordcheck --preds "{r}/preds_grape.csv" --data "{self.data}" '
           f'--calibration "{r}/calibration.json" --out "{self.runs}/recordcheck"')

    # ------------------------------------------------------------------ status
    def status(self) -> pd.DataFrame:
        """One line per step: finished, partly done (with epochs) or not started."""
        rows = []

        def add(step, folder, done_file="done.txt", total=EPOCHS):
            f = self.runs / folder
            if (f / done_file).exists():
                state = "finished"
            elif epochs_done(f):
                state = f"partly done ({epochs_done(f)} of {total} epochs)"
            else:
                state = "not started"
            rows.append({"step": step, "folder": f"runs/{folder}", "state": state})

        rows.append({"step": "dataset", "folder": "expertsplit-data.zip",
                     "state": "finished" if self.data_zip.exists() else "not started"})
        add("disc locator", "locator", total=LOCATOR_EPOCHS)
        rows.append({"step": "disc centres for every photo", "folder": "runs/locator/centres.csv",
                     "state": "finished" if self.centres_file.exists() else "not started"})
        for v in MODELS:
            add(f"train {MODELS[v]}", f"{v}_official")
            ev = self.runs / f"{v}_official" / "preds_papila.conformal.csv"
            rows.append({"step": f"evaluate {MODELS[v]}", "folder": f"runs/{v}_official",
                         "state": "finished" if ev.exists() else "not started"})
        for v in MODELS:
            for cam in CAMERAS:
                d = f"loco_{v}/{cam}"
                if (self.runs / d / "preds.conformal.csv").exists():
                    rows.append({"step": f"camera test {v}, {cam} left out", "folder": f"runs/{d}", "state": "finished"})
                else:
                    add(f"camera test {v}, {cam} left out", d, total=LOCO_EPOCHS[v])
        log = self.runs / "carbon/carbon_logs/emissions.csv"
        text = log.read_text() if log.exists() else ""
        rows.append({"step": "carbon measurement", "folder": "runs/carbon",
                     "state": "finished (T4 epoch)" if "t4-one-epoch" in text else
                              "CPU test only, run once on a T4" if text else "not started"})
        rows.append({"step": "results report", "folder": "runs/results_summary.md",
                     "state": "finished" if (self.runs / "results_summary.md").exists() else "not started"})
        return pd.DataFrame(rows)
