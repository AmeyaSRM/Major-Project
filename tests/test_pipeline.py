"""Functional tests (Sprint 1). Run: python -m pytest -q tests
Each test is one functional test case; IDs match docs/functional_test_cases.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import synthetic as S  # noqa: E402

from expertsplit.prep import chaksu, papila  # noqa: E402
from expertsplit import train, predict, calibrate  # noqa: E402
from expertsplit.inference import Pipeline  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("es")
    tr = S.make_chaksu_zip(root / "Train.zip", "Train", 4, seed=0)
    te = S.make_chaksu_zip(root / "Test.zip", "Test", 2, seed=1)
    out = root / "data"
    chaksu.run(str(root / "Train.zip"), "train", out, size=640, quiet=True)
    chaksu.run(str(root / "Test.zip"), "test", out, size=640, quiet=True)
    papila.run(str(S.make_papila(root)), out, size=640)
    return root, out, tr, te


def test_tc01_chaksu_streams_all_images_and_experts(data):
    root, out, tr, _ = data
    m = pd.read_csv(out / "manifest_chaksu_train.csv")
    assert len(m) == 12 and set(m.camera) == {"Remidio", "Forus", "Bosch"}
    assert (m.n_experts == 5).all()
    for e in range(1, 6):
        assert m[f"label_e{e}"].map(lambda p: (out / p).exists()).all()


def test_tc02_expert_cdr_matches_truth(data):
    root, out, tr, _ = data
    m = pd.read_csv(out / "manifest_chaksu_train.csv")
    errs = [abs(r[f"cdr_e{e}"] - tr[(r.camera, r.image_key, e)]) for _, r in m.iterrows() for e in range(1, 6)]
    assert max(errs) < 0.01


def test_tc03_masks_aligned_after_resize(data):
    _, out, _, _ = data
    r = pd.read_csv(out / "manifest_chaksu_train.csv").iloc[0]
    img = np.asarray(Image.open(out / r.img_path).convert("L")).astype(float)
    lab = np.asarray(Image.open(out / r.label_e1))
    assert img[(lab & 2) > 0].mean() > img[lab == 0].mean() + 40     # cup pixels are the bright ones


def test_tc04_output_is_small(data):
    _, out, _, _ = data
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    assert size / 18 < 400_000                                          # < 0.4 MB per photo incl. 5 experts


def test_tc05_papila_contours_rasterised(data):
    _, out, _, _ = data
    m = pd.read_csv(out / "manifest_papila.csv")
    assert len(m) == 6 and (m.n_experts == 2).all()
    assert np.allclose(m.cdr_e1, 0.5, atol=0.08)


def test_tc06_train_predict_calibrate_and_app_pipeline(data, tmp_path):
    root, out, _, _ = data
    run = tmp_path / "run"
    train.main(["--data", str(out), "--variant", "D", "--epochs", "2", "--warmup-dice-epochs", "1", "--bs", "2",
                "--size", "128", "--workers", "0", "--encoder", "resnet18", "--device", "cpu", "--out", str(run)])
    assert (run / "best.pt").exists()
    predict.main(["--ckpt", str(run / "best.pt"), "--data", str(out), "--workers", "0", "--device", "cpu",
                  "--out", str(run / "preds.csv")])
    p = pd.read_csv(run / "preds.csv")
    assert {"pred_e1", "pred_e5", "y_min", "y_max", "m_lo"} <= set(p.columns) and len(p) == 18
    calibrate.main(["--preds", str(run / "preds.csv"), "--modes", "global", "--n-boot", "10",
                    "--export", str(run / "cal.json")])
    cal = json.load(open(run / "cal.json"))
    assert cal["method"] == "range_scaled"
    pipe = Pipeline(run / "best.pt", None, run / "cal.json", "cpu")
    photo = Image.open(out / pd.read_csv(out / "manifest_chaksu_test.csv").img_path[0])
    r = pipe(photo)
    assert r.ok and r.outcome in {"refer", "no referral", "borderline: review", "unusable"}
    assert r.crop.shape == (128, 128, 3) and r.p_disc.shape == (5, 128, 128)


def test_tc07_black_photo_is_unusable(data, tmp_path):
    root, out, _, _ = data
    from expertsplit.model import build_model
    import torch
    m = build_model("A", encoder="resnet18")
    ck = tmp_path / "m.pt"
    torch.save({"model": m.state_dict(), "cfg": {"variant": "A", "encoder": "resnet18", "head_type": "multi",
                                                "size": 128, "crop_frac": 0.4}}, ck)
    r = Pipeline(ck, None, None, "cpu")(Image.new("RGB", (800, 600)))
    assert not r.ok and r.outcome == "unusable"


def test_resumed_training_log_keeps_its_columns(data, tmp_path):
    """A run cut off during the Dice-only warm-up and resumed later must still give a readable log."""
    root, out, _, _ = data
    run = tmp_path / "run"
    args = ["--data", str(out), "--variant", "D", "--warmup-dice-epochs", "1", "--bs", "2", "--size", "128",
            "--workers", "0", "--encoder", "resnet18", "--device", "cpu", "--out", str(run)]
    train.main(args + ["--epochs", "1"])
    (run / "done.txt").unlink()          # pretend Colab disconnected after epoch 0
    train.main(args + ["--epochs", "3", "--resume"])
    log = pd.read_csv(run / "log.csv")   # fails if resumed rows have more fields than the header
    assert list(log.epoch) == [0, 1, 2]
    assert log.notna().all().all()


def test_resume_cpu_checkpoint_on_gpu_scaler():
    """A checkpoint saved on the CPU (scaler off) must resume where the scaler is on (a T4 with --amp)."""
    import torch
    off = torch.amp.GradScaler("cpu", enabled=False)
    on = torch.amp.GradScaler("cpu", enabled=True)
    train.load_scaler(on, off.state_dict())        # empty state: starts fresh instead of failing
    train.load_scaler(off, on.state_dict())        # and the other way round
    train.load_scaler(on, on.state_dict())
    assert on.is_enabled() and not off.is_enabled()
