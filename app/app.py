"""ExpertSplit demo (Review 1 MVP).

    streamlit run app/app.py -- --ckpt runs/D_official/best.pt --locator runs/locator/best.pt --calibration runs/D_official/calibration.json

Upload a fundus photo -> the five expert heads outline disc and cup -> per-head CDR ->
calibrated CDR band -> referral outcome. Optional: enter the patient's visual-field mean
sensitivity to run RecordCheck.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expertsplit.inference import Pipeline, overlay, REFER_T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/D_official/best.pt")
ap.add_argument("--locator", default="runs/locator/best.pt")
ap.add_argument("--calibration", default="runs/D_official/calibration.json")
ap.add_argument("--recordcheck", default="runs/recordcheck/model.joblib")
args, _ = ap.parse_known_args(sys.argv[1:])

st.set_page_config(page_title="ExpertSplit", layout="wide")
st.title("ExpertSplit: glaucoma screening with an expert-range CDR band")
st.caption("Research prototype for a college project. Not a medical device; every result needs a clinician.")


@st.cache_resource
def get_pipeline(ckpt, locator, cal):
    return Pipeline(ckpt, locator, cal)


if not Path(args.ckpt).exists():
    st.error(f"Model weights not found at {args.ckpt}. Train first (README, step 3) or pass --ckpt.")
    st.stop()
pipe = get_pipeline(args.ckpt, args.locator, args.calibration)

with st.sidebar:
    st.header("Settings")
    camera = st.selectbox("Camera (for per-camera calibration)", ["unknown", "Remidio", "Forus", "Bosch"])
    st.write(f"Referral threshold: vertical CDR {REFER_T}")
    st.write("Disc finder: " + ("locator model" if pipe.locator is not None else "brightness fallback"))
    st.write("Calibration: " + (f"90% interval from {pipe.cal['n_calib']} images" if pipe.cal else "none loaded"))
    show_rc = st.checkbox("Show RecordCheck (Sprint 2 preview)", value=False)
    manual = st.checkbox("Place the disc centre by hand")
    mx = st.slider("Disc centre x (0-1280)", 0, 1280, 640) if manual else None
    my = st.slider("Disc centre y (0-1280)", 0, 1280, 640) if manual else None

up = st.file_uploader("Fundus photo (JPG, PNG or TIFF)", type=["jpg", "jpeg", "png", "tif", "tiff"])
if up is None:
    st.info("Upload a photo to start.")
    st.stop()

photo = Image.open(up)
with st.spinner("Analysing..."):
    r = pipe(photo, None if camera == "unknown" else camera, (mx, my) if manual else None)

c1, c2 = st.columns(2)
c1.image(photo, caption="Uploaded photo", width="stretch")
if not r.ok or not r.disc_found:
    st.error(r.message or "Unusable photo.")
    if r.crop is not None:
        c2.image(r.crop, caption=f"Disc crop ({r.centre_source})", width="stretch")
    st.stop()
c2.image(overlay(r.crop, r.p_disc, r.p_cup), caption=f"Five expert heads: disc (green), cup (blue). Crop from {r.centre_source}",
         width="stretch")

st.subheader("Result")
colour = {"refer": "red", "no referral": "green"}.get(r.outcome, "orange")
st.markdown(f"### Outcome: :{colour}[{r.outcome}]")
m1, m2, m3 = st.columns(3)
m1.metric("CDR band (heads)", f"{max(0, r.band[0]):.2f} – {min(1, r.band[1]):.2f}")
m2.metric("Calibrated interval", f"{r.interval[0]:.2f} – {r.interval[1]:.2f}")
m3.metric("Head spread", f"{np.nanmax(r.head_cdr) - np.nanmin(r.head_cdr):.2f}")
st.caption(f"Analysis time: {r.seconds:.1f} s")
st.write("Per-head vertical CDR: " + ", ".join(f"Expert {i+1}: {c:.2f}" for i, c in enumerate(r.head_cdr)))
if r.message:
    st.warning(r.message)
st.caption("A wide interval means the five experts would likely disagree on this eye, so it goes to review.")

if not show_rc:
    st.stop()
st.subheader("RecordCheck preview (planned for Sprint 2)")
ms = st.number_input("Visual-field mean sensitivity (dB) recorded for this eye", 0.0, 40.0, 0.0, 0.5)
age = st.number_input("Age", 0, 110, 60)
if ms > 0:
    if not Path(args.recordcheck).exists():
        st.info("RecordCheck model not trained yet (README, step 6).")
    else:
        from expertsplit.recordcheck import RecordCheckModel
        rc = RecordCheckModel.load(args.recordcheck)
        res = rc.check(r.head_cdr, r.interval, age, ms)
        st.write(f"Expected field range from this photo: {res['lo']:.1f} – {res['hi']:.1f} dB; p = {res['p']:.3f}")
        if res["flag"]:
            st.error("Pairing concern: this field test is unusual for this photo. Check patient and eye.")
        else:
            st.success("No pairing concern.")
