"""Web server for the Review 1 website: serves website/ and grades uploaded photos.

    python website/start_review.py            (normal use)
    python -m expertsplit.webserver --port 8000

The page sends the photo to POST /api/analyse (the raw file as the request body, options in
the query string: camera=Bosch|Forus|Remidio, x=..&y=.. for a hand-placed disc centre on the
1280 px photo). The server runs the same Pipeline as the command line and answers with JSON:
outcome, per-head CDRs, band, calibrated interval, time, and two pictures (the photo with the
crop box, the crop with the five heads' outlines) as data URLs. Nothing is written to disk.
GET /api/status says whether the model has loaded.
"""
from __future__ import annotations

import argparse
import base64
import http.server
import io
import json
import math
import threading
import traceback
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "website"
MAX_UPLOAD = 60 * 1024 * 1024   # 60 MB; Chákṣu photos are at most a few MB
CAMERAS = ("Bosch", "Forus", "Remidio")


def _data_url(a, fmt="PNG", quality=88) -> str:
    im = a if isinstance(a, Image.Image) else Image.fromarray(a)
    buf = io.BytesIO()
    if fmt == "JPEG":
        im.convert("RGB").save(buf, "JPEG", quality=quality)
    else:
        im.save(buf, "PNG", optimize=True)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _num(x):
    x = float(x)
    return None if not math.isfinite(x) else round(x, 4)


def analyse(pipe, data: bytes, camera: str | None = None, centre: tuple | None = None) -> dict:
    """Grade one photo (bytes) and return a JSON-ready dict."""
    from .inference import overlay
    from .prep import common as C

    try:
        photo = Image.open(io.BytesIO(data))
        photo.load()
    except Exception:
        return {"ok": False, "outcome": "unusable", "message": "This file is not a photo the app can read. Use a JPG, PNG or TIFF."}
    photo = photo.convert("RGB")
    r = pipe(photo, camera if camera in CAMERAS else None, centre)

    # the photo as the model sees it (field of view, 1280 px), small, with the crop box drawn
    view, _ = C.process_image(photo, C.OUT_SIZE)
    view = view.convert("RGB")
    if r.box:
        d = ImageDraw.Draw(view)
        d.rectangle(r.box, outline=(242, 194, 124), width=8)
    preview = view.resize((640, 640), Image.BILINEAR)

    out = {
        "ok": bool(r.ok),
        "outcome": r.outcome,
        "message": r.message,
        "disc_found": bool(r.disc_found),
        "centre_source": r.centre_source,
        "seconds": round(float(r.seconds), 3),
        "camera": camera if camera in CAMERAS else "unknown",
        "photo": _data_url(preview, "JPEG"),
        "photo_size": C.OUT_SIZE,
        "box": list(r.box) if r.box else None,
        "head_cdr": [_num(c) for c in r.head_cdr],
        "band": [_num(v) for v in r.band],
        "interval": [_num(v) for v in r.interval],
        "calibrated": pipe.cal is not None,
    }
    finite = [c for c in r.head_cdr if math.isfinite(c)]
    out["head_spread"] = _num(max(finite) - min(finite)) if finite else None
    if r.crop is not None:
        if r.ok and r.disc_found and r.p_disc is not None:
            out["overlay"] = _data_url(overlay(r.crop, r.p_disc, r.p_cup))
        else:
            out["overlay"] = _data_url(r.crop)
    return out


class _State:
    pipe = None
    error = None
    loading = True
    info: dict = {}


def load_pipeline(state: _State, ckpt, locator, calibration, device=None):
    try:
        import torch
        from .inference import Pipeline
        if not Path(ckpt).exists():
            raise FileNotFoundError(f"Model weights not found at {ckpt}. Download runs/D_official/best.pt from Drive (README section 5).")
        state.pipe = Pipeline(ckpt, locator, calibration, device)
        state.info = {
            "device": "GPU" if state.pipe.device.type == "cuda" else "CPU",
            "gpu_name": torch.cuda.get_device_name(0) if state.pipe.device.type == "cuda" else None,
            "locator": state.pipe.locator is not None,
            "n_calib": state.pipe.cal.get("n_calib") if state.pipe.cal else None,
        }
        # warm up once so the first real photo is fast
        state.pipe(Image.new("RGB", (900, 700), (150, 60, 30)))
    except Exception as e:  # shown on the page
        state.error = str(e)
        traceback.print_exc()
    finally:
        state.loading = False


def make_handler(state: _State, site: Path):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(site), **k)

        def log_message(self, *a):  # keep the window quiet
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if urlparse(self.path).path == "/api/status":
                return self._json({"loading": state.loading, "ready": state.pipe is not None,
                                   "error": state.error, **state.info})
            return super().do_GET()

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/api/analyse":
                return self._json({"error": "not found"}, 404)
            if state.pipe is None:
                msg = "The model is still loading." if state.loading else (state.error or "The model did not load.")
                return self._json({"ok": False, "outcome": "unusable", "message": msg}, 503)
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json({"ok": False, "outcome": "unusable", "message": "Upload one photo under 60 MB."}, 400)
            data = self.rfile.read(n)
            q = parse_qs(u.query)
            camera = (q.get("camera") or [None])[0]
            centre = None
            if "x" in q and "y" in q:
                try:
                    centre = (float(q["x"][0]), float(q["y"][0]))
                except ValueError:
                    centre = None
            try:
                with state_lock:
                    res = analyse(state.pipe, data, camera, centre)
            except Exception as e:
                traceback.print_exc()
                return self._json({"ok": False, "outcome": "unusable", "message": f"Analysis failed: {e}"}, 500)
            return self._json(res)

    return Handler


state_lock = threading.Lock()   # one photo at a time on the GPU


def serve(port=8000, ckpt="runs/D_official/best.pt", locator="runs/locator/best.pt",
          calibration="runs/D_official/calibration.json", device=None, site=SITE, host="127.0.0.1"):
    """Start loading the model in the background and return a running server (call .serve_forever())."""
    state = _State()
    threading.Thread(target=load_pipeline, args=(state, ckpt, locator, calibration, device), daemon=True).start()
    server = http.server.ThreadingHTTPServer((host, port), make_handler(state, Path(site)))
    server.state = state
    return server


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ckpt", default="runs/D_official/best.pt")
    ap.add_argument("--locator", default="runs/locator/best.pt")
    ap.add_argument("--calibration", default="runs/D_official/calibration.json")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    s = serve(a.port, a.ckpt, a.locator, a.calibration, a.device)
    print(f"ExpertSplit website: http://localhost:{a.port}  (Ctrl+C to stop)")
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
