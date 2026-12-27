"""Start the ExpertSplit Review 1 website, with the photo analysis built in.

    python website/start_review.py

Run it from the Major-Project folder with the expertsplit environment active. It loads the
trained model (runs/D_official/best.pt, runs/locator/best.pt, runs/D_official/calibration.json),
serves the website at http://localhost:8000 and opens it in the browser. Upload a photo in the
"Live demo" section to grade it. Press Ctrl+C in this window to stop.

Options:
    --port 8080     use another port
    --no-browser    don't open a browser tab
    --ckpt, --locator, --calibration   other model files
"""
import argparse
import sys
import time
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from expertsplit.webserver import serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--ckpt", default=str(REPO / "runs/D_official/best.pt"))
    ap.add_argument("--locator", default=str(REPO / "runs/locator/best.pt"))
    ap.add_argument("--calibration", default=str(REPO / "runs/D_official/calibration.json"))
    ap.add_argument("--device", default=None, help="cuda or cpu (default: the GPU if there is one)")
    a = ap.parse_args()

    try:
        server = serve(a.port, a.ckpt, a.locator, a.calibration, a.device)
    except OSError:
        print(f"Port {a.port} is already in use. Close the other window, or run: python website/start_review.py --port 8080")
        return
    url = f"http://localhost:{a.port}"
    print("ExpertSplit website:", url)
    print("Loading the model (the first start can take a minute)...")
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if not a.no_browser:
        webbrowser.open(url)
    st = server.state
    try:
        while st.loading:
            time.sleep(0.5)
        if st.pipe is not None:
            i = st.info
            print(f"Model ready on the {i['device']}" + (f" ({i['gpu_name']})" if i.get("gpu_name") else "") + ".")
        else:
            print("The model did not load:", st.error)
            print("The website still works; only the live analysis is off.")
        print("Press Ctrl+C here to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        print("Stopped.")


if __name__ == "__main__":
    main()
