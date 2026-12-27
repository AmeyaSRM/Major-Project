"""Start everything for the Review 1 presentation with one command.

    python website/start_review.py

Run it from the Major-Project folder with the expertsplit environment active.
It starts the Streamlit demo app (http://localhost:8501) in the background,
serves this review website at http://localhost:8000 and opens it in the browser.
Press Ctrl+C in this window to stop both.

Options:
    --no-app      only serve the website (the app is already running, or not needed)
    --port 8000   use another port for the website
"""
import argparse
import functools
import http.server
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
APP_URL = "http://localhost:8501"


def app_is_up():
    try:
        with urllib.request.urlopen(APP_URL + "/_stcore/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-app", action="store_true", help="only serve the website")
    ap.add_argument("--port", type=int, default=8000, help="port for the website (default 8000)")
    ap.add_argument("--app", default="app/app.py", help=argparse.SUPPRESS)
    args = ap.parse_args()

    app = None
    if not args.no_app:
        if app_is_up():
            print("The demo app is already running at", APP_URL)
        else:
            print("Starting the demo app (the first start can take a minute while PyTorch loads)...")
            app = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", args.app, "--server.headless", "true",
                 "--server.port", "8501", "--browser.gatherUsageStats", "false"],
                cwd=REPO)

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):  # keep the window quiet
            pass

    handler = functools.partial(QuietHandler, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    site_url = f"http://localhost:{args.port}"
    print("Review website:", site_url)
    webbrowser.open(site_url)

    try:
        if app is not None:
            for _ in range(240):  # wait up to about 4 minutes
                if app.poll() is not None:
                    print("The demo app stopped. Scroll up for the error, or run: streamlit run app/app.py")
                    break
                if app_is_up():
                    print("Demo app ready:", APP_URL)
                    break
                time.sleep(1)
        print("Press Ctrl+C here to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        if app is not None and app.poll() is None:
            app.terminate()
        print("Stopped.")


if __name__ == "__main__":
    main()
