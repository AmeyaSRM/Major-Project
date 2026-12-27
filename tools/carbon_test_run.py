"""One logged CodeCarbon test run for ExpertSplit (Review 1 sustainability set-up).

Usage (from the repository folder, after `pip install codecarbon`):
    python tools/carbon_test_run.py                      # short GPU/CPU test workload, about 1 minute
    python tools/carbon_test_run.py --train "python -m expertsplit.train --data data --fold official --variant D --epochs 1 --bs 4 --amp --out runs/carbon_test"

Writes emissions.csv in ./carbon_logs. Copy the row into the log sheet (13_Carbon_Measurement_Setup.docx, section 4).
"""
import argparse
import os
import subprocess
import time

from codecarbon import OfflineEmissionsTracker

ap = argparse.ArgumentParser()
ap.add_argument("--train", default=None, help="command to measure, e.g. one training epoch")
ap.add_argument("--seconds", type=int, default=60, help="length of the built-in test workload")
ap.add_argument("--experiment-id", default="review1-test-run", help="label saved with the row in emissions.csv")
args = ap.parse_args()

os.makedirs("carbon_logs", exist_ok=True)
tracker = OfflineEmissionsTracker(project_name="ExpertSplit", experiment_id=args.experiment_id,
                                  country_iso_code="IND", output_dir="carbon_logs", log_level="warning",
                                  measure_power_secs=5)
tracker.start()
t0 = time.time()
if args.train:
    subprocess.run(args.train, shell=True, check=True)
else:
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.randn(2048, 2048, device=dev)
        while time.time() - t0 < args.seconds:
            x = (x @ x).tanh()
        print("Test workload ran on", dev)
    except ImportError:
        import numpy as np
        x = np.random.rand(1024, 1024)
        while time.time() - t0 < args.seconds:
            x = np.tanh(x @ x)
        print("Test workload ran on CPU (NumPy)")
kg = tracker.stop()
print(f"Duration: {time.time() - t0:.1f} s, emissions: {kg:.6f} kg CO2eq")
print("Details saved in carbon_logs/emissions.csv")
