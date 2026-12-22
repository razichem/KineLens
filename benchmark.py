"""Reproducible small, offline benchmark. Run with python benchmark.py."""

import os, time, statistics, sys

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
start = time.perf_counter()
from PySide6.QtWidgets import QApplication
from kinelens.gui import Window
from kinelens.inference import analyze, example, predict
import numpy as np

app = QApplication([])
w = Window()
w.show()
app.processEvents()
print("Window and first analysis (s):", round(time.perf_counter() - start, 3))
times = []
for i in range(7):
    start = time.perf_counter()
    r = analyze(*example(), sigma=0.03, grid=121)
    times.append(time.perf_counter() - start)
print("Median 7 analyses, 25 times, A+B (s):", round(statistics.median(times), 4))
if sys.platform == "linux":
    import resource

    print(
        "Peak RSS including desktop (MiB):",
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    )
w.close()
# Matched assumptions. Deliberately small sanity check, not external validation.
rng = np.random.default_rng(591)
for sigma in (0.02, 0.08):
    confusion = np.zeros((3, 4), int)
    for m in range(3):
        for i in range(10):
            t = np.linspace(0, 12, 16)
            v = predict(m, t, 1, rng.uniform(0.25, 0.95), rng.uniform(0.15, 0.85))
            y = {s: v[s] + rng.normal(0, sigma, len(t)) for s in "AB"}
            r = analyze(t, y, sigma=sigma, grid=61)
            confusion[m, 3 if "ambiguous" in r["flags"] else r["best"]["model"]] += 1
    print(
        "sigma (M)",
        sigma,
        "rows = truth, columns = direct, sequential, parallel, unsure",
    )
    print(confusion)
