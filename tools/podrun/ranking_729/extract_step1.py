"""Step-1 extraction for the #729 forecast-only check (run on the pod, with the run's venv).

Writes, for the newest predictions_calibration_* of the model:
  step1_predictions.parquet: origin_index (0-12), origin_month, month_id, priogrid_id, target, draw_00..draw_15, mean
      (one row per cell, per origin, per target; targets lr_* = the ranker's RAW SCORE since
      views-hydranet 0.1.15, by_* = the gate's probability). Step 1 of origin i is its
      manifest `first_month`, NOT time.min() of the array.
  step1_truth.parquet: month_id, priogrid_id, lr_sb_best, lr_ns_best, lr_os_best (raw counts),
      for exactly the step-1 months, from the data this run pulled (data/raw).
  STEP1_CHECKS.txt: non-finite counts per target, row counts, and the pull's shape and maxima.
No skill metric is computed here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

model_dir = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
pred_dir = sorted(model_dir.glob("data/generated/predictions_calibration_*"))[-1]
man = json.loads((pred_dir / "emission_manifest.json").read_text())
lines = [f"predictions: {pred_dir.name}", f"package_version: {man.get('package_version')}",
         f"quantities: {man.get('quantities')}"]
frames = []
for o in man["origins"]:
    # The directory is named by the SEQUENCE number (0-12); the manifest's `origin_index` is the
    # origin MONTH (e.g. 456), not a directory index. Both are written to the output.
    i, first, origin_month = o["sequence_number"], o["first_month"], o["origin_index"]
    for tdir in sorted((pred_dir / f"origin_{i}").iterdir()):
        y = np.load(tdir / "y_pred.npy", mmap_mode="r")
        ids = np.load(tdir / "identifiers.npz")
        m = ids["time"] == first
        a = np.asarray(y[m], dtype="float32")
        nonfinite = int((~np.isfinite(a)).sum())
        lines.append(f"origin {i:2d} month {first} {tdir.name}: rows {a.shape[0]}, draws {a.shape[1]}, non-finite {nonfinite}")
        df = pd.DataFrame(a, columns=[f"draw_{k:02d}" for k in range(a.shape[1])])
        df.insert(0, "target", tdir.name)
        df.insert(0, "priogrid_id", ids["unit"][m])
        df.insert(0, "month_id", ids["time"][m])
        df.insert(0, "origin_month", origin_month)
        df.insert(0, "origin_index", i)
        df["mean"] = a.astype("float64").mean(axis=1)
        frames.append(df)
pred = pd.concat(frames, ignore_index=True)
pred.to_parquet(out / "step1_predictions.parquet", index=False)
months = sorted({o["first_month"] for o in man["origins"]})
raw = pd.read_parquet(next(model_dir.glob("data/raw/calibration_datafactory_df.parquet")))
t = raw.index.get_level_values("month_id") if "month_id" not in raw.columns else raw["month_id"]
lines.append(f"pull: rows {len(raw):,}, months {int(np.min(t))}-{int(np.max(t))}")
for c in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
    lines.append(f"pull max {c}: {float(raw[c].max()):,.0f}")
tr = raw.reset_index() if "month_id" not in raw.columns else raw
tr = tr[tr["month_id"].isin(months)][["month_id", "priogrid_id", "lr_sb_best", "lr_ns_best", "lr_os_best"]]
tr.to_parquet(out / "step1_truth.parquet", index=False)
lines.append(f"step1 months: {months}; truth rows {len(tr):,}; prediction rows {len(pred):,}")
(out / "STEP1_CHECKS.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines[-6:]))
