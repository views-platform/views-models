"""Content fingerprint of a model's pulled calibration data (#729 real run).

All five pods must train on the same data. The provenance sidecar's queryset digest proves only
that the REQUEST was the same, so this fingerprints the CONTENT: shape, months, and for each
target its sum, max and count of positive cells, plus a hash over the three target columns in
index order. Printed as one line; the operator compares it across pods before trusting a pod.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

raw = Path(sys.argv[1]) / "data" / "raw" / "calibration_datafactory_df.parquet"
file_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
df = pd.read_parquet(raw)
if "month_id" in df.columns:
    df = df.set_index(["month_id", "priogrid_id"])
df = df.sort_index()
cols = ["lr_sb_best", "lr_ns_best", "lr_os_best"]
h = hashlib.sha256(pd.util.hash_pandas_object(df[cols], index=True).values.tobytes()).hexdigest()[:16]
m = df.index.get_level_values(0)
parts = [f"rows={len(df)}", f"months={int(m.min())}-{int(m.max())}"]
for c in cols:
    s = df[c]
    parts.append(f"{c}:sum={float(s.sum()):.0f},max={float(s.max()):.0f},pos={int((s > 0).sum())}")
parts.append(f"hash={h}")
# The file's own sha256 is RECORDED (the #729 prereg asks for it per run) but not compared:
# identical content can be written to different bytes. watch_pods.sh compares the rest.
parts.append(f"file_sha256={file_sha}")
print(" ".join(parts))
