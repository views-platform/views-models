"""The #729 five-pod scripts parse, and their two data helpers do what the run relies on."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "tools" / "podrun" / "ranking_729"


@pytest.mark.parametrize("script", ["realrun_driver.sh", "launch_pod.sh", "watch_pods.sh"])
def test_the_shell_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(HERE / script)]).returncode == 0


def test_the_driver_requires_exactly_0_1_16():
    """0.1.16 is the first release whose manifest labels a ranker's output 'score' (#785 reads it)."""
    assert "WANT=0.1.16;" in (HERE / "realrun_driver.sh").read_text()


def _raw(model: Path, sb_last: float) -> None:
    (model / "data" / "raw").mkdir(parents=True)
    idx = pd.MultiIndex.from_product([range(121, 125), range(1, 4)], names=["month_id", "priogrid_id"])
    df = pd.DataFrame({"lr_sb_best": [0.0, 1.0, 2.0] * 4, "lr_ns_best": 0.0, "lr_os_best": [5.0, 0, 0] * 4}, index=idx)
    df.iloc[-1, 0] = sb_last
    df.to_parquet(model / "data" / "raw" / "calibration_datafactory_df.parquet")


def _fingerprint(model: Path) -> str:
    out = subprocess.run([sys.executable, str(HERE / "data_fingerprint.py"), str(model)],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_the_fingerprint_is_stable_and_sees_a_single_changed_value(tmp_path):
    _raw(tmp_path / "a", 2.0)
    _raw(tmp_path / "b", 2.0)
    _raw(tmp_path / "c", 3.0)
    assert _fingerprint(tmp_path / "a") == _fingerprint(tmp_path / "b")
    assert _fingerprint(tmp_path / "a") != _fingerprint(tmp_path / "c")


def test_step1_is_the_manifests_first_month_from_the_sequence_directory(tmp_path):
    """The directory is origin_<sequence_number>; the manifest's origin_index is a MONTH (e.g. 456)."""
    model = tmp_path / "m"
    pred = model / "data" / "generated" / "predictions_calibration_20261204_000000"
    origins = []
    for seq in range(2):
        first = 457 + seq
        origins.append({"sequence_number": seq, "origin_index": 456 + seq, "first_month": first})
        for t in ("lr_sb_best", "by_sb_best"):
            d = pred / f"origin_{seq}" / t
            d.mkdir(parents=True)
            time = np.repeat(np.arange(first, first + 3), 2)
            np.save(d / "y_pred.npy", np.arange(6 * 4, dtype="float32").reshape(6, 4))
            np.savez(d / "identifiers.npz", time=time, unit=np.tile([7, 8], 3))
    (pred / "emission_manifest.json").write_text(json.dumps({"origins": origins, "package_version": "x", "quantities": {}}))
    (model / "data" / "raw").mkdir(parents=True)
    idx = pd.MultiIndex.from_product([range(121, 505), [7, 8]], names=["month_id", "priogrid_id"])
    pd.DataFrame({"lr_sb_best": 1.0, "lr_ns_best": 0.0, "lr_os_best": 0.0}, index=idx).to_parquet(
        model / "data" / "raw" / "calibration_datafactory_df.parquet")
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(HERE / "extract_step1.py"), str(model), str(out)], check=True,
                   capture_output=True)
    p = pd.read_parquet(out / "step1_predictions.parquet")
    t = pd.read_parquet(out / "step1_truth.parquet")
    assert sorted(p.month_id.unique()) == [457, 458]
    assert sorted(p.origin_index.unique()) == [0, 1] and sorted(p.origin_month.unique()) == [456, 457]
    assert len(p) == 2 * 2 * 2          # origins x targets x cells, step 1 only
    assert sorted(t.month_id.unique()) == [457, 458] and len(t) == 4


def test_the_fingerprint_records_the_files_sha256_but_the_watcher_does_not_compare_it(tmp_path):
    """The prereg records each pull's sha256; equal content written to different bytes must not alarm."""
    _raw(tmp_path / "a", 2.0)
    line = _fingerprint(tmp_path / "a")
    assert "file_sha256=" in line and len(line.split("file_sha256=")[1]) == 64
    assert "sed 's/ file_sha256=.*//'" in (HERE / "watch_pods.sh").read_text()
