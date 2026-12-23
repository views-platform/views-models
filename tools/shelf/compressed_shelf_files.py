"""One (run, target) of a pooled forecast, written for the shelf as COMPRESSED monthly files.

WHY THIS EXISTS (views-models#822). The store that holds the shelf accepts a file below 5 MiB and
refuses one of 5 MiB or more (measured 2026-12-19: 5,242,879 bytes accepted, 5,242,880 refused,
`limit_file_size_exceeded`). views-pipeline-core's `publish_sampled_forecast` writes each month as
an UNCOMPRESSED zip: 64,742 cells x 128 draws of float32 is 33 MB, so it can no longer be
uploaded. The same values compressed are about 0.1 MB.

WHAT IS THE SAME AS THE LIBRARY'S FILE, and what is not. A monthly file is still "a zip
containing exactly" `y_pred.npy`, `identifiers.npz` and `metadata.json` (ADR-013 §3.1, in
views-postprocessing). The members are byte for byte the library's: `y_pred.npy` is written by
the library's own `save_pf`, the header by its `build_header` and `header_bytes`, the names by its
templates, the wire name by its `wire_target`. Only the zip is compressed (deflate) where the
library stores. The manifest declares the SHA-256 of the bytes that are uploaded, which is the
hash the reader verifies, and it is uploaded last, as the library's is.

A READER NEEDS NO CHANGE. views-postprocessing opens a monthly file with `zipfile` and reads the
members by name (`contract/track_a_source.py`, `read_shard`); `zipfile` decompresses on read.
`read_back` below takes the same steps, and every file is read back and compared with the frame
it came from BEFORE anything is uploaded.

NOT BYTE-REPRODUCIBLE ACROSS MACHINES. The library's uncompressed zip is the same bytes
wherever it is written. A deflated zip depends on the zlib that wrote it, so the same forecast
staged on two machines can give two different files with two different hashes. Nothing depends
on that here: the manifest declares the hash of the file that was uploaded.

TWO STEPS, so that a file the store would refuse stops the run before the first upload:
`stage_target` writes all of a target's files to a local directory and checks each; `upload_target`
sends them and then the manifest.

WHEN THIS FILE GOES AWAY. It repeats about sixty lines of the library's publisher. That is
deliberate (two copies that are understood, not a switch added to a library that has no release
planned), and it ends when views-pipeline-core's publisher can write a file the store accepts
(views-pipeline-core#656). Then `publish_pooled_forecast.py` calls the library again and this
module is deleted.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

#: The store refuses a file of this many bytes or more. Measured on the shelf bucket on
#: 2026-12-19 (views-models#822): 5,242,879 accepted, 5,242,880 refused.
STORE_REFUSES_FROM_BYTES = 5 * 1024 * 1024

MEMBERS = ("y_pred.npy", "identifiers.npz", "metadata.json")


class NotPublishable(ValueError):
    """A file that must not be uploaded: the store would refuse it, or it does not read back."""


@dataclass(frozen=True)
class StagedFile:
    name: str
    path: Path
    sha256: str
    size: int
    time_id: int


@dataclass(frozen=True)
class StagedTarget:
    """Everything `upload_target` sends for one (run, target), already checked."""

    run_id: str
    target: str  # the wire name
    level: str
    generated_at: str
    months: tuple[int, ...]
    expected_cell_count: int
    files: tuple[StagedFile, ...]

    @property
    def largest(self) -> int:
        return max(file.size for file in self.files)


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _zip_bytes(members: dict[str, bytes], compression: int) -> bytes:
    """A zip of `members` in insertion order, with the member timestamp the library pins."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = compression
            archive.writestr(info, data)
    return buffer.getvalue()


def monthly_file_bytes(values_npy: bytes, time: np.ndarray, unit: np.ndarray, header: bytes) -> bytes:
    """The compressed monthly file: the library's three members, deflated."""
    identifiers = _zip_bytes(
        {"time.npy": _npy_bytes(np.asarray(time)), "unit.npy": _npy_bytes(np.asarray(unit))},
        zipfile.ZIP_STORED,
    )
    return _zip_bytes(
        {"y_pred.npy": values_npy, "identifiers.npz": identifiers, "metadata.json": header},
        zipfile.ZIP_DEFLATED,
    )


def read_back(file_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Open a monthly file the way views-postprocessing's `read_shard` does."""
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        if sorted(archive.namelist()) != sorted(MEMBERS):
            raise NotPublishable(f"a monthly file holds {archive.namelist()}, not exactly {list(MEMBERS)}")
        header = json.loads(archive.read("metadata.json"))
        values = np.load(io.BytesIO(archive.read("y_pred.npy")))
        with zipfile.ZipFile(io.BytesIO(archive.read("identifiers.npz"))) as identifiers:
            time = np.load(io.BytesIO(identifiers.read("time.npy")))
            unit = np.load(io.BytesIO(identifiers.read("unit.npy")))
    return values, time, unit, header


def _refuse_unless_it_reads_back(file_bytes: bytes, month_frame: Any, header: dict, name: str) -> None:
    values, time, unit, read_header = read_back(file_bytes)
    expected = np.asarray(month_frame.values)
    if values.dtype != np.float32 or values.shape != expected.shape:
        raise NotPublishable(
            f"{name}: read back as {values.dtype} {values.shape}, the frame is float32 {expected.shape}"
        )
    if not np.array_equal(values, expected, equal_nan=True):
        raise NotPublishable(f"{name}: the values read back differ from the frame's")
    if not np.array_equal(time, month_frame.identifiers["time"]) or not np.array_equal(
        unit, month_frame.identifiers["unit"]
    ):
        raise NotPublishable(f"{name}: the identifiers read back differ from the frame's")
    if read_header != header:
        raise NotPublishable(f"{name}: the header read back differs from the one written")


def stage_target(
    frame: Any,
    directory: Path,
    *,
    ensemble_name: str,
    internal_target: str,
    run_id: str,
    level: str,
    reconciled: bool,
    generated_at: str | None = None,
) -> StagedTarget:
    """Write one target's monthly files to `directory`, each checked; upload nothing."""
    from views_pipeline_core.managers.ensemble.sampled_forecast_publisher import (
        SHARD_NAME_TEMPLATE,
        build_header,
        header_bytes,
        wire_target,
    )
    from views_pipeline_core.managers.prediction.prediction_frame_io import save_pf

    target = wire_target(internal_target)
    if generated_at is None:
        generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    times = np.asarray(frame.index.time, dtype=np.int64)
    months = tuple(int(month) for month in np.unique(times))
    cells = {month: int((times == month).sum()) for month in months}
    if len(set(cells.values())) != 1:
        raise NotPublishable(
            f"{internal_target}: months carry differing cell counts {cells}. A manifest "
            f"declares one count for every month (ADR-013 §3.2), so this cannot be published."
        )

    files = []
    for index, month in enumerate(months):
        month_frame = frame.select(times == month)
        staging = directory / f"{target}_m{month:06d}"
        save_pf(month_frame, staging)  # the library's own writer: `y_pred.npy` is its bytes
        header = build_header(
            sample_count=frame.sample_count,
            spatial_level=level,
            target_wire=target,
            time_id=month,
            run_id=run_id,
            generated_at=generated_at,
            ensemble_name=ensemble_name,
            reconciled=reconciled,
            shard_index=index,
            shard_count=len(months),
        )
        name = SHARD_NAME_TEMPLATE.format(run_id=run_id, target=target, time_id=month)
        file_bytes = monthly_file_bytes(
            (staging / "y_pred.npy").read_bytes(),
            month_frame.identifiers["time"],
            month_frame.identifiers["unit"],
            header_bytes(header),
        )
        for leftover in staging.iterdir():
            leftover.unlink()
        staging.rmdir()
        # Everything below is checked on the bytes read from the file that will be uploaded,
        # not on the bytes in memory: the hash in the manifest must be the uploaded file's.
        path = directory / name
        path.write_bytes(file_bytes)
        staged_bytes = path.read_bytes()
        if len(staged_bytes) >= STORE_REFUSES_FROM_BYTES:
            raise NotPublishable(
                f"{name} is {len(staged_bytes):,} bytes compressed. The store refuses a file of "
                f"{STORE_REFUSES_FROM_BYTES:,} bytes or more (views-models#822), so it was not "
                f"uploaded."
            )
        _refuse_unless_it_reads_back(staged_bytes, month_frame, header, name)
        files.append(
            StagedFile(name, path, hashlib.sha256(staged_bytes).hexdigest(), len(staged_bytes), month)
        )

    return StagedTarget(
        run_id=run_id,
        target=target,
        level=level,
        generated_at=generated_at,
        months=months,
        expected_cell_count=next(iter(cells.values())),
        files=tuple(files),
    )


def _upload(datastore: Any, *, file: Path, name: str, kind: str, staged: StagedTarget, description: str) -> str:
    from views_pipeline_core.managers.ensemble.sampled_forecast_publisher import FORECAST_CATEGORY

    result = datastore.upload_data(
        file=file,
        filename=name,
        loa=staged.level,
        name=name,
        type=kind,
        targets=[staged.target],
        category=FORECAST_CATEGORY,
        description=description,
    )
    if not getattr(result, "success", False):
        raise RuntimeError(
            f"the store did not accept {name!r} ({getattr(result, 'error', 'no error detail')}). "
            f"The manifest is withheld, so this target of run {staged.run_id} stays invisible "
            f"to readers (ADR-013 §3.2)."
        )
    return result.data["file_id"]


def upload_target(datastore: Any, staged: StagedTarget) -> dict:
    """Send a staged target's monthly files, then its manifest. The manifest is the commit."""
    from views_pipeline_core.managers.ensemble.sampled_forecast_publisher import (
        MANIFEST_NAME_TEMPLATE,
        MANIFEST_TYPE,
        SHARD_TYPE,
        WIRE_CONTRACT_VERSION,
    )

    shards = []
    for file in staged.files:
        file_id = _upload(
            datastore,
            file=file.path,
            name=file.name,
            kind=SHARD_TYPE,
            staged=staged,
            description=f"Track A sampled-forecast shard (ADR-013 §3.1), run {staged.run_id}",
        )
        shards.append({"name": file.name, "file_id": file_id, "sha256": file.sha256, "time_id": file.time_id})

    manifest = {
        "contract_version": WIRE_CONTRACT_VERSION,
        "run_id": staged.run_id,
        "target": staged.target,
        "generated_at": staged.generated_at,
        "shards": shards,
        "expected_months": list(staged.months),
        "expected_cell_count": staged.expected_cell_count,
        "sidecar_sha256": None,  # produced downstream, as in the library's manifest
    }
    name = MANIFEST_NAME_TEMPLATE.format(run_id=staged.run_id, target=staged.target)
    path = staged.files[0].path.parent / name
    path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    _upload(
        datastore,
        file=path,
        name=name,
        kind=MANIFEST_TYPE,
        staged=staged,
        description=f"Track A manifest (commit marker, ADR-013 §3.2), run {staged.run_id}",
    )
    return manifest
