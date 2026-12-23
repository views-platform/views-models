"""The compressed monthly shelf files (views-models#822).

The store that holds the shelf refuses a file of 5 MiB or more, so `tools/shelf/
compressed_shelf_files.py` writes the library's monthly file deflated. These tests hold that:

  * a file carries the library's three members byte for byte, and only the zip differs;
  * a file reads back through the steps views-postprocessing's reader takes;
  * the manifest declares the hash of the bytes uploaded, and is uploaded last;
  * a file the store would refuse stops the run before anything is uploaded;
  * nothing is uploaded past a refusal by the store, and no manifest follows it.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

pytest.importorskip("views_pipeline_core.managers.ensemble.sampled_forecast_publisher")

import views_pipeline_core.managers.ensemble.sampled_forecast_publisher as library  # noqa: E402
from views_pipeline_core.managers.prediction.prediction_frame_io import load_pf  # noqa: E402

import tools.shelf.compressed_shelf_files as subject  # noqa: E402
from tools.shelf.compressed_shelf_files import (  # noqa: E402
    NotPublishable,
    read_back,
    stage_target,
    upload_target,
)

MONTHS = (563, 564, 565)
CELLS = 5
DRAWS = 4
RUN = "some_ensemble_forecasting_20261218_203926"
WHEN = "2026-12-19T16:00:00+00:00"


def _frame(tmp_path: Path, *, months=MONTHS, cells=CELLS, values: np.ndarray | None = None):
    """A pooled frame as the pod writes it: months x cells rows, DRAWS columns, every value distinct."""
    rows = len(months) * cells
    directory = tmp_path / "pool" / "lr_sb_best"
    directory.mkdir(parents=True)
    if values is None:
        values = np.arange(rows * DRAWS, dtype=np.float32).reshape(rows, DRAWS) / 7.0
    np.save(directory / "y_pred.npy", values)
    np.savez(
        directory / "identifiers.npz",
        time=np.repeat(np.asarray(months, dtype=np.int64), cells),
        unit=np.tile(np.arange(100, 100 + cells, dtype=np.int64), len(months)),
    )
    return load_pf(directory, level="pgm", mmap=True)


def _stage(frame, tmp_path: Path, **overrides):
    directory = tmp_path / "staging"
    directory.mkdir(exist_ok=True)
    keywords = dict(
        ensemble_name="some_ensemble", internal_target="lr_sb_best", run_id=RUN, level="pgm",
        reconciled=False, generated_at=WHEN,
    )
    keywords.update(overrides)
    return stage_target(frame, directory, **keywords)


class _Store:
    """Stands where `DatastoreModule` stands. `refuse` names the upload attempts (counted from 0)
    that it refuses; every other attempt is accepted and recorded."""

    def __init__(self, refuse: tuple[int, ...] = (), result_without_success: bool = False) -> None:
        self.uploads: list[dict] = []
        self.attempts = 0
        self.refuse = refuse
        self.result_without_success = result_without_success

    def upload_data(self, *, file, filename, loa, name, type, targets, category, description):
        attempt, self.attempts = self.attempts, self.attempts + 1
        if attempt in self.refuse:
            return types.SimpleNamespace(success=False, error="refused by the test store", data=None)
        self.uploads.append(
            {"name": name, "filename": filename, "type": type, "targets": targets, "loa": loa,
             "category": category, "bytes": Path(file).read_bytes()}
        )
        if self.result_without_success:
            return types.SimpleNamespace(data={"file_id": f"id-{len(self.uploads)}"})
        return types.SimpleNamespace(success=True, data={"file_id": f"id-{len(self.uploads)}"})


def _library_publish(frame) -> list[dict]:
    """What the library's own publisher uploads for the same frame and the same provenance."""
    store = _Store()
    library.publish_sampled_forecast(
        store, frame, ensemble_name="some_ensemble", internal_target="lr_sb_best", run_id=RUN,
        level="pgm", reconciled=False, generated_at=WHEN,
    )
    return store.uploads


def _members(file_bytes: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_a_monthly_file_holds_the_librarys_members_byte_for_byte_and_is_deflated(tmp_path: Path) -> None:
    """The claim the whole change rests on: same content as the library's file, another zip."""
    frame = _frame(tmp_path)
    staged = _stage(frame, tmp_path)
    ours = {file.name: file.path.read_bytes() for file in staged.files}
    theirs = {upload["name"]: upload["bytes"] for upload in _library_publish(frame)
              if upload["type"] == library.SHARD_TYPE}

    assert list(ours) == list(theirs)  # the same names in the same order
    assert len(ours) == len(MONTHS)
    for name in ours:
        assert _members(ours[name]) == _members(theirs[name]), name
        assert list(_members(ours[name])) == ["y_pred.npy", "identifiers.npz", "metadata.json"]
        assert ours[name] != theirs[name]  # not the same bytes: the zip is compressed
        with zipfile.ZipFile(io.BytesIO(ours[name])) as archive:
            assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_DEFLATED}
        with zipfile.ZipFile(io.BytesIO(theirs[name])) as archive:
            assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_STORED}


def test_a_monthly_file_reads_back_as_the_frames_month(tmp_path: Path) -> None:
    frame = _frame(tmp_path)
    staged = _stage(frame, tmp_path)
    all_values = np.asarray(frame.values)
    for index, file in enumerate(staged.files):
        values, time, unit, header = read_back(file.path.read_bytes())
        rows = slice(index * CELLS, (index + 1) * CELLS)
        assert values.dtype == np.float32
        assert np.array_equal(values, all_values[rows])
        assert time.tolist() == [MONTHS[index]] * CELLS
        assert unit.tolist() == list(range(100, 100 + CELLS))
        assert header["time_id"] == MONTHS[index] == file.time_id
        assert header["target"] == "lr_ged_sb"
        assert header["sample_count"] == DRAWS
        assert header["sharding"] == {"scheme": "per_month", "index": index, "count": len(MONTHS)}
        assert header["provenance"]["ensemble"] == "some_ensemble"
        assert header["provenance"]["reconciled"] is False


def test_the_reconciled_claim_reaches_the_header(tmp_path: Path) -> None:
    staged = _stage(_frame(tmp_path), tmp_path, reconciled=True)
    assert all(read_back(f.path.read_bytes())[3]["provenance"]["reconciled"] is True for f in staged.files)


def test_the_manifest_is_last_and_declares_the_hash_of_the_bytes_uploaded(tmp_path: Path) -> None:
    frame = _frame(tmp_path)
    staged = _stage(frame, tmp_path)
    store = _Store()
    manifest = upload_target(store, staged)

    assert [upload["type"] for upload in store.uploads] == [library.SHARD_TYPE] * 3 + [library.MANIFEST_TYPE]
    last = store.uploads[-1]
    assert last["name"] == f"{RUN}__lr_ged_sb__manifest.json"
    assert json.loads(last["bytes"]) == manifest
    for upload, entry in zip(store.uploads[:-1], manifest["shards"]):
        assert entry["name"] == upload["name"] == upload["filename"]
        assert entry["sha256"] == hashlib.sha256(upload["bytes"]).hexdigest()
    assert [entry["time_id"] for entry in manifest["shards"]] == list(MONTHS)
    assert {(u["loa"], u["category"], tuple(u["targets"])) for u in store.uploads} == {("pgm", "forecast", ("lr_ged_sb",))}


def test_the_manifest_equals_the_librarys_except_for_the_hashes(tmp_path: Path) -> None:
    """Every field a reader uses to find and count the run is what the library would write."""
    frame = _frame(tmp_path)
    ours = upload_target(_Store(), _stage(frame, tmp_path))
    theirs = json.loads(_library_publish(frame)[-1]["bytes"])

    def without_hashes(manifest: dict) -> dict:
        return {**manifest, "shards": [{k: v for k, v in s.items() if k != "sha256"} for s in manifest["shards"]]}

    assert list(ours) == list(theirs)  # the same keys in the same order
    assert without_hashes(ours) == without_hashes(theirs)
    assert [s["sha256"] for s in ours["shards"]] != [s["sha256"] for s in theirs["shards"]]


def test_a_file_the_store_would_refuse_stops_the_run_before_any_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit is lowered for the test; the values are random, so they do not compress."""
    values = np.random.default_rng(0).random((len(MONTHS) * CELLS, DRAWS), dtype=np.float32)
    frame = _frame(tmp_path, values=values)
    monkeypatch.setattr(subject, "STORE_REFUSES_FROM_BYTES", 200)
    with pytest.raises(NotPublishable, match="The store refuses a file of 200 bytes or more"):
        _stage(frame, tmp_path)


def test_the_limit_is_the_one_measured_on_the_shelf() -> None:
    """5,242,879 bytes were accepted and 5,242,880 refused (2026-12-19)."""
    assert subject.STORE_REFUSES_FROM_BYTES == 5_242_880


def test_a_file_exactly_at_the_limit_is_refused_and_one_byte_below_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _frame(tmp_path)
    size = _stage(frame, tmp_path).largest
    monkeypatch.setattr(subject, "STORE_REFUSES_FROM_BYTES", size)
    with pytest.raises(NotPublishable):
        _stage(frame, tmp_path)
    monkeypatch.setattr(subject, "STORE_REFUSES_FROM_BYTES", size + 1)
    assert _stage(frame, tmp_path).largest == size


def _rewritten(file_bytes: bytes, **replaced: bytes) -> bytes:
    """The same monthly file with some members replaced (or, given None, left out)."""
    members = {**_members(file_bytes), **replaced}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            if data is not None:
                archive.writestr(name, data)
    return buffer.getvalue()


def _npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _identifiers(time: np.ndarray, unit: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("time.npy", _npy(time))
        archive.writestr("unit.npy", _npy(unit))
    return buffer.getvalue()


def _one_value_off(file_bytes: bytes) -> bytes:
    values = np.load(io.BytesIO(_members(file_bytes)["y_pred.npy"]))
    values[0, 0] += 1.0
    return _rewritten(file_bytes, **{"y_pred.npy": _npy(values)})


def _as_float64(file_bytes: bytes) -> bytes:
    values = np.load(io.BytesIO(_members(file_bytes)["y_pred.npy"]))
    return _rewritten(file_bytes, **{"y_pred.npy": _npy(values.astype(np.float64))})


def _a_row_short(file_bytes: bytes) -> bytes:
    values = np.load(io.BytesIO(_members(file_bytes)["y_pred.npy"]))
    return _rewritten(file_bytes, **{"y_pred.npy": _npy(values[:-1])})


def _own_identifiers(file_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(io.BytesIO(_members(file_bytes)["identifiers.npz"])) as identifiers:
        return np.load(io.BytesIO(identifiers.read("time.npy"))), np.load(io.BytesIO(identifiers.read("unit.npy")))


def _cells_reversed(file_bytes: bytes) -> bytes:
    """The file's own months, untouched, and its cells in another order than its values."""
    time, unit = _own_identifiers(file_bytes)
    return _rewritten(file_bytes, **{"identifiers.npz": _identifiers(time, unit[::-1].copy())})


def _another_month(file_bytes: bytes) -> bytes:
    """The file's own cells, untouched, under a month that is not the frame's."""
    time, unit = _own_identifiers(file_bytes)
    return _rewritten(file_bytes, **{"identifiers.npz": _identifiers(time + 400, unit)})


def _another_header(file_bytes: bytes) -> bytes:
    header = json.loads(_members(file_bytes)["metadata.json"])
    header["provenance"]["reconciled"] = True
    return _rewritten(file_bytes, **{"metadata.json": json.dumps(header).encode()})


def _a_member_missing(file_bytes: bytes) -> bytes:
    return _rewritten(file_bytes, **{"metadata.json": None})


def _a_member_too_many(file_bytes: bytes) -> bytes:
    return _rewritten(file_bytes, **{"extra.txt": b"not part of a monthly file"})


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (_one_value_off, "values read back differ"),
        (_as_float64, "read back as float64"),
        (_a_row_short, "read back as float32"),
        (_cells_reversed, "identifiers read back differ"),
        (_another_month, "identifiers read back differ"),
        (_another_header, "header read back differs"),
        (_a_member_missing, "not exactly"),
        (_a_member_too_many, "not exactly"),
    ],
)
def test_a_file_that_does_not_read_back_as_its_frame_is_not_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt, message: str
) -> None:
    """Each way a written file could differ from the frame it came from is refused."""
    frame = _frame(tmp_path)
    real = subject.monthly_file_bytes
    monkeypatch.setattr(subject, "monthly_file_bytes", lambda *arguments: corrupt(real(*arguments)))
    with pytest.raises(NotPublishable, match=message):
        _stage(frame, tmp_path)


def test_the_hash_and_the_checks_are_taken_from_the_file_that_is_uploaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the file on disk differed from the bytes in memory, the file on disk is what is judged."""
    frame = _frame(tmp_path)
    real_write = Path.write_bytes

    def write_something_else(self: Path, data: bytes) -> int:
        if self.name.endswith(".tap.zip"):
            return real_write(self, _one_value_off(data))
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", write_something_else)
    with pytest.raises(NotPublishable, match="values read back differ"):
        _stage(frame, tmp_path)


def _stored_not_deflated(file_bytes: bytes) -> bytes:
    """The same members in an uncompressed zip: other bytes, a larger file, the same content."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, data in _members(file_bytes).items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _write_the_monthly_files_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    """From here on, what lands on disk for a monthly file is NOT the bytes it was handed."""
    real_write = Path.write_bytes

    def write(self: Path, data: bytes) -> int:
        return real_write(self, _stored_not_deflated(data) if self.name.endswith(".tap.zip") else data)

    monkeypatch.setattr(Path, "write_bytes", write)


def test_the_hash_and_the_size_recorded_are_the_file_on_disks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The file on disk differs from the bytes in memory but holds the same content.

    It reads back equal, so staging succeeds. The manifest's hash must then be the hash of the
    file that will be uploaded, or the reader refuses every month of the run.
    """
    frame = _frame(tmp_path)
    in_memory = {file.name: (file.sha256, file.size) for file in _stage(frame, tmp_path).files}
    _write_the_monthly_files_stored(monkeypatch)
    staged = _stage(frame, tmp_path)
    for file in staged.files:
        on_disk = file.path.read_bytes()
        assert file.sha256 == hashlib.sha256(on_disk).hexdigest() != in_memory[file.name][0]
        assert file.size == len(on_disk) > in_memory[file.name][1]
    manifest = upload_target(_Store(), staged)
    assert [entry["sha256"] for entry in manifest["shards"]] == [
        hashlib.sha256(file.path.read_bytes()).hexdigest() for file in staged.files
    ]


def test_the_size_limit_is_applied_to_the_file_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In memory the file is below the limit; the file on disk is not. The file on disk is refused."""
    frame = _frame(tmp_path)
    deflated = _stage(frame, tmp_path).largest
    monkeypatch.setattr(subject, "STORE_REFUSES_FROM_BYTES", deflated + 1)
    assert _stage(frame, tmp_path).largest == deflated  # the control: as written, it fits
    _write_the_monthly_files_stored(monkeypatch)
    with pytest.raises(NotPublishable, match="The store refuses a file of"):
        _stage(frame, tmp_path)


def test_months_with_differing_cell_counts_are_refused(tmp_path: Path) -> None:
    directory = tmp_path / "pool" / "lr_sb_best"
    directory.mkdir(parents=True)
    np.save(directory / "y_pred.npy", np.zeros((5, DRAWS), dtype=np.float32))
    np.savez(directory / "identifiers.npz", time=np.array([563, 563, 563, 564, 564], dtype=np.int64),
             unit=np.array([1, 2, 3, 1, 2], dtype=np.int64))
    with pytest.raises(NotPublishable, match="differing cell counts"):
        _stage(load_pf(directory, level="pgm", mmap=True), tmp_path)


def test_one_refused_monthly_file_stops_the_uploads_and_withholds_the_manifest(tmp_path: Path) -> None:
    """The store refuses the second file ONLY and would accept everything after it.

    If the refusal were ignored, the third file and the manifest would follow, and the run
    would be committed with a month missing.
    """
    staged = _stage(_frame(tmp_path), tmp_path)
    store = _Store(refuse=(1,))
    with pytest.raises(RuntimeError, match="The manifest is withheld"):
        upload_target(store, staged)
    assert [upload["type"] for upload in store.uploads] == [library.SHARD_TYPE]
    assert store.attempts == 2  # nothing was tried after the refusal


def test_a_refused_manifest_is_an_error(tmp_path: Path) -> None:
    """All three monthly files are accepted and the manifest alone is refused: not a success."""
    staged = _stage(_frame(tmp_path), tmp_path)
    store = _Store(refuse=(3,))
    with pytest.raises(RuntimeError, match="manifest.json"):
        upload_target(store, staged)
    assert [upload["type"] for upload in store.uploads] == [library.SHARD_TYPE] * 3


def test_a_store_answer_that_does_not_say_success_is_a_refusal(tmp_path: Path) -> None:
    staged = _stage(_frame(tmp_path), tmp_path)
    store = _Store(result_without_success=True)
    with pytest.raises(RuntimeError, match="did not accept"):
        upload_target(store, staged)
    assert store.attempts == 1


def test_every_file_of_a_target_and_its_manifest_carry_one_generation_time(tmp_path: Path) -> None:
    """When no time is handed in, one is taken once, not once per file."""
    import itertools

    ticks = itertools.count()

    class _Clock:
        @staticmethod
        def now(zone):
            import datetime as real

            return real.datetime(2026, 12, 19, 16, 0, next(ticks), tzinfo=zone)

    original = subject.datetime
    subject.datetime = _Clock
    try:
        staged = _stage(_frame(tmp_path), tmp_path, generated_at=None)
    finally:
        subject.datetime = original
    stamps = {read_back(file.path.read_bytes())[3]["generated_at"] for file in staged.files}
    assert stamps == {staged.generated_at} == {"2026-12-19T16:00:00+00:00"}
    assert upload_target(_Store(), staged)["generated_at"] == staged.generated_at


def test_a_frame_holding_a_missing_value_is_staged_as_it_is(tmp_path: Path) -> None:
    """A NaN reads back as a NaN. Whether a forecast may hold one is not this module's rule."""
    values = np.arange(len(MONTHS) * CELLS * DRAWS, dtype=np.float32).reshape(-1, DRAWS)
    values[2, 1] = np.nan
    staged = _stage(_frame(tmp_path, values=values), tmp_path)
    read = np.concatenate([read_back(file.path.read_bytes())[0] for file in staged.files])
    assert np.array_equal(read, values, equal_nan=True) and np.isnan(read[2, 1])


def test_an_internal_target_with_no_wire_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No wire-name mapping"):
        _stage(_frame(tmp_path), tmp_path, internal_target="by_sb_best")
