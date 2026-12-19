"""Guards for `tools/shelf/publish_pooled_forecast.py`.

The script's job is to put an already-pooled, already-reconciled forecast on the
`production_forecasts` shelf — an **irreversible, outward-facing** write whose
`reconciled=True` flag reaches a UN partner through `deliveries/un_crafd.py`'s
`REQUIRE.reconciled`.

So these tests are about the refusals, not the happy path. Each one corresponds to a way the
script could put a wrong forecast on that shelf, and each has a prior in the register:

| refusal | prior |
|---|---|
| no `RECONCILIATION_RESIDUAL` at all | ADR-025 — absence is not a pass |
| a residual that says PARTIALLY | **C-192** (Tier 1), **C-145** |
| a pool missing a target | the `POOLABLE` gate in `pod_run_chrome_box.sh`, one hop later |
| a directory name the run_id cannot be derived from | `source_selection` fails loud *after* upload |

⭐ **None of these tests can publish anything.** They exercise the guards, which all run before
any credential is read and before any store is constructed — the script imports
`PredictionStoreConfig` only inside the `--publish` branch. A test that reached the upload path
would need the nine shelf variables, and this file never sets them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import tools.shelf.publish_pooled_forecast as tool  # noqa: E402
from tools.shelf.publish_pooled_forecast import (  # noqa: E402
    POOL_DIR,
    REQUIRED,
    TARGETS,
    Refuse,
    load_platform_environment,
    main,
    refuse_a_partial_pool,
    refuse_a_version_the_pool_was_not_built_with,
    refuse_unless_the_residual_says_fully,
    run_identity,
    what_the_ensemble_declares,
)

FULLY = "=== RECONCILIATION RESIDUAL ===\n\n✅ FULLY RECONCILED. Every country's mass is on the grid.\n"
PARTIAL = "=== RECONCILIATION RESIDUAL ===\n\n⚠️  UP TO 7.321% OF THE COUNTRY FORECAST'S FATALITIES ARE NOT ON THE\n   GRID.\n"
GARBAGE = "truncated\n"


def _pool(tmp_path: Path, *, targets=TARGETS, rows=4, draws=3, name="predictions_forecasting_20261102_120000") -> Path:
    """A minimally valid pool: one directory per target, each with the two arrays.

    Tiny on purpose — the guards under test read directory structure and one text file, never
    the array contents, so a 4-row frame exercises them exactly as a 2,330,712-row one does.
    """
    pool = tmp_path / "parquet" / name
    for target in targets:
        d = pool / target
        d.mkdir(parents=True)
        np.save(d / "y_pred.npy", np.arange(rows * draws, dtype=np.float32).reshape(rows, draws))
        np.savez(
            d / "identifiers.npz",
            time=np.arange(rows, dtype=np.int64),
            unit=np.arange(rows, dtype=np.int64),
        )
    return pool


def _ensemble(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    meta: str,
    hyperparameters: str = '{"expected_models": 1, "expected_samples_per_model": 3}',
) -> None:
    """A stand-in `ensembles/<name>/configs/` the tool reads instead of the repository's.

    `meta` and `hyperparameters` are the dictionary literals the two files return, written out
    as source, because the tool loads the files by path and calls their functions — the same
    thing it does to the real ones.
    """
    configs = tmp_path / "ensembles" / name / "configs"
    configs.mkdir(parents=True)
    (configs / "config_meta.py").write_text(f"def get_meta_config():\n    return {meta}\n")
    (configs / "config_hyperparameters.py").write_text(f"def get_hp_config():\n    return {hyperparameters}\n")
    monkeypatch.setattr(tool, "ENSEMBLES", tmp_path / "ensembles")


# --------------------------------------------------------------------------------------
# The guard that is about truth rather than shape
# --------------------------------------------------------------------------------------


def test_a_missing_residual_refuses_rather_than_assuming_reconciled(tmp_path: Path) -> None:
    """⛔ Absence is not a pass (ADR-025).

    ⚠️ Not hypothetical: the retained 2026-10-30 `chrome_box` delivery carries `STATUS: OK`,
    a MANIFEST, and **no** `RECONCILIATION_RESIDUAL` — because it predates the residual check.
    That is the delivery which was short by 4.023% / 7.321% / 2.943%. Run against it, the
    script refuses here, which is the behaviour this test exists to keep.
    """
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="Absence is not a pass"):
        refuse_unless_the_residual_says_fully(pool)


def test_a_partially_reconciled_residual_refuses(tmp_path: Path) -> None:
    """C-192 at Tier 1: the run reports OK and the mass is not on the grid."""
    pool = _pool(tmp_path)
    (pool.parent.parent / "RECONCILIATION_RESIDUAL").write_text(PARTIAL)
    with pytest.raises(Refuse, match="PARTIALLY"):
        refuse_unless_the_residual_says_fully(pool)


def test_an_unreadable_residual_refuses_and_says_so(tmp_path: Path) -> None:
    """A residual whose format changed is UNREADABLE, which is neither verdict.

    It must not fall through to either — the whole point of ADR-025's third verdict.
    """
    pool = _pool(tmp_path)
    (pool.parent.parent / "RECONCILIATION_RESIDUAL").write_text(GARBAGE)
    with pytest.raises(Refuse, match="UNREADABLE"):
        refuse_unless_the_residual_says_fully(pool)


def test_a_fully_reconciled_residual_is_accepted_and_its_path_returned(tmp_path: Path) -> None:
    """The one accepting case, and it returns WHICH file it read.

    Returning the path rather than a bool is deliberate: the script prints it, so the operator
    sees which file the verdict came from rather than taking "checked" on trust (C-191).
    """
    pool = _pool(tmp_path)
    expected = pool.parent.parent / "RECONCILIATION_RESIDUAL"
    expected.write_text(FULLY)
    assert refuse_unless_the_residual_says_fully(pool) == expected


def test_the_residual_is_found_beside_parquet_not_only_inside_the_pool(tmp_path: Path) -> None:
    """⛔ Where the pod actually puts it.

    `pod_run_chrome_box.sh` writes `RECONCILIATION_RESIDUAL` into `$OUT`, beside `parquet/`,
    while the pool is `$OUT/parquet/predictions_forecasting_<ts>/`. A guard that looked only
    inside the pool would never find it and would refuse every real delivery — so the search
    walks upward, and this pins that it does.
    """
    pool = _pool(tmp_path)
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)  # two levels above the pool
    assert refuse_unless_the_residual_says_fully(pool).parent == tmp_path


# --------------------------------------------------------------------------------------
# Shape guards
# --------------------------------------------------------------------------------------


def test_a_pool_missing_a_target_refuses(tmp_path: Path) -> None:
    """All three or none — a short run on the shelf reports success.

    The mirror of `pod_run_chrome_box.sh`'s `POOLABLE` gate, which refuses to pool 7 members
    of 8 because nothing downstream notices. This is that gate one hop later: nothing
    downstream notices a manifest naming two streams where `REQUIRE.targets` declares three.
    """
    pool = _pool(tmp_path, targets=("lr_sb_best", "lr_os_best"))
    with pytest.raises(Refuse, match="lr_ns_best"):
        refuse_a_partial_pool(pool, TARGETS)


def test_a_target_directory_missing_its_identifiers_refuses(tmp_path: Path) -> None:
    """Both arrays, not just `y_pred.npy`.

    `load_pf` needs `identifiers.npz` to build the `SpatioTemporalIndex`; a directory holding
    only the values would pass a `is_dir()` check and fail at load — after the other targets
    may already have been published, had the loads not all been hoisted first.
    """
    pool = _pool(tmp_path)
    (pool / "lr_ns_best" / "identifiers.npz").unlink()
    with pytest.raises(Refuse, match="lr_ns_best"):
        refuse_a_partial_pool(pool, TARGETS)


def test_the_run_id_is_derived_from_the_directory_name(tmp_path: Path) -> None:
    """The shape `prediction_frame_ensemble.py:781` produces, reproduced exactly.

    `f"{name}_{run_type}_{timestamp}"`. views-postprocessing's `source_selection` matches on
    it and the wire's staging directory is named after it, so a divergent id fails loud there
    — after an irreversible upload.
    """
    pool = _pool(tmp_path, name="predictions_forecasting_20261102_143000")
    assert run_identity(pool, "chrome_box") == ("chrome_box_forecasting_20261102_143000", "forecasting")


@pytest.mark.parametrize(
    "bad",
    ["parquet", "pod_delivery_20261102", "predictions_forecasting", "predictions_forecasting_2026"],
)
def test_a_directory_the_run_id_cannot_be_derived_from_refuses(tmp_path: Path, bad: str) -> None:
    """⛔ Including `pod_delivery_*`, which is what an operator is most likely to point at.

    The rsync target in the guide is `pod_delivery_<date>/`; the pool is the
    `predictions_forecasting_<ts>/` directory *inside* it. Pointing `--pool` at the wrong one
    is the obvious mistake, and it must not produce a run_id built from a date that is not the
    run's timestamp.
    """
    pool = _pool(tmp_path, name=bad)
    with pytest.raises(Refuse, match="not a pool directory name"):
        run_identity(pool, "chrome_box")


def test_the_pool_pattern_requires_a_full_timestamp() -> None:
    """Read the regex rather than infer it — the run identity depends on both groups."""
    m = POOL_DIR.match("predictions_calibration_20261102_143000")
    assert m is not None and m["run_type"] == "calibration" and m["ts"] == "20261102_143000"
    assert POOL_DIR.match("predictions_forecasting_20261102") is None


# --------------------------------------------------------------------------------------
# The default must not publish
# --------------------------------------------------------------------------------------


def test_the_default_run_publishes_nothing_and_constructs_no_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """⛔ `--publish` is opt-in, and the dry path must not touch a credential.

    Enforced by poisoning the import: if the default path reaches
    `PredictionStoreConfig.from_environment()`, this fails. That is stronger than asserting on
    the printed text, because the text could say DRY RUN while a store had already been built.
    """
    pool = _pool(tmp_path)
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    _ensemble(tmp_path, monkeypatch, "chrome_box", meta='{"reconciliation": "pgm_cm"}')

    import views_pipeline_core.configs.prediction_store as ps

    def explode() -> None:
        raise AssertionError("the dry path read a credential")

    monkeypatch.setattr(ps.PredictionStoreConfig, "from_environment", staticmethod(explode))

    assert main(["--pool", str(pool)]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "nothing was sent" in out
    assert "chrome_box_forecasting_20261102_120000" in out


def test_targets_disagreeing_on_the_draw_count_refuse(tmp_path: Path) -> None:
    """One target not from this run would put an unpoolable set on the shelf.

    Checked after loading all three and before publishing any — the loads are hoisted for
    exactly this reason, so a disagreement is caught while the shelf is still untouched.
    """
    pool = _pool(tmp_path)
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    d = pool / "lr_os_best"
    np.save(d / "y_pred.npy", np.zeros((4, 7), dtype=np.float32))  # 7 draws, not 3
    with pytest.raises(Refuse, match="disagree on the draw count"):
        main(["--pool", str(pool)])


# --------------------------------------------------------------------------------------
# ⛔ THE WIRING. The tests above prove the guards WORK; these prove main() CALLS them.
#
# Added after a mutation pass caught the gap: deleting
# `refuse_unless_the_residual_says_fully(pool)` and `refuse_a_partial_pool(pool, TARGETS)`
# from `main()` left all fifteen tests green, because every refusal was exercised as a unit
# and the only tests reaching `main()` were ones set up to pass. A guard that exists and is
# not called is not a guard, and the unit tests could not see the difference.
#
# This is the same defect as C-182 one level up: the subject set was right and the unit of
# attribution was wrong. The audit question that finds it — "if exactly one call were
# dropped, which test fails?" — had no answer. Now each of these is that answer.
# --------------------------------------------------------------------------------------


def test_main_refuses_a_pool_whose_residual_is_missing(tmp_path: Path) -> None:
    """Through main(), not the helper — pins that main() calls the residual guard."""
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="Absence is not a pass"):
        main(["--pool", str(pool)])


def test_main_refuses_a_pool_whose_residual_says_partially(tmp_path: Path) -> None:
    """Through main() — the C-192 case, wired."""
    pool = _pool(tmp_path)
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(PARTIAL)
    with pytest.raises(Refuse, match="PARTIALLY"):
        main(["--pool", str(pool)])


def test_main_refuses_a_partial_pool(tmp_path: Path) -> None:
    """Through main() — pins that main() calls the partial-pool guard.

    ⚠️ The residual is FULLY here on purpose. If main() stopped calling
    `refuse_a_partial_pool`, the missing target would instead surface as a `load_pf`
    FileNotFoundError, which is a different exception and a worse message — so this asserts
    on `Refuse` and the target's name, not merely that something raised.
    """
    pool = _pool(tmp_path, targets=("lr_sb_best", "lr_os_best"))
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    with pytest.raises(Refuse, match="lr_ns_best"):
        main(["--pool", str(pool)])


def test_main_refuses_a_directory_the_run_id_cannot_come_from(tmp_path: Path) -> None:
    """Through main() — pins the run_identity call, with everything else valid."""
    pool = _pool(tmp_path, name="pod_delivery_20261102")
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    with pytest.raises(Refuse, match="not a pool directory name"):
        main(["--pool", str(pool)])


def test_main_checks_the_pool_before_reading_anything_expensive(tmp_path: Path) -> None:
    """Order matters: the refusals must precede the loads.

    A guard that runs after `load_pf` has mmapped three 27 GiB arrays still refuses, but it
    refuses minutes later and after touching the data. `main()` resolves the run identity and
    both refusals before it imports `load_pf` at all, and the cheapest way to pin that is to
    make the load impossible: the target directories hold no arrays, so if any load were
    attempted first this would raise something other than `Refuse`.
    """
    pool = tmp_path / "parquet" / "predictions_forecasting_20261102_120000"
    for target in TARGETS:
        (pool / target).mkdir(parents=True)  # directories, no arrays
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    with pytest.raises(Refuse, match="no y_pred.npy"):
        main(["--pool", str(pool)])



# ─────────────────────────────────────────────────────────────────────────────────────────
# The pool comes from argv, and the entry point loads its own environment (#767).
#
# These guard the two things that made this script unusable alone, and whose workaround was
# a dated one-shot wrapper per run with the pool path typed inside it.
# ─────────────────────────────────────────────────────────────────────────────────────────

import importlib.metadata as _md  # noqa: E402
import os  # noqa: E402


def _installed_pipeline_core() -> str:
    return _md.version("views-pipeline-core")


def test_a_pool_whose_manifest_names_another_pipeline_core_refuses(tmp_path: Path) -> None:
    """The publisher stamps its OWN version into every shard, so a mismatch is a provenance
    lie a partner cannot detect. Refusing is the only honest option."""
    pool = _pool(tmp_path)
    (tmp_path / "MANIFEST").write_text("pipeline_core: 0.0.1 (floor 0.0.1)\n")
    with pytest.raises(Refuse) as refusal:
        refuse_a_version_the_pool_was_not_built_with(pool, allow_mismatch=False)
    message = refusal.value.args[0]
    assert "0.0.1" in message, "the refusal must name the version that built the pool"
    assert _installed_pipeline_core() in message, "and the one that would be stamped"


def test_the_version_mismatch_can_be_overridden_but_stamps_the_running_version(tmp_path: Path) -> None:
    """--allow-version-mismatch proceeds, and returns what will actually be written — not what
    the pool was built with. A flag that silently reported the pool's version would make the
    override worse than no guard."""
    pool = _pool(tmp_path)
    (tmp_path / "MANIFEST").write_text("pipeline_core: 0.0.1 (floor 0.0.1)\n")
    assert refuse_a_version_the_pool_was_not_built_with(
        pool, allow_mismatch=True
    ) == _installed_pipeline_core()


def test_a_matching_manifest_version_is_accepted(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    (tmp_path / "MANIFEST").write_text(
        f"pipeline_core: {_installed_pipeline_core()} (floor 3.4.0)\n"
    )
    assert refuse_a_version_the_pool_was_not_built_with(
        pool, allow_mismatch=False
    ) == _installed_pipeline_core()


def test_an_absent_manifest_does_not_refuse_but_is_not_silent(tmp_path: Path, capsys) -> None:
    """⚠️ A deliberate asymmetry from the residual guard, where absence IS a refusal (ADR-025).

    The residual carries the delivery's central claim, so it cannot be absent. The version is
    provenance: valuable, but refusing on its absence would block publishing any pool produced
    before the MANIFEST carried the line. So it warns — and the warning must be visible, or
    this becomes a silent unverified stamp.
    """
    pool = _pool(tmp_path)
    assert refuse_a_version_the_pool_was_not_built_with(
        pool, allow_mismatch=False
    ) == _installed_pipeline_core()
    printed = capsys.readouterr().out
    assert "unverified" in printed, "an unknown producing version must be stated, not skipped"


def test_the_manifest_version_is_read_from_beside_parquet_not_only_inside_the_pool(tmp_path: Path) -> None:
    """Same upward search as the residual, because the pod writes both beside `parquet/`."""
    pool = _pool(tmp_path)
    (tmp_path / "MANIFEST").write_text("pipeline_core: 0.0.1 (floor 0.0.1)\n")
    with pytest.raises(Refuse):
        refuse_a_version_the_pool_was_not_built_with(pool, allow_mismatch=False)


def test_an_already_exported_value_is_never_overwritten_from_a_file(tmp_path: Path, monkeypatch) -> None:
    """⛔ The C-177 defect in miniature: during a rotation the environment holds the NEW key and
    the file holds the old one, so a loader that prefers the file silently un-rotates it. This
    is the same defect #755 fixed in platform_env.sh and it must not be reintroduced here.
    """
    monkeypatch.setenv("APPWRITE_DATASTORE_API_KEY", "shell-CURRENT-rotated-key")
    load_platform_environment(tmp_path / "no-such-registry.toml")
    assert os.environ["APPWRITE_DATASTORE_API_KEY"] == "shell-CURRENT-rotated-key"


def test_a_missing_registry_is_not_fatal_on_its_own(tmp_path: Path) -> None:
    """An operator who exports the nine by hand must not be blocked by an absent registry. The
    refusal belongs to the REQUIRED check, which names what is actually missing."""
    loaded, secret = load_platform_environment(tmp_path / "no-such-registry.toml")
    assert loaded == 0


def test_publishing_with_the_environment_incomplete_refuses_and_names_every_absence(tmp_path: Path, monkeypatch) -> None:
    """The failure this replaces: a missing coordinate surfacing AFTER a ~27 GiB load. It must
    fire before any frame is read, and name all of them rather than the first.
    """
    pool = _pool(tmp_path)
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    for name in REQUIRED:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(Refuse) as refusal:
        main([
            "--pool", str(pool), "--publish", "--no-env-load",
            "--registry", str(tmp_path / "absent.toml"),
        ])
    message = refusal.value.args[0]
    for name in REQUIRED:
        assert name in message, f"{name} is required but the refusal does not name it"


def test_all_nine_required_names_are_the_ones_the_store_asks_for() -> None:
    """A hand-typed roster goes stale the day the store adds a coordinate. It is pinned here so
    the staleness is a test failure rather than a publish failure (the ADR-025 shape).
    """
    assert len(REQUIRED) == 9
    assert REQUIRED[:3] == (
        "APPWRITE_ENDPOINT",
        "APPWRITE_DATASTORE_PROJECT_ID",
        "APPWRITE_DATASTORE_API_KEY",
    )
    assert all(name.startswith("APPWRITE_") for name in REQUIRED)


# --------------------------------------------------------------------------------------
# Reconciled or not is read from the ensemble, never chosen here (views-models#816).
#
# `rusty_bucket`, the FAO ensemble, declares no reconciliation. Before #816 this tool passed
# `reconciled=True` for every pool. The claim reaches a UN partner in every shard header, so
# these tests look at the value handed to the publisher, not at what the tool prints.
# --------------------------------------------------------------------------------------


def test_the_two_published_ensembles_declare_what_this_tool_reads() -> None:
    """Read from the repository's own files: the real subjects, not stand-ins.

    If `rusty_bucket` ever declares a reconciliation, or `chrome_box` stops, the flag this tool
    publishes changes with it. This pins what it is today, so that change is seen.
    """
    assert what_the_ensemble_declares("chrome_box") == ("pgm_cm", 1024)
    assert what_the_ensemble_declares("rusty_bucket") == (None, 128)


class _RecordingStore:
    """Stands where `DatastoreModule` stands: it keeps what `upload_data` is handed."""

    def __init__(self) -> None:
        self.uploads: list[dict] = []

    def upload_data(self, *, file, filename, loa, name, type, targets, category, description):
        import types

        self.uploads.append(
            {"name": name, "type": type, "targets": targets, "loa": loa, "category": category,
             "bytes": Path(file).read_bytes()}
        )
        return types.SimpleNamespace(success=True, data={"file_id": f"id-{len(self.uploads)}"})


def _publish_with_a_recording_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ensemble: str) -> list[dict]:
    """Run `main(--publish)` to the end against a store that records what it is handed.

    Returns one record per target, read from the FIRST monthly file uploaded for it: what the
    file itself claims (its header) and the first value it carries.
    """
    import types

    import views_pipeline_core.configs.prediction_store as ps
    import views_pipeline_core.managers.ensemble as ensemble_package

    from tools.shelf.compressed_shelf_files import read_back

    # The real `views_pipeline_core.modules.datastore` imports the Appwrite client, an optional
    # extra that CI does not install. `main` imports `DatastoreModule` from that module by
    # name at the point of use, so a stand-in module is put in its place for the test.
    store = _RecordingStore()
    datastore = types.ModuleType("views_pipeline_core.modules.datastore")
    datastore.DatastoreModule = lambda **keywords: store
    monkeypatch.setitem(sys.modules, "views_pipeline_core.modules.datastore", datastore)

    class _Config:
        def to_appwrite_config(self, path_manager):
            return object()

    path_managers: list[dict] = []

    def path_manager(**keywords):
        path_managers.append(keywords)
        return object()

    monkeypatch.setattr(ps.PredictionStoreConfig, "from_environment", staticmethod(lambda: _Config()))
    monkeypatch.setattr(ensemble_package, "EnsemblePathManager", path_manager)
    for name in REQUIRED:
        monkeypatch.setenv(name, "set-for-the-test")

    pool = _pool(tmp_path)
    # Each target's array starts with its own position, so a frame published under another
    # target's name is seen: the three arrays `_pool` writes are otherwise identical.
    for position, target in enumerate(TARGETS):
        values = np.load(pool / target / "y_pred.npy")
        values[0, 0] = 100.0 + position
        np.save(pool / target / "y_pred.npy", values)
    assert main(["--pool", str(pool), "--ensemble", ensemble, "--publish", "--no-env-load"]) == 0
    assert path_managers == [{"ensemble_name_or_path": ensemble, "validate": False}]

    # 4 monthly files then 1 manifest per target, in TARGETS order: the manifest is last.
    kinds = [upload["type"] for upload in store.uploads]
    assert kinds == (["sampled_forecast_shard"] * 4 + ["sampled_forecast_manifest"]) * 3
    records = []
    for position, target in enumerate(TARGETS):
        first = store.uploads[position * 5]
        values, _time, _unit, header = read_back(first["bytes"])
        records.append(
            {
                "internal_target": target,
                "wire_target": header["target"],
                "document_targets": first["targets"],
                "reconciled": header["provenance"]["reconciled"],
                "ensemble_name": header["provenance"]["ensemble"],
                "run_id": header["run_id"],
                "first_value": float(values[0, 0]),
            }
        )
    assert [record["first_value"] for record in records] == [100.0, 101.0, 102.0]
    assert [record["wire_target"] for record in records] == ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
    assert [record["document_targets"] for record in records] == [["lr_ged_sb"], ["lr_ged_ns"], ["lr_ged_os"]]
    return records


def test_an_ensemble_that_declares_no_reconciliation_is_published_as_not_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FAO case. No residual file exists, and none is asked for."""
    _ensemble(tmp_path, monkeypatch, "rusty_bucket", meta='{"reconciliation": None}')
    calls = _publish_with_a_recording_store(tmp_path, monkeypatch, "rusty_bucket")
    assert [call["internal_target"] for call in calls] == list(TARGETS)
    assert [call["reconciled"] for call in calls] == [False, False, False]
    assert {call["ensemble_name"] for call in calls} == {"rusty_bucket"}
    assert {call["run_id"] for call in calls} == {"rusty_bucket_forecasting_20261102_120000"}


def test_an_ensemble_that_declares_a_reconciliation_is_published_as_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CRAF'd case, unchanged: the residual says FULLY and the flag is True."""
    _ensemble(tmp_path, monkeypatch, "chrome_box", meta='{"reconciliation": "pgm_cm"}')
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    calls = _publish_with_a_recording_store(tmp_path, monkeypatch, "chrome_box")
    assert [call["reconciled"] for call in calls] == [True, True, True]


def test_an_ensemble_that_declares_a_reconciliation_cannot_skip_the_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stand-in that reconciles, and no residual file: the guard still fires through main().

    Its method is `pgm_cm_point`, the other name in use, so a tool that knew only `pgm_cm`
    would publish it as unreconciled.
    """
    _ensemble(tmp_path, monkeypatch, "some_reconciled", meta='{"reconciliation": "pgm_cm_point"}')
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="Absence is not a pass"):
        main(["--pool", str(pool), "--ensemble", "some_reconciled"])


def test_the_dry_run_of_an_unreconciled_ensemble_says_what_it_would_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The stand-in is deliberately not called `rusty_bucket`: the claim comes from what the
    ensemble declares, not from which ensemble it is."""
    _ensemble(tmp_path, monkeypatch, "plain_pool", meta='{"reconciliation": None}')
    pool = _pool(tmp_path)
    assert main(["--pool", str(pool), "--ensemble", "plain_pool"]) == 0
    out = capsys.readouterr().out
    assert "reconciled=False" in out
    assert "plain_pool_forecasting_20261102_120000" in out
    assert "DRY RUN" in out


def test_publishing_a_reconciling_ensemble_without_its_residual_refuses_before_any_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `--publish`, where it matters: the residual guard is not a dry-run-only check."""
    _ensemble(tmp_path, monkeypatch, "chrome_box", meta='{"reconciliation": "pgm_cm"}')
    for name in REQUIRED:
        monkeypatch.setenv(name, "set-for-the-test")
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="Absence is not a pass"):
        main(["--pool", str(pool), "--ensemble", "chrome_box", "--publish", "--no-env-load"])


def test_a_meta_file_without_the_reconciliation_key_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absent is not None. Reading it as None would publish a reconciling ensemble as
    unreconciled and skip the residual guard."""
    _ensemble(tmp_path, monkeypatch, "silent", meta='{"level": "pgm"}')
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="no `reconciliation` key"):
        main(["--pool", str(pool), "--ensemble", "silent"])


@pytest.mark.parametrize("value", ["False", "True", "''", "' '", "0", "['pgm_cm']"])
def test_a_reconciliation_that_is_neither_a_name_nor_none_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """`False`, `''` and `0` are falsy; treating them as "none" would be a guess."""
    _ensemble(tmp_path, monkeypatch, "odd", meta=f'{{"reconciliation": {value}}}')
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="neither a method name nor None"):
        main(["--pool", str(pool), "--ensemble", "odd"])


def test_an_ensemble_this_repository_does_not_have_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensemble(tmp_path, monkeypatch, "rusty_bucket", meta='{"reconciliation": None}')
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="does not exist"):
        main(["--pool", str(pool), "--ensemble", "rusty_buckte"])


def test_an_ensemble_without_its_hyperparameter_file_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensemble(tmp_path, monkeypatch, "half", meta='{"reconciliation": None}')
    (tmp_path / "ensembles" / "half" / "configs" / "config_hyperparameters.py").unlink()
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="config_hyperparameters.py does not exist"):
        main(["--pool", str(pool), "--ensemble", "half"])


@pytest.mark.parametrize("name", ["../ensembles/rusty_bucket", "rusty_bucket/", "a/b", "..", ".", ""])
def test_an_ensemble_given_as_a_path_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The name is stamped into the run_id and its configuration is executed.

    `../ensembles/rusty_bucket` resolves to a real stand-in, so only the name check stops it.
    """
    _ensemble(tmp_path, monkeypatch, "rusty_bucket", meta='{"reconciliation": None}')
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="not the name of a directory under ensembles/"):
        main(["--pool", str(pool), "--ensemble", name])


def test_a_pool_with_another_draw_count_than_the_ensemble_declares_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stand-in declares 2 x 3 = 6 draws; the pool holds 3, as a pool short of a member would."""
    _ensemble(
        tmp_path, monkeypatch, "rusty_bucket", meta='{"reconciliation": None}',
        hyperparameters='{"expected_models": 2, "expected_samples_per_model": 3}',
    )
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="holds 3 draws per row, but 'rusty_bucket' declares 6"):
        main(["--pool", str(pool), "--ensemble", "rusty_bucket"])


@pytest.mark.parametrize("reconciliation", ["None", "'pgm_cm'"])
@pytest.mark.parametrize("pool_draws", [3, 12, 9])
def test_only_the_declared_draw_count_is_accepted_and_nothing_is_uploaded_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reconciliation: str, pool_draws: int
) -> None:
    """Declared: 2 x 3 = 6. Fewer, exactly double, and more-but-not-a-multiple all refuse,
    for a reconciling ensemble as for one that is not, and with `--publish` given.

    The store here would fail the test if it were built: the refusal must come first.
    """
    import views_pipeline_core.configs.prediction_store as ps

    def explode() -> None:
        raise AssertionError("a store was built for a pool of the wrong size")

    monkeypatch.setattr(ps.PredictionStoreConfig, "from_environment", staticmethod(explode))
    for name in REQUIRED:
        monkeypatch.setenv(name, "set-for-the-test")
    _ensemble(
        tmp_path, monkeypatch, "sized", meta=f'{{"reconciliation": {reconciliation}}}',
        hyperparameters='{"expected_models": 2, "expected_samples_per_model": 3}',
    )
    pool = _pool(tmp_path, draws=pool_draws)
    (tmp_path / "RECONCILIATION_RESIDUAL").write_text(FULLY)
    with pytest.raises(Refuse, match=f"holds {pool_draws} draws per row, but 'sized' declares 6"):
        main(["--pool", str(pool), "--ensemble", "sized", "--publish", "--no-env-load"])


@pytest.mark.parametrize(
    "hyperparameters",
    ['{}', '{"expected_models": 8}', '{"expected_models": 8, "expected_samples_per_model": 0}',
     '{"expected_models": True, "expected_samples_per_model": 16}',
     '{"expected_models": "8", "expected_samples_per_model": 16}',
     '{"expected_models": -8, "expected_samples_per_model": -16}',
     '{"expected_models": 8.0, "expected_samples_per_model": 16}'],
)
def test_an_ensemble_that_does_not_declare_its_draw_count_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hyperparameters: str
) -> None:
    _ensemble(tmp_path, monkeypatch, "vague", meta='{"reconciliation": None}', hyperparameters=hyperparameters)
    pool = _pool(tmp_path)
    with pytest.raises(Refuse, match="positive whole numbers"):
        main(["--pool", str(pool), "--ensemble", "vague"])
