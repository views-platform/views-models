#!/usr/bin/env python3
"""Publish an ALREADY-POOLED forecast to the production shelf, as reconciled as its ensemble declares.

WHY THIS EXISTS. `un_crafd` does not read a forecast from local disk — it reads the Appwrite
`production_forecasts` shelf (views-postprocessing `crafd/managers/crafd.py:222` ->
`_build_prod_forecasts_store`). So between a pod run and a CRAF'd wire there is a publish, and
there was no way to do it:

  * `publish_sampled_forecast` has exactly ONE caller in pipeline-core —
    `prediction_frame_ensemble.py:764`, inside `_forecast_ensemble` — so publishing normally
    happens only as part of a forecast run;
  * a forecast run re-pools from the eight members' artifacts, which are 26.7 GiB and
    deliberately left on the pod (`tools/podrun/pod_run_chrome_box.sh:66-70`);
  * publishing needs Appwrite credentials, and RunPod ground rule 5 forbids a publish
    credential on rented hardware.

⇒ The pod has the members and may not hold the credential; this laptop has the credential and
31 GB of RAM against a measured ~64 GiB pooling peak. Neither machine can re-pool-and-publish.
This script does neither: it loads the pool the pod already wrote and publishes it as-is.

⭐ IT INVENTS NOTHING ABOUT THE FORECAST. `load_pf` is pipeline-core's own reader, and the
header, the names and the wire target are pipeline-core's own functions. This file loads the
pool, adds refusals, and hands each target to `compressed_shelf_files`. It does not aggregate,
reconcile, or wrap the store.

THE MONTHLY FILES ARE WRITTEN COMPRESSED (views-models#822). The store refuses a file of 5 MiB
or more, and pipeline-core's `publish_sampled_forecast` writes each month uncompressed (33 MB at
128 draws). `tools/shelf/compressed_shelf_files.py` writes the same three members and the same
header, deflated (about 0.1 MB), reads each file back against its frame, and refuses a file the
store would refuse BEFORE the first upload. The dry run does all of that except the upload.
That module is deleted, and the library's publisher called again, when the library can write a
file the store accepts (views-pipeline-core#656).

⛔ PUBLISHING IS IRREVERSIBLE AND OUTWARD-FACING, so `--publish` is opt-in: the default run
reports what it would do and constructs no store at all. The refusals below are not defensive
programming, they are the four ways this could put a wrong forecast on a shelf a UN partner
reads, and each one has a prior in this repository's register.

USAGE

    # the default: read, check, report. No credential needed, no store constructed.
    python -m tools.shelf.publish_pooled_forecast \\
        --pool ensembles/chrome_box/data/generated/pod_delivery_20261102/parquet/predictions_forecasting_20261102_143000

    # the real thing, after reading the above
    python -m tools.shelf.publish_pooled_forecast --pool <same> --publish

    # the FAO ensemble, which declares no reconciliation: no residual, reconciled=False
    python -m tools.shelf.publish_pooled_forecast --ensemble rusty_bucket \\
        --pool ensembles/rusty_bucket/data/generated/predictions_forecasting_<YYYYMMDD_HHMMSS>

IT LOADS ITS OWN ENVIRONMENT, so it needs no wrapper. The eight non-secret coordinates are
exported from views-appwrite's `coordinate_registry.toml` through that registry's own canonical
reader (`--registry` to point elsewhere, `--no-env-load` to opt out); the one secret,
APPWRITE_DATASTORE_API_KEY, is read from `.env` if it is not already exported. A value already
in the environment is never overwritten from a file — during a rotation the environment is the
fresher of the two.

All nine are reported present-or-absent BEFORE the ~27 GiB load, and `--publish` refuses on a
missing one. `PredictionStoreConfig.from_environment()` is still the authority; this is earlier
and cheaper, not a second implementation.

⛔ It also refuses to publish from an interpreter whose views-pipeline-core differs from the one
the MANIFEST says built the pool, because the publisher stamps its own self-reported version
into every shard's provenance. `--allow-version-mismatch` overrides that, deliberately loudly.

RECONCILED OR NOT IS READ FROM THE ENSEMBLE, NEVER CHOSEN HERE (views-models#816). The first
ensemble published this way, `chrome_box`, reconciles to its country twin, so this script
passed `reconciled=True` and required the residual verdict. `rusty_bucket` (the FAO ensemble)
declares `"reconciliation": None`, and pipeline-core publishes it with
`reconciled=bool(ctx.reconciliation)`, i.e. False (`prediction_frame_ensemble.py`,
`_publish_sampled_forecast`). So the flag is taken from `ensembles/<e>/configs/config_meta.py`:
an ensemble that declares a reconciliation must still show `✅ FULLY RECONCILED`; one that
declares none is published with `reconciled=False` and no residual is looked for. There is no
command-line switch for it, because a switch could put a claim on the shelf that the ensemble
does not make.

The pool's draw count must equal the ensemble's own `expected_models x
expected_samples_per_model` (`config_hyperparameters.py`). That refuses a pool short of a
member, and a `chrome_box` pool (1,024 draws) offered as `rusty_bucket` (128). ⚠️ It does NOT
tell apart two ensembles that declare the same count: `chrome_box` and `chrome_crate` both
declare 1,024. Nothing inside a pool names its ensemble, so for such a pair the operator's
`--ensemble` is taken as given, and the run_id printed by the dry run is the place to see it.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

#: The three regression targets on the wire, in `config_meta.py`'s order. `chrome_box` pools
#: exactly these. `rusty_bucket` pools three `by_*` targets as well; pipeline-core withholds
#: those from the store (they are not in `INTERNAL_TO_WIRE_TARGET`), so they are not published
#: here either. Named rather than globbed: a glob would publish whatever happens to be on
#: disk, and a pool missing a target is exactly the case `_refuse_a_partial_pool` exists to stop.
TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")

#: `prediction_frame_ensemble.py:781` builds the run identity as
#: f"{name}_{run_type}_{timestamp}". The wire's staging directory is named after it and
#: views-postprocessing's `source_selection` matches on it, so it is reproduced exactly rather
#: than invented. The timestamp comes from the pool directory, which is the only place on this
#: machine that still knows it.
REPO = Path(__file__).resolve().parents[2]

#: Where an ensemble's own configuration is read from (`<name>/configs/config_meta.py`).
ENSEMBLES = REPO / "ensembles"

#: The owned registry, read rather than copied (þing-01's read-don't-copy rule). Overridable
#: with --registry for a checkout that does not sit beside views-appwrite.
DEFAULT_REGISTRY = (
    REPO.parent / "views-appwrite" / "docs" / "ADRs" / "platform" / "coordinate_registry.toml"
)

#: The nine `PredictionStoreConfig.from_environment()` requires. Named here so a missing one
#: is reported in seconds rather than as a ConfigurationException after a ~27 GiB load.
REQUIRED = (
    "APPWRITE_ENDPOINT",
    "APPWRITE_DATASTORE_PROJECT_ID",
    "APPWRITE_DATASTORE_API_KEY",
    "APPWRITE_PROD_FORECASTS_BUCKET_ID",
    "APPWRITE_PROD_FORECASTS_BUCKET_NAME",
    "APPWRITE_PROD_FORECASTS_COLLECTION_ID",
    "APPWRITE_PROD_FORECASTS_COLLECTION_NAME",
    "APPWRITE_METADATA_DATABASE_ID",
    "APPWRITE_METADATA_DATABASE_NAME",
)

#: `pipeline_core: 3.4.0 (floor 3.4.0)` in the MANIFEST the pod writes beside the pool.
MANIFEST_PIPELINE_CORE = re.compile(r"^pipeline_core:\s*(?P<version>[0-9][0-9A-Za-z.+-]*)", re.M)


def load_platform_environment(registry: Path) -> tuple[int, Path | None]:
    """Export the nine coordinates this entry point needs, and the one secret.

    ⛔ WHY THIS LIVES HERE NOW. pipeline-core stopped auto-loading a `.env` from the working
    directory (#346, register C-177) — a library reading whatever `.env` its caller stands in
    is what the Appwrite Seam Contract §3 forbids — so the ENTRY POINT must load the
    coordinates. This script had no loader, so calling it directly died with
    `ConfigurationException: Missing required environment variables` on all nine, and the
    workaround was a dated one-shot wrapper per run with the pool path typed inside it
    (`publish_chrome_box_20261102.py`, `publish_chrome_box_20261112.py`).

    Those two files each said the same thing: *"THIRD OCCURRENCE SHOULD PARAMETERISE THIS. The
    only thing that differs between them is POOL — the loader below is generic. A third run
    means the pool belongs in argv, not in a new file."* This is that third run, so the loader
    moved here and `--pool` is the argument it always should have been. The two dated files are
    left alone: they are the record of what was published on those days.

    ⚠️ Does NOT re-implement the check. `PredictionStoreConfig.from_environment()` remains the
    authority and fails loud; this reports earlier and more cheaply.

    An operator who has already exported the nine keeps them: a value present in the
    environment is never overwritten from a file, because the environment is the fresher of
    the two during a rotation and silently replacing it is the C-177 defect in miniature.
    """
    loaded = 0
    if registry.is_file():
        out = subprocess.run(
            [sys.executable, "tools/credentials/registry_to_env.py", str(registry)],
            capture_output=True, text=True, check=True, cwd=REPO,
        ).stdout
        for line in out.splitlines():
            # ⛔ First '=' only. Values contain spaces; a shell `source` of this gets 6 of 9.
            if re.match(r"^[A-Z][A-Z0-9_]*=", line):
                name, value = line.split("=", 1)
                if not os.environ.get(name):
                    os.environ[name] = value.strip().strip('"').strip("'")
                    loaded += 1

    secret_file = REPO / ".env"
    used: Path | None = None
    if secret_file.is_file() and not os.environ.get("APPWRITE_DATASTORE_API_KEY"):
        for line in secret_file.read_text().splitlines():
            if line.strip().startswith("APPWRITE_DATASTORE_API_KEY="):
                name, value = line.split("=", 1)
                os.environ[name.strip()] = value.strip().strip('"').strip("'")
                used = secret_file
    return loaded, used


def refuse_a_version_the_pool_was_not_built_with(pool: Path, allow_mismatch: bool) -> str:
    """⛔ The publisher stamps ITS OWN self-reported version into every shard's provenance.

    So publishing a pool built by pipeline-core 3.4.0 from an interpreter holding 3.6.0 labels
    108 shards with a version that never touched the numbers. That is a provenance lie a
    partner cannot detect, which is the class this repository treats as Tier 1.

    The pod writes `pipeline_core: <version>` into the MANIFEST beside the pool, so the
    producing version is knowable rather than assumed. Searched upward exactly as the residual
    is, because the pod writes both beside `parquet/` rather than inside it.

    ⚠️ The earlier dated wrapper gated on `version.startswith("3.5.")` — a literal typed by
    hand, which goes stale the moment a release lands and says nothing about THIS pool. This
    compares the pool's own record against the running interpreter instead.

    Returns the version that will be stamped. Refuses on a mismatch unless explicitly allowed;
    reports and proceeds when the MANIFEST does not record one, because a missing record is not
    evidence of agreement and the operator should see which version is about to be written.
    """
    import importlib.metadata as md

    try:
        running = md.version("views-pipeline-core")
    except md.PackageNotFoundError:
        raise Refuse(
            "views-pipeline-core is not installed in this interpreter, so there is no version "
            "to stamp into the shards. Run this from the environment that holds it."
        )

    produced = None
    for directory in (pool, *pool.parents[:3]):
        candidate = directory / "MANIFEST"
        if candidate.is_file():
            match = MANIFEST_PIPELINE_CORE.search(candidate.read_text())
            if match:
                produced = match.group("version")
            break

    if produced is None:
        print(f"pipeline-core:  {running}  (stamped into every shard)")
        print("  ⚠️  no `pipeline_core:` line found in a MANIFEST at or above the pool, so the "
              "version that produced it is unknown and this stamp is unverified.")
        return running

    if produced == running or allow_mismatch:
        note = "" if produced == running else "  ⚠️  MISMATCH ALLOWED BY FLAG"
        print(f"pipeline-core:  {running}  (pool built with {produced}){note}")
        return running

    raise Refuse(
        f"⛔ REFUSING: this interpreter holds views-pipeline-core {running}, but the MANIFEST "
        f"beside the pool records that it was built with {produced}. The publisher stamps its "
        f"OWN version into all shards' provenance, so publishing now would label every shard "
        f"{running} when {produced} produced the numbers — a provenance claim a partner cannot "
        f"check.\n"
        f"  Either publish from an environment holding {produced}, or pass "
        f"--allow-version-mismatch if you have established that the difference does not change "
        f"what is written."
    )


POOL_DIR = re.compile(r"^predictions_(?P<run_type>[a-z]+)_(?P<ts>\d{8}_\d{6})$")


class Refuse(SystemExit):
    """Exit non-zero with a message that names what was examined."""

    def __init__(self, message: str) -> None:
        super().__init__(f"!!! publish_pooled_forecast: {message}")


def run_identity(pool: Path, ensemble: str) -> tuple[str, str]:
    """(run_id, run_type) from the pool directory's own name.

    ⛔ Derived, never passed in. `run_id` is the wire identity: views-postprocessing's
    `source_selection` resolves the newest manifest and then requires every declared target to
    carry the same one, so a hand-typed id that disagrees with the shards fails loud there —
    after an irreversible upload. The directory name is the one record of the timestamp that
    survives the rsync.
    """
    m = POOL_DIR.match(pool.name)
    if not m:
        raise Refuse(
            f"{pool.name!r} is not a pool directory name. Expected "
            f"'predictions_<run_type>_<YYYYMMDD_HHMMSS>' — that prefix is a cross-repo "
            f"contract (`model_path.py` matches `predictions_<run_type>`), and the run_id is "
            f"derived from the timestamp in it. Point --pool at the directory that holds the "
            f"per-target subdirectories, not at its parent."
        )
    return f"{ensemble}_{m['run_type']}_{m['ts']}", m["run_type"]


def refuse_a_partial_pool(pool: Path, targets: tuple[str, ...]) -> None:
    """All targets or none.

    A pool short of a target publishes a manifest naming fewer streams than the delivery
    declares, and `deliveries/un_crafd.py`'s `REQUIRE.targets` names all three. The pod's own
    runner guards the mirror of this case — its `POOLABLE` gate refuses to pool 7 members of 8
    because nothing downstream notices a short pool — and this is that gate one hop later.
    """
    missing = [
        t for t in targets
        if not (pool / t / "y_pred.npy").is_file()
        or not (pool / t / "identifiers.npz").is_file()
    ]
    if missing:
        raise Refuse(
            f"these targets have no y_pred.npy + identifiers.npz under {pool}: {missing}. "
            f"Refusing to publish a partial run — a manifest naming fewer streams than "
            f"`REQUIRE.targets` declares is a short delivery that reports success."
        )


def _configuration(ensemble: str, file_name: str, function_name: str) -> dict:
    """One of the ensemble's own configuration dictionaries, loaded from its file by path."""
    if not ensemble or Path(ensemble).name != ensemble or ensemble in (".", ".."):
        raise Refuse(
            f"--ensemble {ensemble!r} is not the name of a directory under ensembles/. It is "
            f"stamped into the run_id and every shard, and its configuration is executed, so "
            f"it must be a plain name, not a path."
        )
    path = ENSEMBLES / ensemble / "configs" / file_name
    if not path.is_file():
        raise Refuse(
            f"{path} does not exist, so nothing says whether {ensemble!r} is reconciled or how "
            f"many draws it pools. Refusing: the name given with --ensemble is stamped into "
            f"every shard, and it must be an ensemble of this repository."
        )
    spec = importlib.util.spec_from_file_location(f"_publish_{ensemble}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)()


def what_the_ensemble_declares(ensemble: str) -> tuple[str | None, int]:
    """(reconciliation, draws) as the ensemble's own configuration files state them.

    `reconciliation` is `config_meta.py`'s value: a method name, or None for an ensemble that
    does not reconcile. `draws` is `expected_models x expected_samples_per_model` from
    `config_hyperparameters.py` (ADR-015).

    ⛔ A missing key refuses. Reading an absent `reconciliation` as "none" would publish a
    reconciling ensemble with `reconciled=False` and skip the residual guard (ADR-025).
    """
    meta = _configuration(ensemble, "config_meta.py", "get_meta_config")
    if "reconciliation" not in meta:
        raise Refuse(
            f"ensembles/{ensemble}/configs/config_meta.py has no `reconciliation` key. Absence "
            f"is not a pass (ADR-025): the ensemble must say which reconciliation it uses, or "
            f"None. Nothing was read as a default."
        )
    reconciliation = meta["reconciliation"]
    if reconciliation is not None and not (isinstance(reconciliation, str) and reconciliation.strip()):
        raise Refuse(
            f"ensembles/{ensemble}/configs/config_meta.py declares reconciliation="
            f"{reconciliation!r}, which is neither a method name nor None."
        )
    hyperparameters = _configuration(ensemble, "config_hyperparameters.py", "get_hp_config")
    counts = [hyperparameters.get(key) for key in ("expected_models", "expected_samples_per_model")]
    if not all(isinstance(count, int) and not isinstance(count, bool) and count > 0 for count in counts):
        raise Refuse(
            f"ensembles/{ensemble}/configs/config_hyperparameters.py must declare "
            f"`expected_models` and `expected_samples_per_model` as positive whole numbers; it "
            f"has {counts}. Without them nothing ties this pool to {ensemble!r}."
        )
    return reconciliation, counts[0] * counts[1]


def refuse_unless_the_residual_says_fully(pool: Path) -> Path:
    """⛔ THE GUARD THAT MATTERS, and the only one that is about truth rather than shape.

    For an ensemble that declares a reconciliation, this script passes `reconciled=True`. It is
    not called for an ensemble that declares none (see `what_the_ensemble_declares`).
    The flag becomes `provenance.reconciled` in every shard
    header and is what `deliveries/un_crafd.py`'s `REQUIRE.reconciled` asserts. It is a claim
    that reaches a UN partner.

    On 2026-10-30 that claim would have been FALSE on a run that reported `STATUS: OK`:
    4.023% / 7.321% / 2.943% of the fatality mass of lr_sb_best / lr_ns_best / lr_os_best was
    never placed on the grid, with `scaling_failures: 0` and nothing in the delivery saying so
    (views-frames#283, register C-192 at Tier 1, C-145 for the field that asserted it).

    So the flag is not taken on trust. It is read from `RECONCILIATION_RESIDUAL`, the file the
    residual check itself wrote, which must carry the `✅ FULLY RECONCILED` verdict — meaning
    unplaced mass 0 for every target and no scaling failure. ⚠️ Deliberately NOT read from the
    MANIFEST (prose that has been wrong in both directions) and NOT recomputed here (a second
    opinion that can disagree with the one the delivery carries).

    Searched upward from the pool, because the pod writes the residual beside `parquet/` rather
    than inside it.
    """
    for directory in (pool, *pool.parents[:3]):
        candidate = directory / "RECONCILIATION_RESIDUAL"
        if candidate.is_file():
            text = candidate.read_text()
            if "✅ FULLY RECONCILED" in text:
                return candidate
            verdict = (
                "PARTIALLY — the residual is non-zero"
                if "UP TO " in text
                else "UNREADABLE — neither verdict line is present"
            )
            raise Refuse(
                f"{candidate} does not say FULLY RECONCILED; it says {verdict}. This script "
                f"publishes with reconciled=True, which `REQUIRE.reconciled` asserts and which "
                f"reaches a UN partner. Refusing (C-192, C-145). Re-run "
                f"`python -m reconciliation.residual --ensemble ensembles/<e>` and fix the "
                f"cause; do not pass this guard by deleting the file."
            )
    raise Refuse(
        f"no RECONCILIATION_RESIDUAL found at or above {pool}. ⛔ Absence is not a pass "
        f"(ADR-025): without it nothing here can establish that reconciled=True is true, and "
        f"that flag is the delivery's central claim. Bring the file home with the pool."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="publish_pooled_forecast",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--pool", required=True, type=Path,
        help="the predictions_<run_type>_<ts>/ directory holding the per-target subdirectories",
    )
    ap.add_argument("--ensemble", default="chrome_box", help="provenance; also the run_id prefix")
    ap.add_argument("--level", default="pgm", help='spatial level ("pgm"/"cm")')
    ap.add_argument(
        "--publish", action="store_true",
        help="actually upload. Without it nothing is sent and no store is constructed.",
    )
    ap.add_argument(
        "--targets", default=None,
        help=(
            "comma-separated subset to publish, for RESUMING after a failed leg. Default: "
            "all three. ⛔ Only use it to resume: see the note in main()."
        ),
    )
    ap.add_argument(
        "--registry", default=DEFAULT_REGISTRY, type=Path,
        help=(
            "views-appwrite's coordinate_registry.toml, READ not copied. Default assumes the "
            "sibling checkout. The nine coordinates are exported from it."
        ),
    )
    ap.add_argument(
        "--no-env-load", action="store_true",
        help=(
            "do not read the registry or .env; use only what is already exported. For an "
            "operator who exports the nine themselves."
        ),
    )
    ap.add_argument(
        "--allow-version-mismatch", action="store_true",
        help=(
            "publish although this interpreter's views-pipeline-core differs from the one the "
            "MANIFEST says built the pool. The version is stamped into every shard."
        ),
    )
    args = ap.parse_args(argv)

    # ⛔ RESUME, NOT SELECTION. The manifest is uploaded LAST per (run, target) and is the
    # commit marker — consumers must ignore unmanifested shards (ADR-013 §3.2) — so a target
    # whose leg died is invisible rather than partial, and re-publishing it is safe. A target
    # that COMMITTED is a different matter: `_upload` has no skip-if-exists, so re-running it
    # re-uploads 36 shards for no reason. Hence resuming names the remaining targets instead
    # of redoing the lot.
    #
    # ⚠️ What this does NOT relax: `refuse_a_partial_pool` below still requires ALL THREE
    # target directories to exist on disk, and the draw-count agreement is still checked
    # across all three. The subset governs what is UPLOADED, never what is verified — a
    # narrowed check is how a short delivery passes (ADR-025).
    selected = TARGETS
    if args.targets:
        selected = tuple(t.strip() for t in args.targets.split(",") if t.strip())
        unknown = [t for t in selected if t not in TARGETS]
        if unknown:
            raise Refuse(f"unknown target(s) {unknown}; known: {list(TARGETS)}")
        if len(set(selected)) != len(selected):
            raise Refuse(f"--targets names a target twice: {list(selected)}. Nothing was sent.")

    pool = args.pool.resolve()
    if not pool.is_dir():
        raise Refuse(f"{pool} is not a directory")

    run_id, run_type = run_identity(pool, args.ensemble)
    refuse_a_partial_pool(pool, TARGETS)
    reconciliation, declared_draws = what_the_ensemble_declares(args.ensemble)
    # ⛔ The one place the claim is decided. An ensemble that reconciles must prove it; one
    # that does not is published saying so. Never a flag, never a default.
    reconciled = reconciliation is not None
    residual = refuse_unless_the_residual_says_fully(pool) if reconciled else None

    print(f"pool:      {pool}")
    print(f"run_id:    {run_id}   (derived from the directory name)")
    print(f"run_type:  {run_type}")
    print(f"level:     {args.level}")
    if reconciled:
        print(f"residual:  {residual}  — ✅ FULLY RECONCILED ({args.ensemble} declares {reconciliation!r})")
    else:
        print(f"residual:  not applicable — {args.ensemble} declares no reconciliation; "
              f"publishing with reconciled=False")

    # ⛔ ORDER IS LOAD-BEARING. Everything above costs nothing and needs no credential. The
    # environment is settled HERE, before `load_pf` reads ~27 GiB, because the failure this
    # prevents is the one pod_run_fao_delivery.sh's author wrote a whole preflight about: a
    # missing coordinate surfacing after the expensive work is already paid for.
    if args.no_env_load:
        print("env:       --no-env-load; using only what is already exported")
    else:
        loaded, secret_file = load_platform_environment(args.registry)
        origin = f"; secret from {secret_file}" if secret_file else ""
        print(f"env:       {loaded} coordinate(s) exported from {args.registry}{origin}")

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing and args.publish:
        raise Refuse(
            f"⛔ {len(missing)} of {len(REQUIRED)} required environment values are absent: "
            f"{missing}\n"
            f"  Nothing was sent. A missing identifier fails the publish exactly as hard as a "
            f"missing secret, so all nine are required.\n"
            f"  The eight coordinates come from the registry; APPWRITE_DATASTORE_API_KEY is a "
            f"secret and is placed by the operator — it is not in the registry and never will "
            f"be."
        )
    if missing:
        print(f"           ⚠️  {len(missing)} absent, which --publish would refuse: {missing}")
    else:
        print(f"           all {len(REQUIRED)} required values present")

    stamped = refuse_a_version_the_pool_was_not_built_with(pool, args.allow_version_mismatch)
    print()

    # ⛔ Load ALL targets before publishing ANY. A load failure after a partial upload leaves
    # the shelf holding a run that can never be completed, and `source_selection` requires
    # every declared target to resolve under one manifest. mmap because the pool is ~27 GiB
    # against 31 GB of RAM; `load_pf` takes the per-target directory, not the run directory.
    from views_pipeline_core.managers.prediction.prediction_frame_io import load_pf

    frames = {}
    for target in TARGETS:
        frame = load_pf(pool / target, level=args.level, mmap=True)
        frames[target] = frame
        rows, draws = frame.values.shape
        print(f"  {target:12s} rows={rows:>10,}  draws={draws:>5,}")

    draw_counts = {f.values.shape[1] for f in frames.values()}
    if len(draw_counts) != 1:
        raise Refuse(
            f"targets disagree on the draw count: {sorted(draw_counts)}. One of them is not "
            f"from this run, and the shelf would carry a run whose streams cannot be pooled."
        )
    draws = draw_counts.pop()
    if draws != declared_draws:
        raise Refuse(
            f"the pool holds {draws:,} draws per row, but {args.ensemble!r} declares "
            f"{declared_draws:,} (expected_models x expected_samples_per_model). This pool is "
            f"not a complete forecast of that ensemble: it is short of a member, holds one "
            f"twice, or belongs to another ensemble. Nothing was sent."
        )
    print(f"\n  all three agree at {draws:,} draws, which is what {args.ensemble} declares")

    # ⛔ Write and check EVERY selected target's files before uploading ANY (views-models#822).
    # The store refuses a file of 5 MiB or more, and the library's publisher writes each month
    # uncompressed (33 MB at 128 draws), so the files are written compressed by
    # `compressed_shelf_files`. A file the store would refuse, or one that does not read back
    # equal to its frame, stops the run here with nothing on the shelf. The dry run does this
    # too: it is the only way to see, before a credential is touched, that the files fit.
    from tools.shelf import compressed_shelf_files

    with tempfile.TemporaryDirectory(prefix="shelf_publish_") as staging:
        staged = {}
        print()
        for target in selected:
            directory = Path(staging) / target
            directory.mkdir()
            try:
                staged[target] = compressed_shelf_files.stage_target(
                    frames[target],
                    directory,
                    ensemble_name=args.ensemble,
                    internal_target=target,
                    run_id=run_id,
                    level=args.level,
                    reconciled=reconciled,
                )
            except compressed_shelf_files.NotPublishable as not_publishable:
                # Every selected target is staged before the first upload, so this is true
                # of the whole invocation, which `stage_target` cannot know.
                raise Refuse(
                    f"{target}: {not_publishable} This run of the tool uploaded nothing."
                ) from not_publishable
            print(f"  {target:12s} {len(staged[target].files)} monthly files written compressed and "
                  f"read back; largest {staged[target].largest:,} bytes "
                  f"(the store refuses {compressed_shelf_files.STORE_REFUSES_FROM_BYTES:,} or more)")

        if not args.publish:
            print()
            print("DRY RUN — nothing was sent and no store was constructed.")
            print("Every check above passed. Re-run with --publish to upload.")
            return 0

        # Only now is a credential touched. `from_environment()` fails loud and names the
        # missing variable; nothing here re-implements that check or defaults around it.
        from views_pipeline_core.configs.prediction_store import PredictionStoreConfig
        from views_pipeline_core.managers.ensemble import EnsemblePathManager
        from views_pipeline_core.modules.datastore import DatastoreModule

        config = PredictionStoreConfig.from_environment()
        path_manager = EnsemblePathManager(ensemble_name_or_path=args.ensemble, validate=False)
        datastore = DatastoreModule(
            appwrite_file_manager_config=config.to_appwrite_config(path_manager)
        )

        if selected != TARGETS:
            print(f"\n⚠️  RESUMING — uploading only {list(selected)}; "
                  f"{[t for t in TARGETS if t not in selected]} already committed or skipped.")
        for target in selected:
            print(f"\npublishing {target} …")
            manifest = compressed_shelf_files.upload_target(datastore, staged[target])
            print(f"  manifest: {manifest}")

    print(f"\n{len(selected)} of {len(TARGETS)} targets published under run_id {run_id}, "
          f"stamped views-pipeline-core {stamped}.")
    print("Read it back from the shelf by that run_id before trusting it.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refuse as refusal:
        print(refusal.args[0], file=sys.stderr)
        sys.exit(1)
