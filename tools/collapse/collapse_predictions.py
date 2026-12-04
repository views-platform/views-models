"""Collapse HydraNet posterior draws to point predictions, and write the researchers' parquet.

**One-off, for views-models#505.** Turns what a `-r calibration -t -e` run leaves on disk —

    <model>/data/generated/predictions_<run_type>_<ts>/origin_<i>/<target>/
        y_pred.npy        (rows, draws)  float32, RAW COUNTS, gate x body composed
        identifiers.npz   time[rows] int32 (month_id), unit[rows] int32 (priogrid_id)

— into one parquet per origin, the shape `views-platform/ensemble-updater` reads:

    month_id | priogrid_id | pred_lr_sb_best | pred_lr_ns_best | pred_lr_os_best

## What this does NOT do, deliberately

- **No scale conversion.** The draws are already counts; hydranet applies `expm1` through its
  scaler registry before the frame is saved (views-models#505). Anything that looks like log
  space here is a bug upstream, not something to fix by transforming — so
  `--min-plausible-max` refuses a suspiciously small per-target maximum instead of
  silently "correcting" it.
- **No gate arithmetic.** The draws are composed already (views-hydranet `vhy_069`,
  `compose_samples`).
- **No reindexing, no fill, no sort.** Rows are emitted in the order the model wrote them.
  Reordering would hide a misalignment between targets rather than surface it.

## The collapse

Whatever the model declares in `aggregate_method` — `arithmetic_mean` or `median`, the two
views-hydranet `vhy_021` defines. Never hard-coded here; an unknown name is refused rather than
defaulted. All eight of the roster declare `arithmetic_mean`, and
`tests/test_roster_conformance.py` fails if that stops being true.

The mean is also the estimator the pipeline's own design points at:
`feature_scaler.py:199` — *"Essential for accurate Arithmetic Mean collapse (ADR 021)"* — INVERT
before COLLAPSE, so the mean is taken in count space. A better point estimate exists
(`gate x mu`, ledger M70) but is unobtainable without replacing `main.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

#: The three regression targets the researchers asked for. `by_*` are gate probabilities,
#: not fatalities, and are deliberately absent.
TARGETS: tuple[str, ...] = ("lr_sb_best", "lr_ns_best", "lr_os_best")

# views-hydranet ADR-021 defines exactly these two and rejects anything else
# (`volume_handler.py::collapse_to_point`). We implement the same two, under the same names,
# so a model's declared `aggregate_method` can be passed straight through.
AGGREGATE_METHODS: tuple[str, ...] = ("arithmetic_mean", "median")
DEFAULT_AGGREGATE_METHOD = "arithmetic_mean"

#: ⛔ DERIVED, NOT CHOSEN — and the previous value of 12.0 was ABOVE the ceiling of the thing
#: this guard tests for, which made part of its refusal region unreachable by the hypothesis.
#:
#: The guard asks one question: "is this frame still in log1p space?" So the bound is
#: `log1p(largest count the data can contain)`. Over the 13-month scoring window the largest
#: observed count is 2,482 (`ged_sb_best`; views-hydranet
#: `reports/2026-10-27_metric_redteam/separation_matrix.out`), and `log1p(2482) = 7.817`.
#:
#: ⇒ A frame genuinely in log1p space CANNOT present a maximum above ~7.8. A value of 11.31
#: therefore proves it is NOT in log1p space: `expm1(11.31) = 81,633`, a count no cell on the
#: global-land grid reaches. The old floor of 12.0 refused the band (7.82, 12.0), in which the
#: dangerous hypothesis is impossible and only a legitimate count-space forecast can sit.
#:
#: 9.0 keeps a ~1.2 margin above the derived ceiling, so a frame log1p'd from a count somewhat
#: larger than any yet observed is still caught.
#:
#: ⚠️ ONE FLOOR, NOT ONE PER TARGET. The bound is set by the LARGEST target, so a single value
#: derived from it is sufficient for the sparser ones and errs toward refusing. `os` is the
#: sparsest and its own ceiling is lower still; tuning per target would weaken the check in
#: exactly the place a corrupted sibling hides (see `_check_scale`'s per-target loop, which is
#: what actually catches that case).
#:
#: ⚠️ AND THE RESIDUAL LIMIT, stated so the next reader does not re-tune this instead: BELOW
#: ~8 the two hypotheses genuinely overlap and no maximum-based test can separate them. A
#: count-space forecast whose largest value is 5 is still falsely refused here. If that case
#: arrives, the answer is a different discriminator — integrality of the draws, or agreement
#: with the gate — not a lower number on this line.
#:
#: ⚠️ THE UNIT IS THE RUN, NOT THE ORIGIN (views-models#777). A target left in log1p space is a
#: property of the code path that emitted it — one scaler, one registry, one run — so it is in
#: log1p space in EVERY origin or in none. Checking each origin on its own refused a healthy
#: run: calm_counter (2026-12-02) had a largest collapsed `pred_lr_os_best` of 6.83 in origin 0
#: but 9.41 in origin 12, while its raw draws reached 33.9, a value no log1p frame can hold. The
#: maximum over all origins of a run is what the hypothesis constrains, so that is what is
#: tested. The residual limit above still holds for a target that stays below the floor in
#: every origin.
MIN_PLAUSIBLE_MAX = 9.0


class CollapseError(RuntimeError):
    """Raised when the inputs are not what the specification says they must be."""


def _load_target(target_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (draws, month_id, priogrid_id) for one target directory, or raise."""
    y_path, ids_path = target_dir / "y_pred.npy", target_dir / "identifiers.npz"
    for p in (y_path, ids_path):
        if not p.is_file():
            raise CollapseError(f"missing {p}")

    draws = np.load(y_path)
    if draws.ndim != 2:
        raise CollapseError(f"{y_path}: expected (rows, draws), got shape {draws.shape}")
    if draws.shape[1] < 2:
        raise CollapseError(
            f"{y_path}: only {draws.shape[1]} draw(s) — nothing to collapse; "
            f"a posterior cube always carries D x K >= 2"
        )
    if not np.isfinite(draws).all():
        n = int((~np.isfinite(draws)).sum())
        raise CollapseError(f"{y_path}: {n} non-finite value(s); refusing to average them away")
    if (draws < 0).any():
        raise CollapseError(f"{y_path}: negative values — these are counts, not log space")

    with np.load(ids_path) as ids:
        for key in ("time", "unit"):
            if key not in ids.files:
                raise CollapseError(f"{ids_path}: no '{key}' array (found {ids.files})")
        month, unit = ids["time"], ids["unit"]

    if month.shape != (draws.shape[0],) or unit.shape != (draws.shape[0],):
        raise CollapseError(
            f"{target_dir}: identifiers {month.shape}/{unit.shape} do not match "
            f"{draws.shape[0]} prediction rows"
        )
    return draws, month, unit


def collapse_origin(
    origin_dir: Path,
    targets: tuple[str, ...] = TARGETS,
    aggregate_method: str = DEFAULT_AGGREGATE_METHOD,
) -> pd.DataFrame:
    """One origin directory -> one DataFrame of point predictions.

    Every target must be present, must carry the same number of draws, and must be indexed
    identically row-for-row. A mismatch is an error, never a merge: silently joining on keys
    would paper over a misalignment that changes which cell a number belongs to.
    """
    if aggregate_method not in AGGREGATE_METHODS:
        raise CollapseError(
            f"unknown aggregate_method {aggregate_method!r}; "
            f"views-hydranet ADR-021 defines only {', '.join(AGGREGATE_METHODS)}"
        )
    if not origin_dir.is_dir():
        raise CollapseError(f"not a directory: {origin_dir}")

    frame: pd.DataFrame | None = None
    reference: tuple[np.ndarray, np.ndarray] | None = None
    n_draws: int | None = None

    for target in targets:
        draws, month, unit = _load_target(origin_dir / target)

        if n_draws is None:
            n_draws = draws.shape[1]
        elif draws.shape[1] != n_draws:
            raise CollapseError(
                f"{origin_dir}: '{target}' has {draws.shape[1]} draws but an earlier target "
                f"has {n_draws}; these cannot be from one run"
            )

        if reference is None:
            reference = (month, unit)
            frame = pd.DataFrame(
                {"month_id": month.astype("int64"), "priogrid_id": unit.astype("int64")}
            )
        else:
            ref_month, ref_unit = reference
            if month.shape != ref_month.shape:
                raise CollapseError(
                    f"{origin_dir}: '{target}' has {month.shape[0]} rows but the first target "
                    f"has {ref_month.shape[0]}; these cannot be from one run"
                )
            if not (np.array_equal(month, ref_month) and np.array_equal(unit, ref_unit)):
                bad = int((month != ref_month).sum() + (unit != ref_unit).sum())
                raise CollapseError(
                    f"{origin_dir}: '{target}' is not row-aligned with the first target "
                    f"({bad} differing identifier entries). Refusing to join."
                )

        wide = draws.astype("float64")  # float32 sums make the answer depend on the draw count
        if aggregate_method == "median":
            frame[f"pred_{target}"] = np.median(wide, axis=1)
        else:
            frame[f"pred_{target}"] = wide.mean(axis=1)

    assert frame is not None  # targets is non-empty by construction

    duplicated = frame.duplicated(["month_id", "priogrid_id"])
    if duplicated.any():
        first = frame.loc[duplicated, ["month_id", "priogrid_id"]].iloc[0]
        raise CollapseError(
            f"{origin_dir}: {int(duplicated.sum())} duplicate (month_id, priogrid_id) row(s), "
            f"first at month {int(first.month_id)} cell {int(first.priogrid_id)}. "
            "ensemble-updater joins on that pair, so a repeat silently wins or loses the join. "
            "Every target agreeing on a duplicated identifier is still a duplicate, which is "
            "why the row-alignment check above cannot see it."
        )
    return frame


def _score_targets(source: Path) -> set[str]:
    """Targets the run's emission manifest labels 'score'. Empty when there is no manifest."""
    manifest = source / "emission_manifest.json"
    if not manifest.is_file():
        return set()
    quantities = json.loads(manifest.read_text()).get("quantities", {})
    return {target for target, quantity in quantities.items() if quantity == "score"}


def _check_scale(frame: pd.DataFrame, origin_dir: Path, min_plausible_max: float) -> None:
    """Refuse a target whose magnitude says it never left log1p space.

    Checked PER TARGET, not on the three flattened together. A single target can be left in
    log1p space while its siblings are correctly inverted — an upstream registry mismatch does
    not have to hit all three — and a combined maximum is then carried over the threshold by a
    healthy sibling while the corrupted one ships as log1p(count). That is exactly the
    "plausible-looking but wrong" parquet this guard exists to stop, and the flattened form
    could not see it.

    The trade-off is deliberate: a genuinely tiny target trips a false alarm and stops the
    conversion. That is the safe direction. The message names the column, so the next step is
    to look upstream — never to expm1 here.
    """
    for col in (c for c in frame.columns if c.startswith("pred_")):
        hi = float(frame[col].max())
        if hi < min_plausible_max:
            raise CollapseError(
                f"{origin_dir}: largest collapsed '{col}' is {hi:.4g}, below "
                f"{min_plausible_max:g}, which is below log1p's own ceiling of ~7.82 "
                f"(log1p of 2482, the largest observed count). A frame still in log1p space "
                f"cannot exceed that, so this value is consistent with the space being wrong. "
                f"expm1({hi:.4g}) = {math.expm1(hi):,.0f}. Investigate upstream — do NOT "
                f"expm1 here (views-models#505)."
            )


def convert_model(
    model_dir: Path,
    run_type: str = "calibration",
    out_dir: Path | None = None,
    targets: tuple[str, ...] = TARGETS,
    min_plausible_max: float = MIN_PLAUSIBLE_MAX,
    aggregate_method: str = DEFAULT_AGGREGATE_METHOD,
) -> list[Path]:
    """Convert every origin of a model's latest prediction directory. Returns files written.

    When several `predictions_<run_type>_<ts>/` exist — a second `-e` on the same artifact
    writes a second one — the lexicographically greatest timestamp wins, which is the newest,
    and is the same rule `ensemble-updater` applies to filenames.
    """
    generated = model_dir / "data" / "generated"
    candidates = sorted(p for p in generated.glob(f"predictions_{run_type}_*") if p.is_dir())
    if not candidates:
        raise CollapseError(f"no predictions_{run_type}_* directory under {generated}")
    source = candidates[-1]
    timestamp = source.name[len(f"predictions_{run_type}_") :]

    origins = sorted(
        (p for p in source.glob("origin_*") if p.is_dir()),
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not origins:
        raise CollapseError(f"no origin_* directories under {source}")

    destination = out_dir if out_dir is not None else generated
    destination.mkdir(parents=True, exist_ok=True)

    # Every origin is collapsed into a staging directory first, and nothing reaches
    # `destination` until the scale check has passed over the WHOLE run (#777). A refusal
    # therefore leaves no parquets behind, which is what the runner's 13-parquet count relies on.
    staging = Path(tempfile.mkdtemp(prefix=".collapse_staging_", dir=destination))
    try:
        run_max: dict[str, float] = {}
        staged: list[tuple[Path, Path]] = []
        for origin in origins:
            index = int(origin.name.split("_")[1])
            frame = collapse_origin(origin, targets, aggregate_method)
            for col in (c for c in frame.columns if c.startswith("pred_")):
                run_max[col] = max(run_max.get(col, -math.inf), float(frame[col].max()))
            name = f"predictions_{run_type}_{timestamp}_{index:02d}.parquet"
            frame.to_parquet(staging / name, index=False)
            staged.append((staging / name, destination / name))
        # A target the run's own emission manifest declares a SCORE (a ranking body's raw
        # output, views-hydranet >= 0.1.16) is not a count, so "is it still in log1p space?" has
        # no meaning for it and the count-scale floor is not applied. Read from the manifest the
        # run wrote, never inferred from the body's name (#729). No manifest, or any other
        # quantity, keeps the check.
        scores = _score_targets(source)
        _check_scale(
            pd.DataFrame({
                col: [hi] for col, hi in run_max.items()
                if col.removeprefix("pred_") not in scores
            }),
            Path(f"{source} (all {len(origins)} origins)"),
            min_plausible_max,
        )
        written: list[Path] = []
        for tmp, final in staged:
            tmp.replace(final)
            written.append(final)
        return written
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model_dir", type=Path, help="models/<model>")
    parser.add_argument("--run-type", default="calibration")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--min-plausible-max", type=float, default=MIN_PLAUSIBLE_MAX)
    parser.add_argument(
        "--aggregate-method",
        default=DEFAULT_AGGREGATE_METHOD,
        choices=AGGREGATE_METHODS,
        help="must match the model's own `aggregate_method` (all eight declare arithmetic_mean)",
    )
    args = parser.parse_args(argv)

    written = convert_model(
        args.model_dir,
        run_type=args.run_type,
        out_dir=args.out_dir,
        min_plausible_max=args.min_plausible_max,
        aggregate_method=args.aggregate_method,
    )
    for path in written:
        print(path)
    print(f"{len(written)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
