"""Data-equivalence oracle for the un_fao datafactory switch (#94).

The un_fao postprocessor was switched from a viewser Queryset (UCDP
``ged_sb_best_sum_nokgi`` etc.) to a datafactory descriptor (``ged_sb_best``
etc.). #94: prove the new actuals match the old ones BEFORE this serves FAO —
a *structurally different* UCDP aggregation would silently change the
historical fatalities FAO publishes.

This is an **integration** check: it fetches live viewser + datafactory data,
so it SKIPS where either is unavailable (e.g. CI) and runs locally. It uses a
fixed, bounded month window — an aggregation difference is systematic, so a
subset detects it.

Finding (2026-06-24, window 480-485, region ``africa_me_legacy``):
  * Coverage is IDENTICAL (same (month, cell) set, no cell added or dropped).
  * Values are NOT bit-identical: ~21 cells / 6 months across the 3 targets
    differ (≈0.03% of cells), net +15 / +14 / +39 fatalities. This is the
    SAME divergence already investigated and resolved as **C-48** in
    ``reports/technical_risk_register.md`` — viewser ``*_sum_nokgi`` vs
    datafactory ``*_best`` match to 99.99%, the residual being UCDP
    ingestion-timing skew between the two snapshots, NOT a different
    aggregation. C-48 cleared it for *model training*; for the un_fao
    *delivery* consumer those cells are the published product, so this guard
    bounds the skew instead of demanding exact equality.

So the guard is two-tier:
  * ``test_..._coverage_matches`` and ``test_..._values_bounded_divergence``
    PASS — they assert the switch did not move the cell set and did not move
    values beyond the small C-48 skew. A structural aggregation change (or a
    wrong region/feature) would break the cell-fraction bound and fail loud.
  * ``test_..._values_equivalent`` (strict bit-equality) is ``xfail`` — it
    documents that the two snapshots are not identical (expected, per C-48),
    without redding CI. Remove the xfail if/when the snapshots are reconciled.
"""
import ast
import os
from pathlib import Path

import pytest

from tests.live_deadline import (
    VIEWSER_DEADLINE_SECONDS,
    DeadlineExceeded,
    deadline,
)

#: ⛔ THIS FILE QUERIES VIEWSER LIVE, and it is the only thing in the suite that does.
#:
#: `_fetch_pair` below calls `Queryset(...).publish().fetch(...)`. There is a standing
#: instruction in this project that viewser is never queried: it is legacy, it is to be
#: removed, and the maintainer does not want requests going to it. A bare `pytest` sent one
#: on 2026-12-01.
#:
#: `pytest.mark.live` alone does not prevent that. The marker is declared in `pyproject.toml`
#: as "tests that touch real external services; skip truthfully offline" — and that is all it
#: does. **There is no `addopts` deselecting it**, so `live` describes these tests without
#: gating them, and the only thing that made this file skip was viewser being unreachable.
#: A marker that depends on the network being broken is not a gate.
#:
#: ⚠️ WHY SKIPPING IS NOT A LOSS OF COVERAGE HERE. This oracle compares the un_fao actuals
#: against the pre-switch viewser queryset, and **its premise has inverted**: views-models#754
#: records that it now fails because datafactory is MORE correct than viewser (13.41% net).
#: So the fetch spends a live viewser request to compare the current data against a baseline
#: already known to be the worse of the two. The file is kept because the comparison is worth
#: being able to re-run deliberately — the #754 investigation needs exactly this — not because
#: it should run unasked.
#:
#: To run it on purpose:
#:
#:     VIEWS_ALLOW_VIEWSER_FETCH=1 pytest tests/test_un_fao_datafactory_equivalence.py
#:
#: Scope, deliberately narrow: this gates the ONE file that queries viewser. It does not
#: change what `live` means or add an `addopts` that would alter what CI collects — that is a
#: suite-wide decision and belongs in its own change.
VIEWSER_FETCH_IS_ALLOWED = bool(os.environ.get("VIEWS_ALLOW_VIEWSER_FETCH"))

pytestmark = [
    pytest.mark.red,
    pytest.mark.live,
    pytest.mark.skipif(
        not VIEWSER_FETCH_IS_ALLOWED,
        reason=(
            "queries viewser live, which this project does not do unasked. Set "
            "VIEWS_ALLOW_VIEWSER_FETCH=1 to run it deliberately. Its premise is also "
            "inverted — see views-models#754, where datafactory is the more correct side."
        ),
    ),
]


#: One fetch serves all three tests — see `_fetch_pair`.
_FETCH_STATE: dict = {}

WINDOW = (480, 485)  # fixed 6-month window for deterministic comparison
REGION = "africa_me_legacy"

# Each datafactory feature's corresponding viewser source column (the equivalence
# pairing — source-side, fixed by the upstream UCDP/viewser schemas).
VIEWSER_SOURCE = {
    "ged_sb_best": "ged_sb_best_sum_nokgi",
    "ged_ns_best": "ged_ns_best_sum_nokgi",
    "ged_os_best": "ged_os_best_sum_nokgi",
}

_UN_FAO_QUERYSET = (
    Path(__file__).resolve().parent.parent
    / "postprocessors" / "un_fao" / "configs" / "config_queryset.py"
)


def _un_fao_feature_rename() -> dict:
    """The un_fao descriptor's datafactory-feature -> target-name map, read from
    source (AST — no import, works without datafactory installed). Single source
    of truth for what the postprocessor renames features to; the test derives the
    target names from it rather than hardcoding them (EPIC #154)."""
    tree = ast.parse(_UN_FAO_QUERYSET.read_text())
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "FEATURE_RENAME" for t in stmt.targets)
            and isinstance(stmt.value, ast.Dict)
        ):
            return {
                k.value: v.value
                for k, v in zip(stmt.value.keys, stmt.value.values)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }
    raise RuntimeError("FEATURE_RENAME not found in un_fao config_queryset.py")


# datafactory feature -> (viewser source column, model target name from the descriptor)
_FEATURE_RENAME = _un_fao_feature_rename()
TARGETS = {df: (VIEWSER_SOURCE[df], _FEATURE_RENAME[df]) for df in VIEWSER_SOURCE}
# Bounds that tolerate C-48 ingestion-timing skew but catch a structural change.
# Observed 2026-06-24: max differing-cell fraction ≈0.014%, max net ≈1.3% of total.
MAX_DIFF_CELL_FRACTION = 0.01   # a structural aggregation change hits orders more cells
MAX_NET_DIFF_FRACTION = 0.10    # net fatality drift per target, as a fraction of total


def _fetch_pair():
    """Fetch (old_viewser, new_datafactory) actuals aligned on (month_id, priogrid_gid).
    Skips if either data source is unavailable.

    **Memoised.** Three tests need the same pair and the fetch is bounded at
    VIEWSER_DEADLINE_SECONDS, so without this a dead backend costs three deadlines
    (measured: 271s) instead of one. The pair is read-only and identical for all three —
    that is why they already shared this helper — so caching changes no verdict."""
    if "skip" in _FETCH_STATE:
        # Inherited, not observed here — say so, or the second and third tests read as
        # three independent confirmations of a failure that was seen once.
        pytest.skip(f"inherited from the first attempt in this session: {_FETCH_STATE['skip']}")
    if "pair" in _FETCH_STATE:
        return _FETCH_STATE["pair"]
    try:
        import pandas as pd  # noqa: F401
        from viewser import Queryset, Column
        from datafactory_query import load_dataset
        from datafactory_query.defaults import DEFAULT_REMOTE
    except ImportError as e:
        pytest.skip(f"viewser/datafactory not importable: {e}")

    start, end = WINDOW
    # old viewser path (the pre-switch un_fao queryset)
    qs = Queryset("un_fao_equiv_test", "priogrid_month")
    for _new, (src, tgt) in TARGETS.items():
        qs = qs.with_column(
            Column(tgt, from_loa="priogrid_month", from_column=src).transform.missing.replace_na()
        )
    try:
        # Bounded — viewser has no timeout of its own and retries a persistent failure
        # sys.maxsize times at 5s (#409). datafactory is already bounded at 120s by
        # backends_zarr._REMOTE_TIMEOUT_SECONDS, so viewser is the one that needs this.
        with deadline(VIEWSER_DEADLINE_SECONDS, "viewser actuals fetch"):
            old = qs.publish().fetch(start_date=start, end_date=end).sort_index()
        # datafactory is NOT inside the bound: it already carries its own 120s
        # (backends_zarr._REMOTE_TIMEOUT_SECONDS). Wrapping both in one 90s window would
        # fail a pair that was healthy on each leg — viewser 50s + datafactory 60s is
        # within both budgets and over the combined bound.
        new = load_dataset(
            region=REGION, features=list(TARGETS),
            start=start, end=end, output_format="dataframe",
            data_dir=DEFAULT_REMOTE.zarr_url,
        )
    except DeadlineExceeded as e:  # before the bare Exception — it is one
        _FETCH_STATE["skip"] = str(e)
        pytest.skip(str(e))
    except Exception as e:  # network/credentials/region failure → can't validate here
        reason = f"data fetch failed (viewser/datafactory/.netrc): {type(e).__name__}: {e}"
        _FETCH_STATE["skip"] = reason
        pytest.skip(reason)

    rename = {df_col: tgt for df_col, (_src, tgt) in TARGETS.items()}
    new = new.rename(columns=rename).fillna(0.0).astype("float64").sort_index()
    _FETCH_STATE["pair"] = (old, new)
    return old, new


def test_un_fao_actuals_coverage_matches():
    """The datafactory and viewser actuals must cover the SAME (month, cell) set —
    a coverage difference would add/drop cells from FAO's historical data."""
    old, new = _fetch_pair()
    only_old = old.index.difference(new.index)
    only_new = new.index.difference(old.index)
    assert len(only_old) == 0 and len(only_new) == 0, (
        f"coverage mismatch: {len(only_old)} cells only in viewser, "
        f"{len(only_new)} only in datafactory"
    )


def test_un_fao_actuals_values_bounded_divergence():
    """Values may differ only by the small C-48 ingestion-timing skew. A structural
    aggregation change (different UCDP variant, wrong region/feature) would move a
    large fraction of cells and/or a large net magnitude — that must fail loud."""
    old, new = _fetch_pair()
    idx = old.index.intersection(new.index)
    n_cells = len(idx)
    breaches = []
    for _df_col, (_src, tgt) in TARGETS.items():
        d = new.loc[idx, tgt] - old.loc[idx, tgt]
        cell_frac = float((d.abs() > 1e-9).sum()) / n_cells
        total = float(old.loc[idx, tgt].sum())
        net_frac = abs(float(d.sum())) / total if total else 0.0
        if cell_frac > MAX_DIFF_CELL_FRACTION:
            breaches.append(f"{tgt}: {cell_frac:.4%} cells differ (> {MAX_DIFF_CELL_FRACTION:.2%})")
        if net_frac > MAX_NET_DIFF_FRACTION:
            breaches.append(f"{tgt}: net diff {net_frac:.2%} of total (> {MAX_NET_DIFF_FRACTION:.0%})")
    assert not breaches, (
        "datafactory actuals diverge from viewser beyond the C-48 skew bound — "
        "possible structural aggregation change: " + "; ".join(breaches)
    )


@pytest.mark.xfail(
    reason="viewser and datafactory snapshots are not bit-identical (~0.03% of cells "
    "differ from UCDP ingestion-timing skew) — expected per C-48. Bounded divergence "
    "is enforced by test_un_fao_actuals_values_bounded_divergence. Remove this xfail "
    "only if the two snapshots are reconciled to exact equality.",
    strict=False,
)
def test_un_fao_actuals_values_equivalent():
    """Strict bit-equality: every (month, cell) value identical across both paths.
    Documents the C-48 snapshot skew; the bounded test above is the real guard."""
    old, new = _fetch_pair()
    idx = old.index.intersection(new.index)
    diffs = {}
    for _df_col, (_src, tgt) in TARGETS.items():
        d = (new.loc[idx, tgt] - old.loc[idx, tgt]).abs()
        n = int((d > 1e-9).sum())
        if n:
            diffs[tgt] = (n, float(d.sum()))
    assert not diffs, (
        "datafactory actuals differ from viewser actuals (cells_differ, net|diff|): "
        f"{diffs}"
    )
