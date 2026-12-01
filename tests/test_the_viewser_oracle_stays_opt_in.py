"""The viewser oracle must not run unasked — and this is the guard that keeps it so.

⛔ WHY THIS FILE IS SEPARATE. The gate it checks is a module-level `pytest.mark.skipif` on
`tests/test_un_fao_datafactory_equivalence.py`, so a guard living *in* that file would be
skipped by the very thing it exists to assert. It has to watch from outside.

⛔ WHY THIS GUARD EXISTS AT ALL. On 2026-12-01 a bare `pytest` sent a live query to viewser.
There is a standing instruction in this project that viewser is never queried: it is legacy
and due for removal. `pytest.mark.live` did not prevent it — the marker is declared in
`pyproject.toml` as "skip truthfully offline" and there is no `addopts` deselecting it, so the
only thing that had ever made that file skip was viewser being unreachable. A gate that
depends on the network being broken is not a gate.

⚠️ This asserts the MECHANISM, not the words. It imports the module and inspects the marks
Python actually built, rather than grepping the source for "skipif" — a guard that matches
text passes on a comment (register C-189, and this repository has paid for that twice).
"""

from __future__ import annotations

import importlib
import os

import pytest

MODULE = "tests.test_un_fao_datafactory_equivalence"
OPT_IN = "VIEWS_ALLOW_VIEWSER_FETCH"


def _skip_marks(module) -> list:
    return [mark for mark in getattr(module, "pytestmark", []) if mark.name == "skipif"]


def test_the_oracle_module_carries_a_skip_mark() -> None:
    """Without this, the file runs on any machine that can reach viewser."""
    module = importlib.import_module(MODULE)
    marks = _skip_marks(module)
    assert marks, (
        f"{MODULE} has no `skipif` in its pytestmark, so it will query viewser on any machine "
        f"that can reach it. Restore the gate; `pytest.mark.live` does not gate anything — "
        f"nothing in pyproject.toml deselects it."
    )


def test_the_skip_is_active_unless_the_opt_in_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """The condition must be TRUE (skip) by default. A gate defaulting the other way is the
    same as no gate, and that is the state this guard was written after."""
    monkeypatch.delenv(OPT_IN, raising=False)
    module = importlib.reload(importlib.import_module(MODULE))
    assert module.VIEWSER_FETCH_IS_ALLOWED is False
    condition = _skip_marks(module)[0].args[0]
    assert condition is True, (
        "with the opt-in unset, the skip condition must be True so the tests do not run. "
        f"It is {condition!r}, which means a bare `pytest` would query viewser."
    )


def test_the_opt_in_really_does_re_enable_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate must be an opt-in, not a deletion. #754's investigation needs to run this
    comparison deliberately, so a gate that could never be opened would be a loss.

    ⚠️ Asserts the CONDITION only. It does not run the oracle, because doing so would send
    the viewser request this whole file exists to prevent.
    """
    monkeypatch.setenv(OPT_IN, "1")
    module = importlib.reload(importlib.import_module(MODULE))
    assert module.VIEWSER_FETCH_IS_ALLOWED is True
    assert _skip_marks(module)[0].args[0] is False, (
        f"with {OPT_IN}=1 the skip condition must be False so the oracle can be run on "
        f"purpose. A gate that cannot be opened is a deleted test wearing a flag."
    )


def test_the_reason_tells_the_reader_how_to_run_it_and_why_it_is_off() -> None:
    """A skip whose reason does not say how to undo it becomes a permanently dark test."""
    module = importlib.reload(importlib.import_module(MODULE))
    reason = _skip_marks(module)[0].kwargs.get("reason", "")
    assert OPT_IN in reason, "the reason must name the variable that re-enables it"
    assert "754" in reason, (
        "the reason must cite views-models#754 — the oracle's premise is inverted there "
        "(datafactory is the more correct side), which is why skipping costs no coverage"
    )


def test_this_guard_is_not_itself_gated() -> None:
    """If this file ever acquires the skip it is policing, it stops policing anything."""
    import sys

    assert not getattr(sys.modules[__name__], "pytestmark", []), (
        "this guard must stay ungated; it is the only thing watching the oracle's gate"
    )


def test_the_opt_in_is_absent_from_this_environment_by_default() -> None:
    """A guard against the variable being exported in a shell profile or CI, which would turn
    the opt-in back off for everyone without anyone editing a file."""
    assert not os.environ.get(OPT_IN), (
        f"{OPT_IN} is set in this environment, so the oracle is live here. If that is "
        f"deliberate, unset it for ordinary runs — an opt-in exported globally is not opt-in."
    )
