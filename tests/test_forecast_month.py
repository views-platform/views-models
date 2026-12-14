"""The forecasting month comes from the data store, not from the calendar (#802, #808).

Two things are guarded here.

1. The repository's own state: every views-datafactory source carries the
   LAST_COMPLETE_MONTH that ``meta/partitions.json`` records, its forecasting partition
   follows that number, and it no longer reads the clock.
2. The tool that writes the number, ``tools.partitions.forecast_month``: it refuses a
   store it cannot trust, writes nothing when it only checks, and writes exactly the
   declared month when told to.
"""
import ast
import json
from pathlib import Path

import pytest

from tests.conftest import (
    ALL_ENSEMBLE_DIRS,
    ALL_MODEL_DIRS,
    ALL_POSTPROCESSOR_DIRS,
    REPO_ROOT,
    load_config_module,
)
from tools.catalogs.data_source import DATAFACTORY, data_source_of
from tools.partitions import forecast_month
from tools.partitions.fileops import extract_values, rewrite_values


# ── Which files must carry the month ────────────────────────────────────────

def _is_datafactory_model(model_dir: Path) -> bool:
    return data_source_of(model_dir / "configs" / "config_queryset.py") == DATAFACTORY


def _is_datafactory_ensemble(ensemble_dir: Path) -> bool:
    modelset = ensemble_dir / "configs" / "config_modelset.py"
    if not modelset.exists():
        return False
    members = load_config_module(modelset).get_modelset_config()["models"]
    return bool(members) and all(
        _is_datafactory_model(REPO_ROOT / "models" / member) for member in members
    )


def _expected_carriers() -> set[Path]:
    """The views-datafactory models, the ensembles made only of them, and the postprocessors."""
    dirs = [d for d in ALL_MODEL_DIRS if _is_datafactory_model(d)]
    dirs += [d for d in ALL_ENSEMBLE_DIRS if _is_datafactory_ensemble(d)]
    dirs += ALL_POSTPROCESSOR_DIRS
    return {d / "configs" / "config_partitions.py" for d in dirs}


EXPECTED = _expected_carriers()
CARRYING = forecast_month.files_carrying_month(REPO_ROOT)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    return names


class TestTheRepositoryFollowsTheStoreMonth:
    def test_there_are_datafactory_sources_to_guard(self):
        """A census that found nothing would make every test below pass on nothing."""
        assert len(EXPECTED) > 100, len(EXPECTED)

    def test_the_carriers_are_exactly_the_datafactory_sources(self):
        carrying = set(CARRYING)
        missing = sorted(str(p.relative_to(REPO_ROOT)) for p in EXPECTED - carrying)
        extra = sorted(str(p.relative_to(REPO_ROOT)) for p in carrying - EXPECTED)
        assert not missing, f"views-datafactory sources still on the calendar rule: {missing}"
        assert not extra, f"sources that carry LAST_COMPLETE_MONTH but do not read the store: {extra}"

    def test_a_month_is_recorded(self):
        recorded = forecast_month.recorded_month(REPO_ROOT)
        assert isinstance(recorded, int) and recorded > 121, (
            "meta/partitions.json records no forecasting month. "
            "Run `python -m tools.partitions.forecast_month --execute`."
        )

    def test_the_record_names_the_store_build_it_came_from(self):
        forecasting = json.loads((REPO_ROOT / "meta" / "partitions.json").read_text())["forecasting"]
        assert forecasting["store_build_commit"], forecasting
        assert tuple(int(x) for x in forecasting["store_contract_version"].split(".")) >= (1, 1, 0)

    def test_every_carrier_names_the_recorded_month(self):
        recorded = forecast_month.recorded_month(REPO_ROOT)
        wrong = {str(p.relative_to(REPO_ROOT)): m for p, m in CARRYING.items() if m != recorded}
        assert not wrong, f"recorded month is {recorded}, but: {wrong}"

    @pytest.mark.parametrize("path", sorted(EXPECTED), ids=lambda p: p.parts[-3])
    def test_the_forecasting_partition_follows_the_month(self, path):
        month = CARRYING[path]
        module = load_config_module(path)
        assert module.LAST_COMPLETE_MONTH == month
        default = module.generate()["forecasting"]
        assert default["train"] == (121, month)
        assert default["test"] == (month + 1, month + 1 + 36)
        assert module.generate(steps=12)["forecasting"]["test"] == (month + 1, month + 1 + 12)

    @pytest.mark.parametrize("path", sorted(EXPECTED), ids=lambda p: p.parts[-3])
    def test_the_file_cannot_read_the_clock(self, path):
        """Read the imports and the loaded module, not the words in a docstring."""
        assert not _imported_modules(path) & {"datetime", "time", "ingester3"}, path
        assert not hasattr(load_config_module(path), "_current_month_id"), path

    def test_the_annual_bump_still_works_on_a_carrier(self):
        """The calibration/validation bump must leave the forecasting month alone."""
        source = sorted(EXPECTED)[0].read_text()
        values = extract_values(source)
        assert values is not None
        bumped = rewrite_values(source, {key: (a, b + 12) for key, (a, b) in values.items()})
        assert forecast_month.carried_month(bumped) == forecast_month.carried_month(source)


# ── The tool ────────────────────────────────────────────────────────────────

GOOD_ATTRS = {
    "last_valid_month_id": 562,
    "build_commit": "395b3a1000000000000000000000000000000000",
    "build_tag": "v1.23.0",
    "contract_version": "1.1.0",
}

CARRIER = '''"""Partitions."""

# Last complete month of UCDP data, as the views-datafactory store declares it.
LAST_COMPLETE_MONTH = 0


def generate(steps: int = 36) -> dict:
    return {
        "calibration": {"train": (121, 456), "test": (457, 504)},
        "validation": {"train": (121, 504), "test": (505, 552)},
        "forecasting": {
            "train": (121, LAST_COMPLETE_MONTH),
            "test": (LAST_COMPLETE_MONTH + 1, LAST_COMPLETE_MONTH + 1 + steps),
        },
    }
'''

CALENDAR = '''from datetime import date


def generate(steps: int = 36) -> dict:
    now = (date.today().year - 1980) * 12 + date.today().month
    return {"forecasting": {"train": (121, now - 1), "test": (now, now + steps)}}
'''


@pytest.fixture
def repo(tmp_path):
    for name, source in (("carrier_one", CARRIER), ("carrier_two", CARRIER), ("calendar_one", CALENDAR)):
        configs = tmp_path / "models" / name / "configs"
        configs.mkdir(parents=True)
        (configs / "config_partitions.py").write_text(source)
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "partitions.json").write_text(
        json.dumps({"calibration": {"train": [121, 456], "test": [457, 504]}, "steps_default": 36})
    )
    return tmp_path


def _snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def _run(repo, attrs=GOOD_ATTRS, execute=False):
    argv = ["--store-url", "http://store.invalid/grid.zarr"] + (["--execute"] if execute else [])
    reader = attrs if callable(attrs) else (lambda url: attrs)
    return forecast_month.main(argv, repo_root=repo, read_attrs=reader)


class TestDeclaredMonth:
    def test_a_current_store_is_accepted(self):
        declared = forecast_month.declared_month(GOOD_ATTRS)
        assert (declared.month, declared.build_tag, declared.contract_version) == (562, "v1.23.0", "1.1.0")

    @pytest.mark.parametrize("contract", ["1.1.0", "1.2.0", "1.10.0", "2.0.0"])
    def test_later_contracts_are_accepted(self, contract):
        assert forecast_month.declared_month({**GOOD_ATTRS, "contract_version": contract}).month == 562

    @pytest.mark.parametrize("contract", ["1.0.0", "1.0.9", "0.9.0"])
    def test_a_store_from_before_the_complete_month_rule_is_refused(self, contract):
        with pytest.raises(forecast_month.StoreRefused, match="not the last\\s+complete month|Before contract"):
            forecast_month.declared_month({**GOOD_ATTRS, "contract_version": contract})

    @pytest.mark.parametrize("key", sorted(GOOD_ATTRS))
    def test_a_store_missing_a_field_is_refused(self, key):
        attrs = {k: v for k, v in GOOD_ATTRS.items() if k != key}
        with pytest.raises(forecast_month.StoreRefused, match=key):
            forecast_month.declared_month(attrs)

    def test_an_unreadable_contract_version_is_refused(self):
        with pytest.raises(forecast_month.StoreRefused, match="not a version number"):
            forecast_month.declared_month({**GOOD_ATTRS, "contract_version": "latest"})


class TestTheConstant:
    def test_only_a_module_level_assignment_counts(self):
        assert forecast_month.carried_month("LAST_COMPLETE_MONTH = 562\n") == 562
        assert forecast_month.carried_month("# LAST_COMPLETE_MONTH = 562\n") is None
        assert forecast_month.carried_month("    LAST_COMPLETE_MONTH = 562\n") is None
        assert forecast_month.carried_month(CALENDAR) is None

    def test_two_assignments_are_an_error(self):
        with pytest.raises(ValueError, match="more than one"):
            forecast_month.carried_month("LAST_COMPLETE_MONTH = 1\nLAST_COMPLETE_MONTH = 2\n")

    def test_rewriting_changes_only_the_number(self):
        rewritten = forecast_month.with_month(CARRIER, 562)
        assert rewritten == CARRIER.replace("LAST_COMPLETE_MONTH = 0", "LAST_COMPLETE_MONTH = 562")

    def test_a_file_without_the_constant_is_not_rewritten(self):
        with pytest.raises(ValueError, match="no LAST_COMPLETE_MONTH"):
            forecast_month.with_month(CALENDAR, 562)


class TestCheckOnly:
    def test_a_mismatch_fails_and_writes_nothing(self, repo, capsys):
        before = _snapshot(repo)
        assert _run(repo) == 1
        assert _snapshot(repo) == before
        assert "MISMATCH" in capsys.readouterr().out

    def test_agreement_passes(self, repo):
        assert _run(repo, execute=True) == 0
        assert _run(repo) == 0

    def test_a_stale_month_fails_after_the_store_moves_on(self, repo):
        assert _run(repo, execute=True) == 0
        assert _run(repo, attrs={**GOOD_ATTRS, "last_valid_month_id": 563}) == 1

    def test_an_old_store_fails_and_writes_nothing(self, repo, capsys):
        before = _snapshot(repo)
        assert _run(repo, attrs={**GOOD_ATTRS, "contract_version": "1.0.0"}, execute=True) == 1
        assert _snapshot(repo) == before
        assert "REFUSED" in capsys.readouterr().out

    def test_a_store_that_cannot_be_read_fails_and_writes_nothing(self, repo, capsys):
        def unreachable(url):
            raise OSError("connection refused")

        before = _snapshot(repo)
        assert _run(repo, attrs=unreachable, execute=True) == 1
        assert _snapshot(repo) == before
        assert "REFUSED" in capsys.readouterr().out

    def test_a_repository_with_no_carrier_fails(self, repo):
        for name in ("carrier_one", "carrier_two"):
            (repo / "models" / name / "configs" / "config_partitions.py").write_text(CALENDAR)
        assert _run(repo, execute=True) == 1


class TestExecute:
    def test_it_writes_the_declared_month_into_every_carrier(self, repo):
        assert _run(repo, execute=True) == 0
        for name in ("carrier_one", "carrier_two"):
            path = repo / "models" / name / "configs" / "config_partitions.py"
            assert path.read_text() == CARRIER.replace("LAST_COMPLETE_MONTH = 0", "LAST_COMPLETE_MONTH = 562")
            assert load_config_module(path).generate()["forecasting"] == {"train": (121, 562), "test": (563, 599)}

    def test_it_leaves_a_calendar_file_alone(self, repo):
        assert _run(repo, execute=True) == 0
        assert (repo / "models" / "calendar_one" / "configs" / "config_partitions.py").read_text() == CALENDAR

    def test_it_records_the_month_and_the_build_and_keeps_the_rest(self, repo):
        assert _run(repo, execute=True) == 0
        canonical = json.loads((repo / "meta" / "partitions.json").read_text())
        assert canonical["calibration"] == {"train": [121, 456], "test": [457, 504]}
        assert canonical["steps_default"] == 36
        forecasting = canonical["forecasting"]
        assert forecasting["last_complete_month"] == 562
        assert forecasting["store_build_commit"] == GOOD_ATTRS["build_commit"]
        assert forecasting["store_build_tag"] == "v1.23.0"
        assert forecasting["store_contract_version"] == "1.1.0"
        assert forecasting["read_at"].endswith("Z")

    def test_running_it_twice_changes_nothing_but_the_read_time(self, repo):
        assert _run(repo, execute=True) == 0
        first = _snapshot(repo)
        assert _run(repo, execute=True) == 0
        second = _snapshot(repo)
        first.pop("meta/partitions.json"), second.pop("meta/partitions.json")
        assert first == second
