"""What a new model folder in views-models must contain, written from this repository's own sources.

The scaffold builder used to write four of these files from views-pipeline-core's templates, and
those templates drifted from views-models' conventions without any test noticing (#788): a viewser
queryset, the previous year's partition windows with an ingester3 import, and an exact `==` pin. The
windows were decided in `meta/partitions.json`, in every model's `config_partitions.py` and, out of
sight, in the upstream template; the yearly bump updated the first two (Ousterhout's information
leakage, Fowler's shotgun surgery). So the conventions that change with THIS repository are written
here, from its sources, and `meta/partitions.json` stays the one place the windows are decided.

Each function returns the text of one file. They hold no state and do no I/O except reading
`meta/partitions.json`, so the builder decides where things are written and the tests can check
the text directly.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PARTITIONS_JSON = REPO_ROOT / "meta" / "partitions.json"

#: The levels a views-models model can be built at, and the data-factory coordinates each implies.
#: cm uses `land_gaul`: the factory sums grid cells by `gaul0_code` to build a country, and the 76
#: land cells without a GAUL country cannot be summed into one (see models/ashen_condor).
LEVELS: dict[str, dict[str, str]] = {
    "cm": {"loa": "country_month", "region": "land_gaul", "identity": "gaul0_code"},
    "pgm": {"loa": "priogrid_month", "region": "land", "identity": "gaul0_code"},
}

#: Declared exactly as the existing data-factory models declare them, so
#: tests/test_requirements_hygiene.py sees one form per package.
SHARED_REQUIREMENTS = (
    "views-pipeline-core>=3.2.0,<4.0.0",
    "views-datafactory>=1.24.0,<2.0.0",
)

RELEASE_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def canonical_partitions(path: Path = PARTITIONS_JSON) -> dict[str, dict[str, tuple[int, int]]]:
    """The calibration and validation windows, read from `meta/partitions.json` every time."""
    data = json.loads(path.read_text())
    return {
        run: {part: tuple(data[run][part]) for part in ("train", "test")}
        for run in ("calibration", "validation")
    }


def last_complete_month(path: Path = PARTITIONS_JSON) -> int:
    """The forecasting month `tools.partitions.forecast_month` last wrote to `meta/partitions.json`."""
    forecasting = json.loads(path.read_text()).get("forecasting")
    if not forecasting or "last_complete_month" not in forecasting:
        raise ValueError(
            f"{path} records no forecasting.last_complete_month. "
            "Run `python -m tools.partitions.forecast_month --execute` first."
        )
    return int(forecasting["last_complete_month"])


def partitions_source(model_name: str, path: Path = PARTITIONS_JSON) -> str:
    """`config_partitions.py` with the canonical windows, in the shape the current models use."""
    w = canonical_partitions(path)
    month = last_complete_month(path)
    return f'''"""Partition definitions for {model_name}.

Defines temporal boundaries for each run type. The calibration and validation windows are a
platform convention, not model-specific: they were copied from ``meta/partitions.json`` when this
model was scaffolded, and the partition bump tool rewrites them across all models each year.
Forecasting follows LAST_COMPLETE_MONTH, the last complete month the data store declares.

Month IDs use VIEWS encoding: month_id = (year - 1980) * 12 + month.
"""

# Last complete month of UCDP data, as the views-datafactory store declares it.
# Written by `python -m tools.partitions.forecast_month`. Do not edit by hand.
LAST_COMPLETE_MONTH = {month}


def generate(steps: int = 36) -> dict:
    """Return partition dict with train/test month_id ranges."""

    def forecasting_train_range():
        return (121, LAST_COMPLETE_MONTH)

    def forecasting_test_range(steps):
        month_last = LAST_COMPLETE_MONTH
        return (month_last + 1, month_last + 1 + steps)

    return {{
        "calibration": {{
            "train": {w["calibration"]["train"]},
            "test": {w["calibration"]["test"]},
        }},
        "validation": {{
            "train": {w["validation"]["train"]},
            "test": {w["validation"]["test"]},
        }},
        "forecasting": {{
            "train": forecasting_train_range(),
            "test": forecasting_test_range(steps=steps),
        }},
    }}
'''


def queryset_source(model_name: str, level: str) -> str:
    """`config_queryset.py` as a views-datafactory descriptor. Never viewser (#788)."""
    c = LEVELS[level]
    return f'''"""Data specification for {model_name} (views-datafactory consumer), at {c["loa"].replace("_", "-")}.

Fetches from the VIEWS data factory via load_dataset(); viewser is not used. The three targets
below are the canonical `lr_*_best` columns (`lr_` means linear raw counts, #151). Add the model's
own features to FEATURE_RENAME.
"""

from __future__ import annotations

from datafactory_query.defaults import DEFAULT_REMOTE
from views_pipeline_core.managers.model import ModelPathManager

model_name = ModelPathManager.get_model_name_from_path(__file__)

ZARR_URL = DEFAULT_REMOTE.zarr_url
REGION = "{c["region"]}"

# Factory name -> the name the model sees
FEATURE_RENAME = {{
    "ged_sb_best": "lr_sb_best",   # state-based fatalities (best estimate)
    "ged_ns_best": "lr_ns_best",   # non-state fatalities
    "ged_os_best": "lr_os_best",   # one-sided violence fatalities
    "{c["identity"]}": "c_id",          # FAO GAUL country code -> identity column
}}


def generate():
    """Data source descriptor (satisfies ModelPathManager.get_queryset() interface)."""
    return {{
        "name": model_name,
        "source": "views-datafactory",
        "zarr_url": ZARR_URL,
        "region": REGION,
        "loa": "{c["loa"]}",
        "features": FEATURE_RENAME,
    }}
'''


def default_manager_import(package_name: str) -> str:
    """The manager a package provides by the platform's naming convention.

    `views-dhurb` -> `views_dhurb.manager.dhurb_manager.DhurbManager`. Derived so that the person
    scaffolding only confirms it (Ousterhout: pull complexity downwards); they can override it.
    """
    stem = package_name.removeprefix("views-").replace("-", "_")
    cls = "".join(part.capitalize() for part in stem.split("_")) + "Manager"
    return f"views_{stem}.manager.{stem}_manager.{cls}"


def main_source(manager_import: str) -> str:
    """`main.py` wired to the model's manager."""
    module, _, cls = manager_import.rpartition(".")
    if not module or not cls:
        raise ValueError(f"manager import must be 'package.module.Class', got {manager_import!r}")
    return f'''from pathlib import Path

from views_pipeline_core.cli import ForecastingModelArgs
from views_pipeline_core.managers import ModelPathManager

from {module} import {cls}

try:
    model_path = ModelPathManager(Path(__file__))
except FileNotFoundError as fnf_error:
    raise RuntimeError(f"File not found: {{fnf_error}}. Check the file path and try again.")
except PermissionError as perm_error:
    raise RuntimeError(f"Permission denied: {{perm_error}}. Check your permissions and try again.")
except Exception as e:
    raise RuntimeError(f"Unexpected error: {{e}}. Check the logs for details.")

if __name__ == "__main__":
    args = ForecastingModelArgs.parse_args()
    manager = {cls}(model_path=model_path)
    if args.sweep:
        manager.execute_sweep_run(args)
    else:
        manager.execute_single_run(args)
'''


def requirement_range(floor: str) -> str:
    """`>=X.Y.Z,<next` for a release floor: next minor below 1.0, next major from 1.0."""
    m = RELEASE_VERSION.match(floor)
    if not m:
        raise ValueError(f"a release floor must be X.Y.Z, got {floor!r}")
    major, minor, _ = (int(g) for g in m.groups())
    upper = f"{major}.{minor + 1}.0" if major == 0 else f"{major + 1}.0.0"
    return f">={floor},<{upper}"


def requirements_source(package_name: str, floor: str) -> str:
    """`requirements.txt`: the engine first (tests/test_algorithm_coherence.py reads the first
    non-comment line as the engine), then the shared lines every data-factory model declares."""
    lines = [f"{package_name}{requirement_range(floor)}", *SHARED_REQUIREMENTS]
    return "\n".join(lines) + "\n"


def set_meta_level(meta_text: str, level: str) -> str:
    """Write the level into the `config_meta.py` the pipeline-core template produced.

    The template leaves `# "level": "pgm",` commented; a model needs it set (#788).
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}, got {level!r}")
    pattern = re.compile(r'^(\s*)# "level": "[a-z]+",.*$', re.M)
    if len(pattern.findall(meta_text)) != 1:
        raise ValueError("config_meta.py does not contain exactly one commented level line")
    return pattern.sub(lambda m: f'{m.group(1)}"level": "{level}",', meta_text)


#: Every scaffolded `run.sh` carries this header after its shebang (189 of them, byte-identical),
#: and tests/test_run_sh_portability.py requires it. views-pipeline-core's template does not emit
#: it (checked on 3.5.0, 3.6.0 and development @ 63384fa), so the builder writes it. Found
#: building #789: the #788 fix had not covered run.sh.
RUN_SH_HEADER = """# GENERATED — do not edit by hand.
# Source: views_pipeline_core.templates.model.template_run_sh, applied by
# tools/scaffold/build_model_scaffold.py. A fix made here reaches one model out of
# 129; fix the template instead (views-models#310, views-pipeline-core#384).
# The only intended per-model variable is `env_path`.
"""


def stamp_run_sh(run_sh_text: str) -> str:
    """Insert RUN_SH_HEADER after the shebang of a freshly generated run.sh (once)."""
    if RUN_SH_HEADER in run_sh_text:
        return run_sh_text
    first, sep, rest = run_sh_text.partition("\n")
    if not first.startswith("#!"):
        raise ValueError("run.sh does not start with a shebang")
    return first + sep + RUN_SH_HEADER + rest
