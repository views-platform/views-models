"""Every tracked config must actually LOAD — not merely carry the right values.

`test_roster_conformance.py` compares 184 individual config values against a reference dict and
passes. It never constructs a `HydraNetConfig`. So a config can satisfy every pinned value and still
be **unloadable**, and the suite stays green.

That is not hypothetical. On 2026-09-07 an emit run over the roster found `bold_comet` and
`heavy_freighter` could not be run at all: both had scheduled sampling active (`ss_schedule='linear'`,
`ss_epsilon_max=0.5`) with `ss_feedback` unset, so it defaulted to `'mean'` and contradicted their own
`rollout_feedback='sample'` — C-259, reported as views-hydranet#295. **Two of eight production
ensemble members had been unrunnable since August and every test passed.**

The validation itself was never missing: `HydraNetConfig` raised correctly, and the platform's
`CoreConfigSniffer` is the wrong layer (it has no knowledge of `ss_feedback`). What was missing was
anything that ran that validation *cheaply, in CI, over every tracked config* instead of only
when someone tried to launch a model.

"Every tracked config" is wider than the roster, and was not always: see `TRACKED_MODELS`.
"""

from __future__ import annotations

import importlib.util
import shlex
from importlib.metadata import version as installed_version
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

# One declaration of the roster, not three. `rusty_bucket`'s modelset was reordered precisely so
# that the two existing declarations could not drift apart; this file must not become a third.
from tests.test_roster_conformance import (
    EXPERIMENT_ARMS,
    ROSTER_MODELS,
    SEED_REPLICATES,
)

#: Every tracked HydraNet config in the repository, in all three categories that exist.
#:
#: The roster is the eight. An experiment arm is a tracked model directory that exists to be
#: trained against one of the eight as a control; it is deliberately NOT a roster member
#: (`test_roster_conformance.EXPERIMENT_ARMS` says why) and so it was invisible to this file
#: until it was named here. It must be, because the defect in the docstring above is one an
#: arm inherits by construction: an arm is a COPY of its control's config with two or three
#: values changed, which copies every latent config fault along with it, and the arm's whole
#: point is that it is launched on rented hardware where a load failure costs provisioning
#: time rather than a second (views-models#552).
#:
#: A seed replicate inherits that reasoning exactly — it is also a copy of a control's config
#: launched on rented hardware — and it is additionally the case that a replicate failing to
#: load wastes a pod whose only purpose is to measure variance, so the loss is the estimate
#: and not just the provisioning time (views-models#565).
#: The ranking-objective pair (views-models#729): five `*_counter` controls and five `*_ranker`
#: arms, seeds 42-46. Declared here and not in `EXPERIMENT_ARMS`, whose value pins they do not
#: fit (whether they should is still open, #729). Until views-models#746 they were in no list,
#: so no test built them, and all five counters were unloadable unnoticed: they carried a
#: `loss_reg_y_max` their body does not read, which views-hydranet refuses.
RANKING_PAIR = tuple(
    f"{seed_name}_{arm}"
    for seed_name in ("calm", "keen", "mellow", "nimble", "quiet")
    for arm in ("counter", "ranker")
)

#: The NB control seed families, `*_lander` and `*_orbiter`, six seed names each. They are the
#: comparator for the HydraNet experiments (views-models#729 lists them as such), and they too
#: were in no list until views-models#746, found by `test_every_hydranet_in_the_repository_is_tracked`.
NB_CONTROL_SEEDS = tuple(
    f"{seed_name}_{family}"
    for seed_name in ("calm", "keen", "mellow", "nimble", "quiet", "rapid")
    for family in ("lander", "orbiter")
)

#: The lognormal experiment (views-models#825): five `*_binomial` controls (`nll_softplus_nb`) and
#: five `*_lognormal` arms (`nll_softplus_lognormal`), seeds 42-46, copies of violet_visitor. They
#: are the first tracked configs that ask for a DIFFERENT views-hydranet (==0.3.0) than the rest
#: (<0.2.0), and 0.1.x refuses the lognormal body. So each model is constructed by the release it
#: declares, and CI installs one release per step: see `test_every_declared_release_is_loaded_in_ci`.
LOGNORMAL_EXPERIMENT = tuple(
    f"{seed_name}_{arm}"
    for seed_name in ("calm", "keen", "mellow", "nimble", "quiet")
    for arm in ("binomial", "lognormal")
)

#: The hurdle experiment (views-models#828; views-hydranet epic #832): arm H `tidal_lantern`
#: (`nll_softplus_truncated_nb`, the zero-truncated NB) and arm N `copper_kettle` (`nll_softplus_nb`),
#: seed 42, copies of calm_binomial. Both ask views-hydranet==0.3.1, a third declared release, so CI
#: has a third step. Their names follow the README rule and say nothing about the arm.
#: 2026-12-23: arm L `russet_lynx` (`nll_softplus_lognormal`) joins, a copy of copper_kettle on 0.3.1.
HURDLE_EXPERIMENT = ("tidal_lantern", "copper_kettle", "russet_lynx")

#: Models that left the roster but whose folders stay, so their configs are still loaded here.
#: 2026-12-27: golden_voyager left rusty_bucket (the maintainer's decision; see
#: ensembles/rusty_bucket/configs/config_modelset.py).
LEFT_THE_ROSTER = ("golden_voyager",)

TRACKED_MODELS = (
    list(ROSTER_MODELS)
    + list(EXPERIMENT_ARMS)
    + list(SEED_REPLICATES)
    + list(RANKING_PAIR)
    + list(NB_CONTROL_SEEDS)
    + list(LOGNORMAL_EXPERIMENT)
    + list(HURDLE_EXPERIMENT)
    + list(LEFT_THE_ROSTER)
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "roster_configs_load.yml"


def _declared_hydranet(model: str) -> SpecifierSet:
    """The views-hydranet range the model's own requirements.txt asks for. Parsed, not grepped."""
    for raw in (MODELS_DIR / model / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and Requirement(line).name == "views-hydranet":
            return Requirement(line).specifier
    raise AssertionError(f"models/{model}/requirements.txt declares no views-hydranet")



def _assemble(model: str) -> dict:
    """Merge the config parts the pipeline merges, plus the `run_type` it supplies at launch."""
    parts: dict = {"run_type": "calibration"}
    configs = MODELS_DIR / model / "configs"
    # ADR-017 Phase 2: a source carries config_maturity.py OR config_deployment.py. The
    # new file wins, as in pipeline-core's load_maturity_config (3.2.0). Read whichever exists.
    maturity_stem = "config_maturity" if (configs / "config_maturity.py").exists() else "config_deployment"
    for stem in ("config_hyperparameters", "config_meta", maturity_stem):
        path = configs / f"{stem}.py"
        if not path.exists():
            continue
        spec = importlib.util.spec_from_file_location(stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        getters = [n for n in dir(mod) if n.startswith("get_")]
        assert getters, f"{path} exposes no get_* function"
        parts.update(getattr(mod, getters[0])())
    return parts


@pytest.mark.parametrize("model", TRACKED_MODELS)
def test_the_tracked_config_can_be_constructed(model):
    """The whole test. If it raises, that model cannot be run — whatever else is green."""
    pytest.importorskip("views_hydranet")
    from views_hydranet.utils.config_initializer import ConfigInitializer

    # A model is constructed by the release it asks for, not by whichever one this run has.
    # The step of the CI job that installs a matching release constructs it; the guard
    # `test_every_declared_release_is_loaded_in_ci` keeps such a step in existence (#825).
    installed = Version(installed_version("views-hydranet"))
    declared = _declared_hydranet(model)
    # prereleases=True: the same rule as the pod runner's own check (stage verify_hydranet_version).
    if not declared.contains(installed, prereleases=True):
        pytest.skip(f"{model} asks views-hydranet{declared}; this run has {installed}")

    try:
        ConfigInitializer(_assemble(model)).get_config()
    except Exception as exc:  # noqa: BLE001 - the failure text is the useful part
        pytest.fail(
            f"{model}'s config does not load, so the model cannot be run:\n{exc}"
        )


@pytest.mark.parametrize("model", TRACKED_MODELS)
def test_scheduled_sampling_declares_its_feedback(model):
    """The specific defect, pinned so it cannot return by a different route.

    A model with scheduled sampling ACTIVE must say what it feeds back. Inactive (`eps_max == 0`)
    is fine unset — that is `violet_visitor`, and it is a legitimate difference, not an oversight.

    Parametrized rather than looping internally so that its scope is declared in the same
    place, and in the same form, as the construction test's — which is what
    `test_every_category_of_tracked_config_is_in_scope` is able to read.
    """
    cfg = _assemble(model)
    active = cfg.get("ss_schedule") and (cfg.get("ss_epsilon_max") or 0) > 0
    assert not (active and not cfg.get("ss_feedback")), (
        f"scheduled sampling is active in {model} but ss_feedback is unset. It defaults to "
        "'mean', which contradicts rollout_feedback='sample' and makes the config unloadable "
        "(C-259, views-hydranet#295)."
    )


def _parametrized_scope(func) -> set[str]:
    """The model names pytest will actually collect for `func`.

    This reads the `parametrize` decorator, not the module-level list the decorator happens
    to be given today. The distinction is the whole point of the test below: the previous
    version of that test compared `TRACKED_MODELS` against the two declarations, so it
    could not see

        -@pytest.mark.parametrize("model", TRACKED_MODELS)
        +@pytest.mark.parametrize("model", ROSTER_MODELS)

    which leaves the arm unconstructed with the full suite green. The only trace that edit
    leaves anywhere is one fewer SKIP, and nobody reads the skip count.
    """
    marks = [m for m in getattr(func, "pytestmark", []) if m.name == "parametrize"]
    assert len(marks) == 1, (
        f"{func.__name__} is no longer parametrized exactly once, so its real scope cannot "
        f"be read here and this guard cannot do its job"
    )
    _argnames, argvalues = marks[0].args
    return set(argvalues)


@pytest.mark.parametrize(
    "func",
    [test_the_tracked_config_can_be_constructed, test_scheduled_sampling_declares_its_feedback],
    ids=lambda f: f.__name__,
)
def test_every_category_of_tracked_config_is_in_scope(func):
    """The guard on this file's own scope, which is where it failed before.

    Renamed from `test_both_categories_...` when the third declaration arrived: a name that
    counts the categories goes stale every time one is added, so it now says "every".

    ⚠️ Known limit, and it cannot be closed here: while `SEED_REPLICATES` is empty, dropping
    `+ list(SEED_REPLICATES)` from `TRACKED_MODELS` leaves `scope == declared` and this guard
    green. It fires the moment a replicate is declared, which is why views-models#567 — the
    PR that declares the first three — must mutation-test this guard rather than inherit it.

    Narrowing a parametrization back to the roster is a one-line edit that leaves every
    other test in the repository green — a smaller parametrization is not a failure. That is
    how `amber_kestrel` came to be pinned by four tests and constructed by none
    (views-models#552), and the first attempt at this guard did not close it: it asserted on
    the list, and the cheaper mutation edits the decorator.

    So this asserts on the collected scope, for every test in this file that has one, and
    compares it against the three source-of-truth declarations read independently.
    """
    declared = (
        set(ROSTER_MODELS) | set(EXPERIMENT_ARMS) | set(SEED_REPLICATES) | set(RANKING_PAIR)
        | set(NB_CONTROL_SEEDS) | set(LOGNORMAL_EXPERIMENT) | set(HURDLE_EXPERIMENT) | set(LEFT_THE_ROSTER)
    )
    scope = _parametrized_scope(func)
    assert scope == declared, (
        f"{func.__name__} runs over {sorted(scope)}, but the tracked configs are "
        f"{sorted(declared)}. Missing: {sorted(declared - scope)}; unexpected: "
        f"{sorted(scope - declared)}. Every model in ROSTER, every experiment arm and every "
        f"seed replicate must be built through HydraNetConfig here; a value pin elsewhere is "
        f"not a substitute (C-259, views-hydranet#295)."
    )
    assert EXPERIMENT_ARMS, (
        "EXPERIMENT_ARMS is empty, so this file is covering the roster only. If the last arm "
        "was genuinely retired, delete this assertion deliberately rather than letting the "
        "next arm arrive unconstructed."
    )


def _every_hydranet_in_the_repository() -> set[str]:
    """Read from the model folders, not from any list in this file or its imports."""
    return {
        path.parts[-3]
        for path in MODELS_DIR.glob("*/configs/config_meta.py")
        if '"algorithm": "HydraNet"' in path.read_text(encoding="utf-8")
    }


def test_every_hydranet_in_the_repository_is_tracked():
    """The gap the guard above cannot see: a HydraNet folder that is in NO declaration.

    `test_every_category_of_tracked_config_is_in_scope` compares the collected scope with the
    declarations, so a model missing from every declaration is missing from both sides and the
    guard stays green. That is how the ten views-models#729 models went unbuilt from
    2026-11-22 to 2026-12-01 while all five counters could not load. This compares against
    the folders themselves.
    """
    found = _every_hydranet_in_the_repository()
    assert len(found) >= 30, f"only {len(found)} HydraNet folders found; the discovery is broken"
    untracked = found - set(TRACKED_MODELS)
    assert not untracked, (
        f"these HydraNet models are in no declaration, so no test constructs their config: "
        f"{sorted(untracked)}. Add each to the list it belongs to."
    )


def _ci_steps_that_load_configs() -> list[set[Version]]:
    """For each workflow step that runs this file: the views-hydranet releases it installs.

    Read from the parsed workflow, token by token, not by searching the file's text: a comment
    naming a release must not count as installing it.
    """
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    loading = []
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            tokens = shlex.split(step.get("run") or "", comments=True)
            if "tests/test_roster_configs_load.py" not in tokens:
                continue
            name = step.get("name", "?")
            pins = [i for i, t in enumerate(tokens) if t.startswith("views-hydranet==")]
            # Each of these left the job green with ten models unconstructed (guard audit, #825):
            # a skipped step, a swallowed failure, a narrowed selection, and pytest running
            # before the install, against the release the PREVIOUS step left behind.
            assert "if" not in step, f"step {name!r} is conditional"
            assert not {"||", "-k", "--deselect"} & set(tokens), f"step {name!r} narrows or masks the run"
            assert pins and max(pins) < tokens.index("pytest"), (
                f"step {name!r} must install views-hydranet before it runs pytest"
            )
            loading.append({
                Version(t.split("==", 1)[1]) for t in tokens if t.startswith("views-hydranet==")
            })
    return loading


def test_every_declared_release_is_loaded_in_ci():
    """A model skipped for its release must be constructed by another CI step, or by none.

    The construction test skips a model whose declared views-hydranet does not contain the
    installed one (#825). That is only safe while CI has a step that installs a release the
    model accepts AND runs this file in the same step. Without this guard, deleting that step
    would turn the ten #825 constructions into ten skips and leave the job green.
    """
    steps = _ci_steps_that_load_configs()
    assert steps and all(steps), (
        f"{WORKFLOW.name}: expected every step that runs this file to install views-hydranet==X "
        f"in the same step; found {steps}"
    )
    unloaded = {
        model: str(_declared_hydranet(model))
        for model in TRACKED_MODELS
        if not any(release in _declared_hydranet(model) for step in steps for release in step)
    }
    assert not unloaded, (
        f"no step of {WORKFLOW.name} installs a views-hydranet these models accept, so CI "
        f"never constructs them: {unloaded}"
    )
