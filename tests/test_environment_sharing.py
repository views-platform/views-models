"""Which conda environment each launcher uses, and who it shares it with (C-115, C-116).

131 `requirements.txt` resolve into **11 environments**. `run.sh` pip-installs only
its own file into that shared prefix and never uninstalls, so an environment's
contents depend on which tenant ran last. Measured consequences, both directions:

    declared but absent   `ensembles/skinny_love` declared views-frames>=1.7.0,<2.0.0
                          while `envs/views_ensemble` had it not installed — and the
                          model completed a run in that state (2026-07-22, wandb
                          atomic-jazz-101). The declaration was removed in PR #325.
    present, undeclared   27 models receive views-datafactory because a co-tenant
                          declares it; in `envs/views-baseline` only 10 of 29 did before
                          epic #595's sixteen members joined that env (now 45 tenants, and
                          all sixteen declare it, so 26 of 45).

The tests here guard the one case where that sharing is not merely misleading but
**silently wrong**, and they exist because the trap is invisible: it looks like a typo.
"""

from pathlib import Path
import re
import subprocess

import pytest

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

pytestmark = pytest.mark.green

REPO_ROOT = Path(__file__).resolve().parents[1]
# Two declaration shapes, because there are two kinds of launcher. Models and ensembles
# carry the conda prefix inline; postprocessors name it and let the shared delivery body
# build the path (ADR-022). Both are a launcher naming its environment, which is the only
# thing this file is about — matching one and not the other would silently drop a whole
# class of launcher from the mapping below.
_ENV_PATH = re.compile(
    r'^(?:env_path="\$project_path/envs/(?P<env>[^"]+)"'
    r'|POSTPROCESSOR_ENV_NAME="(?P<env_name>[^"]+)")',
    re.M,
)

# ── the trap, and why it is currently defused ─────────────────────────
# These two directory names differ by ONE character, and that character used to be
# load-bearing. Their tenants declared mutually unsatisfiable versions:
#
#   envs/views_r2darts2  (22 tenants)  views-r2darts2==0.1.0  x12
#                                      views-r2darts2>=0.1.0  x10
#   envs/views-r2darts2  ( 9 tenants)  views-r2darts2>=1.0.0,<2.0.0
#
# Merging the names — the obvious tidy-up, and what a regenerated run.sh would do —
# put both in one prefix, where run.sh installs each tenant's file with no uninstall
# and the resolved version becomes whatever ran last. There is no error: pip reports
# success, the models train, and half of them forecast with the wrong algorithm
# version. Registered as **C-115, Tier 1**.
#
# **Since #317 every r2darts2 tenant declares one spec** (31 then; 42 since #489 added the
# eleven pgm models) — `views-r2darts2[manager]>=0.2.3,<0.3.0` since #485 (2026-09-19);
# `>=0.1.1,<0.2.0` before — so there is
# nothing left for a merge to resolve differently and the Tier-1 hazard above cannot
# currently fire. The two directories still exist; the reason they had to has gone.
#
# One spec is what defuses this — not which spec. If any future change reintroduces a
# second r2darts2 spec across these two prefixes, C-115 is armed again.
#
# The measurement that forced it is worth keeping, because the old comment asserted a
# falsehood for a month: **`==0.1.0` was never on PyPI**. The tag exists, the publish
# workflow fires on GitHub Release, and 0.1.0 never got one. `>=1.0.0,<2.0.0` was never
# satisfiable either. So 21 of the 31 could not install at all, while this comment, the
# register and two issues all described `==0.1.0` as the safe, pinned one.
#
# The invariant below is kept and still earns its place: it is about ANY package whose
# specs cannot co-resolve in one prefix, and one spec today does not stop two tomorrow.
#
# This is enforced by test_no_environment_holds_mutually_unsatisfiable_specs below,
# which asserts the invariant rather than the directory names — a single model moved
# between the two environments is as dangerous as a rename, and a name-based check
# passes it.

# pip accepts these as requirements.txt lines; PEP 508 does not parse them.
_BARE_URL_PREFIXES = ("git+", "http://", "https://", "-e ", "-r ", "--")


def _env_by_launcher():
    out = subprocess.run(
        ["git", "ls-files", "-z", "*run.sh"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    mapping = {}
    for name in out.split("\0"):
        if not name:
            continue
        match = _ENV_PATH.search((REPO_ROOT / name).read_text(encoding="utf-8"))
        if match:
            mapping[name] = match.group("env") or match.group("env_name")
    return mapping


def _candidate_versions(specifier_sets):
    """Versions worth testing: every version named, plus its immediate successors.

    Enough to decide satisfiability for the range shapes this repo uses (`==`,
    `>=`, `<`), without pretending to solve it in general.
    """
    seen = set()
    for spec_set in specifier_sets:
        for spec in spec_set:
            try:
                base = Version(spec.version)
            except InvalidVersion:
                continue
            major, minor, micro = base.major, base.minor, base.micro
            seen.update({
                str(base),
                f"{major}.{minor}.{micro + 1}",
                f"{major}.{minor + 1}.0",
                f"{major + 1}.0.0",
            })
    return seen


def test_no_environment_holds_mutually_unsatisfiable_specs():
    """The real invariant: co-tenants of one environment must be able to agree.

    Two models sharing a conda prefix while declaring specs with no version in
    common cannot both get what they asked for. `run.sh` installs each tenant's
    file into the shared prefix and never uninstalls, so pip reports success to
    both and the resolved version is whichever ran last — no error, wrong output.

    This is asserted over the actual (environment, spec) pairs rather than over
    directory *names*, because the dangerous change is not only the full rename:
    moving a single `==0.1.0` model into the `>=1.0.0,<2.0.0` environment breaks
    it just as thoroughly and would leave both names in place. An earlier draft of
    this test checked the names and passed that scenario. See **C-115**.
    """
    launcher_env = _env_by_launcher()
    by_env = {}
    for launcher, env in launcher_env.items():
        req = REPO_ROOT / Path(launcher).parent / "requirements.txt"
        if not req.is_file():
            continue
        for raw in req.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith(_BARE_URL_PREFIXES):
                continue
            try:
                parsed = Requirement(line)
            except InvalidRequirement:
                continue
            if parsed.url:
                continue
            by_env.setdefault(env, {}).setdefault(parsed.name, {}).setdefault(
                str(parsed.specifier), []
            ).append(launcher)

    conflicts = []
    for env, packages in sorted(by_env.items()):
        for package, variants in sorted(packages.items()):
            if len(variants) < 2:
                continue
            spec_sets = [SpecifierSet(s) for s in variants]
            combined = SpecifierSet(",".join(variants))
            candidates = _candidate_versions(spec_sets)
            if not any(combined.contains(v, prereleases=True) for v in candidates):
                detail = "; ".join(
                    f"{spec or '(none)'} <- {len(files)} model(s), e.g. {files[0]}"
                    for spec, files in sorted(variants.items())
                )
                conflicts.append(f"  envs/{env}: {package}: {detail}")

    assert not conflicts, (
        "an environment's tenants declare specs with no version in common — pip will "
        "report success to each and the resolved version will be whichever ran last:\n"
        + "\n".join(conflicts)
        + "\n\nIf this appeared after renaming or merging environment directories, "
        "revert that: envs/views_r2darts2 and envs/views-r2darts2 are kept apart on "
        "purpose (C-115). Reconcile the specs before unifying the names."
    )


def test_every_launcher_names_an_environment():
    """A launcher with no `env_path` would install into whatever is active."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "*run.sh"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    all_launchers = {n for n in out.split("\0") if n and n != "monthly_run.sh"}
    resolved = set(_env_by_launcher())
    missing = sorted(all_launchers - resolved)
    assert not missing, (
        "run.sh with no `env_path=\"$project_path/envs/...\"` line — it would install "
        "into whichever environment happened to be active:\n"
        + "\n".join(f"  {n}" for n in missing)
    )


def test_environment_sharing_is_recorded_not_discovered():
    """Pin the tenant counts, so a change to who-shares-what is a visible diff.

    This is a characterization test: it asserts nothing about what the numbers
    *should* be, only that changing them is deliberate. Adding a model to a
    37-tenant environment is currently a silent act; this makes it a review
    comment. Update the expected mapping when the change is intended.
    """
    counts = {}
    for env in _env_by_launcher().values():
        counts[env] = counts.get(env, 0) + 1

    expected = {
        # 37 -> 29: the eight temporary_* scaffold models (views-baseline clones, retired by
        # rusty_bucket's own modelset config) were deleted in the 2026-09 roster cleanup.
        # 29 -> 45: epic #595's sixteen chrome_box members — eight pgm (*_sparrow, #596) and
        # eight cm (*_condor, #597) — all run on views-baseline. ⚠️ Per C-116 each of them now
        # inherits every package its 44 co-tenants install, which is why their
        # requirements.txt declares views-pipeline-core DIRECTLY rather than relying on
        # views-baseline's own floor: views-baseline 1.0.2 floors it at >=3.0.0, below the
        # 3.2.0 that can read configs/config_maturity.py, and an env holding exactly 3.0.0
        # satisfies that range, upgrades nothing, and dies on a missing config_deployment.py.
        # That is #594, and it broke Hop A on 2026-10-22.
        # 45 -> 55 on 2026-11-03: the ten views-models#695 smoothed climatology arms, which
        # install into this prefix like every other views-baseline source. ⚠️ They float the
        # prefix to views-baseline >=1.1.0 — the first release carrying the three smoothed
        # algorithms — and a shared prefix means the other 45 tenants get 1.1.0 too. That is
        # safe in the direction it runs (the floor is nested inside their <2.0.0 ceiling and
        # pip does not downgrade to meet a floor already met) and is recorded in this file's
        # divergence register rather than left to be rediscovered.
        #: 55 -> 66 on 2026-11-12: the eleven comparison models of #717/#730/#731. Every one
        #: inherits what its 65 co-tenants install (C-116), which is why this is recorded here
        #: rather than discovered.
        # 66 -> 70 on 2026-11-17: the four moving-window models (#736, #716). They raise the
        # prefix's views-baseline floor to >=1.5.0, which every co-tenant then installs — the
        # C-116 inheritance this test exists to make visible. Satisfiable with all 70: same
        # ceiling, strictly higher floor.
        # 72 -> 74 on 2026-12-11: fast_cheetah and high_roller, #801's data-factory zero and
        # last-month baselines. They declare views-baseline >=1.0.2, below the prefix's existing
        # floors, so they raise nothing for their co-tenants.
        # 74 -> 72 on 2026-12-12: both removed (duplicates of existing baselines, #801).
        "views-baseline": 72,
        "views_stepshifter": 32,
        # 22 -> 33: the eleven pgm datafactory r2darts2 models from staging_202608 (#489).
        "views_r2darts2": 33,
        # 13 -> 15: epic #595 S3's two ensembles, `chrome_box` and `chrome_crate`. They
        # share `envs/views_ensemble` with the other thirteen because their run.sh is a
        # byte copy of the generated launcher, which is what sets env_path — an ensemble
        # with its own environment would be a deliberate act, not a side effect.
        # ⚠️ This environment's tenants are additionally pinned BY NAME below; the comment
        # above claims the two new ensembles specifically, and a count cannot check that.
        "views_ensemble": 15,
        "views-r2darts2": 9,
        # 8 -> 9: models/amber_kestrel, the truncated-body / soft-gate arm of the
        # views-hydranet#396 composition experiment. It shares the roster's environment
        # deliberately — an arm that installed a different stack would confound the
        # composition change with the dependency change (C-116).
        # 9 -> 10: models/copper_kestrel, the pos_weight arm, whose control IS
        # amber_kestrel. Its requirements.txt is byte-identical to amber_kestrel's and
        # tests/test_roster_conformance.py asserts that, so sharing the environment is not
        # a convenience here — a different stack would confound the one variable.
        # 10 -> 13 on 2026-10-19: models/{silver,bronze,cobalt}_kestrel, the three SEED
        # REPLICATES of amber_kestrel (views-models#567). Sharing the environment is not a
        # convenience for these three — it is the measurement. They exist to produce σ̂, the
        # run-to-run variance at FIXED config, so a dependency difference between them would
        # be counted as run-to-run variance and inflate the very number they are for. Their
        # requirements.txt files are byte-identical to amber_kestrel's and
        # tests/test_roster_conformance.py asserts that (C-116).
        # 13 -> 15 on 2026-10-19: models/{indigo,russet}_kestrel, the two zero-decay
        # intervention arms (views-models#568). Each varies weight_decay alone against a
        # seed-matched control, so a dependency difference would be a SECOND variable in a
        # one-variable contrast (C-116). requirements.txt byte-identical to the control's.
        # 15 -> 19 on 2026-11-02: models/{ctlfullzero,upctwofullzero}_{fortytwo,fortythree},
        # EXP-02's four 300-lesson arms (views-models#685). Two architecture arms and their
        # two seed-matched controls: `upctwofullzero_*` vary `model` alone against
        # `ctlfullzero_*` of the SAME seed, never across seeds, because P-23 is a within-seed
        # sign test. A dependency difference between an arm and its control would be a second
        # variable in a one-variable contrast, and between the two seeds of one family it
        # would land inside the variance estimate (C-116). requirements.txt is byte-identical
        # across all four (md5 57be5d42ab81728d801dfcb79bea7780).
        # 19 -> 27 on 2026-11-03: EXP-03's eight arms, seeds 44-47. Four more within-seed pairs,
        # bought to estimate sigma at 5 degrees of freedom instead of 1 — the h36 between-seed sd
        # (0.0049) and the within-seed MDE (0.0047) came out the same size on EXP-02, so the
        # effect sits below both and the noise estimate itself rests on one dof. Sharing the
        # prefix is the measurement, not a convenience: a dependency difference between an arm
        # and its seed-matched control would be a second variable in a one-variable contrast, and
        # between seeds it would land inside the variance being bought (C-116).
        #: 27 -> 37 on 2026-11-12: the ten #729 arms. Each inherits what its 36 co-tenants
        #: install (C-116).
        #: 37 -> 29 on 2026-12-24: the eight FAO models moved to envs/views-hydranet-0.3.1
        #: (views-datafactory#841; the maintainer's decision to train them on 0.3.1).
        "views-hydranet": 29,
        # 7 -> 6: fake_model (a views-stepshifter tenant) deleted in the same cleanup.
        "views-stepshifter": 6,
        # 1 -> 2: un_crafd joined un_fao in this prefix (#333). Both install the same
        # views-postprocessing package, so sharing one environment is deliberate.
        "views-postprocessing": 2,
        # views-dhurb: 1 on 2026-12-05, models/amber_heron (#789), the package's first source; alone
        # in its prefix, so it inherits nothing from co-tenants (C-116).
        "views-dhurb": 1,
        # views-markov: 1 on 2026-12-11, models/first_gambler (#801), the package's first
        # source; alone in its prefix (C-116).
        # 1 -> 2 the same day: thick_whale, first_gambler with the glm learner (#801).
        "views-markov": 2,
        # views-hydranet-0.3: 10 on 2026-12-21, the lognormal experiment of #825. Its ten models
        # ask views-hydranet==0.3.0 while the 37 tenants of envs/views-hydranet ask <0.2.0, and one
        # prefix cannot hold both (test_no_environment_holds_mutually_unsatisfiable_specs, C-115).
        # So their run.sh names their own prefix: a deliberate act, the only difference from the
        # violet_visitor launcher they were copied from. All ten share it, because control and
        # treatment must install the same code (C-116).
        "views-hydranet-0.3": 10,
        # views-hydranet-0.3.1: 2 on 2026-12-22, the hurdle experiment of #828 (tidal_lantern,
        # copper_kettle). They ask ==0.3.1, which neither envs/views-hydranet (<0.2.0) nor
        # envs/views-hydranet-0.3 (==0.3.0) can hold beside its tenants (C-115). Both arms share
        # it, so control and treatment install the same code (C-116).
        # 2 -> 3 on 2026-12-23: russet_lynx, the lognormal arm of #828.
        # 3 -> 11 on 2026-12-24: the eight FAO models (purple_alien, violet_visitor, pink_pirate,
        # blue_stranger, bold_comet, bright_starship, heavy_freighter, blazing_meteor), moved to
        # ==0.3.1 for the December 2026 delivery (views-datafactory#841). The maintainer allowed
        # the one-line env_path change in their run.sh the same day.
        # 11 -> 15 on 2026-12-26: the four new FAO ensemble members (azure_drifter, crimson_rover,
        # golden_voyager, silent_cruiser), copies of violet_visitor, so on its prefix by construction.
        "views-hydranet-0.3.1": 15,
        "views-graphdb": 1,
        #: `views-seldon: 1` and `views-faoapi: 1` REMOVED 2026-11-29 (#284) with
        #: `apis/seldon_api/` and `apis/un_fao/`. Each prefix had exactly one tenant — the
        #: launcher's own `run.sh` — so both entries went to zero rather than losing a
        #: co-tenant, and no surviving source's dependency set changed. `views-faoapi`'s
        #: service is started by systemd from that repo (its ADR-034); `views-seldon` named
        #: a package that has never existed on PyPI or GitHub.
        #:
        #: ⚠️ This test is why the census belongs here and not in a grep. The #284 audit
        #: searched for the string `apis/` across tools, tests and CI and concluded nothing
        #: enumerated the launchers. This test did — keyed on the **environment name** that
        #: `run.sh` declares, not on the folder path, so the path search could not see it.
        #: It is the characterization test doing exactly its job: a deletion that looked
        #: inert from one angle moved a recorded number. Do not replace it with a search.
    }
    assert counts == expected, (
        "the environment -> tenant mapping changed.\n"
        f"  expected: {dict(sorted(expected.items()))}\n"
        f"  actual:   {dict(sorted(counts.items()))}\n"
        "If deliberate, update `expected` in this test. If you are adding a model, "
        "note that it inherits every package its co-tenants install (C-116)."
    )


def test_the_ensemble_environments_tenants_are_pinned_by_name():
    """⛔ The census above is a set of CARDINALITIES, and a cardinality cannot see a
    compensating swap. Moving `chrome_box` off `envs/views_ensemble` onto `views-baseline`
    and any one `views-baseline` model the other way leaves both counts unchanged and the
    census green — while the comment beside `"views_ensemble": 15` goes on claiming the
    two S3 ensembles are there, and the claim that an ensemble with its own environment
    "would be a deliberate act, not a side effect" stops being checked by anything.

    So for this one environment — the one epic #595 S3 changed — the tenants are pinned by
    name. The other environments remain a count-only census: they are a deliberate
    characterization test over ~180 launchers, and converting all of them is a fleet-wide
    change, not S3's. ⚠️ A compensating swap between any two of THOSE is still invisible,
    which is a known hole and is recorded as one rather than implied away.
    """
    tenants = sorted(
        Path(launcher).parent.name
        for launcher, env in _env_by_launcher().items()
        if env == "views_ensemble"
    )
    assert tenants == [
        "chrome_box",        # epic #595 S3 (#598), the pgm reconciling side
        "chrome_crate",      # epic #595 S3 (#598), its cm twin
        "chunky_bunny",
        "cruel_summer",
        "first_love",
        "golden_hour",
        "pink_ponyclub",
        "rude_boy",
        "rusty_bucket",
        "skinny_love",
        "stellar_horizon",
        "synthetic_chant",
        "synthetic_choir",
        "synthetic_chorus",
        "white_mustang",
    ], (
        "the tenants of envs/views_ensemble are not the fifteen ensembles this test "
        f"names: {tenants}. An ensemble leaving this environment, or a model joining it, "
        "is a deliberate act — update the list and say why in the diff."
    )


# ── the provenance record (C-117) ─────────────────────────────────────

def test_environment_snapshots_are_not_gitignored():
    """`.gitignore` must not swallow the one artifact that exists to be committed.

    `monthly_run.sh` writes a `pip freeze` per environment into
    `reports/env_snapshots/`, so the package versions behind a delivered forecast
    survive the laptop that produced them (C-117). A blanket `*.txt` rule
    (`.gitignore:275`) covers exactly that filename, and the negation added beside
    it is the only thing keeping these tracked.

    This repo has already lost a file to a blanket rule once: `.gitignore`'s `*.yml`
    silently swallowed a new workflow, `git add` reported it, and the commit went
    through without it. The check costs nothing; discovering it in six months, when
    the snapshots were the point, costs everything they were for.
    """
    probe = "reports/env_snapshots/20260803T000709Z__views_ensemble.txt"
    # Without -v, `check-ignore` exits 0 only when the path is genuinely IGNORED.
    # With -v it also exits 0 when the winning rule is a NEGATION, which is the
    # opposite verdict — the first draft of this test read that as "ignored".
    verdict = subprocess.run(
        ["git", "check-ignore", "-q", probe],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    explain = subprocess.run(
        ["git", "check-ignore", "-v", probe],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert verdict.returncode != 0, (
        f"{probe} is gitignored by: {explain.stdout.strip()}\n"
        "Environment snapshots exist to be committed — a snapshot that is not in git "
        "is exactly as ephemeral as the environment it describes (C-117)."
    )


def test_monthly_run_captures_a_snapshot_after_the_run_not_before():
    """Order matters: `run.sh` may install into the environment as it starts.

    A snapshot taken first would describe what was there beforehand, which is not
    what produced the forecast.
    """
    script = (REPO_ROOT / "monthly_run.sh").read_text(encoding="utf-8")
    body = script[script.index("run_folder () {"):]
    run_call = body.index("bash run.sh")
    capture_call = body.index("capture_env_snapshot")
    assert capture_call > run_call, (
        "monthly_run.sh captures the environment snapshot before running the folder; "
        "it must be captured after, or it describes the wrong environment."
    )
