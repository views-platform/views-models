"""`tools/credentials/platform_env.sh` — the one writer of the Appwrite environment (#308, #309).

These are **behavioural** tests: each one sources the real shell file against a fixture
registry and asserts on exit codes and stderr. The tests they replace grepped `run.sh` for
strings, which was the best available when the logic was inline and unreachable — a string
test cannot tell "the code does this" from "a comment mentions this", which is C-57 and
which those tests actually tripped over once.

Two rules under test:

* **#308** — an unresolvable or unreadable registry is fatal. Warning and continuing does
  not save the run; it moves the failure to the datastore boundary minutes later, where it
  describes a symptom instead of a cause.
* **#309** — coordinates come from the registry and the secret from the operator. `.env`
  declaring a coordinate the registry owns is a data race decided by line order, so it is
  reported as an error rather than resolved by precedence.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.green]

REPO_ROOT = Path(__file__).resolve().parent.parent
PLATFORM_ENV = REPO_ROOT / "tools" / "credentials" / "platform_env.sh"

pytest.importorskip("tomllib", reason="registry_to_env needs Python 3.11+ for tomllib")

REGISTRY = """
[connection.APPWRITE_ENDPOINT]
class = "connection"
value = "https://fixture.test/v1"

[target.APPWRITE_UNFAO_BUCKET_ID]
class = "target"
value = "unfao_bucket"
"""


@pytest.fixture
def repo(tmp_path):
    """A minimal fake checkout carrying only what platform_env.sh needs."""
    (tmp_path / "tools" / "credentials").mkdir(parents=True)
    shutil.copy(PLATFORM_ENV, tmp_path / "tools" / "credentials" / "platform_env.sh")
    shutil.copy(
        REPO_ROOT / "tools" / "credentials" / "registry_to_env.py",
        tmp_path / "tools" / "credentials" / "registry_to_env.py",
    )
    (tmp_path / "registry.toml").write_text(REGISTRY, encoding="utf-8")
    return tmp_path


def call(repo, snippet, registry=None, env_extra=None):
    """Source platform_env.sh in the fake repo and run `snippet`."""
    env = dict(os.environ)
    # The interpreter running these tests can read the registry; make it the one on PATH.
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    env["APPWRITE_REGISTRY"] = str(registry if registry is not None else repo / "registry.toml")
    for key in ("APPWRITE_ENDPOINT", "APPWRITE_UNFAO_BUCKET_ID", "APPWRITE_DATASTORE_API_KEY"):
        env.pop(key, None)
    env.update(env_extra or {})
    return subprocess.run(
        ["bash", "-c", f'. "{repo}/tools/credentials/platform_env.sh"\n{snippet}'],
        capture_output=True, text=True, env=env, timeout=60,
    )


# ── #308: absence and unreadability are both fatal ────────────────────────────────────

def test_missing_registry_is_fatal_and_names_the_path_and_the_override(repo):
    result = call(repo, "platform_env_require_registry", registry="/nonexistent/registry.toml")
    assert result.returncode == 1
    assert "/nonexistent/registry.toml" in result.stderr, "must name the path it tried"
    assert "APPWRITE_REGISTRY=" in result.stderr, (
        "must name the override — the person hitting this has a different layout and "
        "needs the escape hatch, not a diagnosis"
    )


def test_unreadable_registry_is_fatal(repo):
    (repo / "broken.toml").write_text("this is not = valid = toml [[[", encoding="utf-8")
    result = call(repo, "platform_env_coordinates", registry=repo / "broken.toml")
    assert result.returncode == 1, "a registry that exists but will not parse is not a source"
    assert "could not be read" in result.stderr


def test_registry_declaring_no_coordinates_is_fatal(repo):
    """Silence here would export nothing and let validation pass on an empty set."""
    (repo / "empty.toml").write_text("[meta]\nnote = 'nothing here'\n", encoding="utf-8")
    result = call(repo, "platform_env_coordinates", registry=repo / "empty.toml")
    assert result.returncode == 1
    assert "declared no coordinates" in result.stderr


@pytest.mark.red
def test_a_failed_read_does_not_report_success(repo):
    """The bug this file shipped with, pinned so it cannot return.

    The first draft captured the exit status inside `if ! cmd; then status=$?; fi`, where
    `$?` is the status of the NEGATION — 0, because the negation succeeded. Every caller
    then reported success while exporting nothing: the same shape as a write path that
    logs "uploaded successfully" and uploads nothing.
    """
    result = call(
        repo,
        'platform_env_load; echo "LOAD=$?"\nplatform_env_validate; echo "VALIDATE=$?"',
        registry="/nonexistent/registry.toml",
    )
    assert "LOAD=1" in result.stdout, "a failed load must not report success"
    assert "VALIDATE=1" in result.stdout, "validation must not pass on an unloaded environment"


# ── #309: one writer ──────────────────────────────────────────────────────────────────

def test_env_declaring_a_registry_owned_coordinate_is_fatal(repo):
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=fake\nAPPWRITE_ENDPOINT=https://wrong.example\n",
        encoding="utf-8",
    )
    result = call(repo, "platform_env_assert_no_env_conflicts")
    assert result.returncode == 1
    assert "APPWRITE_ENDPOINT" in result.stderr, "must name the variable"
    assert str(repo / ".env") in result.stderr, "must name .env as one source"
    assert "registry" in result.stderr.lower(), "must name the registry as the other"


def test_env_carrying_only_the_secret_is_fine(repo):
    (repo / ".env").write_text("APPWRITE_DATASTORE_API_KEY=fake\n", encoding="utf-8")
    assert call(repo, "platform_env_assert_no_env_conflicts").returncode == 0


def test_coordinates_are_exported_from_the_registry(repo):
    (repo / ".env").write_text("APPWRITE_DATASTORE_API_KEY=fake\n", encoding="utf-8")
    result = call(repo, 'platform_env_load && echo "E=$APPWRITE_ENDPOINT B=$APPWRITE_UNFAO_BUCKET_ID"')
    assert result.returncode == 0, result.stderr
    assert "E=https://fixture.test/v1 B=unfao_bucket" in result.stdout


def test_an_absent_secret_is_fatal_and_names_the_variable(repo):
    """No `.env`, so the secret is absent. The contract is that the NAME is reported.

    Asserting on the word "missing" would pin the wording rather than the contract: after
    the C-112 fix the gap is caught earlier, by `platform_env_export_secret`, whose message
    is more specific ("is not set and <path> does not exist"). Naming the variable is what
    a person needs; the phrasing is not the promise.
    """
    result = call(repo, "platform_env_load; echo STATUS=$?")
    assert "STATUS=0" not in result.stdout, "an absent secret must be fatal"
    assert "APPWRITE_DATASTORE_API_KEY" in result.stderr, (
        "the failure must name the variable, not just report a count"
    )


def test_the_secret_value_is_never_rendered(repo):
    """A check that prints a credential to prove it found one has published it."""
    sentinel = "SENTINEL-SECRET-MUST-NOT-APPEAR"
    (repo / ".env").write_text(f"APPWRITE_DATASTORE_API_KEY={sentinel}\n", encoding="utf-8")
    result = call(repo, "platform_env_load && platform_env_validate")
    assert result.returncode == 0, result.stderr
    assert sentinel not in result.stdout and sentinel not in result.stderr


# ── sourcing must be inert ────────────────────────────────────────────────────────────

def test_sourcing_has_no_side_effects(repo):
    """A library that mutates the environment on source cannot be reasoned about.

    Both halves are measured **inside one bash process**, so the comparison cannot be
    perturbed by the ambient environment. The first version built the two sides through
    different code paths — one via `call()` (which pops three Appwrite variables), one via
    raw `os.environ` — and so failed spuriously whenever the developer's shell already had
    those variables set, which is the normal state after sourcing the file by hand.
    """
    result = call(repo, f'''
        before="$(env | sort)"
        . "{repo}/tools/credentials/platform_env.sh"
        after="$(env | sort)"
        if [ "$before" = "$after" ]; then echo UNCHANGED; else
          echo CHANGED; diff <(echo "$before") <(echo "$after") | head -20
        fi
    ''')
    assert "UNCHANGED" in result.stdout, (
        f"sourcing platform_env.sh changed the environment — it must only define "
        f"functions.\n{result.stdout}\n{result.stderr}"
    )


@pytest.mark.red
def test_a_set_but_unexported_secret_is_promoted_not_skipped(repo):
    """C-112, and the bug this PR shipped with before review caught it.

    `un_fao/run.sh` sources `.env` early for GITHUB_TOKEN, which leaves the secret as a
    SHELL variable. A guard that tests `[ -n "$VAR" ]` sees a value and skips the export,
    so the child process receives nothing while every check reports success. Exported
    scope is the only scope that answers "will the child see this?".
    """
    (repo / ".env").write_text("APPWRITE_DATASTORE_API_KEY=fake-secret\n", encoding="utf-8")
    result = call(repo, f'''
        . "{repo}/.env"                 # set, NOT exported — the run.sh sequence
        platform_env_export_secret || echo "EXPORT_FAILED"
        python -c 'import os; print("CHILD=" + ("yes" if os.environ.get("APPWRITE_DATASTORE_API_KEY") else "no"))'
    ''')
    assert "CHILD=yes" in result.stdout, (
        f"a set-but-unexported secret was skipped rather than promoted, so the child got "
        f"nothing — #293 reintroduced (C-112).\n{result.stdout}\n{result.stderr}"
    )


@pytest.mark.red
def test_an_unsourceable_env_is_fatal_not_swallowed(repo):
    """`|| true` on the source would report success with the secret unset."""
    (repo / ".env").write_text('APPWRITE_DATASTORE_API_KEY="unterminated\n', encoding="utf-8")
    result = call(repo, 'platform_env_export_secret; echo "STATUS=$?"')
    assert "STATUS=0" not in result.stdout, (
        f"a .env that fails to source reported success.\n{result.stdout}\n{result.stderr}"
    )


@pytest.mark.red
def test_is_exported_handles_readonly_and_empty_and_prefixes(repo):
    """`export -p | grep '^declare -x NAME='` was wrong three ways; `compgen -e` is not.

    Bash prints `declare -rx NAME=` for a readonly export, so the original pattern reported
    a variable the child demonstrably receives as unavailable — the same category of error
    as the bug it was written to fix.
    """
    result = call(repo, '''
        export RO=x; readonly RO
        export EMPTYV=""
        platform_env_is_exported RO      && echo "RO=yes"      || echo "RO=no"
        platform_env_is_exported EMPTYV  && echo "EMPTY=yes"   || echo "EMPTY=no"
        platform_env_is_exported ROX     && echo "PREFIX=yes"  || echo "PREFIX=no"
        NOTEXPORTED=1
        platform_env_is_exported NOTEXPORTED && echo "LOCAL=yes" || echo "LOCAL=no"
    ''')
    assert "RO=yes" in result.stdout, "readonly+exported is still exported"
    assert "EMPTY=yes" in result.stdout, "exported-but-empty is still exported"
    assert "PREFIX=no" in result.stdout, "must not match a name that merely shares a prefix"
    assert "LOCAL=no" in result.stdout, "a shell-local variable is not exported"


def test_the_registry_is_read_once_per_load_not_once_per_step(repo, tmp_path):
    """`platform_env_load` runs three functions that each need the registry.

    Without a cache that is three subprocess spawns and three TOML parses per launcher
    invocation, across ~130 launchers. The first memoisation attempt assigned the cache
    inside a command substitution — a subshell — so it silently saved nothing.
    """
    counter = tmp_path / "pycalls"
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    real = Path(sys.executable)
    (shim_dir / "python").write_text(
        f'#!/bin/bash\necho x >> "{counter}"\nexec "{real}" "$@"\n', encoding="utf-8"
    )
    (shim_dir / "python").chmod(0o755)

    (repo / ".env").write_text("APPWRITE_DATASTORE_API_KEY=fake\n", encoding="utf-8")
    env_extra = {"PATH": f"{shim_dir}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    result = call(repo, "platform_env_load", env_extra=env_extra)
    assert result.returncode == 0, result.stderr

    spawns = counter.read_text().count("x") if counter.exists() else 0
    assert spawns == 1, (
        f"the registry was read {spawns} times in one platform_env_load; the cache is not "
        f"reaching the caller's shell (assigning it inside $(...) does nothing)"
    )


def test_the_probe_is_silent_and_non_fatal_when_there_is_no_env(repo):
    """`bootstrap.sh` must be able to ask "is the secret there?" on a virgin machine.

    The fatal `platform_env_export_secret` cannot answer it: with no `.env` it printed
    "FATAL: ... does not exist. Run ./bootstrap.sh" — at the person running
    ./bootstrap.sh. A setup script whose first output is a false FATAL and circular
    advice has failed at the one job #311 gave it.
    """
    result = call(repo, 'platform_env_secret_available; echo "STATUS=$?"')
    assert "STATUS=1" in result.stdout, "no .env means the secret is not available"
    assert "FATAL" not in result.stderr, (
        f"the probe must be silent — it is called before the machine is set up.\n"
        f"{result.stderr}"
    )
    assert result.stderr.strip() == "", f"the probe printed: {result.stderr!r}"


@pytest.mark.parametrize(
    "line,available,why",
    [
        ("APPWRITE_DATASTORE_API_KEY=fake", True, "a plain value is available"),
        ("export APPWRITE_DATASTORE_API_KEY=fake", True, "the export prefix is allowed"),
        ('APPWRITE_DATASTORE_API_KEY="fake"', True, "double quotes are stripped"),
        ("APPWRITE_DATASTORE_API_KEY='fake'", True, "single quotes are stripped"),
        ("APPWRITE_DATASTORE_API_KEY=a=b=c", True, "a value containing '=' survives"),
        ("APPWRITE_DATASTORE_API_KEY=", False, "declared-but-empty is not available"),
        # The case the round-2 fix addressed and which nothing tested: a trailing-`.`
        # regex matches the opening quote, so `NAME=""` read as available, routing
        # bootstrap into the fatal path and re-creating the circular
        # "Run ./bootstrap.sh" advice for a different input. Reverting the quote
        # stripping must turn this red.
        ('APPWRITE_DATASTORE_API_KEY=""', False, "QUOTED-empty is not available either"),
        ("APPWRITE_DATASTORE_API_KEY=''", False, "single-quoted empty likewise"),
        ("SOMETHING_ELSE=fake", False, "a different key is not the secret"),
    ],
)
def test_the_probe_judges_availability_correctly(repo, line, available, why):
    (repo / ".env").write_text(line + "\n", encoding="utf-8")
    out = call(repo, 'platform_env_secret_available; echo "STATUS=$?"').stdout
    expected = "STATUS=0" if available else "STATUS=1"
    assert expected in out, f"{why}: {line!r} -> {out.strip()!r}"


def test_load_validates_and_uses_the_documented_order(repo):
    """`platform_env_load` claims to be the whole contract; it must include validation."""
    (repo / ".env").write_text("SOMETHING_ELSE=1\n", encoding="utf-8")   # no secret
    result = call(repo, 'platform_env_load; echo "STATUS=$?"')
    assert "STATUS=0" not in result.stdout, (
        "platform_env_load returned success with the secret missing — it must validate"
    )


# ── #755: the audience secrets, carried beside the required one ───────────────────────
# `views-postprocessing` 1.5.0 reads `APPWRITE_CRAFD_PUBLISHER_API_KEY` to write into
# CRAF'd's own Appwrite project. This file carried exactly one secret name, so that key
# had nowhere to live. These tests pin the three properties that make the addition safe:
# a present key reaches the child, an absent one is NOT fatal, and no value is rendered.


def _secret(repo, extra=None):
    """env with the required secret satisfied, so the optional one is what is under test."""
    env = {"APPWRITE_DATASTORE_API_KEY": "required-secret"}
    env.update(extra or {})
    return env


def test_an_exported_audience_secret_reaches_the_child(repo):
    """Exported already: carried through, and SAID so.

    The report matters as much as the carry. An operator running a CRAF'd delivery has no
    other way to see, before the delivery refuses minutes later, whether the publisher key
    came along.
    """
    r = call(
        repo,
        'platform_env_load >/dev/null || exit 9\n'
        'env | grep -q "^APPWRITE_CRAFD_PUBLISHER_API_KEY=" && echo REACHES || echo ABSENT',
        env_extra=_secret(repo, {"APPWRITE_CRAFD_PUBLISHER_API_KEY": "publisher-value"}),
    )
    assert r.returncode == 0, r.stderr
    assert "REACHES" in r.stdout, r.stdout
    assert "audience secrets carried: APPWRITE_CRAFD_PUBLISHER_API_KEY" in r.stderr, r.stderr


def test_an_audience_secret_set_but_not_exported_is_promoted(repo):
    """The C-112 trap, for the optional name too.

    A set-but-unexported value reaches no child. The required secret already promotes;
    an optional one that merely passed the `[ -n ... ]` test and moved on would be the
    same report-success-deliver-nothing shape, wearing a different name.
    """
    r = call(
        repo,
        'APPWRITE_CRAFD_PUBLISHER_API_KEY=publisher-value\n'   # set, NOT exported
        'platform_env_load >/dev/null || exit 9\n'
        'env | grep -q "^APPWRITE_CRAFD_PUBLISHER_API_KEY=" && echo REACHES || echo ABSENT',
        env_extra=_secret(repo),
    )
    assert r.returncode == 0, r.stderr
    assert "REACHES" in r.stdout, r.stdout


def test_an_absent_audience_secret_is_not_fatal(repo):
    """Absence is reported, not refused — and that is deliberate.

    Refusing here would break every FAO run to protect a CRAF'd one. views-postprocessing
    refuses at the point of use instead, which is where the caller that needs the key can
    be named: `appwrite_env.assert_env_declared`, unconditional in 1.5.0, raising
    `EnvironmentError` naming the variable before any client is built.

    ⚠️ This docstring first named `assert_audience_is_not_the_shelf`. That was the wrong
    half of the right file — its credential branch was conditional in 1.5.0 (their #368),
    so a blank key skipped the comparison. Corrected by that repo's own measurement on the
    1.5.0 tag, 2026-11-29.
    """
    r = call(repo, "platform_env_load >/dev/null", env_extra=_secret(repo))
    assert r.returncode == 0, r.stderr
    assert "audience secrets absent: APPWRITE_CRAFD_PUBLISHER_API_KEY" in r.stderr, r.stderr


def test_an_audience_secret_value_is_never_rendered(repo):
    """Same rule as the required secret: names may be printed, values never.

    A loader that proves it found a credential by showing it has published it.
    """
    r = call(
        repo,
        "platform_env_load >/dev/null",
        env_extra=_secret(repo, {"APPWRITE_CRAFD_PUBLISHER_API_KEY": "s3cret-publisher-value"}),
    )
    assert "s3cret-publisher-value" not in r.stdout
    assert "s3cret-publisher-value" not in r.stderr


def test_the_required_secret_is_still_fatal_when_absent(repo):
    """The optional list must not have softened the required one.

    This is the mutation that would make the whole change dangerous: if adding optional
    names turned the required secret into just another optional one, every caller would
    get a silently incomplete environment.
    """
    r = call(repo, "platform_env_load >/dev/null")
    assert r.returncode != 0, "an absent APPWRITE_DATASTORE_API_KEY must still be fatal"
    assert "APPWRITE_DATASTORE_API_KEY" in r.stderr, r.stderr


# ── #755, round two: the `.env` branch, which the first five tests never reached ───────
# A code review reproduced two defects in that branch and the five tests above missed both,
# because every one of them supplied the optional secret through the process environment or
# omitted it. The branch that reads `.env` is where the bugs were. These four cover it.


def test_an_audience_secret_in_dotenv_reaches_the_child(repo):
    """The happy path of the `.env` branch — untested in the first round."""
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=required-secret\n"
        "APPWRITE_CRAFD_PUBLISHER_API_KEY=publisher-from-dotenv\n",
        encoding="utf-8",
    )
    r = call(
        repo,
        'platform_env_load >/dev/null || exit 9\n'
        'env | grep -q "^APPWRITE_CRAFD_PUBLISHER_API_KEY=publisher-from-dotenv$" '
        '&& echo REACHES || echo ABSENT',
    )
    assert r.returncode == 0, r.stderr
    assert "REACHES" in r.stdout, r.stdout


def test_reading_an_audience_secret_does_not_overwrite_the_required_one(repo):
    """🔴 The regression test for the defect this round exists to fix.

    The first version sourced `.env` when it saw the optional name declared there. Sourcing
    sets EVERY name in the file, so this function became a second writer of the required
    secret: an operator who had exported a freshly rotated key got it silently replaced by
    whatever stale value `.env` still held — exit 0, no warning, and `platform_env_validate`
    blind to it because it checks that the name is exported, not which value it carries.

    That is the data race this file's header says it exists to end, and ADR-018's one-writer
    rule, reintroduced by the function meant to extend it.
    """
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=dotenv-STALE-key\n"
        "APPWRITE_CRAFD_PUBLISHER_API_KEY=publisher-value\n",
        encoding="utf-8",
    )
    r = call(
        repo,
        'platform_env_load >/dev/null || exit 9\n'
        'echo "REQUIRED=$APPWRITE_DATASTORE_API_KEY"',
        env_extra={"APPWRITE_DATASTORE_API_KEY": "shell-CURRENT-rotated-key"},
    )
    assert r.returncode == 0, r.stderr
    assert "REQUIRED=shell-CURRENT-rotated-key" in r.stdout, (
        "the operator's exported secret must survive reading an audience secret from .env; "
        f"got: {r.stdout!r}"
    )
    assert "dotenv-STALE-key" not in r.stdout


def test_an_unparseable_dotenv_does_not_silently_report_the_secret_absent(repo):
    """The second reproduced defect: a broken `.env` reported as "key not declared".

    The old branch sourced with `|| true`, so an unterminated quote became the message
    "audience secrets absent" — telling the operator the key is not declared when the file
    declaring it is broken. Reading one name with grep cannot be defeated by a syntax error
    elsewhere in the file, so the value is found and the misreport is impossible.

    ⚠️ The required secret is supplied through the environment here, and that is the whole
    point of the setup rather than convenience. When it is NOT already exported,
    `platform_env_export_secret` sources `.env` itself and refuses loudly and first —
    "could not be sourced (exit 2). Usually an unterminated quote" — so a broken file never
    reaches this function. The reviewer's scenario needs that early return taken, which is
    what exporting it does. So this test pins the one path where a malformed `.env` can
    still reach the optional step at all.
    """
    (repo / ".env").write_text(
        'APPWRITE_DATASTORE_API_KEY=dotenv-value-never-read\n'
        'SOMETHING_ELSE="unterminated\n'
        "APPWRITE_CRAFD_PUBLISHER_API_KEY=publisher-value\n",
        encoding="utf-8",
    )
    r = call(
        repo,
        "platform_env_load >/dev/null",
        env_extra={"APPWRITE_DATASTORE_API_KEY": "already-exported"},
    )
    assert r.returncode == 0, r.stderr
    assert "absent" not in r.stderr, (
        "a declared key must not be reported absent because another line is malformed; "
        f"stderr: {r.stderr!r}"
    )
    assert "carried: APPWRITE_CRAFD_PUBLISHER_API_KEY" in r.stderr, r.stderr


def test_an_exported_but_empty_audience_secret_is_not_reported_carried(repo):
    """A cleared or mistyped profile line must not produce a positive claim.

    `export NAME=` makes the name exported, so an is-exported test calls it carried. The
    report exists so an operator can see at a glance whether the key came along; reporting
    an empty value as carried defeats exactly that.
    """
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=required-secret\n", encoding="utf-8"
    )
    r = call(
        repo,
        "platform_env_load >/dev/null",
        env_extra={"APPWRITE_CRAFD_PUBLISHER_API_KEY": ""},
    )
    assert r.returncode == 0, r.stderr
    assert "absent: APPWRITE_CRAFD_PUBLISHER_API_KEY" in r.stderr, (
        f"an empty value must read as absent, not carried; stderr: {r.stderr!r}"
    )


# ── whitespace-only is not a credential (views-postprocessing, 2026-11-29) ────────────
# That repo measured its own 1.5.0 manager path and reported: `assert_env_declared` decides
# membership with `not os.getenv(name)`, so a single space passes as DECLARED, and the
# delivery then runs to a 401 from inside the upload — after the whole read and transform.
# Their instruction was explicit: "do not use a whitespace-only value as your marker for
# absent — unexport the name, or leave it empty." These pin that.


@pytest.mark.parametrize(
    "blank",
    [" ", "  ", "\t", "\n"],
    ids=["space", "two-spaces", "tab", "newline"],
)
def test_a_whitespace_only_audience_secret_is_discarded_not_passed_on(repo, blank):
    """It must not reach the child, because the consumer would accept it as declared.

    Asserting the value is gone from the EXPORTED environment, not merely that we called it
    absent. Reporting absence while still passing the value on would make our own message a
    lie and still buy the late 401 — so the function `unset`s the name.
    """
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=required-secret\n", encoding="utf-8"
    )
    r = call(
        repo,
        'platform_env_load >/dev/null\n'
        'env | grep -q "^APPWRITE_CRAFD_PUBLISHER_API_KEY=" && echo PRESENT || echo GONE',
        env_extra={"APPWRITE_CRAFD_PUBLISHER_API_KEY": blank},
    )
    assert r.returncode == 0, r.stderr
    assert "GONE" in r.stdout, (
        "a whitespace-only value must not reach the child; the consumer's declaration "
        f"check accepts it as declared. stdout: {r.stdout!r}"
    )


def test_a_whitespace_only_audience_secret_is_reported_as_blank_not_just_absent(repo):
    """A typo and a missing key need different fixes, so they get different messages."""
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=required-secret\n", encoding="utf-8"
    )
    r = call(
        repo,
        "platform_env_load >/dev/null",
        env_extra={"APPWRITE_CRAFD_PUBLISHER_API_KEY": "   "},
    )
    assert r.returncode == 0, r.stderr
    assert "BLANK" in r.stderr, (
        "a declared-but-blank name must be distinguished from an absent one, or the "
        f"operator looks for the wrong thing. stderr: {r.stderr!r}"
    )
    assert "APPWRITE_CRAFD_PUBLISHER_API_KEY" in r.stderr


def test_a_whitespace_only_value_in_dotenv_is_also_discarded(repo):
    """`NAME=" "` in `.env` survives quote-stripping as a single space. Same rule."""
    (repo / ".env").write_text(
        'APPWRITE_DATASTORE_API_KEY=required-secret\n'
        'APPWRITE_CRAFD_PUBLISHER_API_KEY=" "\n',
        encoding="utf-8",
    )
    r = call(
        repo,
        'platform_env_load >/dev/null\n'
        'env | grep -q "^APPWRITE_CRAFD_PUBLISHER_API_KEY=" && echo PRESENT || echo GONE',
    )
    assert r.returncode == 0, r.stderr
    assert "GONE" in r.stdout, r.stdout
    assert "BLANK" in r.stderr, r.stderr


def test_a_real_audience_secret_is_still_carried_after_the_blank_rule(repo):
    """The blank rule must not have eaten the working case."""
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=required-secret\n"
        "APPWRITE_CRAFD_PUBLISHER_API_KEY=a-real-looking-key\n",
        encoding="utf-8",
    )
    r = call(
        repo,
        'platform_env_load >/dev/null\n'
        'env | grep -q "^APPWRITE_CRAFD_PUBLISHER_API_KEY=a-real-looking-key$" '
        '&& echo REACHES || echo ABSENT',
    )
    assert r.returncode == 0, r.stderr
    assert "REACHES" in r.stdout, r.stdout
    assert "carried: APPWRITE_CRAFD_PUBLISHER_API_KEY" in r.stderr, r.stderr
    assert "BLANK" not in r.stderr, r.stderr


def test_the_blank_and_absent_reports_remain_distinguishable(repo):
    """C-202. This loader is the ONLY place on the platform where a mistyped credential
    is distinguishable from a missing one, and the distinction lives in a message.

    After #760 unsets a whitespace-only value, the consumer sees the same absence either
    way: views-postprocessing's `assert_env_declared` decides membership with
    `not os.getenv(name)` and **never reads the value** — deliberately, because a function
    that reads secrets to judge them cannot safely log which names are missing. So "the
    operator typed a blank" is knowable only here.

    Nothing downstream consumes that distinction, no exit code reflects it, and no artefact
    records it. Folding `DECLARED BUT BLANK` into `absent` would therefore delete the
    information from the whole platform, and **nothing would report its loss** — which is
    why this is a test and not a comment. A comment asks; a test refuses.

    Named by the views-postprocessing session on 2026-11-29 as a consequence of the fix it
    had itself prompted.
    """
    (repo / ".env").write_text(
        "APPWRITE_DATASTORE_API_KEY=required-secret\n", encoding="utf-8"
    )
    blank = call(
        repo,
        "platform_env_load >/dev/null",
        env_extra={"APPWRITE_CRAFD_PUBLISHER_API_KEY": " "},
    ).stderr
    missing = call(repo, "platform_env_load >/dev/null").stderr

    assert blank != missing, (
        "a mistyped credential and a missing one must not produce the same report: this "
        "loader is the only place the difference survives (C-202)"
    )
    name = "APPWRITE_CRAFD_PUBLISHER_API_KEY"
    assert name in blank and name in missing, "both must name the variable"
    assert "BLANK" in blank, f"the blank case must say so; got {blank!r}"
    assert "BLANK" not in missing, (
        f"the absent case must NOT claim a blank was declared; got {missing!r}"
    )
