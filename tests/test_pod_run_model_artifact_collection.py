"""Guards on pod_run_model.sh's artefact collection (views-models#549).

THESE TESTS EXECUTE THE SHELL. They do not grep the script for a word.

A source-level assertion that `pod_run_model.sh` mentions ".pt" would have passed
against every version of this script that loses the artefact, including the one
that lost eight models on 2026-09-28. So the collection block is extracted from
the real script, run against fabricated artefact directories with `stage` and
`die` stubbed, and judged on what it leaves on disk.

WHAT THESE CANNOT DO. The block is located by its `stage collect_artifact`
marker and run in isolation, so they prove the block behaves; they do not prove
it is still reached on both legs of the script, and they cannot run the pod. The
reachability of the stage is asserted separately below, on position rather than
on presence.
"""

import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "podrun" / "pod_run_model.sh"

STAGE_MARKER = "stage collect_artifact"
BLOCK_END = "these weights are NOT fit to measure"

def _block() -> str:
    """The collection block, lifted out of the real script.

    Extraction failing IS a test failure: it means the block was renamed,
    removed, or its terminating branch was restructured.
    """
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == STAGE_MARKER]
    assert len(starts) == 1, f"expected exactly one {STAGE_MARKER!r}, found {len(starts)}"
    ends = [i for i, line in enumerate(lines) if BLOCK_END in line]
    assert len(ends) == 1, "the rehearsal branch's closing echo moved or multiplied"
    assert ends[0] > starts[0], "the INCOMPLETE branch precedes the stage it belongs to"
    return "\n".join(lines[starts[0] : ends[0] + 2])

def _planted_contents(name: str) -> str:
    """Fixture bytes that differ per file, so reading the wrong one is detectable."""
    if name.endswith(".sha256"):
        return "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0\n"
    if name.endswith(".config.json"):
        return '{"model": "HydraBNUNet06_LSTM4"}\n'
    return "not really a tensor\n"


def _commit_something(repo: Path) -> str:
    """Give the fixture repo a HEAD, and return its short sha."""
    (repo / "README").write_text("fixture\n", encoding="utf-8")
    env = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
        "PATH": os.environ.get("PATH", ""), "HOME": str(repo),
    }
    subprocess.run(["git", "-C", str(repo), "add", "README"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "fixture"],
                   check=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True, env=env,
    ).stdout.strip()


#: What `_run()` writes to `$OUT/.region`. Not a real region, on purpose: see `_run()`.
PLANTED_REGION = "region_planted_by_the_fixture"

def _run(
    tmp_path: Path,
    artefacts: dict[str, int | None],
    *,
    rehearsal: str = "",
    forecast: str = "0",
) -> subprocess.CompletedProcess:
    """Run the block with `artefacts` planted. Values are mtime offsets from START."""
    root = tmp_path / "workspace"
    model = "violet_visitor"
    adir = root / "views-models" / "models" / model / "artifacts"
    out = root / "deliver" / model
    adir.mkdir(parents=True)
    out.mkdir(parents=True)
    (out / ".lessons").write_text("300" if not rehearsal else rehearsal, encoding="utf-8")
    # check_config writes this on the line after the REGION gate passes. PROVENANCE used to
    # print `region: land` as a LITERAL, which no mutation of the gate could falsify — the
    # assertion below was sound only because a test in another file pinned the gate, a
    # coupling no reader of this file could see. Planted here so the line is a read value.
    # A value no script would hardcode: a PROVENANCE line printing the literal `land_gaul`
    # would pass a fixture that plants `land_gaul`, and the line would be a literal again.
    (out / ".region").write_text(PLANTED_REGION, encoding="utf-8")
    # The block runs `git -C $REPO rev-parse --short HEAD`, and that needs an actual
    # COMMIT. An empty repo returns nothing, the script falls back to "unknown", and a
    # PROVENANCE assertion against the fallback cannot tell a real sha from a hardcoded
    # one — which is how `git: unknown` survived mutation once already.
    repo = root / "views-models"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _commit_something(repo)

    start = int(time.time())
    for name, offset in artefacts.items():
        f = adir / name
        # DISTINCT per file. Identical bytes everywhere meant PROVENANCE could read its
        # sha256 from `.config.json` and still print the right string.
        f.write_text(_planted_contents(name), encoding="utf-8")
        if offset is not None:
            os.utime(f, (start + offset, start + offset))

    # A previous attempt's output, planted in the directory the operator rsyncs. Every
    # fixture used to start from an empty artifact/, so `rm -rf "$OUT/artifact"` could be
    # deleted with the suite green — leaving a stale .pt, its sidecars and a stale
    # INCOMPLETE beside a PROVENANCE that describes only one of them.
    stale_dir = out / "artifact"
    stale_dir.mkdir()
    (stale_dir / "calibration_model_19990101_000000.pt").write_bytes(b"a previous attempt")
    (stale_dir / "INCOMPLETE").write_text("from a previous attempt", encoding="utf-8")

    harness = tmp_path / "harness.sh"
    harness.write_text(
        "set -uo pipefail\n"
        f'ROOT="{root}"\nREPO=$ROOT/views-models\nMODEL="{model}"\nOUT=$ROOT/deliver/$MODEL\n'
        f"START={start}\n"
        f'FORECAST="{forecast}"\nREHEARSAL_LESSONS="{rehearsal}"\n'
        'stage() { echo "STAGE:$1"; }\n'
        'die()   { echo "DIE:$1"; exit 1; }\n' + _block() + "\n",
        encoding="utf-8",
    )
    harness.chmod(harness.stat().st_mode | stat.S_IEXEC)
    proc = subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, timeout=60
    )
    adir_out = out / "artifact"
    proc.collected = sorted(p.name for p in adir_out.iterdir()) if adir_out.is_dir() else []
    prov = adir_out / "PROVENANCE"
    proc.provenance = prov.read_text(encoding="utf-8") if prov.is_file() else ""
    return proc

PT = "calibration_model_20261012_220000.pt"

def test_the_state_dict_and_both_sidecars_are_collected():
    """The .pt alone is not loadable by our own code, so all three come home."""
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.config.json": 0, f"{PT}.sha256": 0})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # Exact, not a subset: anything extra arriving in the directory the operator rsyncs is a
    # thing the consumer has to interpret, so a new file here is a deliberate decision.
    assert proc.collected == [
        "PROVENANCE",
        PT,
        f"{PT}.config.json",
        f"{PT}.sha256",
    ], proc.collected

def test_a_training_run_that_produced_no_artefact_fails_loudly():
    """The 2026-09-28 defect: eight models trained, STATUS said OK, weights gone.

    An empty artefacts directory after a `-t` run means training produced
    nothing, and the run must not be allowed to report success.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {})
    assert proc.returncode == 1, "a run with no artefact exited 0"
    assert "DIE:no .pt in models/violet_visitor/artifacts" in proc.stdout

def test_a_previous_runs_artefact_is_not_passed_off_as_this_runs():
    """The source is the repo tree, which this script never clears.

    A second run for the same model on the same pod sees the first run's .pt.
    Collecting it would hand back weights whose MANIFEST describes a different
    training run — the stale-artefact failure the parquet and draws stages
    already guard with `rm -rf`.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: -3600})
    assert proc.returncode == 1, "a stale artefact was collected as this run's"
    assert "DIE:newest artefact" in proc.stdout and "predates this run" in proc.stdout

def test_a_missing_config_sidecar_is_recorded_on_disk_not_only_warned():
    """Degraded, not fatal — but not silent either.

    The weights are worth keeping without the sidecar; refusing would throw a
    trained model away over metadata. A warning inside a 4 MB run.log is not a
    signal, so the condition is written as a file, the way REHEARSAL is.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.sha256": 0})
        assert proc.returncode == 0, "a missing sidecar discarded the weights"
        assert PT in proc.collected, "the weights were not collected"
        assert "INCOMPLETE" in proc.collected, "nothing on disk records the gap"

def test_a_missing_sha256_alone_is_not_flagged_as_incomplete():
    """Only the config sidecar is load-bearing.

    model_artifact_fetcher.py warns and loads on a missing .sha256 ("legacy
    artifact"); it cannot reconstruct the model at all without the config. So
    the marker tracks the one that stops the artefact being usable.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.config.json": 0})
    assert proc.returncode == 0
    assert "INCOMPLETE" not in proc.collected, "a missing .sha256 was treated as fatal metadata"

SECTION_START = "stage train"
SECTION_END = 'echo "train + inference took'


def _run_section() -> str:
    """The script from `stage train` through the end of inference, lifted out verbatim.

    Wider than `_block()` on purpose. The question these tests answer is not what the
    collection block does — that is covered above — but whether it is REACHED, between
    the right two things, on BOTH legs. That is a question about control flow, so the
    control flow has to run: an `if [ "$FORECAST" != "1" ]` wrapper around the collection
    block moves no string offset, and a guard built on `src.index(a) < src.index(b)`
    cannot see it.
    """
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == SECTION_START]
    assert len(starts) == 1, f"expected exactly one {SECTION_START!r}, found {len(starts)}"
    ends = [i for i, line in enumerate(lines) if SECTION_END in line]
    assert len(ends) == 1, "the inference section's closing timing line moved or multiplied"
    assert ends[0] > starts[0], "inference precedes training"
    return "\n".join(lines[starts[0] : ends[0] + 1])


def _trace_section(tmp_path: Path, *, forecast: str = "0", rehearsal: str = "") -> list[str]:
    """Run the section with main.py stubbed, and return what happened, in order.

    The stub stands in for `$VENV/bin/python`. On a `-t` call it creates the artefact
    triple in the pod's repo tree, exactly where train_model.py puts it. On every call it
    records its own flags AND whether the collected artefact is already sitting in
    `$OUT/artifact` at that moment — which is the property under test, stated as the
    script's own invariant rather than as a position in a file.
    """
    root = tmp_path / "workspace"
    model = "violet_visitor"
    repo = root / "views-models"
    adir = repo / "models" / model / "artifacts"
    out = root / "deliver" / model
    adir.mkdir(parents=True)
    out.mkdir(parents=True)
    (out / ".lessons").write_text(rehearsal or "300", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    trace = tmp_path / "trace"
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    stub = venv_bin / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'TRACE="{trace}"\nOUT="{out}"\nARTEFACTS="{adir}"\n'
        # What the collection stage is for: at the moment inference starts, the weights
        # must already be out of the repo tree and in the directory that comes home.
        'if ls "$OUT"/artifact/*.pt >/dev/null 2>&1; then P=collected; else P=absent; fi\n'
        'echo "python $* | artefact_in_OUT=$P" >> "$TRACE"\n'
        # Mimic train_model.py: the state dict and its two sidecars, in the repo tree.
        'for a in "$@"; do if [ "$a" = "-t" ]; then\n'
        '  PT=$ARTEFACTS/calibration_model_20261012_220000.pt\n'
        '  echo weights > "$PT"; echo "{}" > "$PT.config.json"; echo deadbeef > "$PT.sha256"\n'
        'fi; done\n',
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    harness = tmp_path / "section.sh"
    harness.write_text(
        "set -uo pipefail\n"
        f'ROOT="{root}"\nREPO=$ROOT/views-models\nMODEL="{model}"\nOUT=$ROOT/deliver/$MODEL\n'
        f'VENV="{tmp_path / "venv"}"\nFORECAST="{forecast}"\nREHEARSAL_LESSONS="{rehearsal}"\n'
        'stage() { echo "stage $1" >> ' + f'"{trace}"' + '; }\n'
        'die()   { echo "die $1" >> ' + f'"{trace}"' + '; exit 1; }\n' + _run_section() + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, timeout=120
    )
    recorded = trace.read_text(encoding="utf-8").splitlines() if trace.is_file() else []
    assert proc.returncode == 0, "\n".join(recorded) + "\n" + proc.stdout + proc.stderr
    return recorded


def test_the_calibration_leg_collects_between_training_and_evaluation():
    """Executed control flow, not a string offset — and this is the regression.

    The previous version of this guard asserted only that `stage collect_artifact`
    appeared before `stage collapse` in the file. That was TRUE of the script that ran
    `main.py -t -e` as one invocation and collected afterwards, which left the weights
    unprotected for the 54 minutes between `.pt` written at 03:31:12 and collection at
    04:25:10 on the 2026-10-12 run. The guard passed on the defect it was written for.

    What is asserted now is the property itself: when the invocation that runs inference
    starts, the artefact is already in the directory that comes home.
    """
    with tempfile.TemporaryDirectory() as td:
        trace = _trace_section(Path(td))

    assert "stage train" in trace, trace
    assert "stage collect_artifact" in trace, trace
    assert "stage evaluate" in trace, trace
    assert trace.index("stage train") < trace.index("stage collect_artifact") \
        < trace.index("stage evaluate"), trace

    calls = [line for line in trace if line.startswith("python ")]
    assert len(calls) == 2, f"expected a training call and an inference call, got {calls}"
    training, inference = calls
    assert " -t" in training and "artefact_in_OUT=absent" in training, training
    assert "artefact_in_OUT=collected" in inference, (
        "inference began with no artefact in $OUT/artifact — a crash in it destroys the "
        f"trained model, which is views-models#549\n  {inference}"
    )


def test_the_forecast_leg_collects_too():
    """The leg the position guard claimed to cover and could not.

    Wrapping the collection block in `if [ "$FORECAST" != "1" ]` moves no string offset,
    so the old assertion `collect < src.index('exit 0')` stayed green while the forecast
    leg trained a model and never collected it — the #549 loss, on one of two legs,
    silently. Both legs train, so both must collect.
    """
    with tempfile.TemporaryDirectory() as td:
        trace = _trace_section(Path(td), forecast="1")

    assert "stage collect_artifact" in trace, (
        f"the forecast leg never reached the collection stage\n  {trace}"
    )
    assert trace.index("stage train") < trace.index("stage collect_artifact") \
        < trace.index("stage forecast"), trace

    calls = [line for line in trace if line.startswith("python ")]
    assert len(calls) == 2, f"expected a training call and a forecast call, got {calls}"
    assert "artefact_in_OUT=collected" in calls[1], (
        f"the forecast leg began forecasting with no artefact collected\n  {calls[1]}"
    )


def test_training_and_inference_are_never_one_invocation():
    """The flag combination the split exists to prevent.

    A combined invocation puts inference INSIDE the training call, so no amount of
    reordering stages can protect the artefact. Checked on the invocation lines; the
    prose above them has to be free to name `-t -e` as the thing that was wrong.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    invocations = [
        ln.strip()
        for ln in src.splitlines()
        if "main.py" in ln and not ln.lstrip().startswith("#")
    ]
    assert invocations, "no main.py invocation found — the run is launched some other way"
    for line in invocations:
        flags = set(line.split())
        assert not ({"-t"} & flags) or not ({"-e", "-f"} & flags), (
            f"training and inference are one invocation again, so the collection stage "
            f"cannot sit between them\n  {line}"
        )


def test_inference_reads_the_dataframe_training_fetched_rather_than_a_fresh_one():
    """`--saved` is a correctness flag here, not a speed one.

    Splitting the run means the second invocation fetches its own data unless told not
    to. Evaluating a different viewser snapshot than was trained on would be a silent
    mismatch: both halves succeed, the parquets are well-formed, and nothing records that
    the model never saw this data. pipeline-core also refuses a non-training run without
    it (`cli/args.py:414-417`), so dropping the flag fails loudly — but AFTER training,
    which is an hour of GPU time to learn it.

    Both spellings are accepted. The first version of this guard required the literal
    `-sa`, which would have failed on the long form and on `-r "$RUN_TYPE"` — correct
    edits both. A guard that fires on a correct change gets edited out of the way.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    # Scoped to lines that INVOKE the interpreter. "main.py" appears in comments (already
    # excluded) and now also inside a `die` message that names the command that failed —
    # which made this guard count three inference calls and fail on a correct change. That
    # is the third time on this branch an assertion has fired on prose about the code
    # rather than the code; the fix each time is to key on what executes.
    inference = [
        ln.strip()
        for ln in src.splitlines()
        if "main.py" in ln
        and not ln.lstrip().startswith("#")
        and ln.lstrip().startswith('"$VENV/bin/python"')
        and ({"-e", "-f"} & set(ln.split()))
    ]
    assert len(inference) == 2, f"expected one evaluation and one forecast call, got {inference}"
    for line in inference:
        flags = set(line.split())
        assert flags & {"-sa", "--saved"}, (
            f"an inference invocation runs without --saved: it will fetch a fresh snapshot "
            f"and evaluate a model on data it was not trained on\n  {line}"
        )


def _startup_clear_block() -> str:
    """The lines that clear the previous attempt's markers, from the real script."""
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == 'rm -f "$OUT/STATUS"')
    end = next(i for i, ln in enumerate(lines) if ln.strip() == 'rm -f "$OUT/FAILURE"')
    assert end > start, "FAILURE is cleared before STATUS — the block was restructured"
    return "\n".join(lines[start : end + 1])


def test_every_marker_from_a_previous_attempt_is_cleared_before_the_run_starts():
    """A stale FAILURE beside a fresh `STATUS: OK` is the state we shipped in.

    STATUS is overwritten by the next `die`, so a stale one is at least replaced
    on the next failure. FAILURE is written only BY a `die`, so it survives a
    successful rerun — and the 2026-10-12 vehicle came home with an appwrite
    import error in FAILURE sitting next to a clean STATUS, with nothing on disk
    to say which run the artefact beside them belonged to.
    """
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "deliver" / "violet_visitor"
        out.mkdir(parents=True)
        stale = ("STATUS", "FAILURE", "REHEARSAL", ".lessons")
        for name in stale:
            (out / name).write_text("from the previous attempt", encoding="utf-8")

        harness = Path(td) / "clear.sh"
        harness.write_text(
            f'set -uo pipefail\nOUT="{out}"\n' + _startup_clear_block() + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["bash", str(harness)], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        survivors = [name for name in stale if (out / name).exists()]
    assert survivors == [], f"a previous attempt's markers survived into this run: {survivors}"


def _venv_guard_line() -> str:
    """The refusal that keeps a hand-built venv from being reused."""
    src = SCRIPT.read_text(encoding="utf-8")
    marker = '[ -f "$VENV/.built-by-pod-run-model" ]'
    assert src.count(marker) == 1, "the venv-provenance guard moved or multiplied"
    i = src.index(marker)
    return src[i : src.index("\n", src.index("die", i))]


def test_a_venv_this_script_did_not_build_is_refused_rather_than_reused():
    """The failure that cost the 2026-10-12 launch, guarded by execution.

    The install block is ordered — the appwrite extra before the toolz override,
    because reversing them silently downgrades toolz below 0.12.1 and breaks
    every datafactory fetch (C-151). The order is not recoverable by inspecting
    the result, so "a venv exists" is not evidence that it is the right venv. A
    venv built from the runbook's own Step 2.2 was reused, the install block was
    skipped, and verify_env then failed on an import that block provides.
    """
    guard = _venv_guard_line()
    with tempfile.TemporaryDirectory() as td:
        venv = Path(td) / "venv"
        venv.mkdir()

        def run() -> subprocess.CompletedProcess:
            harness = Path(td) / "guard.sh"
            harness.write_text(
                f'set -uo pipefail\nVENV="{venv}"\n'
                'die() { echo "DIE:$1"; exit 1; }\n' + guard + "\n",
                encoding="utf-8",
            )
            return subprocess.run(
                ["bash", str(harness)], capture_output=True, text=True, timeout=60
            )

        unmarked = run()
        (venv / ".built-by-pod-run-model").touch()
        marked = run()

    assert unmarked.returncode == 1, "a venv built by hand was accepted"
    # Asserted on the marker and the remedy, not on a diagnosis. The message deliberately
    # stopped saying "was not built by this script": the marker establishes provenance, not
    # cause, and a venv built correctly by an OLDER version of this script is unmarked too.
    # An operator told a false cause debugs the wrong thing.
    assert ".built-by-pod-run-model" in unmarked.stdout, unmarked.stdout
    assert "rm -rf" in unmarked.stdout, (
        f"the refusal does not say what to do about it\n{unmarked.stdout}"
    )
    # The inverse, which is what makes the guard a guard rather than a refusal to run.
    assert marked.returncode == 0, marked.stdout + marked.stderr


def test_the_venv_refusal_sits_where_it_can_actually_fire():
    """Behaviour is not enough for this one: placement IS the guarantee.

    The line is extracted and run in isolation above, which proves what it does and
    nothing about whether it is reached. Two placements leave it correct and useless:
    moved into the branch that BUILDS the venv, it fires on every fresh pod (the marker
    does not exist yet) and never on the reuse path it exists for; moved to the end of
    the script, a hand-built venv is reused through training and inference and the
    refusal arrives after the money is spent. Both left the extracted-line test green.

    So the refusal must sit inside the `else` of the venv-exists branch, and before
    anything is verified or trained.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    marker = '[ -f "$VENV/.built-by-pod-run-model" ]'
    assert src.count(marker) == 1, "the venv-provenance guard moved or multiplied"
    refusal = src.index(marker)

    reuse_branch = src.index('echo "venv already present')
    install_block = src.index('touch "$VENV/.built-by-pod-run-model"')
    assert install_block < refusal < reuse_branch, (
        "the venv refusal is not in the reuse branch: it must follow the install block's "
        "marker write and precede the 'reusing' message, or it fires on fresh pods and "
        "not on the path it exists for"
    )
    assert refusal < src.index("stage verify_env"), (
        "the venv refusal comes after verify_env; a hand-built venv is already in use "
        "by then, and after the run it is after the money is spent"
    )
    # Reached unconditionally within that branch, not nested behind a further condition.
    line = next(ln for ln in src.splitlines() if marker in ln)
    assert line.startswith("  ["), (
        f"the venv refusal is nested deeper than the reuse branch itself\n  {line!r}"
    )


def _appwrite_check() -> str:
    """The Appwrite import check and its fallback, lifted out of the real script."""
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    starts = [
        i for i, ln in enumerate(lines)
        if "Appwrite SDK is not importable" in ln and "<<'PY'" in ln
    ]
    assert len(starts) == 1, "the Appwrite check's opening line moved or multiplied"
    ends = [i for i, ln in enumerate(lines) if ln.strip() == "PY" and i > starts[0]]
    assert ends, "the Appwrite heredoc is unterminated"
    return "\n".join(lines[starts[0] : ends[0] + 1])


def test_the_publish_path_check_cannot_stop_a_run_that_publishes_nothing():
    """Advisory here, fatal where a publish follows — and EXECUTED, not spell-checked.

    The header promises at :8 that this script uploads nothing and no stage in it reaches
    a datastore. The import check is still worth running — missing it is how the first FAO
    delivery failed after hours of training (#517) — but making it fatal means a
    calibration run that needs no credentials refuses to start over a capability it never
    uses, which cost a launch on 2026-10-12.

    The first version of this guard grepped the line for the substring "die". That made it
    a spell-checker for one failure idiom: `|| { echo "..."; exit 1; }` restored the
    fatality with the guard green. So the check is run against a python that fails the
    import, and judged on its exit status.
    """
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        stub = venv_bin / "python"
        # Stands in for a venv without the appwrite extra: every import fails.
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'echo "ModuleNotFoundError: No module named \'appwrite\'" >&2\n'
            "cat > /dev/null\nexit 1\n",
            encoding="utf-8",
        )
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

        harness = tmp_path / "appwrite.sh"
        harness.write_text(
            "set -uo pipefail\n"
            f'VENV="{tmp_path / "venv"}"\n'
            'die() { echo "DIE:$1"; exit 1; }\n'
            + _appwrite_check()
            + '\necho "REACHED THE NEXT STAGE"\n',
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["bash", str(harness)], capture_output=True, text=True, timeout=60
        )

    assert proc.returncode == 0, (
        "a missing Appwrite SDK stopped a run that publishes nothing\n"
        + proc.stdout + proc.stderr
    )
    assert "REACHED THE NEXT STAGE" in proc.stdout, (
        "the Appwrite check exited the script rather than continuing\n"
        + proc.stdout + proc.stderr
    )
    assert "NOTE" in proc.stdout, "the missing SDK was not reported at all"


def test_the_environment_verification_itself_stays_fatal():
    """The inverse of the test above, or it would pass on a script with no checks left.

    Demoting the Appwrite import is a statement about one capability this script does not
    use. It is not a statement about CUDA, torch, tlz or the pipeline packages, whose
    absence means the run cannot work at all.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    verify = src[src.index("stage verify_env") :]
    opening = verify.splitlines()[1]
    assert "<<'PY'" in opening and "|| die" in opening, (
        f"verify_env's own failure is no longer fatal\n  {opening}"
    )

def test_the_header_contract_lists_the_artefact():
    """The header block is what an operator reads to know what comes home."""
    src = SCRIPT.read_text(encoding="utf-8")
    header = src[: src.index("set -uo pipefail")]
    assert "/workspace/deliver/<model>/artifact/" in header, (
        "the script collects the artefact without promising it"
    )


def test_the_artefact_carries_its_own_lesson_count_and_commit():
    """artifact/ is what the operator rsyncs, so it must describe itself.

    The config sidecar records architecture and nothing else — no lessons, no
    region, no commit. Separated from $OUT, a 5-lesson artefact and a 300-lesson
    one are byte-indistinguishable, which is the hazard the script names at :38
    and then guards in $OUT/REHEARSAL, a file that does not travel.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.config.json": 0, f"{PT}.sha256": 0})
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "PROVENANCE" in proc.collected
        prov = proc.provenance
    assert "lessons:     300" in prov, prov
    assert "mode:        production" in prov, prov
    # The whole value, up to the text that follows it: `"region:      land" in prov` was
    # satisfied by `land_gaul` and by `land` alike, so it could not tell the two apart.
    assert f"region:      {PLANTED_REGION} (enforced" in prov, prov


def test_a_rehearsal_artefact_says_so_in_the_directory_that_travels():
    """The one that matters: a rehearsal must not arrive looking real.

    $OUT/REHEARSAL is written at the END of the run — after this stage — and
    lives outside artifact/, so copying it here would have copied nothing. The
    marker is generated instead, from $REHEARSAL_LESSONS, which is known here.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(
            Path(td), {PT: 0, f"{PT}.config.json": 0, f"{PT}.sha256": 0}, rehearsal="5"
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "REHEARSAL" in proc.collected, "a rehearsal artefact travels unmarked"
        prov = proc.provenance
        marker = (
            Path(td) / "workspace" / "deliver" / "violet_visitor" / "artifact" / "REHEARSAL"
        ).read_text(encoding="utf-8")
    assert "mode:        REHEARSAL -- NOT FIT FOR MEASUREMENT OR DELIVERY" in prov, prov
    assert "lessons:     5" in prov, prov
    assert "DO NOT MEASURE OR DELIVER IT" in marker


def test_a_stale_artefact_directory_is_cleared_rather_than_added_to():
    """`rm -rf "$OUT/artifact"` is load-bearing, and nothing used to assert it.

    A second run for the same model on the same pod inherits the previous attempt's
    output in the directory the operator rsyncs. The exact-contents assertion in
    test_the_state_dict_and_both_sidecars_are_collected says it exists so that "a new
    file here is a deliberate decision" — but with every fixture starting from an empty
    directory, no stale file could ever appear for it to catch.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.config.json": 0, f"{PT}.sha256": 0})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "calibration_model_19990101_000000.pt" not in proc.collected, (
        "a previous attempt's weights came home beside this run's, described by a "
        f"PROVENANCE that names only one of them\n  {proc.collected}"
    )
    assert "INCOMPLETE" not in proc.collected, (
        "a previous attempt's INCOMPLETE marker survived into a complete collection"
    )


def test_the_newest_artefact_is_the_one_collected():
    """Which of two artefacts, not whether there is one.

    The script picks with `ls -1t | head -1`. No fixture planted two `.pt` files, so
    `head -1` could become `tail -1` with the suite green: the mtime check then refuses
    the run with "newest artefact ... predates this run", which is both a failure where
    there should be none AND a message that sends the operator looking for a missing
    artefact that is in fact sitting right there.
    """
    older = "calibration_model_20261012_100000.pt"
    with tempfile.TemporaryDirectory() as td:
        proc = _run(
            Path(td),
            {
                older: 10,
                f"{older}.config.json": 10,
                f"{older}.sha256": 10,
                PT: 60,
                f"{PT}.config.json": 60,
                f"{PT}.sha256": 60,
            },
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert PT in proc.collected, f"the newest artefact was not collected: {proc.collected}"
    assert older not in proc.collected, (
        f"the older of two artefacts was collected as this run's: {proc.collected}"
    )


def test_provenance_records_the_artefacts_own_checksum_and_commit():
    """The two fields the guard above is named for and never checked.

    `sha256:` can be read from the wrong sidecar and `git:` can be hardcoded to
    "unknown" with the suite green — and `git:` is the one field
    `artifact/INCOMPLETE` depends on: it tells the reader to reconstruct the
    architecture "from the model's own config at the git sha in PROVENANCE".
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.config.json": 0, f"{PT}.sha256": 0})
        assert proc.returncode == 0, proc.stdout + proc.stderr
        repo = Path(td) / "workspace" / "views-models"
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        planted = (
            repo / "models" / "violet_visitor" / "artifacts" / f"{PT}.sha256"
        ).read_text(encoding="utf-8").strip()
        prov = proc.provenance

    assert head, "the fixture repo has no HEAD, so the git: assertion below proves nothing"
    assert f"artefact:    {PT}" in prov, prov
    assert f"sha256:      {planted}" in prov, (
        f"PROVENANCE does not carry the artefact's own recorded checksum — it is reading "
        f"the wrong file, or none\n{prov}"
    )
    assert f"git:         {head}" in prov, (
        f"PROVENANCE does not carry the commit it was built at (expected {head}). This is "
        f"the one field artifact/INCOMPLETE depends on: it tells the reader to rebuild the "
        f"architecture from the config at that sha.\n{prov}"
    )


def test_a_production_run_writes_no_rehearsal_marker():
    """The inverse, which is the half that makes the marker mean anything.

    A marker present on every run would be ignored on every run.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _run(Path(td), {PT: 0, f"{PT}.config.json": 0, f"{PT}.sha256": 0})
    assert "REHEARSAL" not in proc.collected, "a production artefact was marked a rehearsal"


# ─── the failure handlers nobody was pinning ─────────────────────────────────────────
#
# A review of this branch replaced `|| die` with `|| true` on ALL THREE `main.py`
# invocations and the whole suite stayed green: 67 passed. Every test above runs the
# section against a stub that SUCCEEDS, so none of them could see it.
#
# What that mutation buys an attacker, or a careless editor: training exits non-zero, the
# script proceeds to collection, finds no .pt and dies — which is survivable. But on the
# forecast leg, inference exits non-zero and the script proceeds to write a MANIFEST and
# `OK`, and pod_run_fao_delivery.sh pools the roster on OK. So the FAO delivery path could
# report success for a forecast that never ran.
#
# These tests make the failing stub the subject. A source grep would not do: `|| die`,
# `|| { echo; exit 1; }` and an `if ! ...; then die` are three spellings of one behaviour,
# and a guard that only knows the first one fires on correct edits and misses the rest
# (two guards on this branch already did exactly that).


def _trace_failing(
    tmp_path: Path, fail_on: str, *, forecast: str = "0"
) -> subprocess.CompletedProcess:
    """Run the section with the stub exiting 1 on the call carrying `fail_on`.

    `fail_on` is a flag: `-t` for the training call, `-e` or `-f` for inference.
    """
    root = tmp_path / "workspace"
    model = "violet_visitor"
    repo = root / "views-models"
    adir = repo / "models" / model / "artifacts"
    out = root / "deliver" / model
    adir.mkdir(parents=True)
    out.mkdir(parents=True)
    (out / ".lessons").write_text("300", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _commit_something(repo)

    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    stub = venv_bin / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'ARTEFACTS="{adir}"\nFAIL_ON="{fail_on}"\n'
        # Train successfully even when the failing call is a later one, so the forecast and
        # evaluate cases reach inference with a real artefact already collected.
        'for a in "$@"; do if [ "$a" = "-t" ]; then\n'
        '  PT=$ARTEFACTS/calibration_model_20261012_220000.pt\n'
        '  echo weights > "$PT"; echo "{}" > "$PT.config.json"; echo deadbeef > "$PT.sha256"\n'
        'fi; done\n'
        'for a in "$@"; do if [ "$a" = "$FAIL_ON" ]; then\n'
        '  echo "stub: exiting 1 on $FAIL_ON" >&2; exit 1\n'
        'fi; done\n'
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    harness = tmp_path / "failing.sh"
    harness.write_text(
        "set -uo pipefail\n"
        f'ROOT="{root}"\nREPO=$ROOT/views-models\nMODEL="{model}"\nOUT=$ROOT/deliver/$MODEL\n'
        f'VENV="{tmp_path / "venv"}"\nFORECAST="{forecast}"\nREHEARSAL_LESSONS=""\n'
        'stage() { echo "STAGE:$1"; }\n'
        'die()   { echo "DIE:$1"; exit 1; }\n' + _run_section() + "\n"
        'echo "REACHED THE CODE AFTER INFERENCE"\n',
        encoding="utf-8",
    )
    return subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, timeout=120
    )


@pytest.mark.parametrize(
    ("fail_on", "forecast", "what"),
    [
        ("-t", "0", "training"),
        ("-e", "0", "evaluation"),
        ("-f", "1", "forecasting"),
    ],
)
def test_a_main_py_that_exits_non_zero_stops_the_run(fail_on, forecast, what):
    """Each invocation separately, because each has its own handler to lose."""
    with tempfile.TemporaryDirectory() as td:
        proc = _trace_failing(Path(td), fail_on, forecast=forecast)

    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, (
        f"main.py failed during {what} and the script carried on with exit 0\n{out}"
    )
    assert "REACHED THE CODE AFTER INFERENCE" not in proc.stdout, (
        f"a failed {what} did not stop the script — it ran on to the stages that write "
        f"MANIFEST and STATUS\n{out}"
    )
    assert "DIE:" in proc.stdout, (
        f"the script exited non-zero on a failed {what} without calling die, so nothing "
        f"was written to $OUT/FAILURE and $OUT/STATUS keeps whatever it held\n{out}"
    )


def test_the_environment_verification_is_fatal_when_the_imports_fail():
    """Executed, replacing a `"|| die" in opening` source grep.

    That grep knew one of the two idioms this file uses for a fatal check, so it would
    have fired on a behaviour-preserving rewrite to `|| { echo ...; exit 1; }` while
    passing on any check that was already written the other way. The sibling test for the
    Appwrite demotion runs its block; this one is its inverse and must too.

    Demoting the Appwrite import was a statement about one capability this script does not
    use. It was not a statement about CUDA, torch, tlz or the pipeline packages, whose
    absence means the run cannot work at all.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    verify = src[src.index("stage verify_env") :]
    # Through the heredoc terminator, so the block is whole and runnable.
    end = verify.index("\nPY\n") + len("\nPY\n")
    block = verify[:end]

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        # A python that fails every import, which is what a venv missing torch looks like.
        stub = venv_bin / "python"
        stub.write_text(
            "#!/usr/bin/env bash\ncat >/dev/null\n"
            'echo "ModuleNotFoundError: No module named \'torch\'" >&2\nexit 1\n',
            encoding="utf-8",
        )
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

        harness = tmp_path / "verify.sh"
        harness.write_text(
            "set -uo pipefail\n"
            f'VENV="{tmp_path / "venv"}"\n'
            'stage() { echo "STAGE:$1"; }\n'
            'die()   { echo "DIE:$1"; exit 1; }\n'
            + block
            + '\necho "REACHED THE NEXT STAGE"\n',
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["bash", str(harness)], capture_output=True, text=True, timeout=60
        )

    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, f"a venv that cannot import torch was accepted\n{out}"
    assert "REACHED THE NEXT STAGE" not in proc.stdout, (
        f"verify_env reported the failure and continued to training anyway\n{out}"
    )
    assert "DIE:" in proc.stdout, f"verify_env failed without calling die\n{out}"


# ─── the forecast leg's OK ───────────────────────────────────────────────────────────


def _forecast_verify(tmp_path: Path, plant: dict[str, str | None]) -> subprocess.CompletedProcess:
    """Run the forecast leg's verification block against a planted generated/ directory.

    `plant` maps a name under data/generated/ to its contents; None makes it an empty
    DIRECTORY, which is the case that matters — pipeline-core creates the PredictionFrame
    directory before it writes into it, so "the directory exists" is not "the forecast
    exists".
    """
    src = SCRIPT.read_text(encoding="utf-8")
    lines = src.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.strip() == "stage verify_forecast"]
    assert len(starts) == 1, (
        f"expected exactly one 'stage verify_forecast', found {len(starts)}. The forecast "
        f"leg's verification was renamed or removed."
    )
    ends = [i for i, ln in enumerate(lines) if "forecast outputs found" in ln]
    assert len(ends) == 1, "the verification's closing echo moved or multiplied"
    assert ends[0] > starts[0]
    block = "\n".join(lines[starts[0] : ends[0] + 1])

    root = tmp_path / "workspace"
    model = "violet_visitor"
    gen = root / "views-models" / "models" / model / "data" / "generated"
    gen.mkdir(parents=True)
    for name, contents in plant.items():
        if contents is None:
            (gen / name).mkdir()
        elif contents.startswith("DIR:"):
            d = gen / name
            d.mkdir()
            (d / "part-0.parquet").write_text(contents[4:], encoding="utf-8")
        else:
            (gen / name).write_text(contents, encoding="utf-8")

    harness = tmp_path / "verify_forecast.sh"
    harness.write_text(
        "set -uo pipefail\n"
        f'ROOT="{root}"\nREPO=$ROOT/views-models\nMODEL="{model}"\n'
        'stage() { echo "STAGE:$1"; }\n'
        'die()   { echo "DIE:$1"; exit 1; }\n' + block + "\n",
        encoding="utf-8",
    )
    return subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, timeout=60
    )


def test_the_forecast_leg_refuses_to_report_ok_with_no_forecast():
    """The C-94 shape on the path that ships.

    Before this check, the forecast leg wrote `echo OK > $OUT/STATUS` without opening the
    directory its own MANIFEST claimed the forecast was in, while the calibration leg
    gated OK on 13 parquets and an archived-vs-found draw count. `main.py` exiting 0
    having written nothing is not hypothetical here — it is the same class as the Appwrite
    upload that returned success having written nothing and broke the first FAO delivery
    (C-155), and pod_run_fao_delivery.sh pools the roster on this STATUS.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _forecast_verify(Path(td), {})
    assert proc.returncode != 0, (
        f"the forecast leg accepted an empty generated/ directory\n{proc.stdout}"
    )
    assert "DIE:" in proc.stdout and "no non-empty predictions_forecasting_*" in proc.stdout, (
        proc.stdout + proc.stderr
    )


def test_a_forecast_directory_that_exists_but_is_empty_is_not_a_forecast():
    """The near-miss, and the reason the check counts contents rather than names.

    pipeline-core's PredictionFrame writer creates the directory and then writes into it.
    An interrupted or declined write leaves the directory behind, so a `[ -d ]` test would
    pass on exactly the state this check exists to catch.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _forecast_verify(Path(td), {"predictions_forecasting_20261012_000000": None})
    assert proc.returncode != 0, (
        f"an empty forecast directory was counted as a forecast\n{proc.stdout}"
    )


def test_the_glob_is_anchored_so_working_directories_are_not_counted():
    """pipeline-core's `_`-prefixed working directories must not count as a forecast.

    This test was first written to cover an explicit `case ... in _*) continue` in the
    script. Removing that line left the suite green, which is how the line was found to be
    DEAD: a name cannot both start with `predictions_` and start with `_`. The exclusion was
    always the glob's anchor, and the dead line was deleted.

    So what this now pins is the anchor. Unanchoring the glob to `*predictions_forecasting_*`
    is a plausible edit — it looks more permissive, and more permissive looks safer in a
    check that refuses things — and it would count a half-written working directory as a
    delivered forecast.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _forecast_verify(
            Path(td), {"_predictions_forecasting_20261012_000000": "DIR:rows"}
        )
    assert proc.returncode != 0, (
        f"a _-prefixed working directory was counted as a forecast, but rusty_bucket will "
        f"not read it — the glob is no longer anchored at `predictions_`\n{proc.stdout}"
    )


@pytest.mark.parametrize(
    ("name", "contents", "shape"),
    [
        ("predictions_forecasting_20261012_000000", "DIR:rows", "PredictionFrame directory"),
        ("predictions_forecasting_20261012_000000.parquet", "rows", "parquet file"),
    ],
)
def test_both_real_output_shapes_are_accepted(name, contents, shape):
    """Both exist upstream, so refusing either would refuse a correct run.

    pipeline-core resolves `predictions_<run_type>_*` as files
    (_get_generated_predictions_data_file_paths) and as directories
    (_get_generated_pf_prediction_paths). A check that knew only one would turn a good
    delivery into a failed one — the kind of guard that gets edited out of the way.
    """
    with tempfile.TemporaryDirectory() as td:
        proc = _forecast_verify(Path(td), {name: contents})
    assert proc.returncode == 0, (
        f"a forecast delivered as a {shape} was refused\n{proc.stdout}{proc.stderr}"
    )
    assert "forecast outputs found: 1" in proc.stdout, proc.stdout


def test_check_config_records_the_region_it_gated_on():
    """The other half of PROVENANCE's region line, and it was unguarded.

    PROVENANCE reads `$OUT/.region`. The fixture in `_run()` plants that file, so deleting
    the line in check_config that WRITES it left the whole suite green — the assertion was
    testing the fixture. Both halves have to be pinned or the pair proves nothing: this test
    runs check_config's gate and asserts the file appears, with the gate's own value in it.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    start = src.index('region = getattr(load("config_queryset"), "REGION", None)')
    end = src.index("\nCFGCHECK", start)
    block = src[start:end]

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        out = tmp_path / "deliver"
        out.mkdir()
        cfg = tmp_path / "config_queryset.py"
        cfg.write_text('REGION = "land_gaul"\n', encoding="utf-8")
        runner = tmp_path / "gate.py"
        runner.write_text(
            "import importlib.util, os, sys\n"
            "from pathlib import Path\n"
            "def load(stem):\n"
            f"    spec = importlib.util.spec_from_file_location(stem, r'{cfg}')\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    return mod\n" + block + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(runner)],
            capture_output=True, text=True, timeout=60,
            env={**os.environ, "OUT": str(out)},
        )
        written = (out / ".region")
        contents = written.read_text(encoding="utf-8").strip() if written.is_file() else ""

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert contents == "land_gaul", (
        f"check_config passed its REGION gate without recording what it gated on, so "
        f"PROVENANCE's region line falls back to `unknown` — or, worse, reports the region "
        f"a previous attempt in this directory passed. Got {contents!r}.\n"
        + proc.stdout + proc.stderr
    )


def _startup_region() -> str:
    """From `mkdir -p "$OUT"` through the end of the clear block, runnable."""
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == 'mkdir -p "$OUT"')
    end = next(i for i, ln in enumerate(lines) if ln.strip() == 'rm -f "$OUT/FAILURE"')
    assert end > start, "the clear block no longer follows the directory creation"
    region = "\n".join(lines[start : end + 1])
    # The log redirection would swallow the harness's own output; the lock is the subject.
    return region.replace('exec > >(tee -a "$LOG") 2>&1', ": # log redirection elided")


def _run_startup(tmp_path: Path, *, lock_held: bool) -> tuple[subprocess.CompletedProcess, dict]:
    """Run the startup region with a live run's markers planted, and report what survived."""
    out = tmp_path / "deliver" / "violet_visitor"
    out.mkdir(parents=True)
    (out / ".lessons").write_text("300", encoding="utf-8")
    (out / "STATUS").write_text("running", encoding="utf-8")
    (out / "FAILURE").write_text("a reason from the live run", encoding="utf-8")
    if lock_held:
        # What a live run leaves while it works. Its own trap removes this on exit, so the
        # directory itself is the only thing standing between two invocations.
        (out / ".lock").mkdir()

    harness = tmp_path / "startup.sh"
    harness.write_text(
        "set -uo pipefail\n"
        f'OUT="{out}"\nLOG="{tmp_path / "run.log"}"\n'
        'stage() { :; }\n'
        'die()   { echo "DIE:$1"; exit 1; }\n' + _startup_region() + "\n"
        'echo "PAST THE CLEARS"\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, timeout=60
    )
    survived = {
        name: (out / name).read_text(encoding="utf-8")
        for name in (".lessons", "STATUS", "FAILURE")
        if (out / name).is_file()
    }
    return proc, survived


def test_an_invocation_that_loses_the_lock_cannot_clear_the_live_runs_markers():
    """The clears must sit below the lock, and placement is the whole guarantee.

    Asserted by running it rather than by comparing source offsets, because a position
    guard cannot see a conditional wrapper and this branch has already had one such guard
    fail for exactly that reason.

    When the clears sat above the lock, an invocation that was about to discover the lock
    and exit deleted the live run's STATUS, FAILURE and .lessons on its way out. The live
    run then reported `lessons: unknown` in its own MANIFEST and PROVENANCE — robbed by a
    process that did no work.
    """
    with tempfile.TemporaryDirectory() as td:
        proc, survived = _run_startup(Path(td), lock_held=True)

    assert proc.returncode != 0, (
        "an invocation ran on while another held the lock\n" + proc.stdout + proc.stderr
    )
    assert "PAST THE CLEARS" not in proc.stdout, (
        "the loser reached the clears before discovering the lock\n" + proc.stdout
    )
    assert survived.get(".lessons") == "300", (
        f"the live run's lesson count was deleted by an invocation that did no work, so its "
        f"MANIFEST and PROVENANCE will say `lessons: unknown`. Survivors: {survived}"
    )
    assert survived.get("STATUS") == "running", (
        f"the live run's STATUS was deleted by an invocation that did no work, and the "
        f"header advertises STATUS as the way to watch from outside. Survivors: {survived}"
    )
    assert survived.get("FAILURE") == "a reason from the live run", (
        f"the live run's FAILURE was deleted by an invocation that did no work. "
        f"Survivors: {survived}"
    )


def test_an_invocation_that_takes_the_lock_does_still_clear_them():
    """The inverse, or the test above would pass on a script with no clears at all.

    Deleting the clear block entirely satisfies "the loser deleted nothing" perfectly, and
    reintroduces the stale-STATUS defect the block exists for.
    """
    with tempfile.TemporaryDirectory() as td:
        proc, survived = _run_startup(Path(td), lock_held=False)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PAST THE CLEARS" in proc.stdout, proc.stdout
    assert not survived, (
        f"a previous attempt's markers survived into a run that owns the directory: "
        f"{survived}. A stale STATUS or FAILURE sits beside this run's output describing a "
        f"different one."
    )
