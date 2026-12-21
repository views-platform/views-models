#!/usr/bin/env bash
# pod_run_model.sh [--rehearsal <lessons>] [--forecast] <model_name>
#
# ┌──────────────────────────────────────────────────────────────────────────────────────┐
# │  VERSION 0.1.0 — PROVISIONAL.  NOT part of the monthly production run.                │
# │  Exercised on ONE model family (HydraNet) and ONE partition (calibration), during the │
# │  first rented-GPU deployment (2026-09-28). No CI runs it. It uploads nothing.         │
# │  See tools/podrun/__init__.py for what promoting it out of 0.1.0 would require.       │
# └──────────────────────────────────────────────────────────────────────────────────────┘
#
# One HydraNet, calibration partition, global land, on a rented pod — from a bare
# runpod/pytorch image to parquets a researcher can open, without a person watching.
#
# It is written to fail LOUDLY and EARLY. Every expensive step is preceded by a check
# that costs seconds, because the failure mode that matters here is discovering after
# seven hours of paid GPU time that a credential was missing or a disk was full.
#
# Leaves behind:
#   /workspace/deliver/<model>/artifact/   the trained state dict + its two sidecars (~4 MB)
#                                          + PROVENANCE, and REHEARSAL on a rehearsal run
#   /workspace/deliver/<model>/parquet/    13 point-prediction parquets  (~9 MB)
#   /workspace/deliver/<model>/draws/      the lr_* posterior, zstd      (~7 MB)
#   /workspace/deliver/<model>/STATUS      OK or FAILED:<stage>
#   /workspace/deliver/<model>/FAILURE     the reason, on failure only (written directly)
#   /workspace/deliver/<model>/run.log     the whole transcript
#   /workspace/deliver/<model>/REHEARSAL   present ONLY on a --rehearsal run
#   /workspace/deliver/<model>/INCOMPLETE  present when the deliverable is short of its
#                                          declared shape but the run otherwise succeeded
#
# Sizes are from the 2026-10-12 violet_visitor run, measured. Keep them in step with the
# guide's transfer figure (docs/runpod_run_guide.md, Phase 5) — an operator who is told to
# abort if rsync "is trying to move gigabytes" needs the two documents to agree on what
# normal looks like.
#
# TWO MODES.
#   (default)          production. total_lessons must be >= 300, and the run refuses otherwise.
#   --rehearsal <n>    exercises the whole chain on a deliberately undertrained model at <n>
#                      lessons. Patches the POD's clone of the config — never a tracked file
#                      — and marks the output as unfit to deliver.
#
# The lesson floor exists because a 300-lesson budget can be spent by ACCIDENT — a config
# left at a sweep value, a stale checkout. It was never meant to forbid a deliberate cheap
# end-to-end test, which is a routine and necessary thing to want, especially after a run
# that failed late. Before --rehearsal existed the only way to get one was to edit the guard
# out, which produced output indistinguishable from a real run: the cheap test and the
# accident looked the same on disk. That is the actual hazard, and it is what REHEARSAL and
# the MANIFEST `mode:` line address. Wasted GPU time is recoverable; an undertrained
# forecast reaching a partner as a real one is not.
#
# Progress is readable from outside at any time:  cat /workspace/deliver/<model>/STAGE

set -uo pipefail

# --rehearsal takes the lesson count rather than reading it from the config, so a rehearsal
# needs NO edit to a tracked file. main.py has no hyperparameter override, so the count has
# to reach the model through its config; this script patches the POD's ephemeral clone and
# verifies the patch (see the config check). The count is REQUIRED — there is exactly one way
# to ask for a rehearsal, and it states the number out loud in the command that starts it.
USAGE='usage: pod_run_model.sh [--rehearsal <lessons>] [--forecast] <model_name>'
REHEARSAL_LESSONS=""
# --forecast selects the FAO leg: train on the forecasting partition and PRODUCE a forecast
# (`-r forecasting -t -f`) instead of train-and-evaluate on calibration. The two legs want
# different deliverables, so sections 4 and 5 — the 13-origin collapse and the posterior
# archive — are CALIBRATION-only and are skipped. A forecast has one origin, and what the
# FAO chain consumes is the pooled ensemble output, not per-model parquets.
#
# Kept in this script rather than a copy of it because everything before section 3 is
# identical and already exercised: the preflight, the venv, the appwrite check, the config
# patch-and-verify. A second script would have been a second place for C-151 to rot.
FORECAST=0
while [ $# -gt 0 ]; do
    case "$1" in
        --rehearsal)
            [ $# -ge 2 ] || { echo "!!! --rehearsal needs a lesson count, e.g. --rehearsal 40" >&2
                              echo "!!! $USAGE" >&2; exit 1; }
            REHEARSAL_LESSONS="$2"
            case "$REHEARSAL_LESSONS" in
                ''|*[!0-9]*) echo "!!! --rehearsal needs a positive integer, got: $REHEARSAL_LESSONS" >&2
                             exit 1 ;;
            esac
            [ "$REHEARSAL_LESSONS" -ge 1 ] || { echo "!!! --rehearsal 0 has nothing to rehearse" >&2; exit 1; }
            shift 2 ;;
        --forecast) FORECAST=1; shift ;;
        --*) echo "!!! unknown option: $1" >&2; echo "!!! $USAGE" >&2; exit 1 ;;
        *)   break ;;
    esac
done
MODEL="${1:?$USAGE}"
# Honours PODRUN_ROOT for the same reason pod_run_fao_delivery.sh does, and — more
# importantly — so the two AGREE. The delivery script reads $ROOT/deliver/<model>/STATUS to
# decide whether a model may be pooled; if it relocated its workspace and this script did not,
# it would read a STATUS this script never wrote. On a pod both are /workspace and nothing
# changes.
ROOT="${PODRUN_ROOT:-/workspace}"
REPO=$ROOT/views-models
VENV=$ROOT/venv
OUT=$ROOT/deliver/$MODEL
LOG=$OUT/run.log

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

stage() { echo "$1" > "$OUT/STAGE"; echo "=== [$(date +%H:%M:%S)] $1 ==="; }
die()   {
    echo "FAILED:$(cat "$OUT/STAGE" 2>/dev/null)" > "$OUT/STATUS"
    # Written directly, not through the tee subshell: on a hard kill (preemption, OOM)
    # the last buffered log lines can be lost, and that is exactly when the reason matters.
    printf '%s\n' "$1" > "$OUT/FAILURE"
    echo "!!! $1"
    exit 1
}

if ! mkdir "$OUT/.lock" 2>/dev/null; then
    echo "!!! $OUT/.lock exists -- another run for $MODEL is in progress on this pod."
    echo "!!! If you are certain it is dead: rmdir $OUT/.lock"
    exit 1
fi
trap 'rmdir "$OUT/.lock" 2>/dev/null' EXIT

# ── 0a. clear the previous attempt's markers — AFTER the lock, never before ───────
# These deletions sit below the lock deliberately. They used to sit above it, which meant a
# second invocation for the same model deleted the LIVE run's STATUS, FAILURE and .lessons on
# its way to discovering the lock and exiting. The live run then reported `lessons: unknown`
# in its own MANIFEST and PROVENANCE, having been quietly robbed by a process that did no
# work. An invocation that is about to lose the lock must touch nothing.
#
# A previous attempt on this pod may have left FAILED here. Clear it before anything else,
# or `cat STATUS` reports that old failure for the whole of this run -- and the header
# advertises STATUS/STAGE as the way to watch from outside, so a stale one actively misleads.
rm -f "$OUT/STATUS"
# Same reasoning for the rehearsal marker: a production run in a directory left behind by an
# earlier rehearsal must not inherit its "undeliverable" mark, and — far worse — a rehearsal
# must not inherit a previous production run's ABSENCE of one.
rm -f "$OUT/REHEARSAL" "$OUT/.lessons"
# And the region the run was gated on, for the same reason: PROVENANCE must report THIS run's
# gate, not the one a previous attempt in this directory happened to pass.
rm -f "$OUT/.region"
# And FAILURE, for the same reason as STATUS and with one extra consequence. STATUS is
# overwritten by the next `die`, so a stale one is at least replaced on the next failure;
# FAILURE is only ever written BY a `die`, so a successful rerun leaves the previous
# attempt's reason sitting beside `STATUS: OK`. That is the state the 2026-10-12 vehicle
# came home in: an appwrite import error in FAILURE, a clean run in STATUS, and nothing on
# disk to say which one described the artefact next to them.
rm -f "$OUT/FAILURE"

echo "### $MODEL — started $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ── 0. preflight: everything that can be known before spending money ──────────────
stage preflight
[ -s /root/.netrc ] || die "/root/.netrc missing — the datafactory fetch would fail after setup"
[ "$(stat -c %a /root/.netrc)" = "600" ] || chmod 600 /root/.netrc
nvidia-smi -L || die "no GPU visible"
AVAIL_GB=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
[ "$AVAIL_GB" -ge 40 ] || die "only ${AVAIL_GB}GB free on $ROOT; one model needs ~20GB"
echo "free on $ROOT: ${AVAIL_GB}GB"

# ── 0b. repo, and the views-hydranet this model asks for ─────────────────────────
# The clone comes BEFORE the environment, because the install below reads the model's own
# requirements.txt (#825). Until 2026-12-21 the install named one fixed 0.1.x range for
# views-hydranet and gave every model 0.1.x whatever it declared; the #825 models ask
# ==0.3.0, and 0.1.x refuses their body. The roster asks >=0.1.11,<0.2.0, which resolves to the same 0.1.x as before.
if [ ! -d "$REPO/.git" ]; then
  stage clone
  git clone --depth 1 -b development https://github.com/views-platform/views-models.git "$REPO" \
    || die "clone failed"
fi
[ -d "$REPO/models/$MODEL" ] || die "no such model: models/$MODEL"
MODEL_REQUIREMENTS="$REPO/models/$MODEL/requirements.txt"
[ -f "$MODEL_REQUIREMENTS" ] || die "no requirements file: models/$MODEL/requirements.txt"
[ "$(grep -c -E '^[[:space:]]*views-hydranet([[:space:]]|[~=<>!])' "$MODEL_REQUIREMENTS")" = 1 ] \
  || die "models/$MODEL/requirements.txt must declare views-hydranet exactly once, with a version"
HYDRANET_SPEC=$(grep -E '^[[:space:]]*views-hydranet([[:space:]]|[~=<>!])' "$MODEL_REQUIREMENTS" | sed 's/#.*//' | tr -d '[:space:]')
echo "views-hydranet asked for by models/$MODEL/requirements.txt: $HYDRANET_SPEC"

# ── 1. environment (skipped if a previous run on this pod built it) ───────────────
if [ ! -x "$VENV/bin/python" ]; then
  stage install_system
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq libpq-dev build-essential zstd rsync || die "apt failed"

  stage install_python
  uv venv --python 3.11 "$VENV" || die "venv creation failed"
  # views-pipeline-core[appwrite] is requested EXPLICITLY, with no version, so
  # views-hydranet's own range still decides which pipeline-core is installed. The extra is
  # what carries the Appwrite SDK, and without it `_build_datastore` raises at publish time
  # — which is AFTER the full training run. That is exactly how the first FAO delivery
  # attempt failed on 2026-09-29 (views-models#517); it was fixed by hand on a pod that no
  # longer exists, so the repository never learned it.
  uv pip install --python "$VENV/bin/python" \
      "$HYDRANET_SPEC" "views-datafactory>=1.24.0,<2.0.0" \
      "views-pipeline-core[appwrite]" packaging || die "pip install failed"
  # register C-151: viewser pins toolz<0.12, which cannot import tlz submodules on
  # Python 3.11 and breaks EVERY datafactory fetch. Override after resolution.
  #
  # This MUST stay the last install in this block. Any pip install appended below it
  # re-resolves this prefix and can silently pull toolz back under 0.12 — which happened on
  # 2026-09-29, when installing the appwrite extra by hand reverted it 1.1.0 -> 0.11.2 with
  # no error. Pinned by tests/test_falsification_40_lesson_run_readiness.py.
  uv pip install --python "$VENV/bin/python" "toolz>=0.12.1" || die "toolz override failed"
  # Written LAST, after the toolz override, so its presence means the whole block ran in
  # the order above and not merely that a venv exists.
  #
  # `|| die` because this is the one command in the block whose silent failure is invisible
  # and expensive: every later run on this pod would refuse a perfectly good venv, and the
  # refusal would name a cause ("not built by this script") that is false.
  touch "$VENV/.built-by-pod-run-model" || die "cannot write $VENV/.built-by-pod-run-model"
else
  # A venv built by hand is refused rather than reused. The install block above is ordered
  # — the appwrite extra before the toolz override, because reversing them silently
  # downgrades toolz to a version that breaks every datafactory fetch (C-151) — and the
  # order is not recoverable by inspecting the result. On 2026-10-12 a venv built from the
  # runbook's own Step 2.2, which omits the appwrite extra, was reused here; the block was
  # skipped, verify_env then checked an import that block provides, and the launch was lost
  # before training began. `rm -rf` is cheap: the install takes about two minutes.
  #
  # The marker is a PROVENANCE check, not a diagnosis. What it establishes is "this script
  # wrote the venv and reached the end of the install block"; what it cannot establish is why
  # an unmarked venv is unmarked. A venv built correctly by an older version of this script
  # has no marker either, and is refused too. That is deliberate — refusing a good venv costs
  # one reinstall, reusing a bad one costs the run — but the message must not claim to know
  # which case it is looking at, because an operator told a false cause debugs the wrong thing.
  [ -f "$VENV/.built-by-pod-run-model" ] \
      || die "$VENV exists but carries no .built-by-pod-run-model marker, so this script cannot establish the order it was installed in -- rm -rf it and re-run. It may be fine; the point is that nothing here can tell (C-151, #517). The reinstall is ~2 minutes with a warm torch cache."
  echo "venv already present and built by this script — reusing"
fi

stage verify_hydranet_version
# A venv is built once per pod and reused by the next model. If that model asks for another
# views-hydranet (#825), reuse would train it on the wrong release and report success.
HYDRANET_SPEC="$HYDRANET_SPEC" "$VENV/bin/python" - <<'PY' \
  || die "the venv's views-hydranet does not satisfy $HYDRANET_SPEC (models/$MODEL/requirements.txt), or the check could not run (see the Python error above). A venv built for another model -- rm -rf $VENV and re-run (#825)."
import os
from importlib.metadata import version
from packaging.requirements import Requirement
wanted = Requirement(os.environ["HYDRANET_SPEC"])
have = version("views-hydranet")
if not wanted.specifier.contains(have, prereleases=True):
    raise SystemExit(f"views-hydranet {have} is installed; the model asks for {wanted.specifier}")
print("views-hydranet", have, "satisfies", wanted.specifier)
PY

stage verify_env
"$VENV/bin/python" - <<'PY' || die "environment verification failed"
import torch, tlz.curried, views_hydranet, views_pipeline_core, datafactory_query
assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "cap", torch.cuda.get_device_capability())

import pandas, numpy
print("pandas", pandas.__version__, "numpy", numpy.__version__)
PY

# The publish path, checked but NOT required. The check belongs in preflight rather than at
# publish time — without the appwrite extra, `_build_datastore` raises after hours of
# training, which is how the first FAO delivery attempt failed (#517). But THIS script
# publishes nothing: its header says so at :8, no stage in it reaches a datastore, and the
# forecasts it produces come home by rsync. Making the import fatal here means a calibration
# run that needs no credentials and writes nothing to the shelf refuses to start over a
# capability it will never use — which is what happened on 2026-10-12, costing a launch.
# Fatal in the FAO chain, where a publish actually follows; advisory here.
"$VENV/bin/python" - <<'PY' || echo "### NOTE: the Appwrite SDK is not importable. This run publishes nothing, so it proceeds. A publishing run on this venv would fail at handover (#517)."
import appwrite  # noqa: F401  — the SDK itself; views-pipeline-core[appwrite] provides it
from views_pipeline_core.modules.appwrite import file as _appwrite_file  # noqa: F401
print("appwrite client importable — the publish path exists")
PY

# ── 2. repo (cloned in 0b, before the environment) ────────────────────────────────
stage check_checkout
[ -d "$REPO/models/$MODEL" ] || die "no such model: models/$MODEL"
[ -f "$REPO/tools/collapse/collapse_predictions.py" ] \
  || die "tools/collapse is not in this checkout — copy it to the pod before running (PR #506)"

stage check_config
# Load and CALL the config rather than pattern-matching the file. A text check here would be
# the same defect this repo has already shipped once (#501, "the guard that was not one"): a
# substring assertion satisfied by a COMMENT recording the value's history, so the guard passed
# on the wrong region. A comment cannot satisfy this one.
# REHEARSAL/OUT/MODEL reach the script through the environment: the heredoc is quoted, so
# the shell does not interpolate into it, and that is deliberate — the config values must
# come from the config file, not from string substitution.
REHEARSAL_LESSONS="$REHEARSAL_LESSONS" OUT="$OUT" MODEL="$MODEL" \
"$VENV/bin/python" - "$REPO/models/$MODEL" <<'CFGCHECK' || die "config check failed"
import importlib, importlib.util, os, re, subprocess, sys
from pathlib import Path

model = Path(sys.argv[1])

def load(name):
    path = model / "configs" / (name + ".py")
    spec = importlib.util.spec_from_file_location("_podrun_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

cfg_path = model / "configs" / "config_hyperparameters.py"
requested = os.environ.get("REHEARSAL_LESSONS") or ""

lessons = load("config_hyperparameters").get_hp_config()["total_lessons"]
print("total_lessons:", lessons, "(read from the config, not the file text)")

if not requested:
    # A rehearsal patches this pod's clone, and section 2 does NOT re-clone when .git already
    # exists — so a production run started on a pod that has rehearsed reads the LEFTOVER
    # patch. It would refuse (the floor holds), but it would blame the committed config and
    # tell the operator to use --rehearsal, which is the opposite of what they want. Name the
    # real cause instead. Checked before the floor so the accurate message wins.
    dirty = subprocess.run(
        ["git", "-C", str(model), "status", "--porcelain", "--", str(cfg_path)],
        capture_output=True, text=True,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        sys.exit(
            "%s is MODIFIED in this checkout, so total_lessons=%s is not what the committed\n"
            "  config says. This pod has almost certainly run --rehearsal already, and that\n"
            "  patch is still in place. A production run must start from the committed config:\n"
            "      git -C %s checkout -- %s\n"
            "  Refusing rather than training on a config neither of us chose."
            % (cfg_path, lessons, model, cfg_path.relative_to(model))
        )

if requested:
    # Patch the POD's clone. This is a throwaway checkout on rented hardware; the tracked
    # config keeps saying 300, which is the production truth and must not be edited to get a
    # cheap test. Substitution is anchored on the same literal the file is known to contain.
    target = int(requested)
    text = cfg_path.read_text()
    patched, n = re.subn(r"('total_lessons'\s*:\s*)\d+", r"\g<1>%d" % target, text)
    if n != 1:
        sys.exit(
            "--rehearsal %d: expected exactly one 'total_lessons': <int> in %s, found %d.\n"
            "  Refusing rather than guessing which one to patch."
            % (target, cfg_path, n)
        )
    cfg_path.write_text(patched)

    # VERIFY by re-importing, not by trusting the substitution. A patch that silently failed
    # would otherwise produce a 300-lesson run wearing a rehearsal label, or the reverse.
    importlib.invalidate_caches()
    lessons = load("config_hyperparameters").get_hp_config()["total_lessons"]
    if lessons != target:
        sys.exit(
            "--rehearsal %d: patched %s but it still reports total_lessons=%s. Not proceeding."
            % (target, cfg_path, lessons)
        )
    print("REHEARSAL: patched the pod's config to %d lessons and re-read it to confirm." % lessons)
    print("           Output will be marked NOT FIT TO DELIVER.")

# Recorded for the MANIFEST, so the manifest reports the value the run was GATED on rather
# than re-deriving it by grepping the file text. Two readings of one number can disagree.
Path(os.environ["OUT"], ".lessons").write_text(str(lessons))

if not requested and lessons < 300:
    sys.exit(
        "total_lessons is %s, expected >= 300 - this pod would train a throwaway model.\n"
        "  If you MEANT a cheap end-to-end test, that is what --rehearsal is for:\n"
        "      pod_run_model.sh --rehearsal %s %s\n"
        "  It takes the lesson count on the command line, patches only the pod's clone, and\n"
        "  marks the output as unfit to deliver — so a deliberate cheap run cannot be\n"
        "  confused with an accidental one, and no tracked config has to be edited."
        % (lessons, lessons, os.environ.get("MODEL", "<model>"))
    )

region = getattr(load("config_queryset"), "REGION", None)
print("REGION:", region)
if region != "land_gaul":
    sys.exit("REGION is %r, expected 'land_gaul' - this would not be a global-land run" % region)
# Recorded for PROVENANCE for the same reason as .lessons above, and for one more: a
# PROVENANCE line that is a hardcoded literal cannot be falsified by deleting the gate it
# describes. Written only on the line AFTER the gate passed, so its presence is the gate's
# own evidence rather than a sentence about it.
Path(os.environ["OUT"], ".region").write_text(str(region))
CFGCHECK

# ── 3. training ───────────────────────────────────────────────────────────────────
# Training and inference are TWO invocations of main.py, not `-t -e` in one. The reason is
# the artefact: section 3.5 below exists to get the weights out of the pod's repo tree
# before anything expensive can kill the run, and under `-t -e` it could not. main.py
# returns only after evaluation, so on the 2026-10-12 run the weights were written at
# 03:31:12 and collected at 04:25:10 — 54 minutes in which a crash would have destroyed a
# trained model exactly the way 2026-09-28 did. The comment on 3.5 claimed otherwise and
# was wrong; this is the change that makes it true.
#
# The split is behaviour-neutral for the model, which is what makes it safe to make:
#
#   - evaluation ALREADY reloads the artefact from disk. hydranet_manager.py:367 is
#     `model = self._load_model_artifact(artifact_name)`, resolved through
#     get_latest_model_artifact_path(run_type); it never uses the in-memory trained model,
#     so a second process is handed the same bytes the first one wrote.
#   - the RNG is re-seeded ABSOLUTELY at the start of inference, not inherited.
#     _setup_evaluation calls ReproducibilityGate.lock_entropy(np_seed, torch_seed)
#     (hydranet_manager.py:318-321 -> reproducibility_gate.py:71-75, torch.manual_seed),
#     so the draws do not depend on how far training advanced the generator and a
#     two-process run samples like a one-process run.
#   - `-sa/--saved` on the second invocation is REQUIRED, and not merely as an
#     optimisation. pipeline-core refuses a non-training run without it
#     (cli/args.py:414-417), and it makes the second invocation read the dataframe the
#     first one fetched rather than fetching a fresh snapshot. Evaluating a different
#     snapshot than was trained on is the failure that flag prevents here.
stage train
cd "$REPO/models/$MODEL" || die "cannot enter model dir"
# WANDB_MODE=offline is NOT optional. Without it main.py calls wandb.login(), which blocks
# on an interactive prompt no one is watching, and the first forecasting run on a pod died
# there after the environment was already built.
export WANDB_MODE=offline WANDB_SILENT=true
START=$(date +%s)
RUN_TYPE=calibration
[ "$FORECAST" = "1" ] && RUN_TYPE=forecasting
"$VENV/bin/python" main.py -r "$RUN_TYPE" -t \
    || die "main.py exited non-zero during training -- no artefact to collect"
echo "training took $(( ($(date +%s) - START) / 60 )) minutes"

# ── 3.5. the TRAINED ARTEFACT ────────────────────────────────────────────────────
# Collected here, immediately after training and before the deliverable stages, for one
# reason: the expensive failures on this hardware happen in EVALUATION, not in training —
# the 25x posterior-sampling collapse and the OOM the memory guard cannot see
# (postmortem_runpod_first_deployment_2026-09.md, 2.3 and 2.5). If the run dies after this
# point the weights are already in $OUT and the GPU time bought something.
#
# Why this exists at all: train_model.py writes the state dict into the POD's repo tree,
# models/<model>/artifacts/, which is NOT under deliver/ and is NOT what comes home. On
# 2026-09-28 all eight models were trained, delivered their parquets, reported OK, and their
# weights died with the pods. There is no second copy: nothing in views-hydranet or
# views-models calls wandb log_artifact. views-models#549.
stage collect_artifact
rm -rf "$OUT/artifact"
mkdir -p "$OUT/artifact"
ARTIFACTS=$REPO/models/$MODEL/artifacts
# Newest first. A second run for the same model on the same pod leaves the previous .pt in
# place -- the source is the repo tree, which this script does not clear -- so "the newest
# one" is not enough on its own and the mtime is checked against this run's start below.
PT=$(ls -1t "$ARTIFACTS"/*.pt 2>/dev/null | head -1)
[ -n "$PT" ] || die "no .pt in models/$MODEL/artifacts after a -t run -- training produced no artefact"
# -ge rather than -gt: a run short enough to finish in the same second as it started is a
# rehearsal at a handful of lessons, which is a case we deliberately support.
[ "$(stat -c %Y "$PT")" -ge "$START" ] || die "newest artefact $(basename "$PT") predates this run -- it is a previous run's, and this run's is missing"
# The two sidecars come with it. .pt.config.json is NOT optional: the fetcher rebuilds the
# model from it (model_artifact_fetcher.py, choose_model(arch_config) then load_state_dict)
# and without it falls through to torch.load(weights_only=False), which on a state-dict file
# returns an OrderedDict and raises AttributeError on .to(). The .pt alone is not loadable
# by our own code.
cp "$PT"* "$OUT/artifact/" || die "cannot copy the artefact into $OUT/artifact"
ls -l "$OUT/artifact/"
# Degraded rather than fatal: the weights are worth having even if a sidecar is missing, and
# refusing here would throw away a trained model over metadata. But it must not be SILENT --
# a warning in a 4 MB log is not a signal, so it is recorded as a file, the way REHEARSAL is.
if [ ! -f "$OUT/artifact/$(basename "$PT").config.json" ]; then
    {
        echo "THE COLLECTED ARTEFACT IS INCOMPLETE."
        echo
        echo "artefact: $(basename "$PT")"
        echo "missing:  $(basename "$PT").config.json"
        echo
        echo "views-hydranet rebuilds the model from that sidecar before loading the state"
        echo "dict. Without it, ModelArtifactFetcher falls through to a legacy full-object"
        echo "load and raises AttributeError on an OrderedDict. The weights are here and are"
        echo "intact; reconstruct the architecture from the model's own config at the git sha"
        echo "in PROVENANCE beside this file before loading them."
    } > "$OUT/artifact/INCOMPLETE"
    echo "### WROTE $OUT/artifact/INCOMPLETE -- the config sidecar is missing"
fi

# artifact/ is the directory the operator is told to rsync, so it has to be self-describing.
# Nothing inside the artefact records how long it trained, on what region, or at which commit:
# the config sidecar carries architecture only -- model, channels, dropout, seeds,
# output_distribution, reg_activation, n_head_samples, and nothing else. So a --rehearsal 5
# artefact and a 300-lesson artefact are byte-indistinguishable once separated from this
# directory, and an africa-trained artefact is indistinguishable from a global-land one because
# the net is fully convolutional. The script already guards the first hazard with
# $OUT/REHEARSAL -- but that is written at the END of the run, after this stage, and is not
# under artifact/, so it neither exists yet nor travels with what it describes.
#
# Written here rather than copied at the end, because the values are all known HERE and the
# artefact must not be able to leave without them.
PROV=$OUT/artifact/PROVENANCE
{
    echo "model:       $MODEL"
    echo "artefact:    $(basename "$PT")"
    echo "sha256:      $(cat "$PT.sha256" 2>/dev/null || echo 'not recorded')"
    echo "lessons:     $(cat "$OUT/.lessons" 2>/dev/null || echo unknown)"
    echo "region:      $(cat "$OUT/.region" 2>/dev/null || echo unknown) (enforced at check_config -- the run refuses any other)"
    echo "run_type:    $([ "$FORECAST" = "1" ] && echo forecasting || echo calibration)"
    echo "git:         $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "trained:     $(date -u -d "@$START" +%Y-%m-%dT%H:%M:%SZ) to $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [ -n "$REHEARSAL_LESSONS" ]; then
        echo "mode:        REHEARSAL -- NOT FIT FOR MEASUREMENT OR DELIVERY"
    else
        echo "mode:        production"
    fi
} > "$PROV"
cat "$PROV"
# The rehearsal marker, in artifact/ and written at the same time as the thing it marks. A
# consumer that pulls artifact/ alone would otherwise receive a deliberately undertrained model
# with nothing on disk to say so -- which is the hazard this script names at :38 and then
# guards in a directory that does not travel.
if [ -n "$REHEARSAL_LESSONS" ]; then
    {
        echo "THIS ARTEFACT IS FROM A REHEARSAL. DO NOT MEASURE OR DELIVER IT."
        echo
        echo "artefact: $(basename "$PT")"
        echo "lessons:  $(cat "$OUT/.lessons" 2>/dev/null || echo unknown)"
        echo
        echo "Trained at a deliberately low lesson count to exercise the chain. The weights are"
        echo "well-formed and will load, score and plot exactly like a real model. Nothing in"
        echo "the tensors will tell you. See PROVENANCE beside this file."
    } > "$OUT/artifact/REHEARSAL"
    echo "### WROTE $OUT/artifact/REHEARSAL -- these weights are NOT fit to measure"
fi

# ── 3.6. inference ───────────────────────────────────────────────────────────────
# Only now, with the weights already in $OUT/artifact, is the expensive half run. Both of
# the failures this hardware has actually produced strike here and not in training: the
# 25x posterior-sampling collapse (postmortem_runpod_first_deployment_2026-09.md 2.3) and
# the OOM the memory guard cannot see because disk_guard reads the host's RAM rather than
# the cgroup (2.5). From this line on, a failure costs the GPU hours and the parquets. It
# no longer costs the model.
if [ "$FORECAST" = "1" ]; then
  stage forecast
  "$VENV/bin/python" main.py -r forecasting -f -sa \
      || die "main.py exited non-zero during forecasting -- the artefact is already in $OUT/artifact"
else
  stage evaluate
  "$VENV/bin/python" main.py -r calibration -e -sa \
      || die "main.py exited non-zero during evaluation -- the artefact is already in $OUT/artifact"
fi
echo "train + inference took $(( ($(date +%s) - START) / 60 )) minutes"

# ── 4-5. the CALIBRATION deliverable (13-origin parquets + posterior archive) ─────
# Skipped on the forecast leg: a forecast has one origin, so the 13-parquet count check
# would refuse it, and the FAO chain consumes the pooled ensemble output rather than these.
if [ "$FORECAST" = "1" ]; then
  echo "### forecast leg — skipping the calibration collapse and posterior archive"
  # But CLEAR them, rather than merely not writing them. A previous calibration run on this pod
  # leaves parquet/ and draws/ in this same directory, and the forecast MANIFEST written below
  # would then sit beside 13 parquets belonging to a different run type. The rsync in the guide
  # copies the directory, so they would come home as this run's output. This is the same
  # reasoning as the `rm -rf` guards in sections 4 and 5 — stale artefacts must not be
  # countable as the current run's — applied to the case where the current run produces none.
  rm -rf "$OUT/parquet" "$OUT/draws"

  # ── 4f. the forecast leg earns its OK ──────────────────────────────────────────
  # Until this check existed, the forecast leg wrote `OK` without looking at anything. The
  # calibration leg below gates OK on 13 parquets and an archived-vs-found draw count; the
  # forecast leg asserted in its own MANIFEST that the forecast was "under
  # models/<model>/data/generated/" and never opened the directory.
  #
  # That is the C-94 shape, and it is on the path that ships: pod_run_fao_delivery.sh reads
  # this STATUS and pools the roster on OK. A forecast that main.py declined to write, or
  # wrote somewhere else, would be pooled as an absent model rather than reported as a
  # failure. ADR-024 section 1 defines OK as "the deliverable exists AND has been verified",
  # so an unverified OK is out of contract whatever the exit code said.
  #
  # Both output shapes are accepted because both are real: pipeline-core resolves
  # predictions_<run_type>_* as FILES (_get_generated_predictions_data_file_paths) and as
  # PredictionFrame DIRECTORIES (_get_generated_pf_prediction_paths), and rusty_bucket pools
  # the directory form. A directory that exists but holds nothing is not a forecast, so the
  # contents are counted rather than the name: the writer creates the directory before it
  # writes into it, so `[ -d ]` alone would pass on exactly the state this exists to catch.
  #
  # The glob is ANCHORED at `predictions_`, which is what excludes pipeline-core's
  # `_`-prefixed working directories. It had an explicit `case ... in _*) continue` as well;
  # that line was dead -- a name cannot both start with `predictions_` and start with `_` --
  # and removing it changed nothing in the suite, which is how it was found. The anchor is
  # the real guard and is pinned as such.
  stage verify_forecast
  GEN="$REPO/models/$MODEL/data/generated"
  FC_COUNT=0
  for f in "$GEN"/predictions_forecasting_*; do
      [ -e "$f" ] || continue
      if [ -d "$f" ]; then
          [ -n "$(ls -A "$f" 2>/dev/null)" ] && FC_COUNT=$((FC_COUNT + 1))
      else
          [ -s "$f" ] && FC_COUNT=$((FC_COUNT + 1))
      fi
  done
  [ "$FC_COUNT" -gt 0 ] || die "main.py -r forecasting -f exited 0 but wrote no non-empty predictions_forecasting_* under $GEN -- refusing to report OK for a forecast that is not there (ADR-024 s1, C-94)"
  echo "forecast outputs found: $FC_COUNT"

  stage manifest
  {
    echo "model:        $MODEL"
    echo "finished:     $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "run_type:     forecasting"
    echo "git:          $(git -C "$REPO" rev-parse --short HEAD)"
    echo "lessons:      $(cat "$OUT/.lessons" 2>/dev/null || echo unknown)"
    if [ -n "$REHEARSAL_LESSONS" ]; then
      echo "mode:         REHEARSAL — NOT FIT TO DELIVER"
      echo "config:       PATCHED after checkout — total_lessons forced to $REHEARSAL_LESSONS"
    else
      echo "mode:         production"
      echo "config:       as committed at the git sha above"
    fi
    echo "forecast:     $FC_COUNT non-empty predictions_forecasting_* under $REPO/models/$MODEL/data/generated/ (pooled by rusty_bucket)"
  } > "$OUT/MANIFEST"
  cat "$OUT/MANIFEST"
  if [ -n "$REHEARSAL_LESSONS" ]; then
    {
      echo "THIS OUTPUT IS A REHEARSAL. DO NOT DELIVER IT."
      echo
      echo "model:    $MODEL"
      echo "lessons:  $(cat "$OUT/.lessons" 2>/dev/null || echo unknown)"
      echo "run_type: forecasting"
      echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo
      echo "Produced with --rehearsal to exercise the delivery chain end to end. The model is"
      echo "deliberately undertrained. The forecast is well-formed and will pass every"
      echo "structural check downstream — that is precisely why this file exists. Nothing in"
      echo "the data itself will tell you."
    } > "$OUT/REHEARSAL"
    echo "### WROTE $OUT/REHEARSAL — this forecast is NOT fit to deliver"
  fi
  echo OK > "$OUT/STATUS"
  stage done
  echo "### $MODEL — COMPLETE (forecast leg)"
  exit 0
fi

stage collapse
# Clear a previous attempt first. Parquets are named from the SOURCE run's timestamp, so an
# old set and a new set can coexist; if they happened to sum to 13 the count check below
# would pass while the manifest covered two different training runs.
rm -rf "$OUT/parquet"
mkdir -p "$OUT/parquet"
cd "$REPO" || die "cannot enter repo"
"$VENV/bin/python" -m tools.collapse.collapse_predictions \
    "models/$MODEL" --run-type calibration --out-dir "$OUT/parquet" || die "collapse failed"
N=$(ls -1 "$OUT/parquet"/*.parquet 2>/dev/null | wc -l)
[ "$N" -eq 13 ] || die "expected 13 parquets, got $N"

stage verify_parquet
"$VENV/bin/python" - "$OUT/parquet" <<'PY' || die "parquet verification failed"
import sys, glob, pandas as pd, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/*.parquet"))
total = 0
for f in fs:
    d = pd.read_parquet(f)
    p = [c for c in d.columns if c.startswith("pred_")]
    assert list(d.columns)[:2] == ["month_id", "priogrid_id"], f
    assert len(p) == 3, f
    assert not d.duplicated(["month_id", "priogrid_id"]).any(), f"duplicate keys in {f}"
    v = d[p].to_numpy()
    assert np.isfinite(v).all(), f"non-finite in {f}"
    assert (v >= 0).all(), f"negative in {f}"
    total += len(d)
print(f"{len(fs)} parquets, {total:,} rows, all keys unique, all finite, all non-negative")
PY

# ── 5. compress the posterior (236x on real output — the draws come home too) ─────
stage compress_draws
# Clear any archive from a previous attempt on this pod, so a stale one cannot be counted
# as this run's output.
rm -rf "$OUT/draws"
mkdir -p "$OUT/draws"

SRC=$(ls -d "$REPO/models/$MODEL/data/generated/predictions_calibration_"* 2>/dev/null | tail -1)
[ -n "$SRC" ] || die "no predictions_calibration_* directory under $REPO/models/$MODEL/data/generated"
[ -d "$SRC" ] || die "$SRC is not a directory"
BASE=$(basename "$SRC")

# COUNT FIRST. `find ... -print0 | tar --null -T -` exits 0 and writes a VALID ~22-byte archive
# when find matches nothing, so the obvious pipeline reports success while shipping an empty
# posterior. The only other signal would be a small number in MANIFEST that a human has to
# notice. That is the failure this block exists to make impossible.
N_DRAWS=$(cd "$SRC/.." && find "$BASE" -path '*/lr_*' -name '*.np*' | wc -l)
[ "$N_DRAWS" -gt 0 ] || die "no lr_* draw files under $SRC — the layout is not what this script expects"

( cd "$SRC/.." && find "$BASE" -path '*/lr_*' -name '*.np*' -print0 \
    | tar -I 'zstd -3 -T0' -cf "$OUT/draws/${BASE}_lr.tar.zst" --null -T - ) \
  || die "compressing draws failed"

# And verify the archive actually holds them, rather than trusting tar's exit code.
N_ARCHIVED=$(tar -I zstd -tf "$OUT/draws/${BASE}_lr.tar.zst" | wc -l)
[ "$N_ARCHIVED" -eq "$N_DRAWS" ] \
  || die "archive holds $N_ARCHIVED entries but $N_DRAWS draw files were found"
echo "draws archived: $N_ARCHIVED files"

stage manifest
{
  echo "model:        $MODEL"
  echo "finished:     $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "source:       $(basename "$SRC")"
  echo "raw draws:    $(du -sh "$SRC" | cut -f1)"
  echo "compressed:   $(du -sh "$OUT/draws" | cut -f1)"
  echo "parquets:     $(du -sh "$OUT/parquet" | cut -f1)"
  echo "git:          $(git -C "$REPO" rev-parse --short HEAD)"
  # The value the run was GATED on, written by the config check — not a second, independent
  # grep of the file text, which could disagree with it and be believed.
  echo "lessons:      $(cat "$OUT/.lessons" 2>/dev/null || echo unknown)"
  if [ -n "$REHEARSAL_LESSONS" ]; then
    echo "mode:         REHEARSAL — NOT FIT TO DELIVER"
    # Stated explicitly because the `git:` line above no longer fully describes the run: the
    # pod's config_hyperparameters.py was patched after checkout, so that sha alone would
    # imply 300 lessons. A manifest that has to be cross-read with a flag is a manifest that
    # will be misread.
    echo "config:       PATCHED after checkout — total_lessons forced to $REHEARSAL_LESSONS"
  else
    echo "mode:         production"
    echo "config:       as committed at the git sha above"
  fi
} > "$OUT/MANIFEST"
cat "$OUT/MANIFEST"

# ── the mark that makes a rehearsal unmistakable downstream ───────────────────────
# A rehearsal's parquets are structurally identical to a production run's: same columns,
# same row counts, same names, same finite non-negative values. Every check in section 4
# passes. Nothing about the FILES says the model behind them is undertrained, which is why
# this has to be a separate artefact that travels with them.
#
# This MARKS; it cannot REFUSE. The publish step is not in this script (the header is
# accurate: this runner uploads nothing), so the refusal has to live wherever the forecast
# is handed to a store. Until it does, this file is the only thing standing between a
# rehearsal and a partner, and that is a weaker guarantee than it should be — tracked as
# the second half of the rehearsal work, not as done.
if [ -n "$REHEARSAL_LESSONS" ]; then
  {
    echo "THIS OUTPUT IS A REHEARSAL. DO NOT DELIVER IT."
    echo
    echo "model:    $MODEL"
    echo "lessons:  $(cat "$OUT/.lessons" 2>/dev/null || echo unknown)"
    echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo
    echo "It was produced with --rehearsal to exercise the pipeline end to end. The model is"
    echo "deliberately undertrained. The parquets are well-formed and will pass every"
    echo "structural check, including this runner's own — that is precisely why this file"
    echo "exists. Nothing in the data itself will tell you."
  } > "$OUT/REHEARSAL"
  echo "### WROTE $OUT/REHEARSAL — this output is NOT fit to deliver"
fi

echo OK > "$OUT/STATUS"
stage done
echo "### $MODEL — COMPLETE"
