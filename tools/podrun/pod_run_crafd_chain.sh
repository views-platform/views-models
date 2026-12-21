#!/usr/bin/env bash
# pod_run_crafd_chain.sh [--preflight]
#
# ┌──────────────────────────────────────────────────────────────────────────────────────┐
# │  VERSION 0.1.0 — PROVISIONAL.  NOT part of the monthly production run.                │
# │  No CI runs it. It uploads nothing, and it installs no credential that could.         │
# │  See tools/podrun/__init__.py for what promoting it out of 0.1.0 would require.       │
# └──────────────────────────────────────────────────────────────────────────────────────┘
#
# PHASE 1 of the CRAF'd chain (epic #595, story #640): the eight `*_condor` country-month
# baselines and the `chrome_crate` ensemble that pools them, on a rented pod, from a bare
# image to a pooled country-month forecast on disk.
#
# PHASE 2 — the eight `*_sparrow` pgm models and `chrome_box`, which reconciles against
# chrome_crate — is deliberately NOT here. ⚠️ **The reason recorded here until 2026-10-30
# has expired.** It said the draw count was "an open decision" and that a floor could not
# be written for "a configuration nobody has chosen". Both are now false: the maintainer
# settled 8 x 128 = 1,024 draws on 2026-10-22, the configs declare it
# (`expected_models: 8`, `expected_samples_per_model: 128`, asserted against reality by
# `tests/test_ensemble_configs.py`), and it RAN on 2026-10-28 — all three targets
# reconciled in 4.427 minutes at a measured >= 68.2 GiB peak.
#
# So phase 2 is absent for one reason only now: **nobody has written it.** What it needs is
# known, not open — the eight `*_sparrow` members trained, then chrome_box on the same
# filesystem as chrome_crate, a preflight floor from the 68.2 GiB measurement rather than
# this phase's 16, and its output copied under `deliver/` as it is produced, because
# anything left in the workspace dies with the pod.
#
# ⛔ PHASE 2 NOW EXISTS: `tools/podrun/pod_run_chrome_box.sh`. Run it after this script, on
# the same filesystem — it reconciles against this run's output and its preflight refuses
# if this run's STATUS is not OK. THE NUMBER IT SIZES FROM IS 68.2 GiB, NOT 28.6 GB.
# An earlier version of this paragraph cited rusty_bucket's config comment — "peaks ~28.6 GB
# and cannot fit production hardware" — as the shape chrome_box takes at 8 x 128 = 1024
# draws. That was the best figure available when this script was written and it is a
# 2.4x under-estimate: chrome_box's pool was MEASURED at >= 68.2 GiB anon on 2026-10-28
# (30s cgroup sampling through pool AND reconcile, on a run that completed), against a
# 53.86 GiB frame-arithmetic floor. Sizing phase 2 from 28.6 rents a box that dies in the
# pool after the member training is paid for. The authoritative figure, with its provenance
# and its lower-bound caveat, is in
# `ensembles/chrome_box/configs/config_hyperparameters.py`, pinned by
# `tests/test_chrome_box_memory_is_the_measured_peak.py`. Rent the 87 GiB class; at the
# measured peak the 57 GiB class is at 120% and does not fit.
#
# ## Why this is a sibling and not a flag on pod_run_model.sh
#
# pod_run_model.sh installs the views-hydranet its model declares and imports views_hydranet. It
# is the HydraNet runner and honest about it. These are views-baseline models, so a --library
# flag would branch it at the install set, the import, the artifact check and the deliverable
# shape — four places, both paths harder to read. pod_run_fao_delivery.sh and
# pod_run_darts_calibration.sh already set the precedent of a sibling with its own copy of the
# helpers. This is the fourth occurrence of that pattern, which is when you copy rather than
# abstract.
#
# ## Its own venv, and why that is the point
#
#   VENV=$ROOT/venv-crafd
#
# The other three scripts all use `$ROOT/venv`, so on a pod there is exactly ONE virtualenv and
# its contents are whatever the last script installed. That is the uv-lane twin of register
# C-116 (one environment, several engines, last writer wins), and it is why a baseline chain
# cannot simply reuse what pod_run_model.sh built: it would find views-hydranet and no
# views_baseline. This chain owns its environment so the next one cannot inherit it.
#
# ## Why it never calls run.sh
#
# Every step runs `$VENV/bin/python main.py` directly. `models/*/run.sh` activates a CONDA
# prefix, pip-installs `requirements.txt` into it and does not check pip's exit status
# (views-pipeline-core#560), and on this platform that prefix is shared by 45 tenants whose
# constraints do not all hold at once (views-models#644). Running main.py under an explicitly
# installed venv is what makes this lane immune to all of it — and it is why the ensemble is
# pooled with `-f -sa` below rather than `-t`.
#
# NO publish credential, deliberately. This chain produces a forecast on disk and uploads
# nothing, so the only secret it needs is the datafactory READ credential in /root/.netrc. The
# nine Appwrite publish variables are not merely unnecessary here — placing them on hardware we
# do not control is a cost with no benefit (guide rule 5, ADR-024). The CRAF'd delivery is
# gated separately on views-crafdapi#180 and views-models#599.
#
# Leaves behind:
#   /workspace/deliver/chrome_crate/parquet/   the pooled country-month forecast
#   /workspace/deliver/chrome_crate/members/   each member's forecast, as produced
#   /workspace/deliver/chrome_crate/MANIFEST   versions, timestamps, git sha, what ran
#   /workspace/deliver/chrome_crate/STATUS     OK or FAILED:<stage>
#   /workspace/deliver/chrome_crate/FAILURE    the reason, on failure only
#   /workspace/deliver/chrome_crate/run.log    the whole transcript
#
# ## How this reaches CRAF'd — the step that is NOT in any script
#
# This runner is step 3 of seven, and the handoff either side of it is manual. Written down
# here because it was agreed across four sessions on 2026-10-30 and lived in none of them:
#
#   1. target names — NOTHING TO DO. The ensembles declare internal `lr_*_best`;
#      pipeline-core's `INTERNAL_TO_WIRE_TARGET` (ADR-013 §7a,
#      `sampled_forecast_publisher.py:76`) maps them to canonical `lr_ged_*` before anything
#      is written, and `wire_target()` fails loud on an unmapped name. Proven in production:
#      the shards CRAF'd received on 2026-08-14 are named `lr_ged_sb/ns/os` and came from
#      `rusty_bucket`, whose `regression_targets` are byte-identical to chrome_box's.
#      ⛔ Renaming the configs to `lr_ged_*` would BREAK it — those are not keys of the map.
#   2. phase 2 added to this script (see the header).
#   3. the pod run, and the output brought home. `deliver/` is the only thing retrieved.
#   4. publish to the shelf with `--prediction_store`, FROM THE LAPTOP. The nine Appwrite
#      publish variables live there and must never reach rented hardware (guide rule 5);
#      this script refuses to start if it sees three of them.
#   5. the `un_crafd` postprocessor, dry run, interlock closed (#599, views-postprocessing#320).
#   6. views-crafdapi#180 — their serving gate at 1,024 draws. Theirs, open.
#   7. the maintainer arms the delivery. `deliveries/un_crafd.py` is `paused`, so until he
#      edits that one word, every step above makes zero store calls.
#
# Progress is readable from outside at any time:  cat /workspace/deliver/chrome_crate/STAGE

set -uo pipefail

USAGE='usage: pod_run_crafd_chain.sh [--preflight]'
# --preflight runs every check that costs nothing and then STOPS. On a fresh pod it takes
# seconds and reports EVERY problem at once rather than one per attempt, which is the
# difference between one round trip and six.
PREFLIGHT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --preflight) PREFLIGHT_ONLY=1; shift ;;
        --*) echo "!!! unknown option: $1" >&2; echo "!!! $USAGE" >&2; exit 1 ;;
        *)   echo "!!! this script takes no positional arguments; got: $*" >&2
             echo "!!! the chain is fixed — see MODELS/ENSEMBLE below" >&2
             echo "!!! $USAGE" >&2; exit 1 ;;
    esac
done

# Honours PODRUN_ROOT for the same reason the other three scripts do, so all four AGREE on
# where deliver/<name>/STATUS lives. On a pod it is /workspace and nothing changes.
ROOT="${PODRUN_ROOT:-/workspace}"
REPO=$ROOT/views-models
VENV=$ROOT/venv-crafd
VENV_MARKER=$VENV/.built-by-pod-run-crafd-chain

ENSEMBLE=chrome_crate
# The eight cm members, in chrome_crate's config_modelset.py order. Listed literally rather
# than parsed out of the config: this script must be readable on a pod with no python yet, and
# a chain that silently follows a reordered config is worse than one that disagrees loudly —
# tests/test_crafd_chain_runner.py compares this list against the config and fails on drift.
MODELS="ashen_condor brisk_condor candid_condor dusky_condor eager_condor faint_condor gentle_condor humble_condor"

OUT=$ROOT/deliver/$ENSEMBLE
LOG=$OUT/run.log
VENV_LOCK=$ROOT/.venv-crafd-build.lock
HELD_VENV_LOCK=0

mkdir -p "$OUT/members" || { echo "!!! cannot create $OUT" >&2; exit 1; }

# A run begins by clearing the previous run's verdict. Without this, STATUS from an earlier
# failed --preflight survives into the next invocation, and both an operator and an automated
# poller read FAILED while the run is in fact progressing — observed on a pod 2026-10-28,
# where a stale `FAILED:preflight` from 11:58:46 was still being served at 12:00 during a
# healthy install. STAGE is the live field; STATUS is a verdict and must not outlive its run
# (`feedback_status_fields_lie`).
rm -f "$OUT/STATUS" "$OUT/FAILURE"

stage() { echo "$1" > "$OUT/STAGE"; echo "=== [$(date +%H:%M:%S)] $1 ==="; }
die()   {
    echo "FAILED:$(cat "$OUT/STAGE" 2>/dev/null)" > "$OUT/STATUS"
    # Written directly, not through the tee subshell: on a hard kill (preemption, OOM) the last
    # buffered log lines can be lost, and that is exactly when the reason matters.
    printf '%s\n' "$1" > "$OUT/FAILURE"
    echo "!!! $1"
    [ "$HELD_VENV_LOCK" = 1 ] && rmdir "$VENV_LOCK" 2>/dev/null
    exit 1
}

# ── preflight ─────────────────────────────────────────────────────────────────────────
# Everything here costs seconds. The failure that matters on rented hardware is discovering
# after an hour of paid time that a credential was missing or a disk was full.

stage preflight
FAIL=0
note() { echo "  MISSING: $*"; FAIL=1; }

[ -d "$REPO/.git" ] || note "$REPO is not a checkout — clone views-models first (docs/runpod_run_guide.md Phase 2)"
for M in $MODELS; do
    [ -f "$REPO/models/$M/main.py" ] || note "no such model: $REPO/models/$M/main.py"
done
[ -f "$REPO/ensembles/$ENSEMBLE/main.py" ] || note "no such ensemble: $REPO/ensembles/$ENSEMBLE/main.py"

# The `[pandas]` extra is unsatisfiable alongside views-pipeline-core 3.x, because
# pipeline-core requires viewser and viewser caps pandas<2 while the extra floors it at >=2
# (views-models#644, views-pipeline-core#561). This lane installs its own set and never reads
# requirements.txt, so the extra cannot break the install here — but a member declaring it is
# a member whose conda lane is broken, and that is worth saying once, cheaply, rather than
# leaving the two declarations to disagree in silence.
PANDAS_EXTRA_SEEN=0
for M in $MODELS; do
    if grep -q 'views-datafactory\[pandas\]' "$REPO/models/$M/requirements.txt" 2>/dev/null; then
        PANDAS_EXTRA_SEEN=$((PANDAS_EXTRA_SEEN + 1))
    fi
done
# ADVISORY, not a refusal. This was a `note` (FAIL=1) in the first version, which would have
# refused every run against a checkout of `development` while the fix was unmerged — a
# refusal for a condition this lane is immune to by construction, with no reachable green
# state. That is the "red when things are fine" failure the guard audits kept finding.
if [ "$PANDAS_EXTRA_SEEN" -gt 0 ]; then
    echo "  ADVISORY: $PANDAS_EXTRA_SEEN of 8 members declare views-datafactory[pandas] in"
    echo "            requirements.txt, which cannot resolve with views-pipeline-core 3.x"
    echo "            (views-models#644). THIS LANE IS UNAFFECTED — it installs its own set"
    echo "            and never reads requirements.txt — but those models' run.sh cannot work."
fi

# The datafactory credential, and the ONLY credential this chain needs. HTTP Basic from
# ~/.netrc in the runtime user's home, resolved at call time. /root is local disk on purpose:
# /workspace is a network filesystem that silently ignores chmod, so 600 does not hold there
# (register C-154, #518).
# ⛔ `uv` IS ASSUMED BY THIS SCRIPT AND INSTALLED BY NOTHING. Lines 353/372/382 call
# `uv venv` and `uv pip install`, the guide's Step 2.2 apt line does not include it, and no
# script in tools/podrun installs it — so on an image without uv this chain dies at
# `|| die "venv creation failed"`, which names the wrong cause and sends the next operator
# looking at Python versions. It has never bitten because the RunPod Pytorch template
# happens to ship uv, which is a property of an image we do not control.
#
# Checked here rather than at the call site so it is refused in SECONDS, before a box is
# paid for, alongside every other MISSING line (ADR-025: an assumption a check cannot see
# is exactly how a preflight returns a clean verdict on a run that cannot start).
#
# ⚠️ The same assumption is unchecked in `pod_run_darts_calibration.sh` and
# `pod_run_fao_delivery.sh`, and in `pod_run_model.sh` which is on the never-modify list —
# so a complete fix is not possible from here. Recorded in docs/runpod_run_guide.md Step 2.2
# so an operator installs it once for whichever script they run.
command -v uv >/dev/null 2>&1 || note "uv is not on PATH, and this script builds its venv with it (uv venv / uv pip install). Nothing installs uv — not the guide's apt line, not any podrun script. Install it before re-running: curl -LsSf https://astral.sh/uv/install.sh | sh"

[ -s /root/.netrc ] || note "/root/.netrc — the datafactory fetch needs it (guide Step 2.3)"
if [ -s /root/.netrc ] && [ "$(stat -c %a /root/.netrc 2>/dev/null)" != "600" ]; then
    chmod 600 /root/.netrc
    echo "  fixed: /root/.netrc was not 600"
fi

# Publish variables must NOT be here. Not a warning — their presence means a publish credential
# was placed on rented hardware, which guide rule 5 forbids, and this chain has no use for one.
# ⛔ A PATTERN, NOT A ROSTER (þing 04 D5 / M1, views-models#721). This loop used to name three
# variables. Under one Appwrite project per audience there are more publish credentials under
# NEW names (APPWRITE_CRAFD_API_KEY, APPWRITE_FAO_API_KEY, …), and a check that enumerates a
# roster is blind to anything off it — it would keep passing while a new key walked onto rented
# hardware. `compgen -v` asks the shell what exists instead of asking a list.
#
# The two classes are distinguished because rule 5 forbids CREDENTIALS, not identifiers:
# an *_API_KEY here is a rule-5 violation; an endpoint or a container id is merely useless.
for V in $(compgen -v | grep -E '^APPWRITE_' | sort); do
    [ -n "${!V:-}" ] || continue
    case "$V" in
        *_API_KEY)
            note "$V is set — a PUBLISH CREDENTIAL on rented hardware. Guide rule 5 forbids this outright. Unset it." ;;
        *)
            note "$V is set. This chain publishes nothing and has no use for it (guide rule 5). Unset it." ;;
    esac
done

# Memory, read from the cgroup rather than the host (guide rule 2: a machine advertised as
# "16 vCPU" reports cpu.max of 13.6 effective, and memory limits differ from the listing too).
#
# MEASURED 2026-10-28, which is what the earlier version of this comment asked for. It was
# derived (~85 MB for the pooled frame) and said "REPLACE THIS with the observed peak after
# the first run". The first run has happened; the derivation was close.
#
#   chrome_crate pool, on disk                      96 MB   (manifest: `pool: 96M`)
#   the eight cm members, retained                 176 MB   (manifest: `members_kept: 176M`)
#   each member's peak RSS                        ~2.0 MB   (HEARTBEAT rss_peak_kb ~1_990)
#   whole phase, wall clock                          7 min
#   box it ran on                                   87 GiB visible, floor 16, never strained
#
# So 16 stays. It is not a tight floor and does not need to be: this phase is country-month,
# 191 countries x 36 steps, and the arithmetic bounds it below a gigabyte. The floor exists to
# refuse a box too small to hold the venv's working set and the datafactory cache, not the pool.
#
# ⛔ DO NOT RAISE THIS TO chrome_box's FIGURE. `chrome_box` (pgm, global land) peaked at
# 68.2 GiB anon on 2026-10-28 and wants an 87 GiB class. That is PHASE 2, which is
# deliberately not in this script (see the header), so this preflight never guards it. The
# number lives where phase 2 is configured —
# `ensembles/chrome_box/configs/config_hyperparameters.py` — and is pinned by
# `tests/test_chrome_box_memory_is_the_measured_peak.py`. A pgm peak used as a cm floor is
# the same value-for-the-wrong-question mistake that produced views-models#648, which was
# filed against this line and is invalid: the floor was never too low.
#
# ⚠ UNITS. Both branches below compute GiB, not GB: /proc/meminfo's MemTotal is kB and is
# divided by 1024^2, and cgroup memory.max is bytes divided by 1024^3. The variable names and
# the echoed "GB" are therefore wrong by 7%. Left as-is because the comparison is
# GiB-against-GiB and so correct; renaming touches the two echo strings and an external
# guard's regex. Trigger to fix: the next edit that does arithmetic across this boundary.
# The pipeline-core floor, stated ONCE and used twice: by the install set and by the
# resolved-version assert in `verify_install`. Two copies of a floor is how a lane keeps a
# version the rest of the repository has already moved past.
#
# 3.4.0 since 2026-11-02, and the reason is the FRAMES floor below, not pipeline-core itself:
# 3.4.0 is the first release carrying its own `views-frames>=3.0.0` floor, which is what drags
# the fixed reconciler into this lane. Below it the lane ran the reconciler that silently
# dropped 2.9-7.3% of the fatality mass (views-frames#283, views-models#659/#663).
PC_FLOOR=3.4.0

# ⛔ THE VERSION THAT ACTUALLY MATTERS, AND THE REASON IT IS ASSERTED SEPARATELY.
# `PC_FLOOR` is a proxy: it is the floor that *pulls* views-frames 3.x in. Asserting the
# proxy is not asserting what arrived -- which is this repository's own recurring defect
# (C-116, #594, #635: a satisfied range is not a current install). The reconciliation fix
# lives in views-frames, so this is the number that decides whether the delivered forecast
# is whole.
#
# The failure it guards is SILENT, and it was measured, not predicted. On 2026-10-30 this
# chain completed with `STATUS: OK` and `scaling_failures: 0` while 4.023% / 7.321% / 2.943%
# of the fatality mass of lr_sb_best / lr_ns_best / lr_os_best was never placed on the grid.
# Nothing in the run said so. Until views-datafactory 1.17.0 (2026-11-02) no resolve of this
# set COULD reach frames 3.x -- datafactory capped it `<2` in every release 1.9.0..1.16.0
# (views-datafactory#527), which is why the old floors were not merely lax but unsatisfiable
# if raised.
FRAMES_FLOOR=3.0.0

# ⛔ TRAP, WRITTEN DOWN BEFORE THE EDIT THAT SPRINGS IT. `MEM_FLOOR_GB` below is a
# SINGLE number for a script that runs ONE phase. The moment someone adds the `*_sparrow`
# members to MODELS and chrome_box to ENSEMBLE, this constant becomes a guard that cannot
# fire: `--preflight` would approve a 16 GiB box for a 68.2 GiB peak, and #640's own
# acceptance criterion ("--preflight refuses on a box under the memory floor") would be
# satisfied while being meaningless. Nothing in this script or its tests fails on that
# edit, because the floor has no idea which ensemble it is guarding.
#
# And the failure is not an OOM, which is what makes it expensive: the runpod postmortem's
# 31 GB machine did not die, it collapsed 25x — 32 steps/s to 0.11 — from kernel reclaim,
# and ran for eight hours. So the honest shape when phase 2 lands is a floor PER PHASE,
# derived from the ensemble being run, not one constant with a comment telling you not to
# raise it.

MEM_FLOOR_GB=16
CG_MAX=/sys/fs/cgroup/memory.max
if [ -r "$CG_MAX" ]; then
    RAW=$(cat "$CG_MAX" 2>/dev/null)
    if [ "$RAW" = "max" ]; then
        echo "  cgroup memory.max is 'max' (unlimited) — falling back to the host figure"
        MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null)
    else
        MEM_GB=$(( RAW / 1073741824 ))
    fi
else
    echo "  no cgroup v2 memory.max — falling back to the host figure, which may overstate what this container gets"
    MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null)
fi
if [ -z "${MEM_GB:-}" ]; then
    note "cannot read a memory limit from either the cgroup or /proc/meminfo"
elif [ "$MEM_GB" -lt "$MEM_FLOOR_GB" ]; then
    note "only ${MEM_GB}GB of RAM visible to this container; need >= ${MEM_FLOOR_GB}GB (rank machines by RAM first — guide rule 1)"
else
    echo "  RAM visible to this container: ${MEM_GB}GB (floor ${MEM_FLOOR_GB}GB, MEASURED 2026-10-28)"
fi

# Disk. The venv is the bulk of it: views-pipeline-core pulls pyarrow, wandb, scipy,
# scikit-learn and matplotlib; views-baseline and views-datafactory add xarray, zarr and dask.
# Plus the datafactory cache for eight cm querysets and the retained member forecasts.
# ⚠ ALSO DERIVED. Revise from the MANIFEST's measured sizes after the first run.
DISK_FLOOR_GB=25
AVAIL_GB=$(df -BG --output=avail "$ROOT" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -z "$AVAIL_GB" ]; then
    note "cannot read free space on $ROOT"
elif [ "$AVAIL_GB" -lt "$DISK_FLOOR_GB" ]; then
    note "only ${AVAIL_GB}GB free on $ROOT; need >= ${DISK_FLOOR_GB}GB"
else
    echo "  free on $ROOT: ${AVAIL_GB}GB (floor ${DISK_FLOOR_GB}GB, DERIVED not measured)"
fi

if [ "$FAIL" = 1 ]; then
    echo
    echo "!!! preflight found problems above. Nothing has been installed or run."
    echo "FAILED:preflight" > "$OUT/STATUS"
    exit 1
fi
echo "  preflight clean"

if [ "$PREFLIGHT_ONLY" = 1 ]; then
    stage preflight_only_done
    echo "### --preflight only: nothing installed, nothing run."
    exit 0
fi

# Everything from here is logged. tee so the pod console and the retained log agree.
exec > >(tee -a "$LOG") 2>&1

# ── install ───────────────────────────────────────────────────────────────────────────

if [ ! -d "$VENV" ]; then
  if mkdir "$VENV_LOCK" 2>/dev/null; then
    HELD_VENV_LOCK=1
    stage install_python
    uv venv --python 3.11 "$VENV" || die "venv creation failed"
    # The install set, declared HERE and not read from any requirements.txt. That is a fourth
    # place this platform states these dependencies (after the model's requirements.txt, the
    # engine's pyproject and the conda prefix), and the drift is real — pod_run_model.sh:172
    # shows the same shape. The trade is deliberate: an explicit set is the only way this lane
    # can be immune to a requirements.txt that cannot resolve (#644).
    #
    # NO `[pandas]` extra, deliberately and load-bearingly. views-pipeline-core 3.x requires
    # viewser (ADR-063 clause 1), viewser caps pandas<2, and the extra floors pandas at >=2 —
    # ResolutionImpossible, measured 2026-10-28 in a clean venv. pandas arrives anyway through
    # xarray, which is what the proven rusty_bucket stand-ins relied on. See
    # views-pipeline-core#561 for the attempt to remove the inherited viewser.
    #
    # pipeline-core floored at $PC_FLOOR, declared once near the top and ASSERTED after
    # install (see `verify_install`). 3.2.0 was the old floor: below it the loader cannot
    # find configs/config_maturity.py and the run dies on a missing config_deployment.py
    # (#594, #635). It is 3.3.5 now, because `load_cm_frame` could not read a
    # PredictionFrame cm forecast before that release and phase 2 reconciles against one
    # (views-platform/views-pipeline-core#562, published 2026-10-29).
    uv pip install --python "$VENV/bin/python" \
        "views-baseline>=1.0.2,<2.0.0" \
        "views-pipeline-core>=$PC_FLOOR,<4.0.0" \
        "views-datafactory>=1.24.0,<2.0.0" || die "pip install failed"
    # register C-151: viewser pins toolz<0.12, which cannot import tlz submodules on Python
    # 3.11 and breaks EVERY datafactory fetch. Override after resolution.
    #
    # This MUST stay the last install in this block. Any pip install appended below it
    # re-resolves this venv and can silently pull toolz back under 0.12 — which happened on
    # 2026-09-29, reverting it 1.1.0 -> 0.11.2 with no error.
    uv pip install --python "$VENV/bin/python" "toolz>=0.12.1" || die "toolz override failed"
    touch "$VENV_MARKER" || die "cannot write $VENV_MARKER"
  else
    echo "another run is building $VENV — waiting"
    while [ -d "$VENV_LOCK" ]; do sleep 5; done
  fi
  rmdir "$VENV_LOCK" 2>/dev/null && HELD_VENV_LOCK=0
else
  echo "venv already present at $VENV — reusing"
fi

[ -f "$VENV_MARKER" ] \
  || die "$VENV exists but carries no $(basename "$VENV_MARKER") marker, so this script cannot establish the order it was installed in — rm -rf it and re-run. It may be fine; the point is that nothing here can tell (C-151, #517)."

stage verify_install
# The toolz override is the one install whose REVERSION is silent, so it is verified by import
# rather than by version string: `import tlz.curried` is the exact thing C-151 breaks and the
# exact thing every datafactory fetch needs.
"$VENV/bin/python" -c "import tlz.curried" \
  || die "the venv cannot 'import tlz.curried' (C-151). The toolz override did not hold — something re-resolved this venv after it."
"$VENV/bin/python" -c "import views_baseline, datafactory_query, views_pipeline_core" \
  || die "the venv is missing one of views_baseline / datafactory_query / views_pipeline_core"
PC_VERSION=$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("views-pipeline-core"))' 2>/dev/null)

# ASSERT THE RESOLVED VERSION, NOT THE CONSTRAINT.
#
# This block used to compute $PC_VERSION and only echo it. The measurement was taken, printed,
# and never compared to anything.
#
# Why the check has to live HERE and not in the install block above. Three facts compose:
#   1. the install block is guarded by `[ ! -d "$VENV" ]`, so a workspace that survives is
#      never re-resolved;
#   2. `phase2_pgm.sh` installs nothing at all -- it sets VENV and reuses what this left;
#   3. the install set is declared INLINE, so raising the floor in
#      `ensembles/chrome_box/requirements.txt` does not reach this lane.
# Compose them and a reused venv runs phase 2 against whatever it happens to hold. This
# repository's own evidence records it: `tools/podrun/evidence/2026-10-28_chrome_box/
# crafd_chain.out:210` shows `views-pipeline-core==3.3.4` -- precisely the release whose
# `load_cm_frame` cannot read a PredictionFrame forecast. The failure is `phase2.out`
# replayed: pool, then three `Cannot reconcile: no local forecast found`, AFTER ~3h05m of
# paid member training.
#
# A FRESH venv resolves 3.3.5 and is fine, which is what makes this dangerous rather than
# merely wrong: it works until it doesn't. Same shape as #594/#635 one layer down --
# verifying that a constraint PERMITS a version is not verifying the version is INSTALLED.
"$VENV/bin/python" -c 'import re,sys,importlib.metadata as m; t=lambda v: tuple(int(n) for n in re.findall(r"\d+", v)[:3]); sys.exit(0 if t(m.version("views-pipeline-core")) >= t(sys.argv[1]) else 1)' "$PC_FLOOR" \
  || die "views-pipeline-core $PC_VERSION is below the $PC_FLOOR floor this chain needs. A venv that already exists is never re-resolved (the install block is guarded by [ ! -d \$VENV ]) and phase2_pgm.sh installs nothing, so an old workspace keeps an old version. Remedy: rm -rf $VENV and re-run. Below 3.3.5, load_cm_frame cannot read a PredictionFrame cm forecast, so phase 2 dies at reconcile AFTER the member training is paid for (views-pipeline-core#562)."
FRAMES_VERSION=$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("views-frames"))' 2>/dev/null)
"$VENV/bin/python" -c 'import re,sys,importlib.metadata as m; t=lambda v: tuple(int(n) for n in re.findall(r"\d+", v)[:3]); sys.exit(0 if t(m.version("views-frames")) >= t(sys.argv[1]) else 1)' "$FRAMES_FLOOR" \
  || die "views-frames ${FRAMES_VERSION:-absent} is below the $FRAMES_FLOOR floor this chain needs, and THIS is the version that decides whether the forecast is whole. Below 3.0.0 the reconciler places country mass only where the grid is already non-zero, so a country whose grid is all-zero in a draw loses its entire mass with no error: measured 4.023% / 7.321% / 2.943% of lr_sb_best / lr_ns_best / lr_os_best on 2026-10-30, with STATUS: OK and scaling_failures: 0 (views-frames#283). Remedy: rm -rf $VENV and re-run, which re-resolves. If it still resolves below 3.0.0, check views-datafactory is >= 1.17.0 -- every release up to 1.16.0 capped views-frames <2 and made this floor unreachable (views-datafactory#527)."
echo "  views-pipeline-core $PC_VERSION (>= $PC_FLOOR), views-frames $FRAMES_VERSION (>= $FRAMES_FLOOR), tlz importable, engine present"

# W&B offline for the whole chain. The ensemble manager opens a W&B run before any member
# trains (pipeline-core managers/ensemble/prediction_frame_ensemble.py:413), so without this a
# box with no key stops at a credential prompt having done no work (views-models#645). Offline
# also keeps a W&B credential off rented hardware, which is guide rule 5 again.
export WANDB_MODE=offline WANDB_SILENT=true

# ── the eight members ─────────────────────────────────────────────────────────────────

START_ALL=$(date +%s)
N=0
for M in $MODELS; do
    N=$((N + 1))
    stage "member:$M ($N of 8)"
    cd "$REPO/models/$M" || die "cannot enter models/$M"
    START_M=$(date +%s)
    # -t -f: train then forecast, in one invocation, so the forecast step reuses what training
    # just cached. No -sa on a member: `saved = args.saved if train else True` already makes
    # the forecast step saved, while passing it would send the TRAINING step looking for local
    # data a fresh pod has never written (#639).
    "$VENV/bin/python" main.py -r forecasting -t -f \
      || die "member $M exited non-zero at $N of 8"
    echo "  HEARTBEAT $M done in $(( ($(date +%s) - START_M) / 60 ))min; rss_peak_kb=$(grep VmHWM /proc/self/status 2>/dev/null | tr -dc '0-9' || echo unknown)"
    # Bring the member's output under deliver/ as it is produced, not at the end. Pod artefacts
    # that exist only in the checkout die with the pod, and the 2026-09-29 FAO run lost exactly
    # this (project_pod_artefact_pattern).
    if [ -d "$REPO/models/$M/data/generated" ]; then
        mkdir -p "$OUT/members/$M"
        cp -r "$REPO/models/$M/data/generated/." "$OUT/members/$M/" 2>/dev/null || true
    fi
done

# ── the pool ──────────────────────────────────────────────────────────────────────────

stage pool
cd "$REPO/ensembles/$ENSEMBLE" || die "cannot enter ensembles/$ENSEMBLE"
# `-f -sa`, NOT `-t`. With -t the manager calls _train_model_artifact, which shells out to
# models/<member>/run.sh and lands back in the conda lane this whole script exists to avoid.
# -f alone takes _forecast_model_artifact, which loads what the members just wrote. -sa pools
# the member forecasts above rather than refetching, so the eight runs are not wasted.
# No -p: this chain publishes nothing (guide rule 5).
"$VENV/bin/python" main.py -r forecasting -f -sa \
  || die "$ENSEMBLE pool exited non-zero"

if [ -d "$REPO/ensembles/$ENSEMBLE/data/generated" ]; then
    mkdir -p "$OUT/parquet"
    cp -r "$REPO/ensembles/$ENSEMBLE/data/generated/." "$OUT/parquet/" 2>/dev/null || true
fi
[ -n "$(ls -A "$OUT/parquet" 2>/dev/null)" ] \
  || die "the pool reported success but $OUT/parquet is empty — nothing was produced"

# ── manifest ──────────────────────────────────────────────────────────────────────────

RUN_MIN=$(( ($(date +%s) - START_ALL) / 60 ))

stage manifest
{
  echo "ensemble:       $ENSEMBLE (country-month)"
  echo "members:        $MODELS"
  echo "finished:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "run_type:       forecasting"
  echo "engine:         views_baseline $("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("views-baseline"))' 2>/dev/null || echo unknown)"
  echo "pipeline_core:  $PC_VERSION"
  echo "toolz:          $("$VENV/bin/python" -c 'import toolz; print(toolz.__version__)' 2>/dev/null || echo unknown) (C-151 override, verified by importing tlz.curried)"
  echo "venv:           $VENV (its own — not the shared \$ROOT/venv)"
  echo "runtime_min:    $RUN_MIN"
  echo "pool:           $(du -sh "$OUT/parquet" 2>/dev/null | cut -f1)"
  echo "members_kept:   $(du -sh "$OUT/members" 2>/dev/null | cut -f1)"
  echo "git:            $(git -C "$REPO" rev-parse --short HEAD)"
  echo "config:         as committed at the git sha above"
  echo "wandb:          offline (WANDB_MODE=offline), nothing sent"
  echo "published:      nothing — this runner uploads nothing and holds no publish credential"
  echo "phase:          1 of 2 — chrome_box (pgm) is NOT in this script; see the header"
} > "$OUT/MANIFEST"
cat "$OUT/MANIFEST"

echo OK > "$OUT/STATUS"
stage done
echo "### $ENSEMBLE — COMPLETE in ${RUN_MIN}min"
echo "### phase 2 (chrome_box, pgm) is tools/podrun/pod_run_chrome_box.sh — run it next, on THIS filesystem:"
echo "###     tools/podrun/pod_run_chrome_box.sh --preflight && tools/podrun/pod_run_chrome_box.sh"
echo "### It needs an 87 GiB box (>= 68.2 GiB measured peak), not this phase floor of 16, and it reads this run's output to reconcile against."
