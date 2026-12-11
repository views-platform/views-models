# RunPod Run Guide

**Status:** Active
**Owner:** Project maintainers
**Last reviewed:** 2026-09-28
**Tooling status:** `tools/podrun` is **v0.1.0, provisional** — two model families (HydraNet, r2darts2), one partition, no CI. See its `__init__.py`.
**Related:** `reports/postmortem_runpod_first_deployment_2026-09.md` (the *why*, and every number quoted here); `reports/runpod_cost_and_time_note_2026-09.md` (what it costs); runbook #499; spec #505; epic #532 (the darts chain, Phase 4c)

> How to train VIEWS models on rented cloud GPUs when our own hardware is unavailable. This is
> the *how* and the *gates*; read the post-mortem for the *why*. Every rule below was paid for
> once already — the first machine rented under this procedure was 25× too slow, and the first
> credential we nearly created did not exist.

---

## Ground rules

1. **Rank machines by RAM, then vCPU, then VRAM. Never the reverse.**
   *Why: VRAM is the number the console leads with and the one that does not matter here — peak
   usage is ~3 GB against 24 available. The machine that failed had the best price and the worst
   RAM.*

1b. ⛔ **A rehearsal's per-lesson time does NOT predict a production run's. Never price a
   300-lesson run from a short one.**

   | run | machine | s/lesson |
   |---|---|---|
   | `--rehearsal 10`, lessons 3–9 | `RTX PRO 4500 SE`, 13.6 vCPU | **24.8** |
   | production 300 | `RTX 3090`, 31.1 vCPU | **56.5** |
   | production 300 | `RTX PRO 4500 Blackwell`, 27.2 vCPU | **61** |

   *Measured 2026-10-19 on `silver_kestrel`, all from steady-state lessons with lesson 1 excluded.
   The two production runs agree within 8% on very different hardware. The rehearsal is **2.4×
   optimistic** and matches neither.* The mechanism is not established — the curriculum is
   parameterised on `total_lessons` (`curriculum.py:34`, `total_steps = total_lessons ×
   windows_per_lesson`), so a short run is not simply a prefix of a long one. Until someone
   measures why, **treat a rehearsal as an answer to "is this machine broken", never to "how long
   will this take".**

1c. **Do not pay up for a faster GPU expecting faster training.** Across an `RTX 3090` and an
   `RTX PRO 4500 Blackwell` — two very different cards — production training came out at 56.5 and
   61 s/lesson. **Training was insensitive to the GPU model.** Sampled mid-training: GPU **17%**,
   the python process at **~0.9 of one core**. Neither the GPU nor the core count is saturated, so
   neither is the thing to buy.

   ⚠️ **vCPU is different — it is the one that pays, but in the *evaluation* stage.** There the
   posterior draws are CPU-side, the GPU sits at **0%**, and a 13.6-vCPU machine spent **69% of its
   scheduling periods throttled** (`cpu.stat: nr_throttled 18920 / nr_periods 27584`), at ~21.7 min
   per origin across 13 origins. Buy cores for evaluation, not for training.

2. **Read `/sys/fs/cgroup/`, not the console.**
   *Why: a machine advertised as "16 vCPU" gives `cpu.max` of `1360000 100000` — **13.6**
   effective. An 8-vCPU listing gives 6.8. Memory limits differ from the advertised figure too.*

3. **Add your SSH key to the RunPod account BEFORE creating any pod.**
   *Why: keys are injected at container start. Adding one to a running pod does nothing, and
   restarting does not re-inject it — the environment was fixed at creation.*

4. **Smoke-test new hardware at throwaway length before committing a budget.**
   *Why: this is the single practice that saved the first campaign. Forty minutes and under a
   dollar caught a machine that would have consumed the entire budget.*

5. **Publish credentials never go on rented hardware.**
   *Why: a read credential and a write credential are different decisions. The datafactory key
   only reads. Keys that write to stores our partners consume stay on hardware we control.*

   *This is supported by an interlock, not by wishful thinking: views-postprocessing defaults
   `UPLOAD_ENABLED` to `False` and constructs no store client at all when disarmed, so a run can
   be made that touches no partner system. **What has not been tested is whether a delivery staged
   on one machine can then be published from another.** There is a single entrypoint and no
   `--no-upload` flag; disarming is a governance switch on a committed delivery declaration, not
   an ops convenience. Treat "produce here, publish there" as an open question, not a procedure.*

   *The specific way this rule gets broken is by copying a sibling: `pod_run_fao_delivery.sh`
   **legitimately** needs nine publish variables and the `[appwrite]` extra, because its job is
   to publish. A calibration runner's job is not, so it must install neither — and "start from
   the script that already works" is the obvious and wrong way to write the next one.
   `pod_run_darts_calibration.sh` installs no Appwrite path and reads no publish variable, and
   `tests/test_darts_calibration_runner.py` asserts both, because a comment saying so would not
   survive the next edit.*

---

## Prerequisites

1. **A RunPod account with credit.** Roughly $3 per model — see the cost note.
2. **Your SSH public key uploaded to the account** (Ground rule 3). `~/.ssh/id_ed25519.pub`.
3. **Datafactory access.** This is **not** an environment variable. It is a `~/.netrc` entry for
   the data server, mode 600. There is a `VIEWS_DATAFACTORY` line in `.env.example` — **it is a
   placeholder that no code reads.** Do not create it as a secret; it will do nothing.
   The real entry looks like this in shape (**never commit a real one**):

   ```
   machine <data server IP>
     login <your personal login>
     password <your password>
   ```

   The login is **per person**, not shared. A correct password under the wrong login returns 401.

4. **Awareness that the datafactory speaks plain HTTP.** The credential crosses the public
   internet on every request, readable — base64 is not encryption. On our own network that was an
   accepted risk (register **C-318** in views-datafactory); from a rented datacentre it is a
   different one.

   **The alternative is cheaper than it looks.** A throwaway login is about three commands and
   two minutes for whoever administers the data server — ask for one rather than assuming you
   must reuse your own. Retire it when the campaign ends. If you do reuse your personal login,
   that is a decision, not a default.

5. **`WANDB_MODE=offline`, which this guide sets everywhere.** `main.py` calls `wandb.login()`
   unconditionally, so without it the pod would need a Weights & Biases credential. Offline mode
   makes that call a no-op and writes run records to disk instead. Every run in the first campaign
   completed this way with no W&B key on any pod. **If you unset it, you have added a credential
   requirement** — and W&B run records from a machine you do not control are a separate decision.

6. **Nothing else.** No Appwrite variables, no publishing credentials. If a procedure seems to
   need them on the pod, stop — see Ground rule 5.

---

## Phase 1 — Rent a machine

### Step 1.1 — Apply the selection rule

**RAM ≥ 50 GB · vCPU ≥ 12 · VRAM ≥ 24 GB**

Machines that satisfied it in practice: `RTX PRO 4500 SE`, `RTX PRO 4500`, `RTX A6000`,
`RTX 4090`, `RTX 6000 Ada`, `RTX 5090`, `L40`, `L40S`.

**Prefer 32+ vCPU** among those — for the evaluation stage, not for training (ground rule 1c).

**Do not take `PRO 6000 MIG 24GB`** (31 GB RAM, 6.8 effective CPUs). It is the cheapest listing
and it was 25× slower — 0.11 posterior-sampling steps/s against 2.8 on a machine that fits.

⚠️ **`RTX 3090` is NOT disqualified.** An earlier draft of this guide said it was, on the strength
of a comparison between a 10-lesson rehearsal and a 300-lesson run. That comparison was invalid.
Measured head to head as production runs, the `RTX 3090` came out at **56.5 s/lesson** against the
`RTX PRO 4500 Blackwell`'s **61** — marginally *faster*. It meets the rule; take it if the price is
right.

Availability churns on a scale of seconds; listings vanish mid-form. Hold to the *rule* rather
than a favourite model, or the hunt becomes the bottleneck.

### Step 1.2 — Create the pod

Template `Runpod Pytorch 2.8.0`, **container disk 100 GB**, **volume disk 100 GB at
`/workspace`, encrypted**.

The volume matters: container disk is erased when a pod stops, and a seven-hour run should not
live on it.

### Step 1.3 — Connect

Use the **SSH over exposed TCP** line from the Connect tab (it supports file copy; the other one
does not).

```bash
ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519
```

**The port changes on every restart, and the IP may too.** Re-read the Connect tab after any stop.

---

## Phase 2 — Prepare the pod

### Step 2.1 — Verify what you actually rented

```bash
echo "RAM $(( $(cat /sys/fs/cgroup/memory.max) / 1073741824 )) GB"
awk '{printf "CPUs %.1f\n", $1/$2}' /sys/fs/cgroup/cpu.max
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

Must show **≥ 50 GB**, **≥ 12.0 CPUs**, **≥ 24 GB VRAM**. If not, terminate and take another —
you have spent pennies.

### Step 2.2 — Install

```bash
apt-get update -qq && apt-get install -y -qq libpq-dev build-essential zstd rsync
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh    # see below
cd /workspace && git clone --depth 1 -b development \
    https://github.com/views-platform/views-models.git
```

> ### ⛔ `uv` is assumed by every runner and installed by nothing
>
> `pod_run_model.sh`, `pod_run_crafd_chain.sh`, `pod_run_darts_calibration.sh` and
> `pod_run_fao_delivery.sh` all build their venv with `uv venv` / `uv pip install`. The apt
> line above does not install it and neither does any script. On an image without `uv` the
> run dies at `|| die "venv creation failed"` — a message that **names the wrong cause** and
> sends the next operator looking at Python versions.
>
> It has never bitten because the RunPod Pytorch template happens to ship `uv`. That is a
> property of an image we do not control, which is why the line above checks rather than
> assumes.
>
> **Only `pod_run_crafd_chain.sh`'s preflight checks for it** (added 2026-11-02, pinned by
> `tests/test_crafd_chain_runner.py`). The darts and FAO preflights do not, and
> `pod_run_model.sh` is on the never-modify list — so a complete fix is not available and
> this note is the backstop. Run the `command -v uv` line whichever runner you are using.

> ### ⛔ Do not build the venv by hand if you are going to use `pod_run_model.sh`
>
> **Stop here and go to Phase 3.** The runner builds `/workspace/venv` itself, in an order
> that matters (below), and it **refuses a venv it did not build** — so a hand-built one
> costs you the time you spent on it plus a `rm -rf` before the run can start.
>
> This is not a style preference. On **2026-10-12** a venv built from the commands that used
> to be printed here was reused by the runner, the ordered install was skipped, and the
> launch was lost before training began. The commands below omitted
> `views-pipeline-core[appwrite]`, which is what carries the Appwrite SDK the publish path
> needs. See **views-models #517**.
>
> The runner writes `/workspace/venv/.built-by-pod-run-model` as the last step of its install
> block. That marker is the only evidence the order held, which is why nothing else may
> create it — **do not `touch` it by hand.** Doing so tells the runner a lie it has no way to
> check, and the failure surfaces as a broken datafactory fetch hours later.
>
> `pod_run_fao_delivery.sh --preflight` checks for the marker too, so a delivery run tells
> you about this in seconds rather than at model 1 of 8.

**Only if you are running something other than `pod_run_model.sh`** — a bare `main.py`, a
notebook, a one-off — build it yourself:

```bash
uv venv --python 3.11 /workspace/venv
uv pip install --python /workspace/venv/bin/python \
    "views-hydranet~=0.1.1" "views-datafactory>=1.13.0,<2.0.0" \
    "views-pipeline-core[appwrite]"
uv pip install --python /workspace/venv/bin/python "toolz>=0.12.1"
```

Four of those lines are not obvious and each cost a failed install:

- **`views-pipeline-core[appwrite]`, requested explicitly and before the toolz override.** The
  extra carries the Appwrite SDK; without it `_build_datastore` raises at publish time, which
  is *after* the full training run. That is how the first FAO delivery attempt failed on
  2026-09-29 (**#517**). No version is given, so `views-hydranet`'s own range still decides
  which `views-pipeline-core` is installed.

- **`libpq-dev`** — `views-hydranet` still pulls in `viewser`, which needs Postgres headers to
  build `psycopg2`. Without it the install dies partway.
- **Python 3.11**, not the image's 3.12.
- **`views-datafactory>=1.13.0`**, not the `>=1.9.0` the model requirements still carry. The
  credential-handling fixes landed in 1.13.0: before it, the client could carry a netrc
  credential across a redirect to another host and could embed it in error messages. A
  resolver will normally pick the newest anyway — 1.13.0 is what installed on every pod in the
  first campaign — but on a machine you do not control, ask for it explicitly.
- **`toolz>=0.12.1` installed last, deliberately overriding a pin.** Register **views-models C-151** (views-hydranet's C-151 is an unrelated entry — cross-repo
  register IDs collide, so name the repo): viewser pins `toolz<0.12`, which cannot import `tlz` submodules on Python 3.11. **views-datafactory has
  no toolz dependency at all** — viewser poisons the shared environment, and datafactory fetches
  are simply what dies first, because `datafactory_query` imports dask which imports `tlz`.
  Resolve everything first, then override. Do not go looking for toolz in views-datafactory; it
  is not there. This is a **workaround with an expiry**, not settled practice — the durable fix
  is upstream, in whatever still pins `toolz<0.12`.

Verify:

```bash
/workspace/venv/bin/python -c "import torch, tlz.curried, views_hydranet; \
    print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
```

Must print a torch version, `True`, and a capability tuple.

### Step 2.3 — Place the credential

From your **laptop**, so the secret never passes through a terminal or a log:

```bash
grep -A2 '<data server IP>' ~/.netrc | ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519 \
    'umask 077; cat > /root/.netrc; chmod 600 /root/.netrc'
```

> **Put credentials on `/root`, never on `/workspace` — `/workspace` silently ignores
> `chmod`.**
>
> It is a network filesystem. `chmod 600` there **returns success and does nothing**: the
> file stays mode `666`, readable by every process on the machine, and there is no error to
> notice. `stat -c %a` is the only way to find out, and only if you think to look.
>
> Found on 2026-09-29 while placing the Appwrite publish credentials, which sat
> world-readable on rented hardware until they were moved to `/root/.secrets`. Registered as
> **views-models C-154**; see **#518**.
>
> This is why the command above writes to `/root/.netrc` and why the runner checks
> `stat -c %a /root/.netrc` rather than trusting its own `chmod`. Both are deliberate. The
> `umask 077` is what actually protects the file in transit — the `chmod` is a belt-and-braces
> check that happens to work *here* because `/root` is local disk.

Check it before trusting it — the pipe can silently deliver nothing:

```bash
grep -A2 '<data server IP>' ~/.netrc | wc -l          # must be 3
ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519 'ls -l /root/.netrc'
```

`grep -A2` produces nothing at all if your `~/.netrc` is formatted differently — `login` on the
same line as `machine`, extra indentation, or a second entry for the same host. Count first.

Must end with `/root/.netrc` at mode `600`, **in the home of the runtime user** — `Path.home()`
resolves at call time, so if the pod runs as someone other than root, `/root/.netrc` is the wrong
destination and the fetch will fail with no obvious cause.

Confirm it authenticates before spending anything:

```bash
/workspace/venv/bin/python -c "
from netrc import netrc; from pathlib import Path
import urllib.request, base64
from datafactory_query.defaults import DEFAULT_REMOTE
login, _, pw = netrc(str(Path.home()/'.netrc')).authenticators(DEFAULT_REMOTE.server)
tok = base64.b64encode((login + ':' + pw).encode()).decode()
url = DEFAULT_REMOTE.zarr_url.rstrip('/') + '/.zmetadata'
r = urllib.request.urlopen(urllib.request.Request(
    url, headers={'Authorization': 'Basic ' + tok}), timeout=30)
print('HTTP', r.status)"
```

Must print `HTTP 200`.

**Use `.zmetadata`, not the bare store URL.** `DEFAULT_REMOTE.zarr_url` has no trailing slash and
the server answers it with a **308 redirect**. `urllib` follows that redirect and carries the
`Authorization` header with it, because `Request(headers=...)` puts it in `req.headers` rather
than `unredirected_hdrs` — measured on a live pod, 2026-09-28. So a check against the bare URL
passes, but only by sending the credential across a redirect. It is same-host today and leaks
nothing, but it is the pattern views-datafactory removed in #388, and an operator who hardens it
(refusing redirects, or switching to `requests` with `allow_redirects=False`) gets a 308 and
wrongly concludes the credential is broken. `.zmetadata` is a real object and answers 200
directly.

---

## Phase 3 — Smoke test (DECISION GATE)

**Do not skip this.** Set one model to a throwaway length and run it whole.

```bash
cd /workspace/views-models/models/<model>
sed -i "s/'total_lessons': 300/'total_lessons': 2/" configs/config_hyperparameters.py
export WANDB_MODE=offline WANDB_SILENT=true
/workspace/venv/bin/python main.py -r calibration -t -e
```

Watch the posterior-sampling rate during evaluation.

| observed rate | verdict |
|---|---|
| **≥ 2 steps/s** | healthy — proceed |
| **< 0.5 steps/s sustained** | terminate the pod and take another |

**This threshold is empirical and pod-relative, not a hardware expectation.** It comes from n=1
good machine (2.8 steps/s) and n=1 bad one (0.11), and it discriminates those two, which is all an
operator needs. It is *not* a ceiling: a step is one model forward pass, and an RTX 4070 laptop
does the bare forward at global-land extent at ~15 steps/s. A healthy pod at 2.8 is therefore
already spending most of its time off the GPU — which is why the caveats below say the GPU looks
idle. Do not size a machine by trying to raise this number; size it by RAM and vCPU.

A healthy machine completes this in ~35–60 minutes. **Restore `total_lessons` to 300 before
Phase 4**, or re-clone the repo.

### ⛔ What a smoke test can and cannot tell you

It tells you **whether the machine is broken**. It does **not** tell you how long a run will take —
see ground rule 1b, where a 10-lesson rehearsal came out 2.4× optimistic against two production
runs.

**Within a single run, lesson 1 is also not representative.** Measured 2026-10-19: lesson 1 **88 s**,
lesson 2 **29 s**, steady state **24.8 s** (n=8). The one-off is ~59 s of `VisualDiagnostics` work —
a ~55-second gap ending in six plot writes. So discard lesson 1 whatever you are measuring.

⚠️ **And read the sustained rate, not tqdm's.** The `s/step` tqdm prints is a decaying average over
recent steps and ran ~3.5× pessimistic here. Divide the bar's own elapsed time by its step count
instead: `1465 steps / 13:50` = 0.57 s/step = **1.77 steps/s**, where tqdm displayed `2.25s/step`.

---

## Phase 4 — The real run

Use the runner rather than driving `main.py` by hand — it carries the preflight checks.
It is `tools/podrun/pod_run_model.sh`, **v0.1.0 and provisional**: one model family, one
partition, no CI, no uploads. Read `tools/podrun/__init__.py` before relying on it for
anything this guide does not describe.

```bash
cd /workspace/views-models
nohup setsid bash tools/podrun/pod_run_model.sh <model> \
    > /workspace/<model>.nohup 2>&1 < /dev/null &
```

`setsid` matters: the run must survive your SSH session closing and your laptop sleeping.

It refuses before spending GPU time if `.netrc` is missing, if `total_lessons` is still a
throwaway value, if `REGION` is not `"land"`, if the Appwrite client is not importable, or
if the converter is absent.

### Rehearsing the chain first

After a run that failed late, you usually want the whole chain exercised cheaply before you
commit to a full one. That is `--rehearsal`, and it takes the lesson count:

```bash
nohup setsid bash tools/podrun/pod_run_model.sh --rehearsal 40 <model> \
    > /workspace/<model>.nohup 2>&1 < /dev/null &
```

It patches **the pod's clone** of `config_hyperparameters.py` to 40 lessons, re-reads the
config to confirm the patch took, and marks the output. Nothing tracked in git is edited —
the committed configs stay at their production value, which is the point: a rehearsal
obtained by committing a low lesson count is the failure mode this flag removes.

A rehearsal leaves an extra file, **`REHEARSAL`**, beside the parquets, and `MANIFEST` gains
`mode: REHEARSAL — NOT FIT TO DELIVER`. You need them, because the parquets themselves are
indistinguishable from a real run's: same columns, same row counts, all finite and
non-negative, every structural check green. Nothing in the data will tell you the model
behind it is undertrained.

**What a rehearsal does NOT prove.** It exercises the chain, not the capacity. A 40-lesson
run has a different duration and memory profile from a 300-lesson one, and memory is where
this platform has failed before. A green rehearsal means the hops connect; it does not mean
the full run will fit.

**It marks, it does not refuse.** This runner uploads nothing, so it cannot stop a rehearsal
being published downstream — the `REHEARSAL` file is a warning to a person, not a guard. Do
not publish a directory that contains one.

Monitor without disturbing it:

```bash
cat /workspace/deliver/<model>/STAGE
tr '\r' '\n' < /workspace/deliver/<model>/run.log | grep -oE 'Lesson [0-9]+/300' | tail -1
```

Expect **~4 hours per model, end to end** — 300 lessons of training plus the 13-origin
evaluation. Measured n=3 on RTX PRO 4500 SE class hardware: **202, 253, 272 minutes**.
Training alone is roughly four fifths of that. On fimbulthul's A10 the same work took ~5.5 h,
so these machines are somewhat faster, not slower.

**Running several models at once:** one per pod, not several per pod. Assign models explicitly
and record the assignment — two pods running the same model is silent waste.

---

## Phase 5 — Collapse and bring it home

The runner already does both. Its output is in `/workspace/deliver/<model>/`:

| | |
|---|---|
| `artifact/` | the trained state dict, its two sidecars, and `PROVENANCE` — ~4 MB |
| `parquet/` | 13 files, one per origin, 2,333,448 rows each |
| `draws/` | ⛔ **HALF the posterior** — `lr_*` only, zstd. See the warning below. |
| `MANIFEST` | sizes, timestamps, git sha, lesson count, and `mode:` |
| `STATUS` | `OK`, or `FAILED:<stage>` |
| `REHEARSAL` | present **only** after `--rehearsal` — this output is not fit to deliver |

⛔ **`draws/` IS NOT THE FULL POSTERIOR, and the runner will tell you it is.** This table
said "the full posterior — ~236× smaller than raw" until 2026-10-16, and that was false.
HydraNet writes six target directories per origin: `lr_{sb,ns,os}_best` (the **composed
forecast** — ⛔ not the ungated magnitude body; this said "the magnitude body" until
2026-11-02 and was wrong for all eight roster members, because composition is applied at
emit time and five of them are `soft_gate`, three `threshold_gate`, none `self_zeroed`)
and `by_{sb,ns,os}_best` (the gate that produced it). `pod_run_model.sh` archives `-path '*/lr_*'` — three of
six — and its own `N_DRAWS`/`N_ARCHIVED` guard counts only the half it archives, so the run
reports `STATUS: OK` either way (views-models#558, register **C-161**). `MANIFEST` then prints
`raw draws: 13G` beside `compressed: 34M` as though one were the compression of the other; the
denominator includes the half that was thrown away.

**If your readout is gate-side, you must slice the gate before you destroy the pod.** Every
endpoint the composition and `pos_weight` arms pre-register — median \|gate − p\|, median
implied `w`, gate AP — is computed from the gate posterior, which `draws/` does not contain.
On 2026-10-13 the arm's gate survived only because it was sliced by hand before the pod was
cleared; `violet_visitor`'s 2026-10-12 control is past recovery.

⭐ **For an EXP-02 arm, do not run this by hand — use the arm runner, which cannot skip it.**
`tools/podrun/pod_run_exp02_arm.sh <arm>` drives `pod_run_model.sh`, verifies the data pull,
and then slices the gate, and it writes `EXP02_STATUS: OK` **only if the slice succeeded**
(#686). That is the point: a rule that lives in this paragraph was not followed on 2026-10-26,
and a paragraph cannot gate a teardown. It also refuses a box whose core count breaks the
runner's own `zstd -T0` archive step, and stops an arm that fetched the wrong pull minutes in
rather than 12.5 hours in.

Run this **on the pod**, after the runner reports `OK` and **before** you rsync:

```bash
python3 /workspace/views-models/tools/podrun/slice_gate_posterior.py <model>
```

It writes `gate_endpoints/`, `gate_endpoints.tar.zst` and `gate_endpoints.sha256` **into
`/workspace/deliver/<model>/`**, so the rsync below carries them with everything else and the
runner needs no change.

It slices **two endpoints, h=1 and h=36** — 1/18 of the rows — because the full gate archive
measured 1.3 GB (gate draws are high-entropy floats and compress 4.8×, not 194× like the
zero-heavy `lr_*` draws), and at the 43–48 KB/s measured on that link 1.3 GB is **7.7 hours**.
The h=1 slice alone came home in minutes.

⚠️ **It was h=1 only until 2026-11-02**, which was right for the composition arm (all of whose
endpoints were at h=1) and is wrong for EXP-02, which pre-registers both. A gate that is well
calibrated one month out and has collapsed three years out looks identical in an h=1 readout.

⛔ **h=36 is derived as `first + 35`, never as `time.max()`.** They agree only when the window
really is 36 contiguous months; on a short or gappy window `time.max()` returns the last month
present and labels it `h36`, so a pre-registered endpoint would be reported at the wrong
horizon with nothing downstream able to tell. The window is checked and the slice refuses
otherwise.

It refuses rather than writing a partial slice: no `by_*` directories, a target missing from an
origin, a window that is not exactly 36 contiguous months, a row count that is not 64,818, a
draw count that disagrees between targets or between endpoints, a non-finite probability, or an
archive whose entry count does not match what was written. A refusal part-way through removes
what it had already written, so a half-slice never reaches the rsync.

Verify locally after the rsync:

```bash
cd models/<model>/data/generated/calibration_delivery_<date>/ && sha256sum -c gate_endpoints.sha256
```

⛔ **`artifact/` is the one that cannot be remade.** HydraNet training is not bit-reproducible
(C-317), so a lost state dict is lost for good: on 2026-09-28 eight models trained, delivered
their parquets, reported `OK`, and their weights died with the pods — there is no second copy,
because nothing in this platform calls `wandb log_artifact` outside tests (views-models#549).
The parquets can be recomputed from the weights. The weights cannot be recomputed from
anything. `PROVENANCE` inside it records the lesson count, region, commit and digest, since
nothing in the tensors does.

From your laptop:

```bash
rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" \
    root@<ip>:/workspace/deliver/<model>/ \
    models/<model>/data/generated/calibration_delivery_<date>/
```

Must transfer **~22 MB** without the gate slice, or **~70 MB** with the h=1 slice — measured
end to end on 2026-10-12 and 2026-10-13 respectively, of which ~4 MB is `artifact/`, 6.5 MiB
the `lr_*` archive and ~45 MB the gate archive. (It was ~18 MB before the runner collected the
artefact.) ⚠️ **Both endpoints have not been measured on a real run yet** — the slice is twice
the rows, so budget ~115 MB and treat it as a projection, not a figure. The h=1 number above is
measured; this one is arithmetic.
If it is trying to move gigabytes, you are copying raw predictions rather than the deliverable
— check the path.

Verify before trusting it:

```bash
python -m tools.collapse.plot_collapse_audit \
    models/<model>/data/generated/calibration_delivery_<date>/parquet/<file>_00.parquet \
    --out audit.png
```

Then **look at the picture**. The tests prove the arithmetic; they cannot tell you the field
stopped looking like conflict.

---

## Phase 4b — The FAO delivery (Track B)

Phases 4 and 5 are **Track A**: calibration predictions for research. The FAO delivery is a
different chain and a different script.

```bash
cd /workspace/views-models

# Seconds, costs nothing, checks everything that can be known before GPU time:
bash tools/podrun/pod_run_fao_delivery.sh --preflight

# Then, once preflight is clean:
nohup setsid bash tools/podrun/pod_run_fao_delivery.sh --rehearsal 40 \
    > /workspace/fao.nohup 2>&1 < /dev/null &
```

Drop `--rehearsal 40` for a production delivery.

It runs: the eight HydraNets on the forecasting partition → `rusty_bucket` pools them from
the saved member forecasts → publish → the `un_fao` postprocessor → a read-back of what
actually landed via `python -m tools.liveness`.

Watch it with `cat /workspace/deliver/_fao/STAGE` or `tail -f /workspace/deliver/_fao/run.log`.

**Run `--preflight` on every fresh pod.** At 300 lessons the eight forecasts alone are ~16 GPU
hours, and the two things most likely to stop the delivery are invisible until the end:
the three Appwrite publish secrets, and **`conda`** — the postprocessor launcher requires it
while this pod builds a `uv` venv, so a pod can satisfy the training leg and not the delivery
leg. That failure lands *after* all the training.

### Reading the outcome

- **`DeliveryNotFindableError`** is views-postprocessing 1.4.0 **working**. That build verifies
  a delivery by what it refuses, and the message names every object it checked. Do not read it
  as the script failing.
- A **rehearsal's forecasts reach the FAO shelf and are servable.** Nothing downstream refuses
  a marked rehearsal (#523), and they are structurally indistinguishable from real forecasts —
  same columns, same coverage, all finite. `/workspace/deliver/_fao/REHEARSAL` says so. **Do
  not leave them there**: supersede or remove them before anyone reads them as a forecast.
- A rehearsal proves the **chain**, not the **capacity**. 40 lessons has a different duration
  and memory profile from 300, and memory is where this platform has failed before.

### ⛔ Bring the eight artefacts home before teardown

This phase has no rsync step above, because the forecasts leave by being **published** to the
shelf rather than by being copied. The weights do not. Step 1 of the chain is eight delegated
`pod_run_model.sh --forecast` runs, so after a successful delivery there are eight trained
forecasting models sitting in `/workspace/deliver/<model>/artifact/` that nothing retrieves —
and `deliver/_fao/MANIFEST` names the models but not their artefacts.

That is the 2026-09-28 loss on the delivery path rather than the research path: same models,
same non-reproducibility (C-317), published forecasts whose weights no longer exist.

```bash
for m in violet_visitor bold_comet blazing_meteor blue_stranger \
         heavy_freighter pink_pirate bright_starship purple_alien; do
    rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" \
        root@<ip>:/workspace/deliver/$m/artifact/ \
        models/$m/artifacts/forecasting_delivery_<date>/
done
```

~30 MB in all. Check each `PROVENANCE` says `mode: production` before you keep it, and that
`git:` is a sha rather than `unknown` — an artefact that cannot name the commit it trained at
cannot be compared to a later one, which for a non-reproducible model (C-317) is the whole of
what it could have been used for.

⚠️ This step is an instruction to a person at the end of a sixteen-GPU-hour run, which is the
weakest place to put it. **views-models#551** proposes recording the eight artefacts in
`deliver/_fao/MANIFEST` and refusing to report success without them, so that forgetting this
is visible rather than silent.

## Phase 4c — The darts models (r2darts2), calibration

A third chain, for the eleven pgm `views-r2darts2` models — epic **#532**, deliverable spec
**#505**. Same hardware rule, same credential, **different script and a different install.**

Phases 2.2 and 2.3 still apply for the credential; **do not run Phase 2.2's install.** The
runner builds its own environment, and the package set is not the same one.

```bash
cd /workspace/views-models

# Seconds, costs nothing, and refuses for every reason at once:
bash tools/podrun/pod_run_darts_calibration.sh --preflight dark_river

# Then, once preflight is clean:
nohup setsid bash tools/podrun/pod_run_darts_calibration.sh dark_river \
    > /workspace/darts.nohup 2>&1 < /dev/null &
```

Watch it with `cat /workspace/deliver/<model>/STAGE`.

It runs: build the environment → verify it → load and check the model's config → `main.py -r
calibration -t -e` → collapse the output to delivery parquets → verify them.

**Run `dark_river` first, and read its numbers before renting a second pod.** It is the cheapest
of the eleven — NBEATS, three covariates, one sample — and **no r2darts2 model has ever produced
a prediction at pgm**, so its runtime, peak RAM and peak disk are genuinely unknown. #537 exists
to measure them.

### What is different, and why each one cost something

- **The engine is installed from the git tag `0.2.4`, not from PyPI.** PyPI's newest is 0.2.3,
  and 0.2.3 **never deletes its prediction scratch directory**: ~4 000 of them at ~53 GB each
  filled fimbulthul's 2 TB disk on 2026-09-20 (views-r2darts2#54). 0.2.4 frees them, and makes a
  model that cannot be restored to the GPU raise instead of finishing quietly on the CPU. It is
  tagged and deliberately **not published** — a release is irreversible and other repos resolve
  against the range. The runner asserts the installed version rather than trusting the install,
  because a silent fall back to 0.2.3 does not fail; it fills the machine hours later.
- **`[manager]` is not decoration.** `views-pipeline-core` is an *optional* dependency of
  `views-r2darts2`, reachable only through that extra. Without it `main.py`'s first import dies
  with `ModuleNotFoundError: No module named 'views_pipeline_core'` — which is views-models
  **#531**, still open against eight models on `staging_202608` whose `requirements.txt` omits it.
- **No Appwrite extra, and no publish variable.** A calibration run uploads nothing, so the only
  secret this chain needs is `/root/.netrc`. See ground rule 5 — and note that the *sibling*
  script legitimately installs nine publish variables, so "copy what `pod_run_model.sh` does" is
  exactly how this gets broken. Two tests enforce it.
- **`TMPDIR` is pointed at local disk (`/tmp/podrun-scratch`), NEVER at `/workspace`.** The
  engine writes its Zarr store and prediction memmaps through `TMPDIR`, and `/workspace` is a
  **network filesystem** — the same property that makes `chmod` silently fail there (C-154).
  At 3 covariates that is ~1 GB and harmless; at 71 it is ~15 GB over the network, and
  `blue_ocean` spent **100 minutes at 0% GPU and 11.6% CPU** blocked on I/O without ever
  reaching the GPU. *This guide told you the opposite until 2026-10-09, and that instruction
  cost a model.* The deliverable still goes to `/workspace`, which is right — that volume
  survives a pod stop. Only the throwaway intermediates are local. The runner exports it; if
  you run `main.py` by hand, export it yourself.
- **The run prints a `HEARTBEAT` line every two minutes** — GPU %, CPU %, RSS, scratch size.
  Those three separate the states that look identical from outside: training (GPU busy),
  CPU-bound conversion (GPU idle, CPU pegged), and blocked I/O (both idle). If a run goes
  quiet, read the heartbeat before SSHing in to read `/proc` by hand.
- **Two models are refused:** `little_talks` and `mister_bluesky`. They ask for 100 MC-dropout
  samples, and the engine materialises all 13 rolling origins as Python lists before releasing
  any of them — **measured at ~303 GB of RAM**, against a selection rule of ≥ 50 GB. Nine models
  at one sample need ~11 GB. **#536** decides what those two run at; until it lands the preflight
  refuses them by name rather than discovering it after training.
- **`libpq-dev` is still installed**, for the same reason as Phase 2.2 — the dependency chain
  still reaches `viewser`, and `toolz>=0.12.1` is still the last install for the same
  register **C-151** reason. Both apply unchanged here.

### Phase 5 for darts — what comes home

`/workspace/deliver/<model>/` holds:

| | |
|---|---|
| `parquet/` | **13** delivery parquets, one per rolling origin, 2 333 448 rows each |
| `MANIFEST` | runtime, peak scratch, engine version, git sha, region |
| `STATUS` | `OK`, `PREFLIGHT_OK`, or `FAILED:<stage>` |
| `run.log` | the whole transcript |

**There is no `draws/` archive**, and that is correct rather than missing: nine of the eleven are
deterministic, so there is no posterior to compress. It also means **no `q95` variant is
definable for them** — the quantile correction that fixed the HydraNets' ~5× undershoot has no
analogue here. Say so to anyone comparing the two deliveries.

```bash
rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" \
    root@<ip>:/workspace/deliver/<model>/ \
    models/<model>/data/generated/calibration_delivery_<date>/
```

Before trusting it, look at one origin as a picture. The tests prove the arithmetic; they cannot
tell you the field stopped looking like conflict.

**On teardown, if you shared the pod:** `find /tmp /workspace/tmp -maxdepth 1 -name 'pred_frames_*'
-user "$USER" -exec rm -rf {} +`. On 0.2.4 the scratch frees itself at interpreter exit, so this
is a backstop for a process that was killed — not routine housekeeping.

## Phase 4d — The CRAF'd chain (`chrome_crate` → `chrome_box`)

A different chain again, and until 2026-11-02 the only one this guide did not describe —
which is how an operator ended up being handed improvised commands instead of a procedure.
Epic #595, story #640. Two scripts, run in order, **on one pod and one filesystem**.

⛔ **It is two scripts and not one on purpose.** `chrome_box` declares
`reconcile_with: "chrome_crate"` and reads that forecast from local disk. Phase 2 run without
phase 1 pools for minutes and then dies at reconcile — *after* three hours of paid member
training. Phase 2's preflight refuses that case in seconds instead.

| | phase 1 | phase 2 |
|---|---|---|
| script | `tools/podrun/pod_run_crafd_chain.sh` | `tools/podrun/pod_run_chrome_box.sh` |
| ensemble | `chrome_crate` (country-month) | `chrome_box` (pgm, reconciles to phase 1) |
| members | the eight `*_condor` | the eight `*_sparrow` |
| RAM floor | 16 GB | **84 GB** |
| disk floor | 25 GB | **75 GB** |
| wall clock | **7 min**, whole phase | **~3 h 10 m** (184 min members + 4.4 min pool/reconcile) |
| installs | yes, builds the venv | **nothing** — inherits phase 1's |

Wall clock and member counts are measured on the 2026-10-28 run. **The two phase-2 floors were
raised on 2026-12-01** against the 2026-11-02 FULL run, which is the one that resembles what the
script does — see below.

### Rent for phase 2, not phase 1

**Take the 87 GiB class.**

🔴 **The number to size from is 81.03 GiB, not 68.2.** The 2026-11-02 run — members, pool and
reconcile in ONE invocation, which is what `pod_run_chrome_box.sh` does — recorded in its own
MANIFEST: `PEAK anon: 82973MiB  <- THE REQUIREMENT. Size a box from this and nothing else.`
That is **81.03 GiB**.

⚠️ **An earlier version of this section said ≥ 68.2 GiB and the floor was 80, which was
permissive in the expensive direction**: a box reporting 80 or 81 GiB passed the preflight and
would then have died after ~3 h of paid member training. 68.2 GiB came from the 2026-10-28
probe, which re-ran **only pool and reconcile** over already-trained members, and was
explicitly labelled a lower bound; it was the only figure available when this was written.
Corrected 2026-12-01: the floor is now 84, which admits the 87 GiB class that completed the
2026-11-02 run (`mem_floor: 80GB enforced, box reported 87GB`) and refuses 80, 81 and the
57 GiB class.

⚠️ **Updated 2026-12-01:** a second full run (`chrome_box_forecasting_20261201_044415`, same
members and draws, same 87 GiB class) peaked at **83410 MiB = 81.46 GiB**, 0.5% above the first.
The floor of 84 still holds, with 2.5 GiB to spare. It is the requirement, not a ceiling — a run
with more members or more draws has not been measured.

Phase 1's floor of 16 is honest for phase 1 and must not be used to size the box: a cm floor
against a pgm peak rents a machine that dies after the training is paid for. The config figure,
with its lower-bound caveat, is in `ensembles/chrome_box/configs/config_hyperparameters.py`,
pinned by `tests/test_chrome_box_memory_is_the_measured_peak.py`.

**Disk was raised 60 → 75 for the same reason.** The derived 60 assumed parquet compression
would help; the MANIFEST records `pool: 27G` against 26.7 GiB raw, so it bought nothing. The
pool plus its `deliver/` copy plus the venv is ~57 G, and a floor of 60 sat at 105% of need —
a disk that fills during the final copy loses the run at the last step.

⚠️ Ground rule 1 still applies and is now load-bearing rather than advisory: rank by RAM.

### Its own virtualenv, and why `/workspace/venv` is the wrong path

```
VENV=$ROOT/venv-crafd        # both chain scripts
VENV=$ROOT/venv              # pod_run_model.sh, FAO, darts
```

The chain deliberately does **not** share `$ROOT/venv`. The other three scripts all use it, so
on a shared pod its contents are whatever ran last — the uv-lane twin of register **C-116**
(one environment, several engines, last writer wins). ⛔ So `rm -rf /workspace/venv` does
nothing for this chain. There is normally nothing to remove at all: Phase 6 terminates the pod,
so every chain run starts on a fresh image.

### Run it

```bash
cd /workspace/views-models
bash tools/podrun/pod_run_crafd_chain.sh --preflight     # seconds; reports EVERY problem
nohup setsid bash tools/podrun/pod_run_crafd_chain.sh \
    > /workspace/crafd_chain.out 2>&1 < /dev/null &
```

Then, only once phase 1's `STATUS` reads `OK`:

```bash
bash tools/podrun/pod_run_chrome_box.sh --preflight
nohup setsid bash tools/podrun/pod_run_chrome_box.sh \
    > /workspace/chrome_box.out 2>&1 < /dev/null &
```

`setsid` for the same reason as Phase 4: the run must survive your SSH session closing.

**Rehearsing off-pod.** Both scripts take `PODRUN_ROOT`, so the preflight can be exercised on a
laptop without `/workspace`:
`PODRUN_ROOT=/tmp/ws bash tools/podrun/pod_run_chrome_box.sh --preflight`. It will refuse on the
RAM floor, which is the correct answer there.

### The version asserts, and the one that matters

Both scripts declare `PC_FLOOR=3.4.0` **and** `FRAMES_FLOOR=3.0.0`, and assert both against the
**installed** distribution in `verify_install` — not against the constraint that was requested.

⛔ **views-frames is the version that decides whether the forecast is whole, and it is asserted
in its own right rather than inferred from the pipeline-core floor that pulls it in.** Below
views-frames 3.0.0 the reconciler spreads a country's total only over cells that are already
non-zero, so a country whose grid is all-zero in a draw loses its entire mass **silently**. That
is not hypothetical: the 2026-10-30 delivery reported `STATUS: OK` and `scaling_failures: 0`
while **4.023% / 7.321% / 2.943%** of the fatality mass of `lr_sb_best` / `lr_ns_best` /
`lr_os_best` was never placed on the grid (views-frames#283, register **C-192**).

⚠️ **The interesting refusal is 3.3.5, not 3.3.4.** 3.3.4 dies loudly at reconcile
(views-pipeline-core#562). 3.3.5 carries that fix but not the frames floor, so it runs to
completion, writes a pool, and is short. A guard checking only the 3.3.4 case would pass on the
version that loses mass.

**Where the asserts earn their place:** phase 2 installs nothing and inherits phase 1's venv, and
phase 1's install block is guarded by `[ ! -d "$VENV" ]`. So within one pod — a re-run after a
late failure, which is exactly what happened three times on 2026-10-28 — the resolve does not
happen again. On a genuinely fresh pod the resolve already picks views-frames 3.0.0 unaided.

### What comes home

`/workspace/deliver/chrome_crate/` and `/workspace/deliver/chrome_box/`:

| | |
|---|---|
| `parquet/` | the pooled, reconciled forecast — **this is the product** |
| `members/` | phase 2 only: the eight trained `.pkl` and their offline `wandb` |
| `FREEZE` | every installed package and version |
| `MANIFEST` | including `pipeline_core:`, **`views_frames:`**, `reconciled:`, `residual:`, `peak_history:`, `pool:` |
| `STATUS` | `OK`, or `FAILED:<stage>` |

⛔ **Phase 2 copies the pool, not the members' raw predictions, and that is deliberate** —
8 members × 2,330,712 rows × 128 draws × 3 targets × 4 B is **26.7 GiB** of pure duplication.
The members stay in the pod's clone, which is where a re-run reads them.

From your laptop, per the convention already on disk:

```bash
rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" \
    root@<ip>:/workspace/deliver/chrome_box/ \
    ensembles/chrome_box/data/generated/pod_delivery_<date>/

# ⛔ BOTH. chrome_crate is not optional — see below.
rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" \
    root@<ip>:/workspace/deliver/chrome_crate/ \
    ensembles/chrome_crate/data/generated/pod_delivery_<date>/
```

⛔ **This section listed only `chrome_box` until 2026-11-02 and then said "terminate"** —
which loses `chrome_crate` with the pod (views-models#680, crafdapi's round-2 `/falsify`).
`chrome_crate` is not a by-product:

- it is the forecast `chrome_box` was **reconciled against**, so without it nobody can check
  the reconciliation off-pod — `reconciliation/residual.py` measures the grid product against
  the *country* totals, and those totals are in `chrome_crate`;
- its eight `*_condor` members are 7 minutes of work, but the pool is the only record of what
  `chrome_box` was actually aligned to on this run;
- and Phase 6 **terminates** the pod, so there is no second chance.

### Verification before teardown

1. both `STATUS` files read `OK`;
2. `MANIFEST` records **3** reconciled targets and a `views_frames:` of 3.x;
3. `reconciliation_residual` is a stage of phase 2 and it is **fatal on both** a scaling
   failure (non-zero grid, wrong total) *and* unplaced mass — the latter only when the
   installed views-frames can place it, which on the pod lane it can. ⛔ So a `FAILED` from
   this stage is real: **do not re-run past it.** Below views-frames 3.0.0 unplaced mass is
   reported and the run continues, because nothing could place it there.

   ⚠️ **This item said the opposite until 2026-11-02**, and the reason is worth knowing: it
   read *"reporting — not fatal … a property of the method"* and told you not to trust
   `reconciled:`. Both were true when written and both were made false by PR #676 — which
   was authored in parallel with this section and merged **before** it, so the guide landed
   already stale. Found by crafdapi's round-2 `/falsify`, views-models#678.

4. `reconciled:` in the MANIFEST can now be trusted, because it is read from
   `RECONCILIATION_RESIDUAL` rather than asserted: it says **FULLY** only when unplaced mass
   is 0 for every target with no scaling failure, **PARTIALLY** when the measured residual is
   non-zero, and **⛔ UNKNOWN** when the residual file carries neither verdict. The third case
   is the one to read carefully — it means the check could not be read, not that it passed
   (**C-145**, **C-192**, ADR-025).

   ✅ **Measured on real data, 2026-11-02:** six months of the 2026-10-30 `lr_ns` pool
   (388,452 rows × 1,024 draws) through pipeline-core 3.4.0 and views-frames 3.0.0 took
   unplaced mass from **7.457% to 0.000%** with 0 scaling failures, `residual.main` exited 0,
   and the script's verdict greps read FULLY. That is the first exercise of the >= 3 path on
   a real pool.

⚠️ **Never pass `-t` to either ensemble.** Both run `main.py -r forecasting -f -sa`. With `-t`
the manager calls `_train_model_artifact`, which shells out to `models/<m>/run.sh` and re-enters
the conda lane, where C-151 and the per-model prefixes live (views-models#643, #644).

Neither script uploads anything, installs an Appwrite path, or reads a publish variable —
Ground rule 5.

---

## Phase 6 — Teardown

Confirm `STATUS` is `OK` and the files are on your laptop, then **terminate** the pod — not stop
it. A stopped pod still bills for its volume, at double the running rate.

---

## Known caveats — expected, not defects

- **The console shows ~0% GPU utilisation and looks idle.** The GPU genuinely is idle between
  bursts; this workload is CPU-bound in between. Check lesson progress, not the utilisation graph.
- **`run_integration_tests.sh` will report `TIMEOUT` for every HydraNet.** Its 1800 s default was
  sized when these models trained 40 lessons. At 300 they need ~4 h. That is the budget, not a
  regression — see `docs/CICs/IntegrationTestRunner.md` §0. (That CIC, and the config comments,
  currently say ~7 h from an early bad extrapolation; a correction is pending. The recommended
  `--timeout 30000` is over-provisioned either way and remains safe.)
- **The same applies to the darts models, and `run_integration_tests.sh` is not the way to run
  them on a pod regardless.** They declare `n_epochs: 300`, so the 1800 s default times them out
  too (`--library r2darts2 --timeout 30000` if you do want it locally). On a pod it is the wrong
  tool twice over: it sets no `WANDB_MODE`, so `main.py` calls `wandb.login()` and blocks on a
  prompt nobody is watching — this already killed one run — and it activates a pre-existing
  *named* conda env while a pod builds a `uv` venv. Use `pod_run_darts_calibration.sh`.
- **`pgrep -f <pattern>` matches your own SSH command**, because the pattern appears in its
  command line. Use `ps -eo args | grep -E "[p]attern"` or you will conclude a process is alive
  when it is not.
- **Pasting a multi-line command into the browser web terminal breaks** on a trailing `&&` — the
  shell waits for continuation and appears to hang. One command per line.
- **The in-code memory guard cannot see the container.** It reads the *host's* RAM and will
  approve a run that cannot fit. Do your own arithmetic: the posterior cube is ~3.3 GB at 16
  draws and scales linearly.

---

## Failure modes

| Condition | Behaviour | Recovery |
|---|---|---|
| `.netrc` missing or wrong login | Refuses in preflight, seconds in | Step 2.3; check the login is *yours* |
| `total_lessons` still a throwaway value | Refuses in preflight | Restore to 300, or re-clone |
| `REGION` is not `"land"` | Refuses in preflight | Wrong branch or an edited config |
| Sampling collapses to ~0.1 steps/s | Runs, produces correct output, takes ~8× as long | Terminate; the machine is undersized (Ground rule 1) |
| Pod dies mid-run | Everything on `/workspace` survives; the run does not | Restart the model; the volume persists |
| Fewer than 13 parquets | `STATUS` is `FAILED:collapse` | `run.log` names the origin and the reason |
| SSH refused after a restart | Port changed | Re-read the Connect tab |

The runner never fails silently: every refusal writes `FAILED:<stage>` to `STATUS` and names the
offending path in `run.log`.

---

*First executed 2026-09-28: eight HydraNets, calibration partition, global land, five machines,
about $24. What went wrong and what it taught us is in the post-mortem.*
