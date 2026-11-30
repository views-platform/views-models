"""The CRAF'd delivery.

The second consumer. `postprocessors/un_crafd/` derives everything it needs from this
file — source, coverage and arming are read from here, never typed there (ADR-019,
ADR-021). Changing a line here changes what the launcher does; there is nothing to keep
in step by hand.

**The source is `chrome_box`, and it is a reconciled forecast.** `chrome_box` is the pgm
grid ensemble; it declares `reconciliation: "pgm_cm"` and `reconcile_with:
"chrome_crate"` in its own `config_meta.py`, and reconciles its pooled draws against
`chrome_crate`'s cm country forecast draw by draw *during its own run*. What reaches the
shelf, and therefore CRAF'd, is one pgm wire that has already been reconciled. That is
what `reconciled=True` below asserts.

**Why `send` names one source and not both — this was tried.** ADR-017 §3 and ADR-019 §4
do contemplate sending two: a consumer may want the grid forecast *and* the country
forecast it was reconciled against, and ADR-019 §3 then requires `reconciled=True`
(`coherence.py:390` raises otherwise). Coherence accepts `[pgm("chrome_box"),
cm("chrome_crate")]` happily. `declared_source` does not, and the limit is one
repository away: `views_postprocessing` reads `configs["ensemble"]` as a single string
(`crafd/managers/crafd.py:240`, a subscript, so absence is a `KeyError`) and has no key
for a list. Naming both makes `postprocessors/un_crafd/configs/config_meta.py` raise at
import, so the launcher cannot load at all.

So two sources is not refused by any rule here — it is unimplemented downstream, and
sending the cm stream to CRAF'd would need views-postprocessing to carry two sources and
views-crafdapi to accept a second level. Neither is asked for: the ADR-013 wire CRAF'd
reads is 108 pgm shards (3 targets × 36 months), and `chrome_crate`'s own output is an
input to the reconciliation, not a thing CRAF'd has asked to receive. If it is ever
wanted, that is a two-repository change and Simon's call.

**This closes the modelling gap #422 named.** That issue recorded that reconciliation
existed for `lr_ged_sb` only — no cm forecast for `ns` or `os` existed anywhere in the
repository, so a three-target reconciled delivery was not merely unexpressed but
impossible. `chrome_crate` is a cm ensemble carrying all three, which is #422's option 1.

**Why it is no longer `rusty_bucket`.** It was, and `intent` was `live` — so a hand-run
of this postprocessor would have delivered FAO's ensemble to CRAF'd. Simon's ruling of
2026-10-22 is that `rusty_bucket` is FAO's and must never go to CRAF'd as a stopgap.
⛔ **It did fire. Once, on 2026-08-14, and this repository holds the log.**
`postprocessors/un_crafd/wandb/run-20260814_202751-g06spd7j/files/output.log` records
**111 uploads** completing at 20:36:25: 108 shards (36 months x `lr_ged_sb`, `lr_ged_ns`,
`lr_ged_os`), `rusty_bucket_forecasting_20260727_095355__sidecar.parquet`, the
`__manifest.json` ADR-013 commit marker, and `historical_dataset_20260814_203554.parquet`
— written by `views_postprocessing/contract/wire/sink.py:165` and
`crafd/managers/crafd.py:396`, i.e. the CRAF'd path, not a staging path. An earlier
attempt that day (`run-20260814_040036-az5srom5`) failed on an Appwrite schema error.
`tools/liveness/crafd_delivery.py`'s own "verified live 2026-08-24 ... 111 files" is this
same delivery, counted from the other end.

So FAO's ensemble reached CRAF'd two months BEFORE the 2026-10-22 ruling that it must
not. Earlier versions of this paragraph said "nothing had fired only because
`monthly_run.sh:179` runs `un_fao` and not this one; that is luck, not a safeguard" —
that was wrong, and the disproof was in this repository the whole time. It is recorded
here rather than corrected silently because a decision file that says an event never
happened is how nobody retracts what was already shipped. **What to do about the shards
already on CRAF'd's shelf is the maintainer's call, not this file's.**

**Declared `paused`, and what remains is ONE thing — and it is not any of the three
bullets below.** All three of those are now closed. ⚠️ **The sentence that stood here
until 2026-11-25 said "no reconciled wire has been produced yet". That was false when
it was written and is recorded rather than deleted, for the same reason as the
retraction above: a decision file that says an event never happened is how nobody
retracts what was already shipped.**

🔴 **NEITHER OF THE TWO WIRES BELOW IS A DELIVERABLE, A FALLBACK OR A STOPGAP.** Recorded
here on 2026-11-30, because the paragraph below reads like an asset register and a reader
in a hurry would reach for one. Simon's decision, relayed by the views-crafdapi session the
same day: **the first CRAF'd delivery must come from a completely clean run, end to end,
started from views-models**, so that a problem can be traced to the pipeline rather than to
one old folder. He had already confirmed on 2026-11-29 that the 2026-11-12 `chrome_box` run
was **voided** and a new run is needed.

So both wires exist as **evidence that reconciliation works** and as the input crafdapi
measured 1,024 draws against — nothing more. ⚠️ The 2026-11-12 bullet below still describes
its run as the one views-crafdapi's launch ready list "names for delivery". That ready-list
entry (A4) is stale for the same reason: the run it names is the voided one.

⚠️ **And the hold on the 2026-11-02 folder has been LIFTED** (views-crafdapi session,
2026-11-30). `HOLD_DO_NOT_DELETE.md` says to lift it "when that session confirms the real
CRAF'd upload is verified" — a condition that will never be met, because that folder is not
the delivery and will not become one. **3.1 GB, 111 files, nothing git-tracked.** Deleting
it is Simon's call, not this file's and not a peer session's; it is recorded here so the
next reader does not re-derive the hold's status from a note whose condition is void.

Two reconciled wires exist, both verified on disk 2026-11-25:

  - **2026-11-02** — `data/generated/wire_contract/chrome_box_forecasting_20261102_112346/`,
    **111 files** (108 shards x 3 targets, run manifest, sidecar, historical dataset),
    held under `HOLD_DO_NOT_DELETE.md`, with a byte-verified copy at
    `reports/2026-11-02_chrome_box_delivery_record/`. Its residual reads
    `✅ FULLY RECONCILED`, unplaced mass **0 of 215,683,582** on `lr_os_best` and 0 on
    the other two, `scaling_failures 0`.
  - **2026-11-12** — the pool `views_platform/pod_deliverables/2026-11-12_chrome_box/`,
    the run `views-crafdapi`'s launch ready list names for delivery
    (`chrome_box_forecasting_20261112_210150`, 1,024 draws). Same verdict, 0.000%
    unplaced on all three targets.

**⚠️ What stood here on 2026-11-25 was true then and is false now, and the way it went
stale is worth more than the claim was.** It read: *"`APPWRITE_CRAFD_PROJECT_ID` appears
nowhere in views-models or views-postprocessing … arming this file today would publish
into the old shared project."* Measured again 2026-11-27: `audience_project_id` occurred
**0 times** in `views_postprocessing/crafd/managers/crafd.py` two days ago and **3 times**
today. **views-postprocessing#327 landed** — commits `4840721` *"deliver into CRAF'd's own
Appwrite project, with no fallback to the shelf"* and `95dd68b`, tagged **1.5.0** on
2026-11-27. A statement about another repository's source is true for as long as that
repository holds still.

That code now refuses rather than assumes: `crafd.py:113` calls
`assert_audience_is_not_the_shelf(...)` with the audience and shelf project ids **and**
both credentials, keyword-only, because "four same-typed strings transpose, and a
symmetric check passes when they do".

**The credential was the gate after the project, and it is now closed too.** That code
reads `APPWRITE_CRAFD_PUBLISHER_API_KEY` from the environment. Until 2026-11-29
`tools/credentials/platform_env.sh` carried exactly one secret name
(`APPWRITE_DATASTORE_API_KEY`), so the publisher key had nowhere to live on this side —
**views-models#755, closed 2026-11-29.** `platform_env.sh` now carries it through
`PLATFORM_ENV_OPTIONAL_SECRET_NAMES`: present it reaches the child, absent it is reported
and the run continues, because only a CRAF'd delivery needs it and views-postprocessing
refuses at the point of use. The name is minted in coordinate registry edition v1.9.1, so
the spelling is fixed rather than proposed.

⚠️ **That gate is recorded as closed rather than deleted**, which is this file's own
standard — the same treatment `views-postprocessing#327` got. A reason that stops being
true is marked closed where a reader will meet it, because deleting it leaves the next
reader unable to tell whether the gate was cleared or merely forgotten.

Before re-arming, two more things in this repo: `VIEWS_POSTPROCESSING_PIN` must move
`1.4.0` → `1.5.0` in **both** `postprocessors/un_fao/run.sh` and `un_crafd/run.sh`
together (one shared conda prefix — views-models#757), and that bump also upgrades the
FAO path, which needs neither floor.

  - ~~views-pipeline-core#562~~ — **fixed and PUBLISHED in 3.3.5, 2026-10-29T20:41:59Z.**
    `load_cm_frame` looked for a `.parquet` file where a PredictionFrame ensemble writes
    a directory, so the cm partner could not be loaded. `requirements.txt` here now
    declares `views-pipeline-core>=3.3.5,<4.0.0` — raised in the same change that
    rewrote this paragraph, because a floor of `>=3.2.0` is satisfied by 3.3.4 and
    `run.sh`'s dry-run gate would have upgraded nothing.
    ⚠️ An earlier version of this paragraph said "Fixed but NOT RELEASED, as of
    2026-10-29", which was true when written and false eight hours later. Re-arming
    needs 3.3.5 *published*, not merely written — the distinction that cost five months
    on #320 — and it now is; verified against PyPI's JSON and simple indexes, `pip index
    versions`, a resolving `pip install --dry-run`, and the cut release.
    Their verification turned up a **second** live symptom beyond the one filed: a PF
    cm *model* partner (as opposed to an ensemble) writes per-target parquets, and the
    unfiltered `paths[0]` read the alphabetically-last target, failing with a missing
    `pred_<target>` column. So a cm partner of either shape was broken, differently.
  - views-crafdapi#180 — ✅ **CLOSED 2026-11-25, and it closed with the words "crafdapi no
    longer blocks arming the CRAF'd delivery."** The paragraph below is kept because it was
    the live reasoning for four weeks and a reader who met it needs to know how it ended,
    but **every "not started" and "nobody has measured it" in it is now false.**

    What they measured, on the real reconciled wire
    `chrome_box_forecasting_20261102_112346` — 108 shards, 64,742 cells, **1,024 draws**:
    preflight SERVABLE with all ten gates passing; peak anonymous memory **7.20 GiB** on
    the branch and **7.76 GiB** on deployed v0.7.0; `memory.events` max and oom both
    **0**; and **348 served draw vectors of 1,024 compared against delivered, 0
    mismatched, worst absolute difference 0.0**. So 1,024 draws fits, and the "if it
    scales with the draw count it does not fit" branch below resolved the good way.

    ⚠️ **And the 9 GB figure the paragraph turns on is itself stale.** Since 2026-11-25
    crafdapi runs on a **dedicated 32 GB server under a 24 GB cap** (their #182, closed
    2026-11-27), not the 9 GB box. Relayed from the views-postprocessing session and
    confirmed here only as far as both issues' state and close dates; the memory figures
    above are **their** measurement, not one taken in this seat.

    ⛔ **There are TWO limits and this paragraph used to name only the lower one**, which
    made the gate sound nearly closed when it had not started:

      * **4 GiB — the per-month assembly guard** (`dataset_service.py:49`,
        `_DEFAULT_MAX_ASSEMBLED_BYTES`). A month at 1,024 draws is ~0.80 GB raw, ~2.4 GiB
        with their 3x safety factor, so the run is **not refused**. That much is settled.
      * **9 GB — the whole server process's memory ceiling** on the box they run
        (`deployment/views-crafdapi.service`, `MemoryMax=9G`, `MemoryHigh=8G`). Passing
        the per-month guard says nothing about staying under this, and **this is what
        #180 exists to measure.**

    📌 **HISTORY — this was the state on 2026-11-02 and it is no longer true.** Kept
    verbatim rather than deleted, because the question it poses is the one #180 answered
    and the answer is only meaningful beside it. The ⚠️ it used to carry was removed: a
    marker asserting a current risk is worse than stale prose, since a reader who skims
    markers would act on it.

    > The honest state, from the crafdapi session 2026-11-02: **their gate, NOT STARTED,
    > no ETA**, and the risk is unexplained rather than small — their last cold load peaked
    > at **7.3 GB with 128 draws**, and the per-month design does not account for whatever
    > holds that memory. If it scales with the draw count, 1,024 draws does not fit in 9 GB.
    > If it does not, it does. Nobody has measured it.

    ⭐ It did not scale. **7.20 GiB at 1,024 draws** against 7.3 GB at 128 — so whatever
    holds that memory is not the draw count, which is the one outcome this paragraph
    treated as a coin flip.

    ⇒ **This does NOT gate producing the forecast or building the wire.** It gates
    `intent = live(...)`. Their own guidance is to run in parallel, and the one artefact
    that would help them is the wire from a DISARMED run on local disk (108 shards +
    sidecar + manifest) — they read only the wire, so a pool sample in our format does
    not help. Their remaining items: no route audited for code assuming 128 draws
    (their register C-364), and server disk (~57 GB needed) unchecked on the box.

  - ~~views-models#647~~ — **fixed 2026-10-29.** The GAUL mapping stopped at the
    datafactory store horizon (month 564) while the forecast window ran to 622, so
    reconciliation died on month 565, step 4 of 36. The mapping is now keyed on the
    window the caller asked for; see
    `reconciliation/datafactory_country_mapping_provider.py`'s
    `_broadcast_over_the_requested_window`.

Both defects were verified end to end on a pod on 2026-10-28 by patching past them:
all three targets reconciled, and the output checked to be genuinely reconciled rather
than merely written (grid draws sum to the cm country forecast, worst relative error
1.2e-07, holding at month 597). So the chain is proven and the blockers are specific.

views-postprocessing#320 is **verified and needs nothing**: the wire target names
normalise. pipeline-core's `INTERNAL_TO_WIRE_TARGET` maps these ensembles' internal
`lr_*_best` to the canonical `lr_ged_*` before anything is written, which is what
`REQUIRE.targets` below names and what the consumer expects.

**On `since` / the pause date.** `live(since=2026-08-14)` was the rusty_bucket arming.
It is deliberately not carried over: this is a different delivery of a different
ensemble. ⛔ Note what that does NOT say — CRAF'd has received `rusty_bucket`'s wire
once (2026-08-14, see above). It has never received `chrome_box`, which is why a re-arm
needs a `since` of the day it happens.

**Coherence.** `check()` warns on this file: `chrome_box` is `candidate` and a `prod`
consumer wants `graduate` (ADR-017 §5). Same day-one violation the FAO edge carries,
recorded at ADR-017 §11 — not new, and not a reason to graduate anything hastily.
"""
from datetime import date

from deliveries.vocabulary import (  # noqa: F401  (`live` — kept for the re-arm)
    Delivery, Require, pgm, live, paused, monthly, prod, months,
)

# `live` is imported and unused, deliberately — the mirror of what this comment used to
# say about `paused`. Re-arming should be a one-word edit to `intent`, not an edit to
# `intent` AND an import line, and the moment you reach for it is the moment you least
# want a NameError. Same reasoning as un_fao.py.

DELIVERY = Delivery(               # DECIDES  — change a line, something different happens
    send      = [pgm("chrome_box")],
    frequency = monthly,
    tier      = prod,
    # DISARMED 2026-10-28. Was `live(since=2026-08-14)` pointing at `rusty_bucket`,
    # which is FAO's — see the docstring.
    #
    # ⚠️ This comment used to say "re-arm only when all three conditions in the
    # docstring are met". That was stale and it disagreed with the docstring's own
    # prose: all three bullets are struck through as met, so a reader following the
    # count and a reader following the prose reached different conclusions. The three
    # bullets are NOT the gate. **The gate is that the delivery can reach CRAF'd's own
    # Appwrite project at all** — views-postprocessing#327. Re-arm after that lands,
    # with a `since` of the day it happens, not this one.
    intent    = paused(
        reason=(
            "VIEWS_POSTPROCESSING_PIN must move 1.4.0 -> 1.5.0 in BOTH postprocessor "
            "launchers together (views-models#757), and the CRAF'd forecast itself has "
            "not been produced yet — the 2026-11-12 chrome_box run was voided and the "
            "models are being re-run. TWO EARLIER REASONS ARE NOW CLOSED and are named "
            "here rather than deleted, because a reader who saw them needs to know they "
            "went: views-postprocessing#327 landed 2026-11-27, and views-models#755 "
            "closed 2026-11-29 — platform_env.sh now carries "
            "APPWRITE_CRAFD_PUBLISHER_API_KEY beside the datastore key, so the publisher "
            "credential HAS a home on this side. Also done: views-pipeline-core#562 and "
            "views-models#647 closed, views-crafdapi#180 closed 2026-11-25."
        ),
        since=date(2026, 10, 28),
    ),
)

REQUIRE = Require(                 # REFUSES  — change a line, a different set is rejected
    # A claim about what chrome_box puts on the shelf, not a formality: it reconciles
    # pgm_cm against chrome_crate draw by draw, verified on a pod 2026-10-28 (worst
    # relative error 1.2e-07). With one source `coherence.py` does not check this —
    # `_check_reconciliation` returns early below two sources — so the guard that keeps
    # it honest is in tests/test_delivery_map_truth.py.
    reconciled = True,
    targets    = ("lr_ged_sb", "lr_ged_ns", "lr_ged_os"),
    coverage   = "land_gaul",
    max_age    = months(2),
)
