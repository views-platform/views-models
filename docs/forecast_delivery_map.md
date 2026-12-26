# How a forecast actually reaches a consumer — the map

> **This is not an ADR.** It is a description of how the system works *right now*, and it is expected
> to change. When a legacy element retires, its `[LEGACY]` line here retires with it — so this page
> is a **shrinking list, by design**.
>
> That is exactly why it is not an ADR: ADR-000 says decisions are *"never deleted… superseded, not
> erased"*, and a page designed to shrink cannot live under that rule. vmo_017 and ADR-019 cite this
> page instead of containing it.
>
> **The names here are not examples — they are the current state.** `rusty_bucket`, `un_fao`,
> `un_crafd`, `pink_ponyclub` and the rest are what exists. That is the point of this page, and it
> is also why it is not an ADR: when the source feeding a consumer changes, this page changes with it.
> The ADRs describe the shape; this page records what currently occupies it.
>
> **Last re-traced against the code and the live buckets: 2026-08-05.**
> *Partially amended 2026-08-11 for the second consumer (#333): the delivery-layer entries below
> were re-checked against the code. The **buckets** were not re-observed, so the date above stands
> rather than being bumped on a half re-trace.*
> Every claim below names the file or the bucket it came from, so it can be re-checked rather than
> believed.

---

## Why this page exists

Two things make today's picture harder than it should be:

- there are **two stores** — two different central places a forecast can land; and
- the shelf that matters holds **two disjoint dialects** of document.

Neither is a design; both are transitional. This page makes them visible so the ADRs can stand on
solid ground instead of describing an idealised system.

---

## The monthly run — this is what actually ships to the public API `[LEGACY]`

`monthly_run.sh` is a hand-run list. It runs four **legacy DataFrame ensembles** —
`pink_ponyclub`, `skinny_love`, `rude_boy`, `first_love` — each with `-m`.

`-m` is `--monthly`: it bundles train + forecast + report + **prediction_store**. There is no way to
run `monthly_run.sh` as written without publishing.

Each run goes through **one** method — `_save_predictions` → `PredictionIOManager` — which writes the
forecast three ways:

```
monthly ensemble run (-m)  ->  PredictionIOManager                    [LEGACY]
  ├─ local disk: pandas-parquet (legacy list-in-cell)
  ├─ legacy "views-forecasts" store  (df.forecasts.to_store)          [LEGACY]
  │    -> external API  api.viewsforecasting.org                      [MAIN PUBLIC LINE]
  │       (prio-data/views_api, external)
  └─ Appwrite SHELF: production_forecasts,  type="ensemble"           [LEGACY dialect]
```

There *is* a "savers" path — the single-model PredictionFrame path with the composed
`LocalParquetSaver` / `ViewsForecastsSaver` / `AppwriteSaver` trio (`model.py:572`). It is a
**different, conditional** mechanism `[CURRENT]`, and it is **not** what the monthly ensembles use.

## `rusty_bucket` is a different animal `[TARGET]`

`rusty_bucket` is a **PredictionFrame ensemble (PFE)** — the shape everything is converging toward.
It uses neither path above. It:

- writes `save_pf` (npy/npz) to local disk; and
- with the store on, publishes **wire shards** to the *same shelf*, tagged `type="sampled_forecast_*"`.

Those shards are defined by **views-postprocessing's ADR-013**, the Sampled-Forecast Wire Contract.

> *Note on numbering:* on this page **"ADR-013" always means views-postprocessing's ADR-013** — a
> different repo's ADR. It is not this repo's `013_regression_target_name_agnosticism.md`. Written
> **vpp ADR-013** where confusion is likely.

## So the one shelf holds two disjoint dialects

- legacy documents tagged `type="ensemble"`, and
- contract shards tagged `type="sampled_forecast_*"`.

They never overlap. That separation is vpp ADR-013 §11.4's transition invariant.

## The FAO line — one leg, not two

**Corrected 2026-08-04.** This page previously described a *live legacy leg* and a *dormant contract
leg*. That is now inverted: the legacy leg has been **deleted**, and the contract leg is the only one.

```
production_forecasts   type="sampled_forecast_*"
  -> vpp unfao manager: source_selection.resolve_run(...)
       newest FULLY MANIFESTED run for the ensemble named in the launcher config
  -> enrich (GAUL sidecar) -> validate -> unfao_bucket
  -> views-faoapi serves unfao_bucket
```

**How to re-check each step:**

| claim | where |
|---|---|
| the legacy pandas reader is gone | `unfao/managers/unfao.py::_read_forecast_data` — *"ADR-013 contract only… retired in #149"*. `LEGACY_FORECAST_FILTERS` no longer exists in the file. |
| omitting the contract key is a refusal, not a fallback | `contract/launch_config.py::assert_contract_mode` raises unless `wire_contract` is truthy (register C-63) |
| selection is by identity, not recency | `contract/wire/source_selection.py::resolve_run(port, expected_targets, expected_ensemble, …)` |
| faoapi reads `unfao_bucket`, not the shelf | `views-faoapi/src/views_faoapi/managers/api.py:148,278`; `forecast/ingestion/wire_reader.py:3` |
| the upload is interlocked off by default | `unfao/product.py:36` — `UPLOAD_ENABLED = False`, overridable only by the launcher key `wire_upload_enabled` (vpp ADR-013 §11.4) |

*(`managers/appwrite/config.py:39` in faoapi carries `bucket_id = "production_forecasts"` as a
dataclass default. It is overridden at `api.py:278`. It is **not** a second reader — a stale default,
nothing more.)*

## What is actually true today — and it is not what the register says

**On 2026-08-04, the FAO forecast stream is 145 days stale (#320), and a complete forecast has been
sitting on the shelf unshipped since 27 July.**

- `production_forecasts` holds **461 files**, among them exactly one fully-manifested `rusty_bucket`
  run: `rusty_bucket_forecasting_20260727_095355`, with all three `lr_ged_*` target manifests.
- `unfao_bucket`'s newest `forecast_dataset_*` is **2026-03-10**. Its `historical_dataset_*` stream is
  current (5 days) — so the two halves of the FAO delivery have diverged by 140 days.

**Register entry C-97 is marked Resolved (2026-07-28) on the claim that *"the manifest-addressed run
`rusty_bucket_forecasting_20260727_095355` is what faoapi serves."* That is not true.** faoapi reads
`unfao_bucket`; the run is in `production_forecasts`; nothing carried it across. Run-0 produced the
artifact and stopped there.

**The correct statement of the crossed-wires problem is therefore:** the wire is now built on both
sides — the producer emits contract shards, the consumer can ingest them (faoapi #204 closed,
`wire_reader.py` on `main`) — and the step that *moves the file between them* has never run in
anger. It is a delivery that is fully constructed and has not been performed.

That is a different failure from the one this page used to describe, and a more tractable one.

## Two stores, two roles

- **The `views-forecasts` store** (the old one) — pandas-only front door (`df.forecasts.to_store`);
  feeds the public API. Unstructured, matched by fragile naming — the pile nobody opens. *(It also has
  two **non-delivery** roles no ADR governs — legacy-ensemble constituent transport, and a run-metadata
  registry — whose retirement is sequenced by the pipeline-core roadmap.)*
- **The Appwrite `production_forecasts` shelf** (the new one) — the two-dialect bucket above; feeds
  the FAO postprocessor. vpp ADR-013 makes its contract dialect addressable by *declared provenance*
  instead of filename.

## Direction of travel — what is dying, and where it goes

*Context only. This convergence is owned by the views-frames migration and vpp ADR-013, and sequenced
by pipeline-core's Lean Platform End-State Roadmap (2026-07-27) — **not decided here or by any ADR in
this repo**.*

- **DataFrame ensembles** (the four monthly) → **PredictionFrame / PFE** (the `rusty_bucket` shape).
- **the `views-forecasts` store** → **the Appwrite shelf** (→ Hetzner, eventually).
- **shelf dialect `type="ensemble"`** → **`type="sampled_forecast_*"`** (vpp ADR-013 §11.4).
- **the legacy FAO leg** → **the contract FAO leg.** — **DONE**, retired in #149.

Everything converges on one shape: **frames-native producers → the shelf's contract dialect →
contract-reading consumers.** The ADRs are written for that **target** state. The legacy machinery is
*grandfathered* — described here so it is visible, not endorsed.

---

## Where each config lives today

- **A source's maturity:** `<source>/configs/config_maturity.py` → `maturity`, one of
  `candidate | graduate | retired` (ADR-017 §3) — on the 96 sources whose engine runs pipeline-core
  3.x: 29 baseline, 10 hydranet, 42 r2darts2 (31 cm renamed in #490 after #485 moved the engine to
  3.x; 11 pgm born with it in #491), 15 ensembles (13 + epic #595's `chrome_box` and
  `chrome_crate`). The other 38 — the stepshifter family, whose
  engine is still pinned to pipeline-core 2.x, which requires the old file — still carry
  `configs/config_deployment.py` → `deployment_status`, and every reader translates it by the §3
  map (`shadow`/`baseline` → `candidate`, `deprecated` → `retired`, `deployed` → R2). They move
  when views-stepshifter#103 publishes on ≥3.2.0.
  *(Measured 2026-12-26 on a clean checkout: **183 `candidate`, 3 `retired`, 0 `graduate`** across
  186 `config_maturity.py` files; **37 `shadow`, 1 `deprecated`** across 38 `config_deployment.py`
  files — 224 files in all. Also on 2026-11-12: the ten views-models#729 ranking-objective
  arms, `{calm,keen,mellow,nimble,quiet}_{counter,sorter}` (the `*_sorter` arms were renamed `*_ranker` on 2026-12-02), +10 files, all candidate. One movement on 2026-11-12: the eleven views-baseline comparison models
  of views-models#717/#730/#731 — eight `MatryoshkaConflictology` doll arms (`nested_burlap`,
  `{lone,local,civic,global,mapless,stateless,distant}_burlap`) and three `PooledConflictology`
  levels (`{narrow,middle,broad}_canvas`), +11 files, all candidate. Two movements the same day: EXP-03's eight 300-lesson arms
  (+8 files, all candidate), then the ten smoothed climatology baselines of views-models#695 —
  `models/{short,plain,long}_linen`, `{sheer,plush,flat}_velvet`, `{light,even,heavy}_tweed` and
  the `plain_burlap` control (+10 files, all candidate). One movement on 2026-11-17: the four
  moving-window comparison models of views-models#736/#716 — `rolling_burlap` and
  `{narrow,middle,broad}_sailcloth` (+4 files, all candidate). One movement on 2026-11-19: the
  two neighbourhood controls of views-baseline#178 — `tight_canvas` and `tight_sailcloth`
  (+2 files, all candidate). One movement on 2026-12-05: `amber_heron`, views-dhurb's first model
  (views-models#789), +1 file, candidate. One movement on 2026-12-11: `first_gambler`,
  views-markov's first model (views-models#801), +1 file, candidate; then #801's rerun request,
  `thick_whale` (views-markov, glm learner) and the data-factory baselines `fast_cheetah` and
  `high_roller`, +3 files, all candidate. One movement on 2026-12-12: `fast_cheetah` and `high_roller` removed,
  because they duplicated existing baselines (−2 files). One movement on 2026-12-21: the ten
  lognormal-experiment models of views-models#825, `{calm,keen,mellow,nimble,quiet}_{binomial,lognormal}`,
  copies of `violet_visitor` (+10 files, all candidate). One movement on 2026-12-22: the two
  hurdle-experiment models of views-models#828, `tidal_lantern` and `copper_kettle`, copies of
  `calm_binomial` (+2 files, all candidate). One movement on 2026-12-23: `russet_lynx`, #828's
  lognormal arm, a copy of `copper_kettle` (+1 file, candidate). One movement on 2026-12-26: the four
  new FAO ensemble members `azure_drifter`, `crimson_rover`, `golden_voyager` and `silent_cruiser`, copies of
  `violet_visitor` with seeds 43–46 (+4 files, all candidate). Nothing else changed.
  Previously 2026-11-02: 118 candidate, 3 retired, 0 graduate across 121 config_maturity.py
  files — 159 in all, after EXP-02's four arms (views-models#685).
  Previously 2026-10-27: 114 candidate, 3 retired, 0 graduate across 117 config_maturity.py
  files — 155 in all. Two movements since 2026-10-19, both epic #595: the sixteen members
  (+16 files, all candidate) and then S3's two ensembles, `chrome_box` and `chrome_crate`
  (+2 files, both candidate).
  Previously 2026-10-19: 96 candidate, 3 retired, 0 graduate across 99 config_maturity.py files.
  140 source directories exist, so one — `ensembles/test_ensemble` — carries no maturity at all
  (C-130). The 2026-10-19 move is +3: `silver`/`bronze`/`cobalt_kestrel`, the three seed
  replicates of `amber_kestrel` that measure this pipeline's run-to-run variance
  (views-models#567), then +2: `indigo`/`russet_kestrel`, the two zero-weight-decay
  intervention arms paired to `silver`/`bronze` by seed (views-models#568). All five are
  `candidate` and none is a delivery. Both quote styles must be counted;
  see vmo_017 §2 and register C-127.
  Nothing is `graduate`: the rename was a script, and maturity is an author's sign-off (ADR-017 §3).
  `ensembles/white_mustang`, formerly the only `deployed` source, is `candidate` — its two members,
  `lavender_haze` and `blank_space`, are `candidate` too (stepshifter, translated from `shadow`), and R2
  grants `graduate` to a composite only when every member is.)*
- **An ensemble's members:** `ensembles/<e>/configs/config_modelset.py`.
- **Which ensembles reconcile, and against what:** `ensembles/<e>/configs/config_meta.py` —
  `"reconciliation"` (the method) and `"reconcile_with"` (the partner). Three ensembles declare it:
  `skinny_love → pink_ponyclub`, `white_mustang → cruel_summer`, and
  **`chrome_box → chrome_crate`** (epic #595 S3). The first two declare `pgm_cm_point`, which
  pipeline-core has **deprecated**: it reconciles a point, and its removal path is to move those
  two to `pgm_cm`. `chrome_box` is the first to declare `pgm_cm`, the frames-native draw-aware
  mode — which is why its `main.py` uses `PredictionFrameEnsembleManager`, the DataFrame path
  having refused `pgm_cm` rather than silently return unreconciled predictions.
- **Which source feeds a consumer:** `deliveries/<consumer>.py` — the `send` line. There are two:
  `deliveries/un_fao.py`, sending `rusty_bucket`, and `deliveries/un_crafd.py`, sending
  `pgm("chrome_box")` since 2026-10-28. CRAF'd previously sent `rusty_bucket` too; that was
  repointed because `rusty_bucket` is FAO's and must not go to CRAF'd as a stopgap
  (maintainer's ruling, 2026-10-22). **`chrome_box` alone, not the pair.** It is a reconciled
  forecast — it reconciles against `chrome_crate` during its own run, and `REQUIRE` declares
  `reconciled=True` to say so — but `send` names one source, because `declared_source` refuses
  several: `views_postprocessing` reads `configs["ensemble"]` as a single string and has no key
  for a list (`deliveries/status.py:188`). ADR-019 §4 permits several sources and ADR-019 §3
  would then require `reconciled=True` (`deliveries/coherence.py:390`); the limit that bites is
  one repository away, not here. Each
  consumer's `postprocessors/<consumer>/configs/config_meta.py` **derives** its `"ensemble"`,
  `"region"` and `"wire_upload_enabled"` from that file and names none of them (#347, #348, ADR-021).
- **Whether a delivery is armed:** the `intent` line in the same file. `un_fao` is `live`;
  `un_crafd` is `paused` again since 2026-10-28 — it was armed `live` on 2026-08-14 once
  views-crafdapi's D4 dry run passed (their D5, #45), and is paused now because no
  reconciled wire has been produced from `chrome_box` yet and views-crafdapi#180, their
  own serving gate at 1,024 draws, is open. Both code blockers are closed:
  views-pipeline-core#562 shipped in 3.3.5 (published 2026-10-29) and views-models#647 is
  fixed. Its launcher stages artifacts locally and makes zero store calls.
- **The FAO declaration, in detail:** `deliveries/un_fao.py` — the `send` line.
  `postprocessors/un_fao/configs/config_meta.py` **derives** its `"ensemble"` key from it and no longer
  names a source (#347). The key survives because views-postprocessing reads `configs["ensemble"]` at
  `unfao/managers/unfao.py:195`; the decision moved, the interface did not.
  - *This entry used to describe a smell:* that config's docstring claimed the file was documentation
    only, while one line in it decided which forecast reached the UN. #347 removed the line and rewrote
    the docstring. **Recorded because it is what ADR-019 was written to fix — and because a map that
    keeps reporting a repaired defect teaches readers to distrust it.**
- **Whether the FAO delivery actually uploads:** `intent` in `deliveries/un_fao.py`. The launcher key
  `wire_upload_enabled` is **derived** from it (#348) and is now committed, so arming is answerable
  from a clean checkout — closing the observable half of **C-110**.
  - **Arming is withheld when the repository disagrees with itself.** The delivery declares `coverage`;
    `config_queryset.py` declares `REGION`. If they differ the upload disarms with a warning naming the
    file, rather than shipping a region nobody declared. It warns rather than raising, so a run that
    never intended to upload still works (vpp ADR-013 §11.4 stages artifacts locally).
  - **C-110's residual is now `wire_contract` and `region`**, still working-tree only. A clean checkout
    carries `REGION = "africa_me_legacy"`, so it disarms — visibly, with the file named — instead of
    delivering the wrong region.
- **The main public line's declaration:** *none exists.* It is emergent — `monthly_run.sh`, plus the
  legacy store, plus the external API.

---

## References

- **vmo_017** — sources, composition and delivery (the three axes). Cites this page for today's state.
- **ADR-019** — the delivery declaration (the file format that replaces the buried `"ensemble"` line).
- **ADR-020** — errors must descend.
- **views-postprocessing ADR-013** — the wire contract; owns *how* bytes travel.
- **pipeline-core** *Lean Platform End-State Roadmap* (2026-07-27) — owns the retirement sequencing.
- Register: **C-97** (selection; Resolved on a claim this page contradicts), **C-110** (uncommitted config — residual narrowed to `wire_contract`
  and `region` by #348), **C-121** (no age bound at the delivery boundary), **C-123** (`rusty_bucket`'s config
  does not describe what it emits), **#320** (the 145-day stall).
