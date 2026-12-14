# ADR-011: Partition Boundary Semantics

**Status:** Accepted
**Date:** 2026-04-06
**Deciders:** Simon (project maintainer)
**Informed:** All contributors

---

## Context

All models, ensembles, extractors, and postprocessors share a common temporal partitioning scheme that divides the VIEWS data timeline into calibration, validation, and forecasting windows. These boundaries are critical for cross-model comparability — ensemble aggregation is only meaningful if constituent models were evaluated on the same data.

Partition boundaries are classified as **Tier 1 — Stable** (ADR-004). Each entity has its own self-contained `config_partitions.py` (ADR-002), resulting in the same values duplicated across 73+ files. Prior to this ADR:

- The canonical values existed only implicitly in test assertions
- No migration tooling existed for coordinated updates
- Two files had silently drifted to non-standard values (discovered 2026-04-06)

---

## Decision

### Canonical Partition Boundaries

The single source of truth for partition boundaries is `meta/partitions.json`:

```json
{
  "calibration": {"train": [121, 444], "test": [445, 492]},
  "validation": {"train": [121, 492], "test": [493, 540]},
  "forecasting_offset": -1,
  "forecasting_origin": 121,
  "steps_default": 36
}
```

### ViewsMonth ID Mapping

| ViewsMonth ID | Calendar Date | Role |
|---------------|---------------|------|
| 121 | January 1990 | Training origin (all partitions) |
| 444 | December 2016 | Calibration train end |
| 445 | January 2017 | Calibration test start |
| 492 | December 2020 | Calibration test end / Validation train end |
| 493 | January 2021 | Validation test start |
| 540 | December 2024 | Validation test end |

Formula: `ViewsMonth = (year - 1980) * 12 + month`

### Invariants

1. **No train/test overlap:** For each partition, `train_end < test_start`
2. **Cross-model identity:** All models and ensembles MUST use identical boundaries for calibration and validation to ensure comparability
3. **Forecasting is rolling:** `ViewsMonth.now().id - 1` ensures forecasting always uses the most recent complete month
4. **Origin is fixed:** Training always starts at ViewsMonth 121 (January 1990)

### Override Mechanism

A `config_partitions.py` file may use non-standard boundaries if it contains a declaration:

```python
# PARTITION_OVERRIDE: <reason for deviation>
```

**Consequences of declaring an override:**
- The partition consistency test (`test_config_partitions.py`) will **warn** but not fail
- The bump tool (`tools/partitions/bump.py`) will **skip** the file with a warning
- The override and its rationale are visible in test output and bump logs
- **After a bump, override files retain pre-bump values** — they must be reviewed and updated manually

Undeclared deviations (non-standard values without the marker) are treated as **test failures**.

### Annual Partition Bump

Partitions advance forward by 12 month_ids annually, typically in June/July after UCDP releases calibrated annual data. The bump tool handles this:

```bash
python -m tools.partitions.bump               # dry run (default)
python -m tools.partitions.bump --execute     # apply changes
```

The tool enforces:
- **7 structural invariants:** train start anchored at 121, test windows = 48 months, partition chaining
- **Temporal plausibility:** validation test end cannot exceed Dec (current_year - 1) — blocks double-bumps and future-dated partitions
- **Pre-flight check:** all files must match current canonical before bumping
- **Post-write verification:** every file re-read and compared after writing
- **Atomic writes:** tempfile + os.replace to prevent corruption
- **JSONL lockfile** with git state (commit, branch, dirty flag) in `meta/partition_bump_*.jsonl`

Files with `PARTITION_OVERRIDE` are skipped — the bump summary lists them for manual review.

### Manual Migration (sync without advancing)

To sync all files to canonical values without advancing partitions:

```bash
python -m tools.partitions.bump --bump 0 --execute
```

---

## Consequences

### Positive
- Single source of truth eliminates ambiguity about canonical values
- Bump tool reduces a 100-file manual edit to a single command with safety checks
- Override mechanism permits legitimate deviations while making them visible
- Data leakage test (`test_train_before_test`) catches off-by-one boundary errors
- Temporal plausibility check prevents partitions from extending beyond available UCDP data

### Negative
- `meta/partitions.json` is a new file contributors must know about
- The bump tool is regex-based and assumes the current file structure; a major structural change to `config_partitions.py` would require updating `tools/partitions/fileops.py`
- Override files must be manually reviewed after each bump — they are not automatically updated

---

## Amendment 2026-12-14 — the forecasting month comes from the data store, not the calendar

**What changes.** Invariant 3 says forecasting uses "the most recent complete month" and
implements it as the previous calendar month. That is only true after UCDP has published the
month, which happens around the 20th of the next month. A forecast made earlier trained on an
incomplete month and started one month late. The CRAF'd runs of 2 November and 1 December 2026
did (#802, #805).

**The rule now, for sources that read views-datafactory** (those models, the ensembles made
only of them, and the postprocessors):

1. `config_partitions.py` carries a module-level `LAST_COMPLETE_MONTH = <int>`. Forecasting
   trains on `(121, LAST_COMPLETE_MONTH)` and tests from `LAST_COMPLETE_MONTH + 1`.
2. The file does not read the clock: it imports neither `datetime` nor `time`.
3. The number is written by `python -m tools.partitions.forecast_month --execute`, which
   reads the store's declared `last_valid_month_id` and records the month and the store build
   in `meta/partitions.json` under `forecasting`. Nobody edits the number by hand.
4. The tool refuses a store below contract 1.1.0, where `last_valid_month_id` still meant
   "the last month holding any event".
5. `config_partitions.py` is the only place that sets a run's months. There is no
   command-line override; `--override_timestep` is not used (views-pipeline-core#646).

**The monthly routine.** After the store has been rebuilt with UCDP's new month, run the tool
and merge its change. Before a forecasting run, `python -m tools.partitions.forecast_month`
(no flag) must exit 0. It exits non-zero when the store, `meta/partitions.json` and the files
do not all name the same month, or when the store cannot be read.

**What is not changed.** Sources that read viewser keep the calendar rule; viewser is being
retired. The test range keeps its shape `(X, X + steps)`.

**What this leaves open** (views-models#808). The check before a run is run by a person, not
by the run. The tool is a second small reader of the store beside `tools/liveness`; it belongs
in the single data adapter of epic #792 once that exists.

Enforced by `tests/test_forecast_month.py`.

---

## References

- [ADR-002](002_topology.md) — Self-contained config files (why duplication exists)
- [ADR-004](004_evolution.md) — Partition boundaries as Tier 1 — Stable
- `meta/partitions.json` — Canonical partition values
- `tools/partitions/bump.py` — Annual bump tool
- `tools/partitions/forecast_month.py` — Monthly forecasting-month tool (amendment 2026-12-14)
- `tools/partitions/domain.py` — Partition invariants and temporal validation
- `tools/partitions/fileops.py` — Shared parser for config_partitions.py files
- `tests/test_config_partitions.py` — Enforcement tests
- `tests/test_bump_partitions.py` — Bump tool unit tests
