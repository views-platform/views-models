# ADR-001: Ontology of the Repository

**Status:** Accepted — amended 2026-09-17 (config file set: `config_maturity.py` replaces `config_deployment.py`, ADR-017 Phase 2, #449)
**Date:** 2026-03-15
**Deciders:** Simon (project maintainer)
**Informed:** All contributors

---

## Context

views-models contains many different types of entities — model launchers, configuration files, ensembles, tooling scripts, shared infrastructure, and CI workflows. Without a clear taxonomy, contributors may place new code in the wrong location, conflate concerns, or introduce entities that don't fit the existing structure.

---

## Decision

The repository recognizes the following ontological categories:

### Domain Entities
| Category | Location | Description |
|----------|----------|-------------|
| **Models** | `models/*/` | Individual forecasting model launchers (66 active). Each is a thin `main.py` + config directory that delegates to an external architecture package. |
| **Ensembles** | `ensembles/*/` | Ensemble aggregation launchers (5). Aggregate predictions from constituent models. |

### Configuration Entities
| Category | Location | Description |
|----------|----------|-------------|
| **Model Configs** | `models/*/configs/` | Six config files per model: `config_meta.py`, `config_maturity.py` (ADR-017; the legacy `config_deployment.py` on sources whose engine is still on pipeline-core 2.x), `config_hyperparameters.py`, `config_sweep.py`, `config_queryset.py`, `config_partitions.py` |
| **Ensemble Configs** | `ensembles/*/configs/` | Subset of config files per ensemble |

### Infrastructure Entities
| Category | Location | Description |
|----------|----------|-------------|
| **CI/CD** | `.github/workflows/` | Automated catalog generation |
| **APIs** | ~~`apis/*/`~~ | **RETIRED 2026-11-29 (#284). The category is kept here, not erased, because ADR-000 §Status says a decision that changes is superseded rather than deleted — and because "views-models launches the serving APIs" was a real architectural claim for 14 months.** It held two launchers, `un_fao` → `views-faoapi` and `seldon_api` → `views-seldon`: a thin `main.py` + configs that `pip install`ed and ran an external `views-*` API package. **What replaced it:** nothing in this repository. FAO's service is started by systemd on the Hetzner server from a tag-gated unit file in `views-faoapi/deployment/` (their ADR-034), which is what production has always used. **Why the launchers went:** neither was ever run. `envs/views-faoapi/` and `envs/views-seldon/` never existed on the operator's machine, nothing in `monthly_run.sh`, `bootstrap.sh`, `tools/` or any crontab invoked either `run.sh`, and `views-seldon` **has never existed as a package** — no GitHub repository, 404 on PyPI — so `seldon_api` could not have run even if someone had tried. ⚠️ **Serving is not delivering:** `postprocessors/un_fao/` and `postprocessors/un_crafd/` are untouched and remain live. |

### Data Processing Entities
| Category | Location | Description |
|----------|----------|-------------|
| **Extractors** | `extractors/` | Data extraction modules (e.g., UCDP) |
| **Postprocessors** | `postprocessors/*/` | **Delivery producers** (`un_fao`). A thin `main.py` + configs that delegate to an external manager (`views_postprocessing`) to fetch, transform, and deliver outputs to a partner (`un_fao` → UN FAO, via Appwrite). Run through `PostprocessorPathManager` (same directory scaffold as models). See `postprocessors/un_fao/README.md`. |

### Tooling Entities
| Category | Location | Description |
|----------|----------|-------------|
| **Scaffolding** | `build_model_scaffold.py`, `build_ensemble_scaffold.py`, `build_package_scaffold.py` | Interactive CLI tools for creating new model/ensemble directories |
| **Catalog Generation** | `create_catalogs.py`, `update_readme.py`, `generate_features_catalog.py` | Scripts that generate documentation from configs |

### Testing Entities
| Category | Location | Description |
|----------|----------|-------------|
| **Tests** | `tests/` | Config completeness, structural conventions, CLI consistency, partition delegation, catalog safety |

### Stability Levels

| Level | Categories | Change Policy |
|-------|-----------|---------------|
| **Stable** | Config key requirements, partition boundaries | Changes require ADR or team discussion |
| **Conventional** | Config structure, CLI pattern, naming conventions | Changes require updating all models + tests |
| **Volatile** | Individual model hyperparameters, querysets | Changed freely by model owners |

---

## Consequences

### Positive
- Clear guidance on where new code belongs
- Stability levels prevent accidental changes to load-bearing conventions

### Negative
- Adding a new entity type requires updating this ADR

---

## References

- ADR-002 (Topology)
- `tests/test_model_structure.py` — enforces structural conventions
