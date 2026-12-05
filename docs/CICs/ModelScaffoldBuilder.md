# Class Intent Contract: ModelScaffoldBuilder

**Status:** Active
**Owner:** Project maintainers
**Last reviewed:** 2026-12-05 (#788, #789)
**Related ADRs:** ADR-001, ADR-002, ADR-009

---

## 1. Purpose

> `ModelScaffoldBuilder` creates and validates the directory structure and configuration scripts for a new forecasting model. It ensures that new models conform to the repository's structural conventions.

Located in: `tools/scaffold/build_model_scaffold.py`

---

## 2. Non-Goals (Explicit Exclusions)

- Does **not** train models or run inference
- Does **not** validate hyperparameter values (only creates the files)
- Does **not** modify existing model directories (only creates new ones)
- Does **not** manage conda environments or dependencies

---

## 3. Responsibilities and Guarantees

- Creates a model directory at the path determined by `ModelPathManager`
- Creates all required subdirectories (`configs/`, `data/`, `artifacts/`, etc.)
- Generates `config_maturity.py` (born `candidate`, ADR-017 Phase 2; the legacy `config_deployment.py` is never written for a new source), `config_hyperparameters.py`, `config_meta.py` and `config_sweep.py` from views-pipeline-core's templates, and sets the chosen level in `config_meta.py`
- Writes the four files whose conventions belong to THIS repository from its own sources, via `tools/scaffold/model_conventions.py` (#788):
  - `config_partitions.py` with the windows read from `meta/partitions.json`;
  - `config_queryset.py` as a views-datafactory descriptor (cm: `land_gaul`, pgm: `land`), never viewser;
  - `main.py` importing the chosen manager;
  - `requirements.txt` with the engine as a range, first, then the shared pipeline-core and datafactory lines
- Generates `run.sh` from its template, then stamps the `# GENERATED — do not edit by hand.` header after the shebang and makes it executable. tests/test_run_sh_portability.py requires both of every scaffolded launcher, and the pipeline-core template emits neither (#789)
- Guarantee: a freshly scaffolded model passes the repo's structure, partition, requirement and catalog tests once it is registered (algorithm mapping, pipeline-core declaration list, data-source count). The builder names those three registrations when it finishes
- Creates `README.md` with model name and creation date
- Assesses directory completeness via `assess_model_directory()`
- Assesses script completeness via `assess_model_scripts()`
- Manages `.gitkeep` files in empty directories

---

## 4. Inputs and Assumptions

- Model name must pass `ModelPathManager.validate_model_name()` (lowercase `adjective_noun` format)
- Model name must not already exist as a model or ensemble directory
- User must interactively provide: the algorithm, the level (`cm` or `pgm`), the architecture package, and the manager to import (offered as derived from the package name, `views-<pkg>` → `views_<pkg>.manager.<pkg>_manager.<Pkg>Manager`). When the package has no readable release tag, the user must also give the version floor
- `views_pipeline_core` must be installed (for templates and path management)

---

## 5. Outputs and Side Effects

- Creates filesystem directory tree under `models/{model_name}/`
- Creates 8+ files from templates
- Fetches latest package release version from GitHub (network call)
- Prints the model-specific steps that remain: the features, the hyperparameters, and the three registrations

---

## 6. Failure Modes and Loudness

- Raises `FileExistsError` if model directory already exists (in `build_model_directory()`)
- Raises `FileNotFoundError` if `build_model_scripts()` is called before `build_model_directory()`
- Logs errors for failed subdirectory creation but continues (partial creation possible)
- Invalid package name, level or version floor causes a retry loop via user input
- A package with no release tag is never silently given a 0.1.0 floor; the user is asked

---

## 7. Boundaries and Interactions

- Depends on: `views_pipeline_core.managers.model.ModelPathManager`, `views_pipeline_core.templates.model` (maturity, hyperparameters, meta, sweep, run_sh), `tools/scaffold/model_conventions.py`, `meta/partitions.json`
- Used by: `build_ensemble_scaffold.py` (via inheritance)
- Must not depend on: individual model code, algorithm packages

---

## 8. Examples of Correct Usage

```python
builder = ModelScaffoldBuilder("happy_kitten")
builder.build_model_directory()
builder.build_model_scripts()
builder.update_gitkeep_empty_directories()
```

---

## 9. Examples of Incorrect Usage

```python
# Wrong: calling build_model_scripts before build_model_directory
builder = ModelScaffoldBuilder("happy_kitten")
builder.build_model_scripts()  # Raises FileNotFoundError

# Wrong: using a name that doesn't match convention
builder = ModelScaffoldBuilder("HappyKitten")  # Fails validation
```

---

## 10. Test Alignment

- `tests/test_model_structure.py` validates the output conventions this builder must produce
- `tests/test_scaffold_builders.py::TestScaffoldOutputMeetsTheRepositorysRules` scaffolds a probe model and checks the OUTPUT against the repo's rules (#788): the windows, no viewser import, the level, the manager, the requirement ranges, and that every config imports
- Green tests: file existence, naming convention
- Beige tests: required config files present

---

## 11. Evolution Notes

- `build_model_scripts()` accepts optional `input_fn` and `get_version_fn` keyword arguments for dependency injection. Defaults to `input()` and `PackageManager.get_latest_release_version_from_github()`. Tests can pass mock callables to avoid stdin and network dependencies.
- Template generation for maturity, hyperparameters, meta, sweep and run.sh lives in `views_pipeline_core`. Since #788, partitions, queryset, main.py and requirements.txt are written from this repo's conventions, because they change with this repo and not with pipeline-core releases (Martin, Common Closure). The upstream templates for those four are stale. Deprecating them there is a cross-repo decision.

---

## Known Deviations

- Assessment methods return dicts, not structured types — no type enforcement on the return value

---

## End of Contract

This document defines the **intended meaning** of `ModelScaffoldBuilder`.

Changes to behavior that violate this intent are bugs.
Changes to intent must update this contract.
