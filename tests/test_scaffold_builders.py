"""Tests for scaffold builder injection seams and I/O decoupling.

The scaffold builders (build_model_scaffold.py, build_ensemble_scaffold.py,
build_package_scaffold.py) require views_pipeline_core at import time.
Tests that instantiate the builders are skipped when the package is
unavailable.

Tests that verify the injection seam contract (callback signatures, default
behavior) work regardless of package availability by testing the pattern
at the source level.
"""
import ast
import re
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module", autouse=True)
def _nothing_in_this_file_writes_into_the_repo():
    """The builders under test write real files. Every test here must point them at
    tmp_path — and an incomplete redirect is silent: the suite stays green while
    ``models/fake_model/configs/`` accumulates in the working tree (#464; the directory
    tests used to patch ``_subdirs`` by hand for the same reason). This fires
    if any test in this module leaves the scaffold's fixture model behind. Narrow on
    purpose: a repo-wide "models/ must be clean" check would fire on legitimately
    untracked experiment directories, which are normal here."""
    leak = REPO_ROOT / "models" / "fake_model"
    assert not leak.exists(), f"{leak} exists before this module ran — remove it first"
    yield
    assert not leak.exists(), (
        f"a test in this module wrote {leak} into the repository. Redirect the path "
        "manager's _root to tmp_path BEFORE constructing the builder (see "
        "test_build_model_scripts_uses_injected_input)."
    )


# ---------------------------------------------------------------------------
# Tests that work WITHOUT views_pipeline_core (AST-based verification)
# ---------------------------------------------------------------------------


@pytest.mark.beige
class TestModelScaffoldInjectionSeams:
    """Verify build_model_scaffold.py has the expected injection seams."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        self.source = (REPO_ROOT / "tools" / "scaffold" / "build_model_scaffold.py").read_text()
        self.tree = ast.parse(self.source)

    def test_build_model_scripts_accepts_input_fn(self):
        """build_model_scripts must accept an input_fn keyword argument."""
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "build_model_scripts"):
                kwonly_names = [arg.arg for arg in node.args.kwonlyargs]
                assert "input_fn" in kwonly_names, (
                    "build_model_scripts() missing input_fn keyword argument"
                )
                return
        pytest.fail("build_model_scripts() not found in build_model_scaffold.py")

    def test_build_model_scripts_accepts_get_version_fn(self):
        """build_model_scripts must accept a get_version_fn keyword argument."""
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "build_model_scripts"):
                kwonly_names = [arg.arg for arg in node.args.kwonlyargs]
                assert "get_version_fn" in kwonly_names, (
                    "build_model_scripts() missing get_version_fn keyword argument"
                )
                return
        pytest.fail("build_model_scripts() not found in build_model_scaffold.py")

    def test_no_bare_input_calls(self):
        """build_model_scripts should use input_fn, not bare input()."""
        # Extract just the method body
        method_match = re.search(
            r'def build_model_scripts\(self.*?\n(.*?)(?=\n    def |\nclass |\Z)',
            self.source, re.DOTALL
        )
        assert method_match is not None
        body = method_match.group(1)
        # Find input() calls that are NOT input_fn(
        lines_with_bare_input = []
        for line in body.split('\n'):
            if 'input(' in line and 'input_fn' not in line and 'or input' not in line:
                lines_with_bare_input.append(line.strip())
        assert lines_with_bare_input == [], (
            f"Found bare input() calls (should use input_fn): {lines_with_bare_input}"
        )

    def test_no_bare_github_version_calls(self):
        """build_model_scripts should use get_version_fn, not bare GitHub call."""
        method_match = re.search(
            r'def build_model_scripts\(self.*?\n(.*?)(?=\n    def |\nclass |\Z)',
            self.source, re.DOTALL
        )
        assert method_match is not None
        body = method_match.group(1)
        for line in body.split('\n'):
            if 'get_latest_release_version_from_github(' in line:
                assert 'get_version_fn' in line or 'or ' in line, (
                    f"Bare GitHub API call found (should use get_version_fn): {line.strip()}"
                )

    def test_package_validation_uses_not_instead_of_eq_false(self):
        """Package name validation should use 'not' instead of '== False'."""
        method_match = re.search(
            r'def build_model_scripts\(self.*?\n(.*?)(?=\n    def |\nclass |\Z)',
            self.source, re.DOTALL
        )
        assert method_match is not None
        body = method_match.group(1)
        assert '== False' not in body, (
            "Package validation still uses '== False' instead of 'not'"
        )


@pytest.mark.beige
class TestEnsembleScaffoldInjectionSeams:
    """Verify build_ensemble_scaffold.py has the expected injection seam."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        self.source = (REPO_ROOT / "tools" / "scaffold" / "build_ensemble_scaffold.py").read_text()
        self.tree = ast.parse(self.source)

    def test_build_model_scripts_accepts_pipeline_config(self):
        """build_model_scripts must accept a pipeline_config keyword argument."""
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "build_model_scripts"):
                kwonly_names = [arg.arg for arg in node.args.kwonlyargs]
                assert "pipeline_config" in kwonly_names, (
                    "build_model_scripts() missing pipeline_config keyword argument"
                )
                return
        pytest.fail("build_model_scripts() not found in build_ensemble_scaffold.py")

    def test_no_bare_pipeline_config_instantiation(self):
        """build_model_scripts should use injected pipeline_config, not PipelineConfig()."""
        method_match = re.search(
            r'def build_model_scripts\(self.*?\n(.*?)(?=\n    def |\nclass |\nif |\Z)',
            self.source, re.DOTALL
        )
        assert method_match is not None
        body = method_match.group(1)
        for line in body.split('\n'):
            stripped = line.strip()
            # Skip docstring lines and comments
            if stripped.startswith('#') or stripped.startswith('"') or stripped.startswith("'"):
                continue
            if 'Defaults to' in stripped:
                continue
            if 'PipelineConfig()' in stripped:
                assert 'pipeline_config' in stripped or 'or ' in stripped, (
                    f"Bare PipelineConfig() instantiation (should use injected param): {stripped}"
                )


# ---------------------------------------------------------------------------
# Tests that REQUIRE views_pipeline_core (functional tests with mocked I/O)
# ---------------------------------------------------------------------------

@pytest.mark.green
class TestModelScaffoldBuilderFunctional:
    """Functional tests using the injection seams. Skipped without views_pipeline_core.

    NOTE: These tests access internal attributes (_model.model_dir, _model_algorithm)
    because ModelScaffoldBuilder has no public API for overriding the model directory.
    Changes to ModelPathManager internals in views_pipeline_core could break these tests.
    """

    @pytest.fixture(autouse=True)
    def _skip_without_vpc(self):
        # The PACKAGE always imports; the ensemble builder needs a SUBMODULE that
        # published pipeline-core (2.3.0) does not have. Guarding the package passed
        # and then the builder import raised ImportError -- a check asked one level
        # above the thing that is actually missing (register C-112).
        pytest.importorskip("views_pipeline_core")
        pytest.importorskip("views_pipeline_core.templates.ensemble.template_config_modelset")

    def test_build_model_scripts_uses_injected_input(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager

        # Redirect at the ROOT, before construction (#464). ModelPathManager derives every
        # path — model_dir, configs, queryset_path, ... — from a class-level cached _root,
        # as plain attributes set once. Overriding model_dir afterwards moved nothing else,
        # and build_model_scripts writes to configs and queryset_path: six files landed in
        # the real repo on every run. monkeypatch restores _root after the test.
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = ModelScaffoldBuilder("fake_model")
        builder._model.model_dir.mkdir(parents=True, exist_ok=True)
        builder._model.configs.mkdir(exist_ok=True)
        # requirements_path is normally set by build_model_directory()
        builder.requirements_path = builder._model.model_dir / "requirements.txt"

        # algorithm, level, package, manager (Enter = the derived default) — #788
        responses = iter(["XGBModel", "pgm", "views-stepshifter", ""])
        def mock_input(prompt):
            return next(responses)

        def mock_version(package_name):
            return "1.0.2"

        builder.build_model_scripts(
            input_fn=mock_input,
            get_version_fn=mock_version,
        )
        assert builder._model_algorithm == "XGBModel"
        assert builder.package_name == "views-stepshifter"

    @pytest.mark.red
    def test_build_model_scripts_github_failure_graceful(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager

        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)   # see the test above (#464)
        builder = ModelScaffoldBuilder("fake_model")
        builder._model.model_dir.mkdir(parents=True, exist_ok=True)
        builder._model.configs.mkdir(exist_ok=True)
        # requirements_path is normally set by build_model_directory()
        builder.requirements_path = builder._model.model_dir / "requirements.txt"

        # algorithm, level, package, manager, and — because no tag can be read — the floor
        responses = iter(["XGBModel", "pgm", "views-stepshifter", "", "0.1.0"])

        def mock_version(package_name):
            raise ConnectionError("No network")

        builder.build_model_scripts(
            input_fn=lambda prompt: next(responses),
            get_version_fn=mock_version,
        )
        # Should not raise — the existing try/except handles this gracefully


@pytest.mark.green
class TestModelScaffoldBuilderDirectoryCreation:
    """CIC: ModelScaffoldBuilder must create directories and README."""

    @pytest.fixture(autouse=True)
    def _skip_without_vpc(self):
        # The PACKAGE always imports; the ensemble builder needs a SUBMODULE that
        # published pipeline-core (2.3.0) does not have. Guarding the package passed
        # and then the builder import raised ImportError -- a check asked one level
        # above the thing that is actually missing (register C-112).
        pytest.importorskip("views_pipeline_core")
        pytest.importorskip("views_pipeline_core.templates.ensemble.template_config_modelset")

    # Every test here redirects ModelPathManager._root to tmp_path BEFORE constructing
    # the builder (the #464 pattern). The builder then derives model_dir and _subdirs
    # from the redirected root itself, so nothing is patched by hand and the tests
    # exercise the real declaration — "create what the path manager says exists" —
    # rather than a list the test invented.

    def test_build_model_directory_creates_dir(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = ModelScaffoldBuilder("test_model")
        result = builder.build_model_directory()
        assert result.exists()
        assert result == builder._model.model_dir
        assert result.is_relative_to(tmp_path)

    def test_build_model_directory_creates_readme(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = ModelScaffoldBuilder("test_model")
        builder.build_model_directory()
        readme = builder._model.model_dir / "README.md"
        assert readme.exists()
        assert "test_model" in readme.read_text()

    def test_build_model_directory_creates_subdirs(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = ModelScaffoldBuilder("test_model")
        declared = [Path(d) for d in builder._subdirs]
        assert declared, "the path manager declares no subdirectories — nothing to test"
        builder.build_model_directory()
        for sub in declared:
            assert sub.is_dir(), sub
            assert sub.is_relative_to(tmp_path), sub

    def test_build_model_directory_creates_gitkeep(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = ModelScaffoldBuilder("test_model")
        builder.build_model_directory()
        for sub in builder._subdirs:
            assert (Path(sub) / ".gitkeep").exists(), sub

    @pytest.mark.red
    def test_build_model_scripts_without_directory_raises(self, tmp_path):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        builder = ModelScaffoldBuilder("nonexistent_model")
        builder._model.model_dir = tmp_path / "does_not_exist"
        with pytest.raises(FileNotFoundError):
            builder.build_model_scripts()


@pytest.mark.green
class TestEnsembleScaffoldBuilderDirectoryCreation:
    """CIC: EnsembleScaffoldBuilder must create directories and configs."""

    @pytest.fixture(autouse=True)
    def _skip_without_vpc(self):
        # The PACKAGE always imports; the ensemble builder needs a SUBMODULE that
        # published pipeline-core (2.3.0) does not have. Guarding the package passed
        # and then the builder import raised ImportError -- a check asked one level
        # above the thing that is actually missing (register C-112).
        pytest.importorskip("views_pipeline_core")
        pytest.importorskip("views_pipeline_core.templates.ensemble.template_config_modelset")

    def test_ensemble_inherits_from_model_scaffold(self):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from tools.scaffold.build_ensemble_scaffold import EnsembleScaffoldBuilder
        assert issubclass(EnsembleScaffoldBuilder, ModelScaffoldBuilder)

    @pytest.mark.red
    def test_build_model_scripts_without_directory_raises(self, tmp_path, monkeypatch):
        from tools.scaffold.build_ensemble_scaffold import EnsembleScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager
        # EnsemblePathManager inherits _root; under tmp_path the directory does not exist.
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = EnsembleScaffoldBuilder("nonexistent_ensemble")
        assert not builder._model.model_dir.exists()
        with pytest.raises(FileNotFoundError):
            builder.build_model_scripts()

    def test_build_model_directory_creates_dir(self, tmp_path, monkeypatch):
        from tools.scaffold.build_ensemble_scaffold import EnsembleScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager
        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)
        builder = EnsembleScaffoldBuilder("test_ensemble")
        result = builder.build_model_directory()
        assert result.exists()
        assert result == builder._model.model_dir
        assert result.is_relative_to(tmp_path / "ensembles")


# ---------------------------------------------------------------------------
# PackageScaffoldBuilder tests
# ---------------------------------------------------------------------------


@pytest.mark.beige
class TestPackageScaffoldBuilderStructure:
    """AST-based tests for build_package_scaffold.py — no VPC needed."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        self.source_path = REPO_ROOT / "tools" / "scaffold" / "build_package_scaffold.py"
        self.source = self.source_path.read_text()
        self.tree = ast.parse(self.source)

    def test_has_package_scaffold_builder_class(self):
        classes = [
            n.name for n in ast.walk(self.tree)
            if isinstance(n, ast.ClassDef)
        ]
        assert "PackageScaffoldBuilder" in classes

    def test_has_build_package_scaffold_method(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == "PackageScaffoldBuilder":
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                assert "build_package_scaffold" in methods
                return
        pytest.fail("PackageScaffoldBuilder class not found")

    def test_has_add_gitignore_method(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == "PackageScaffoldBuilder":
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                assert "add_gitignore" in methods
                return
        pytest.fail("PackageScaffoldBuilder class not found")

    def test_has_build_package_directories_method(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == "PackageScaffoldBuilder":
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                assert "build_package_directories" in methods
                return
        pytest.fail("PackageScaffoldBuilder class not found")

    def test_has_build_package_scripts_method(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == "PackageScaffoldBuilder":
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                assert "build_package_scripts" in methods
                return
        pytest.fail("PackageScaffoldBuilder class not found")

    def test_build_package_scaffold_calls_create_and_validate(self):
        """build_package_scaffold must call create_views_package and validate_views_package."""
        for node in ast.walk(self.tree):
            if isinstance(node, ast.FunctionDef) and node.name == "build_package_scaffold":
                calls = [
                    n.attr for n in ast.walk(node)
                    if isinstance(n, ast.Attribute)
                ]
                assert "create_views_package" in calls, (
                    "build_package_scaffold must call create_views_package"
                )
                assert "validate_views_package" in calls, (
                    "build_package_scaffold must call validate_views_package"
                )
                return
        pytest.fail("build_package_scaffold method not found")

    def test_build_package_scaffold_propagates_exceptions(self):
        """build_package_scaffold must re-raise exceptions after logging."""
        source = self.source
        method_match = re.search(
            r'def build_package_scaffold\(self\).*?\n(.*?)(?=\n    def |\nclass |\nif |\Z)',
            source, re.DOTALL
        )
        assert method_match is not None
        body = method_match.group(1)
        assert "raise" in body, (
            "build_package_scaffold must re-raise exceptions, not swallow them"
        )

    def test_main_block_validates_package_name(self):
        """The __main__ block must validate package names before proceeding."""
        assert "validate_package_name" in self.source


# ---------------------------------------------------------------------------
# #788: the OUTPUT, checked against this repository's own rules
# ---------------------------------------------------------------------------

@pytest.mark.red
class TestScaffoldOutputMeetsTheRepositorysRules:
    """What a freshly scaffolded model contains, not how the builder got there.

    The builder's other tests check its mechanics (injected input, directories). None looked at
    what it wrote, so its output drifted from the repo's conventions with every test green
    (#788): a viewser queryset, last year's windows, an exact pin. These scaffold a probe model
    with scripted answers and check the files against the repo's own sources and rules.
    """

    @pytest.fixture(autouse=True)
    def _skip_without_vpc(self):
        pytest.importorskip("views_pipeline_core")
        pytest.importorskip("views_pipeline_core.templates.ensemble.template_config_modelset")

    @pytest.fixture
    def scaffolded(self, tmp_path, monkeypatch):
        from tools.scaffold.build_model_scaffold import ModelScaffoldBuilder
        from views_pipeline_core.managers.model import ModelPathManager

        monkeypatch.setattr(ModelPathManager, "_root", tmp_path)   # the #464 pattern
        builder = ModelScaffoldBuilder("probe_model")
        builder.build_model_directory()
        answers = iter(["DhurbModel", "cm", "views-dhurb", "", "0.1.0"])
        builder.build_model_scripts(input_fn=lambda prompt: next(answers),
                                    get_version_fn=lambda package: None)   # no release tag yet
        return builder._model.model_dir

    @staticmethod
    def _load(path):
        """Execute a generated config. views-datafactory is stubbed, because CI does not install
        it and the descriptor only reads one URL from it. Executing beats matching words."""
        import importlib.util
        import sys
        import types
        inserted = "datafactory_query" not in sys.modules
        if inserted:
            stub = types.ModuleType("datafactory_query")
            defaults = types.ModuleType("datafactory_query.defaults")
            defaults.DEFAULT_REMOTE = types.SimpleNamespace(zarr_url="stub://zarr")
            stub.defaults = defaults
            sys.modules["datafactory_query"] = stub
            sys.modules["datafactory_query.defaults"] = defaults
        try:
            spec = importlib.util.spec_from_file_location(f"probe_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            if inserted:   # never leak the stub into other tests' importorskip
                sys.modules.pop("datafactory_query", None)
                sys.modules.pop("datafactory_query.defaults", None)
        return module

    def test_the_windows_are_meta_partitions_json(self, scaffolded):
        import json
        canonical = json.loads((Path(__file__).resolve().parents[1] / "meta" / "partitions.json").read_text())
        got = self._load(scaffolded / "configs" / "config_partitions.py").generate()
        for run in ("calibration", "validation"):
            for part in ("train", "test"):
                assert tuple(got[run][part]) == tuple(canonical[run][part]), (run, part)
        assert "ingester3" not in (scaffolded / "configs" / "config_partitions.py").read_text()

    def test_forecasting_follows_the_recorded_store_month(self, scaffolded):
        """A new model must not bring the calendar rule back (#802, #808)."""
        import json
        recorded = json.loads(
            (Path(__file__).resolve().parents[1] / "meta" / "partitions.json").read_text()
        )["forecasting"]["last_complete_month"]
        module = self._load(scaffolded / "configs" / "config_partitions.py")
        assert module.LAST_COMPLETE_MONTH == recorded
        assert module.generate()["forecasting"] == {
            "train": (121, recorded),
            "test": (recorded + 1, recorded + 1 + 36),
        }
        assert not hasattr(module, "_current_month_id")

    def test_the_queryset_is_a_datafactory_descriptor_never_viewser(self, scaffolded):
        path = scaffolded / "configs" / "config_queryset.py"
        import ast
        # Read the IMPORTS, not the words: the docstring may say "viewser is not used".
        tree = ast.parse(path.read_text())
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert "viewser" not in imported, imported
        d = self._load(path).generate()
        assert d["source"] == "views-datafactory"
        assert d["loa"] == "country_month" and d["region"] == "land_gaul"
        assert set(d["features"].values()) >= {"lr_sb_best", "lr_ns_best", "lr_os_best"}

    def test_the_level_is_set_in_config_meta(self, scaffolded):
        meta = self._load(scaffolded / "configs" / "config_meta.py").get_meta_config()
        assert meta["level"] == "cm" and meta["algorithm"] == "DhurbModel"

    def test_main_imports_the_derived_manager(self, scaffolded):
        text = (scaffolded / "main.py").read_text()
        assert "from views_dhurb.manager.dhurb_manager import DhurbManager" in text
        compile(text, "main.py", "exec")

    def test_the_requirement_is_a_range_and_the_engine_comes_first(self, scaffolded):
        from packaging.requirements import Requirement
        lines = [ln for ln in (scaffolded / "requirements.txt").read_text().splitlines() if ln and not ln.startswith("#")]
        first = Requirement(lines[0])
        assert first.name == "views-dhurb"
        ops = {s.operator for s in first.specifier}
        assert ops == {">=", "<"}, f"the engine must be declared as a range, got {first.specifier}"
        for line in lines[1:]:
            assert {s.operator for s in Requirement(line).specifier} == {">=", "<"}, line

    def test_every_generated_config_imports(self, scaffolded):
        for path in sorted((scaffolded / "configs").glob("config_*.py")):
            self._load(path)

    def test_run_sh_is_stamped_and_executable(self, scaffolded):
        """tests/test_run_sh_portability.py requires both of every scaffolded launcher (#789)."""
        import os
        from tests.test_run_sh_portability import CLONE_HEADER
        run_sh = scaffolded / "run.sh"
        text = run_sh.read_text()
        assert text.startswith("#!") and CLONE_HEADER in text
        assert text.count(CLONE_HEADER) == 1
        assert os.access(run_sh, os.X_OK)
