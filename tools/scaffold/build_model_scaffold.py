from pathlib import Path
import datetime
import logging
from views_pipeline_core.templates.model import (
    template_config_maturity,
    template_config_hyperparameters,
    template_config_meta,
    template_config_sweep,
    template_run_sh,
)
from views_pipeline_core.managers.model import ModelPathManager
from views_pipeline_core.managers.ensemble import EnsemblePathManager
from views_pipeline_core.managers.package import PackageManager

from tools.scaffold import model_conventions
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelScaffoldBuilder:
    """
    A class to create and manage the directory structure and scripts for a machine learning model.

    Attributes:
        model_name (str): The name of the model for which the directory structure is to be created.
        _model (ModelPathManager): An instance of the ModelPathManager class to manage model paths.
        _subdirs (list of str): A list of subdirectories to be created within the model directory.
        _scripts (list of str): A list of script paths to be created within the model directory.
        _model_algorithm (str): The algorithm used by the model.

    Methods:
        __init__(model_name: str) -> None:
            Initializes the ModelScaffoldBuilder with the given model name and sets up paths.

        build_model_directory() -> Path:
            Creates the model directory and its subdirectories, and initializes necessary files such as README.md
            and requirements.txt.

            Returns:
                Path: The path to the created model directory.

            Raises:
                FileExistsError: If the model directory already exists.

        build_model_scripts() -> None:
            Generates the necessary configuration and main scripts for the model.

            Raises:
                FileNotFoundError: If the model directory does not exist.

        assess_model_directory() -> dict:
            Assesses the model directory by checking for the presence of expected directories.

            Returns:
                dict: A dictionary containing assessment results with two keys:
                    - 'model_dir': The path to the model directory.
                    - 'structure_errors': A list of errors related to missing directories.

        assess_model_scripts() -> dict:
            Assesses the model directory by checking for the presence of expected scripts.

            Returns:
                dict: A dictionary containing assessment results with two keys:
                    - 'model_dir': The path to the model directory.
                    - 'missing_scripts': A set of missing script paths.
    """

    def __init__(self, model_name: str) -> None:
        """
        Initialize a ModelDirectory object with the given model name and set up paths.

        Args:
            model_name (str): The name of the model for which directories and files are to be created.

        Attributes:
            _model (ModelPathManager): An instance of ModelPathManager initialized with the given model name.
            _subdirs (dict_values): The subdirectories associated with the model.
            _scripts (dict_values): The scripts associated with the model.
            _model_algorithm (None): Placeholder for the model algorithm, initially set to None.
        """
        self._model = ModelPathManager(model_name, validate=False)
        self._subdirs = self._model.get_directories().values()
        self._scripts = self._model.get_scripts().values()
        self._model_algorithm = None
        self.package_name = None

    def build_model_directory(self) -> Path:
        """
        Create the model directory and its subdirectories, and initialize necessary files such as README.md and requirements.txt.

        Returns:
            Path: The path to the created model directory.

        Raises:
            FileExistsError: If the model directory already exists.
        """
        if self._model.model_dir.exists():
            logger.info(
                f"Model directory already exists: {self._model.model_dir}. Proceeding with existing directory."
            )
        else:
            self._model.model_dir.mkdir(parents=True, exist_ok=False)
            logger.info(f"Created new model directory: {self._model.model_dir}")

        for subdir in self._subdirs:
            subdir = Path(subdir)
            if not subdir.exists():
                try:
                    subdir.mkdir(parents=True, exist_ok=True)
                    if subdir.exists():
                        logging.info(f"Created subdirectory: {subdir}")
                    else:
                        logging.error(f"Did not create subdirectory: {subdir}")
                except Exception as e:
                    logging.error(f"Error creating subdirectory: {subdir}. {e}")
            else:
                logging.info(f"Subdirectory already exists: {subdir}. Skipping.")
            # Ensure git tracks the directory by placing a .gitkeep immediately.
            # Without this, empty subdirs are lost on fresh clones and downstream
            # ModelPathManager calls crash with cryptic NoneType errors.
            # Guard on subdir.exists() so a failed mkdir above doesn't turn the
            # logged-and-continue path into an unhandled FileNotFoundError.
            if subdir.is_dir():
                gitkeep_path = subdir / ".gitkeep"
                if not gitkeep_path.exists():
                    gitkeep_path.touch()

        # Create README.md and requirements.txt
        readme_path = self._model.model_dir / "README.md"
        with open(readme_path, "w") as readme_file:
            readme_file.write(
                f"# Model README\n## Model name: {self._model.model_name}\n## Created on: {str(datetime.datetime.now())}"
            )
        if readme_path.exists():
            logging.info(f"Created README.md: {readme_path}")
        else:
            logging.error(f"Did not create README.md: {readme_path}")

        self.requirements_path = self._model.model_dir / "requirements.txt"
        return self._model.model_dir

    def build_model_scripts(self, *, input_fn=None, get_version_fn=None):
        """
        Generates various model configuration and script files required for the model.

        This method performs the following steps:
        1. Checks that the model directory exists; raises FileNotFoundError if not.
        2. Writes `config_maturity.py` (maturity: candidate).
        3. Asks for the algorithm, the level (cm or pgm), the architecture package, and the
           manager to import. The manager is offered as derived from the package name. When
           the package has no readable release tag, it also asks for the version floor.
        4. Writes `config_hyperparameters.py`, `config_sweep.py` and `config_meta.py` from the
           pipeline-core templates, and sets the level in `config_meta.py`.
        5. Writes `config_partitions.py` (windows from `meta/partitions.json`),
           `config_queryset.py` (a views-datafactory descriptor), `main.py` (the chosen
           manager) and `requirements.txt` (a range) from this repo's conventions
           (tools/scaffold/model_conventions.py, #788). Then writes `run.sh` from its template.

        Args:
            input_fn: Callable for user prompts. Defaults to builtin input().
            get_version_fn: Callable(package_name) -> version string.
                Defaults to PackageManager.get_latest_release_version_from_github.

        Raises:
            FileNotFoundError: If the model directory does not exist.
        """
        input_fn = input_fn or input
        get_version_fn = get_version_fn or PackageManager.get_latest_release_version_from_github

        if not self._model.model_dir.exists():
            raise FileNotFoundError(
                f"Model directory {self._model.model_dir} does not exist. Please call build_model_directory() first. Aborting script generation."
            )
        # ADR-017 Phase 2: new sources are born in the maturity vocabulary. The template
        # (pipeline-core >= 3.2.0) writes `maturity: candidate`; the legacy
        # template_config_deployment refuses the new filename and is not used here.
        template_config_maturity.generate(
            script_path=self._model.configs / "config_maturity.py"
        )
        self._model_algorithm = str(
            input_fn(
                "Enter the algorithm of the model (e.g. XGBModel, LightGBMModel, HurdleModel, HydraNet): "
            )
        )
        # #788: the level, the package, its manager and its release floor are asked for FIRST,
        # so every file below is written from the answers and from this repository's own
        # sources (tools/scaffold/model_conventions.py), not from views-pipeline-core's
        # templates for the four files whose conventions belong to views-models.
        self._model_level = str(input_fn(f"Enter the level of the model {sorted(model_conventions.LEVELS)}: ")).strip()
        while self._model_level not in model_conventions.LEVELS:
            logging.error(f"Invalid level. Use one of {sorted(model_conventions.LEVELS)}.")
            self._model_level = str(input_fn(f"Enter the level of the model {sorted(model_conventions.LEVELS)}: ")).strip()

        self.package_name = str(input_fn("Enter the name of the architecture package: "))
        while not PackageManager.validate_package_name(self.package_name):
            error = "Invalid input. Please use the format 'views-packagename' in lowercase, e.g., 'views-stepshifter'."
            logging.error(error)
            self.package_name = str(input_fn("Enter the name of the architecture package: "))

        derived = model_conventions.default_manager_import(self.package_name)
        answer = str(input_fn(f"Manager to import [{derived}] (Enter to accept): ")).strip()
        self.manager_import = answer or derived

        try:
            latest = get_version_fn(self.package_name)
        except Exception as e:
            logging.error(f"Could not read {self.package_name}'s release tags: {e}.")
            latest = None
        floor = latest if latest and model_conventions.RELEASE_VERSION.match(str(latest)) else None
        while floor is None:
            # No release tag (or none readable): ASK, never silently write 0.1.0 (#788).
            answer = str(input_fn(f"{self.package_name} has no readable release tag. Enter its minimum version (X.Y.Z): ")).strip()
            floor = answer if model_conventions.RELEASE_VERSION.match(answer) else None

        configs = self._model.configs
        template_config_hyperparameters.generate(script_path=configs / "config_hyperparameters.py")
        template_config_meta.generate(
            script_path=configs / "config_meta.py",
            model_name=self._model.model_name,
            model_algorithm=self._model_algorithm,
        )
        meta = configs / "config_meta.py"
        meta.write_text(model_conventions.set_meta_level(meta.read_text(), self._model_level))
        template_config_sweep.generate(
            script_path=configs / "config_sweep.py",
            model_name=self._model.model_name,
            model_algorithm=self._model_algorithm,
        )
        (configs / "config_partitions.py").write_text(
            model_conventions.partitions_source(self._model.model_name)
        )
        Path(self._model.queryset_path).write_text(
            model_conventions.queryset_source(self._model.model_name, self._model_level)
        )
        (self._model.model_dir / "main.py").write_text(model_conventions.main_source(self.manager_import))
        run_sh = self._model.model_dir / "run.sh"
        template_run_sh.generate(script_path=run_sh, package_name=self.package_name)
        run_sh.write_text(model_conventions.stamp_run_sh(run_sh.read_text()))
        run_sh.chmod(0o755)   # tests/test_run_sh_portability.py: every run.sh is executable
        Path(self.requirements_path).write_text(model_conventions.requirements_source(self.package_name, floor))

        print(
            f"\033[91m\033[1mStill model-specific (#788):\n"
            f"  - the model's own features in {self._model.queryset_path}, and its hyperparameters\n"
            f"  - register it: tests/test_algorithm_coherence.py (algorithm -> package),\n"
            f"    tests/test_requirements_hygiene.py (the sources declaring views-pipeline-core),\n"
            f"    tests/test_data_source_catalog.py (the datafactory source count)\033[0m"
        )

    def assess_model_directory(self) -> dict:
        """
        Assess the structure of the model directory and return any discrepancies.

        This method checks if the model directory exists and validates its structure
        based on the target type ('model' or 'ensemble'). It returns a dictionary
        containing the model directory path and any structural errors found.

        Returns:
            dict: A dictionary with the following keys:
                - "model_dir" (Path): The path to the model directory.
                - "structure_errors" (list): A list of structural errors found in the model directory.

        Raises:
            FileNotFoundError: If the model directory does not exist.
            ValueError: If the target type is invalid.
        """
        assessment = {"model_dir": self._model.model_dir, "structure_errors": []}
        if not self._model.model_dir.exists():
            raise FileNotFoundError(
                f"Model directory {self._model.model_dir} does not exist. Please call build_model_directory() first."
            )
        if self._model.target == "model":
            updated_model_path = ModelPathManager(self._model.model_name, validate=False)
        elif self._model.target == "ensemble":
            updated_model_path = EnsemblePathManager(
                self._model.model_name, validate=False
            )
        else:
            raise ValueError(
                "Invalid target set in ModelPathManager: {self._model.target}."
            )
        assessment["structure_errors"] = set(
            updated_model_path.get_directories().values()
        ) - set(self._subdirs)
        del updated_model_path
        return assessment

    def assess_model_scripts(self) -> dict:
        """
        Assess the presence of model scripts in the model directory.

        This method checks if the model directory exists and verifies the presence
        of each script specified in the `_scripts` attribute. If the model directory
        does not exist, a `FileNotFoundError` is raised. The method returns a 
        dictionary containing the model directory path and a set of missing scripts.

        Returns:
            dict: A dictionary with the following keys:
                - "model_dir" (Path): The path to the model directory.
                - "missing_scripts" (set): A set of script paths that are missing.

        Raises:
            FileNotFoundError: If the model directory does not exist.
        """
        assessment = {"model_dir": self._model.model_dir, "missing_scripts": set()}
        if not self._model.model_dir.exists():
            raise FileNotFoundError(
                f"Model directory {self._model.model_dir} does not exist. Please call build_model_directory() first."
            )
        for script_path in self._scripts:
            script_path = Path(script_path)
            if not script_path.exists():
                assessment["missing_scripts"].add(script_path)
        return assessment

    # Add a .gitkeep file to empty directories and remove it from non-empty directories
    def update_gitkeep_empty_directories(self, delete_gitkeep=False):
        """
        Updates the .gitkeep files in empty directories within the specified subdirectories.

        This method iterates over the subdirectories specified in self._subdirs. For each subdirectory:
        - If the subdirectory is empty, it creates a .gitkeep file if it does not already exist.
        - If the subdirectory is not empty and delete_gitkeep is True, it removes the .gitkeep file if it exists.

        Args:
            delete_gitkeep (bool): If True, removes .gitkeep files from non-empty directories. Default is False —
                gitignored data files (e.g. *.parquet, *.pkl) count as "non-empty" but leave the dir empty
                from git's perspective, so deleting .gitkeep recreates the bug it was added to fix.

        Logs:
            - Creation of .gitkeep files in empty directories.
            - Removal of .gitkeep files from non-empty directories.
        """
        for subdir in self._subdirs:
            subdir = Path(subdir)
            if not subdir.is_dir():
                continue
            if not list(subdir.glob("*")):
                gitkeep_path = subdir / ".gitkeep"
                if not gitkeep_path.exists():
                    gitkeep_path.touch()
                    logging.info(f"Created .gitkeep file in empty directory: {subdir}")
            else:
                if delete_gitkeep:
                    gitkeep_path = subdir / ".gitkeep"
                    if gitkeep_path.exists():
                        gitkeep_path.unlink()
                        logging.info(
                            f"Removed .gitkeep file from non-empty directory: {subdir}"
                        )


if __name__ == "__main__":
    model_name = str(input("Enter the name of the model: "))
    while (
        not ModelPathManager.validate_model_name(model_name)
        or ModelPathManager.check_if_model_dir_exists(model_name)
        or EnsemblePathManager.check_if_model_dir_exists(model_name)
    ):
        error = "Invalid input. Please use the format 'adjective_noun' in lowercase, e.g., 'happy_kitten' that does not already exist as a model or ensemble."
        logging.error(error)
        model_name = str(input("Enter the name of the model: "))
    model_scaffold_builder = ModelScaffoldBuilder(model_name)
    model_scaffold_builder.build_model_directory()
    assessment = model_scaffold_builder.assess_model_directory()
    if not assessment["structure_errors"]:
        logging.info("Model directory structure is complete.")
    else:
        logging.warning(f"Structure errors: {assessment['structure_errors']}")
    model_scaffold_builder.build_model_scripts()
    assessment = model_scaffold_builder.assess_model_scripts()
    if not assessment["missing_scripts"]:
        logging.info("All scripts have been successfully generated.")
    else:
        logging.warning(f"Missing scripts: {assessment['missing_scripts']}")
    model_scaffold_builder.update_gitkeep_empty_directories()
