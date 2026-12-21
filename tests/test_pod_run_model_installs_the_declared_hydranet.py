"""The pod runner gives each model the views-hydranet its own requirements.txt asks for (#825).

Until 2026-12-21 `tools/podrun/pod_run_model.sh` installed one fixed 0.1.x range for every
model. The ten #825 models ask `==0.3.0`; on 0.1.x the lognormal body is refused and the
control trains on the wrong release. Two things now prevent that, and this file runs both:

  * the install reads the model's declared requirement (its extraction line is executed for
    every HydraNet model in `test_config_keys_reach_the_pinned_library.py`);
  * a REUSED venv is checked against that requirement before anything trains, because one
    pod can run several models and the venv is built only once.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER = REPO_ROOT / "tools" / "podrun" / "pod_run_model.sh"
SCRIPT = RUNNER.read_text(encoding="utf-8")


def _version_check_program() -> str:
    """The Python the runner executes in `stage verify_hydranet_version`, verbatim."""
    after = SCRIPT.split("stage verify_hydranet_version", 1)
    assert len(after) == 2, "the runner has no `stage verify_hydranet_version`"
    # The heredoc body starts on the line AFTER the one that ends in `|| die ...`.
    body = after[1].split("<<'PY'", 1)[1].split("\n", 2)[2].split("\nPY\n", 1)[0]
    assert "views-hydranet" in body, "the version check no longer reads views-hydranet"
    return body


def _run_check(tmp_path: Path, installed: str, spec: str) -> subprocess.CompletedProcess:
    """Run the runner's own check against a fake installed views-hydranet."""
    dist = tmp_path / f"views_hydranet-{installed}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: views-hydranet\nVersion: {installed}\n"
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "HYDRANET_SPEC": spec}
    return subprocess.run(
        [sys.executable, "-c", _version_check_program()],
        env=env, capture_output=True, text=True,
    )


def _run_stage(tmp_path: Path, installed: str, spec: str) -> subprocess.CompletedProcess:
    """Run the runner's whole `verify_hydranet_version` stage as shell, `|| die` included."""
    fragment = SCRIPT.split("stage verify_hydranet_version", 1)[1].split("stage verify_env", 1)[0]
    dist = tmp_path / "site" / f"views_hydranet-{installed}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: views-hydranet\nVersion: {installed}\n"
    )
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(sys.executable)
    prelude = 'die() { echo "DIED: $*"; exit 7; }\n'
    env = {
        **os.environ, "PYTHONPATH": str(tmp_path / "site"), "HYDRANET_SPEC": spec,
        "VENV": str(tmp_path / "venv"), "MODEL": "some_model",
    }
    return subprocess.run(["bash", "-c", prelude + fragment], env=env, capture_output=True, text=True)


@pytest.mark.parametrize(
    "installed, spec, accepted",
    [
        ("0.1.19", "views-hydranet>=0.1.11,<0.2.0", True),
        ("0.1.19", "views-hydranet==0.3.0", False),
    ],
)
def test_the_stage_stops_the_run_on_a_wrong_release(tmp_path, installed, spec, accepted):
    """The shell around the check, not only its Python: a refused release must reach `die`."""
    result = _run_stage(tmp_path, installed, spec)
    assert (result.returncode == 0) is accepted, (
        f"installed {installed}, asked {spec}: exit {result.returncode}\n{result.stdout}{result.stderr}"
    )
    if not accepted:
        assert result.returncode == 7 and "DIED:" in result.stdout, "a refusal did not reach die"


@pytest.mark.parametrize(
    "installed, spec, accepted",
    [
        ("0.1.19", "views-hydranet>=0.1.11,<0.2.0", True),   # the roster, as before
        ("0.3.0", "views-hydranet==0.3.0", True),            # the #825 models
        ("0.1.19", "views-hydranet==0.3.0", False),          # #825 model, venv left by the roster
        ("0.3.0", "views-hydranet>=0.1.11,<0.2.0", False),   # roster model, venv left by #825
    ],
)
def test_a_reused_venv_with_another_release_is_refused(tmp_path, installed, spec, accepted):
    result = _run_check(tmp_path, installed, spec)
    assert (result.returncode == 0) is accepted, (
        f"installed {installed}, asked {spec}: exit {result.returncode}\n{result.stdout}{result.stderr}"
    )


def test_the_requirement_is_read_before_the_install_and_checked_on_every_run():
    """Order matters: read, then install with it, then check it even when the venv is reused."""
    read = SCRIPT.index("HYDRANET_SPEC=$(")
    install = SCRIPT.index('"$HYDRANET_SPEC" "views-datafactory')
    reuse = SCRIPT.index('echo "venv already present')
    check = SCRIPT.index("stage verify_hydranet_version")
    verify_env = SCRIPT.index("stage verify_env")
    assert read < install, "the install runs before the model's requirement is read"
    assert reuse < check < verify_env, (
        "the version check must run after the venv block, on reuse as well as on a fresh "
        "build, and before anything imports the library"
    )
