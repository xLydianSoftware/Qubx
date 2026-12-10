"""
A release builds a compiled dependency against the strategy's locked Qubx, and refuses a bundle that does not import.

Real `uv build`, `uv lock` and `uv sync` against PyPI: a probe package, taken from a path or a git source,
cimports `qubx.core.series.Indexed`, whose size grew in Qubx 5.8.1, and the strategy locks Qubx 5.8.0.
"""

import shutil
import subprocess
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from qubx.cli.release import ReleaseInfo, StrategyInfo, create_released_pack
from qubx.utils.runner.configs import StrategyConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not all(shutil.which(t) for t in ("uv", "cc", "git")), reason="needs uv, git and a C compiler"),
]

LOCKED_QUBX = "5.8.0"
OTHER_QUBX = "5.8.3"

_PROBE_PYPROJECT = """
[build-system]
requires = ["setuptools>=61", "cython==3.0.8", "numpy>=2", "qubx>=5.8"]
build-backend = "setuptools.build_meta"

[project]
name = "probe-kit"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["qubx>=5.8"]
"""

_PROBE_SETUP = """
import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

setup(
    ext_modules=cythonize(
        [Extension("probe_kit.series_probe", ["src/probe_kit/series_probe.pyx"], include_dirs=[numpy.get_include()])]
    ),
    package_dir={"": "src"},
    packages=["probe_kit"],
)
"""

_PROBE_PYX = """
from qubx.core.series cimport Indexed


def length(Indexed series):
    return len(series.values)
"""

_STRATEGY_PYPROJECT = """
[project]
name = "probe-strategy"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["qubx=={qubx}", "probe-kit"]

[tool.uv.sources]
probe-kit = {source}
"""

# - only what the release reads from a lock: names, versions, sources
_STRATEGY_LOCK = """
version = 1
requires-python = ">=3.12"

[[package]]
name = "probe-kit"
version = "0.1.0"
source = {source}

[[package]]
name = "probe-strategy"
version = "0.1.0"
source = {{ editable = "." }}

[[package]]
name = "qubx"
version = "{qubx}"
source = {{ registry = "https://pypi.org/simple" }}
"""


def _git_commit(repo: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "probe")
    return git("rev-parse", "HEAD")


@pytest.fixture(params=["path", "git"])
def strategy(request, tmp_path: Path) -> Path:
    kit = tmp_path / "probe-kit"
    (kit / "src" / "probe_kit").mkdir(parents=True)
    (kit / "pyproject.toml").write_text(_PROBE_PYPROJECT)
    (kit / "setup.py").write_text(_PROBE_SETUP)
    (kit / "src" / "probe_kit" / "__init__.py").write_text("")
    (kit / "src" / "probe_kit" / "series_probe.pyx").write_text(_PROBE_PYX)

    if request.param == "git":
        sha = _git_commit(kit)
        source = f'{{ git = "{kit.as_uri()}", rev = "{sha}" }}'
        locked_source = f'{{ git = "{kit.as_uri()}?rev={sha}#{sha}" }}'
    else:
        source = '{ path = "../probe-kit" }'
        locked_source = '{ directory = "../probe-kit" }'

    stg = tmp_path / "probe-strategy"
    stg.mkdir()
    (stg / "pyproject.toml").write_text(_STRATEGY_PYPROJECT.format(qubx=LOCKED_QUBX, source=source))
    (stg / "uv.lock").write_text(_STRATEGY_LOCK.format(qubx=LOCKED_QUBX, source=locked_source))
    (stg / "config.yml").write_text("strategy: probe_kit.ProbeStrategy\n")
    return stg


def _release(strategy: Path, output_dir: Path) -> Path:
    tag = "probe_release"
    with patch("qubx.cli.release._version_exists_on_pypi", return_value=False):
        create_released_pack(
            stg_info=StrategyInfo(name="probe", classes=[], config=StrategyConfig(strategy="probe_kit.ProbeStrategy")),
            git_info=ReleaseInfo(tag=tag, commit="none", user="test", time=datetime.now(), commited_files=[]),
            pyproject_root=str(strategy),
            output_dir=str(output_dir),
            config_file=str(strategy / "config.yml"),
        )
    return output_dir / f"{tag}.zip"


@contextmanager
def _builds_pinned_to(pin: str, tmp_path: Path):
    path = tmp_path / "other-build-constraints.txt"
    path.write_text(pin + "\n")

    @contextmanager
    def other_constraints(_pins: list[str]):
        yield str(path)

    with patch("qubx.cli.release._lock_build_constraints", other_constraints):
        yield


def test_compiled_dependency_is_built_against_the_locked_qubx(strategy: Path, tmp_path: Path):
    zip_path = _release(strategy, tmp_path / "out")

    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as z:
        assert any(n.startswith("wheels/probe_kit-0.1.0-") for n in z.namelist())
        lock = z.read("uv.lock").decode()
    assert f'name = "qubx"\nversion = "{LOCKED_QUBX}"' in lock


def test_bundle_built_against_another_qubx_fails_the_release(strategy: Path, tmp_path: Path):
    # - the probe is compiled for a newer Qubx than the one the strategy locks
    with _builds_pinned_to(f"qubx=={OTHER_QUBX}", tmp_path), pytest.raises(RuntimeError) as err:
        _release(strategy, tmp_path / "out")

    message = str(err.value)
    assert f"qubx {LOCKED_QUBX}" in message
    assert "probe_kit 0.1.0" in message
    assert "probe_kit.series_probe" in message and "size changed" in message
    assert not (tmp_path / "out" / "probe_release.zip").exists()
