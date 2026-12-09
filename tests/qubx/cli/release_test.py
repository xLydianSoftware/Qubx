import os
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import qubx.pandaz.ta as pta
from qubx.backtester.simulator import simulate
from qubx.cli.misc import PyClassInfo, find_pyproject_root
from qubx.cli.release import (
    ReleaseInfo,
    StrategyInfo,
    _build_strategy_wheel,
    _bundle_source_overrides,
    _check_compiled_imports,
    _compiled_modules,
    _find_uv_workspace_root,
    _find_workspace_member_for_package,
    _generate_release_pyproject,
    _get_plugin_deps,
    _lock_build_constraints,
    _lock_constraint_dependencies,
    _resolve_source_lockfile,
    create_released_pack,
)
from qubx.core.series import OHLCV
from qubx.data import CsvStorage
from qubx.utils.runner.configs import ExchangeConfig, LoggingConfig, ReleaseSourceConfig, StrategyConfig

# Add tests/strategies to the path
sys.path.append(str(Path(__file__).parent.parent.parent.parent / "tests" / "strategies" / "macd_crossover" / "src"))

from pytest import approx

from tests.strategies.macd_crossover.src.macd_crossover.indicators.macd import macd
from tests.strategies.macd_crossover.src.macd_crossover.models.macd_crossover import MacdCrossoverStrategy

N = lambda x, r=1e-4: approx(x, rel=r, nan_ok=True)

_CSV_STORAGE = "tests/data/storages/csv/"


class TestMacdCrossoverSimulation:
    def test_macd_indicator(self):
        r = CsvStorage(_CSV_STORAGE).get_reader("BINANCE.UM", "SWAP")

        ohlc = r.read("ETHUSDT", "ohlc(1h)", start="2023-06-01", stop="+30d").to_ohlc()  # type: ignore
        assert isinstance(ohlc, OHLCV)
        _macd = macd(ohlc.close).to_series().dropna()
        expected_macd = pta.macd(ohlc.close.pd()).dropna()
        assert N(_macd[-50:]) == expected_macd[-50:]

    def test_macd_crossover_simulation(self):
        ld = CsvStorage(_CSV_STORAGE)
        test0 = simulate(
            MacdCrossoverStrategy(),
            ld,
            capital=100_000,
            instruments=["BINANCE.UM:BTCUSDT"],
            commissions="vip0_usdt",
            start="2023-07-01",
            stop="2023-07-10",
            debug="INFO",
            n_jobs=1,
        )
        sim = test0[0]
        assert len(sim.executions_log) > 1


class TestCreateReleasedPack:
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def mock_git_info(self):
        """Create a mock ReleaseInfo object."""
        from datetime import datetime

        return ReleaseInfo(
            tag="R_MacdCrossoverStrategy_20240101000000",
            commit="abcdef1234567890",
            user="test_user",
            time=datetime.now(),
            commited_files=["tests/strategies/macd_crossover/src/macd_crossover/models/macd_crossover.py"],
        )

    @pytest.fixture
    def mock_strategy_info(self):
        """Create a mock PyClassInfo object for the MACD strategy."""
        # Get the actual path to the MACD strategy
        strategy_path = Path("tests/strategies/macd_crossover/src/macd_crossover/models/macd_crossover.py").absolute()
        return PyClassInfo(
            path=str(strategy_path),
            name="MacdCrossoverStrategy",
            docstring="MACD Crossover Strategy.",
            parameters={"timeframe": "1h", "leverage": 1.0, "fast_period": 12, "slow_period": 26, "signal_period": 9},
            is_strategy=True,
        )

    @pytest.fixture
    def mock_config_file(self):
        """Get the path to the MACD strategy config file."""
        return str(Path("tests/strategies/macd_crossover/config.yml").absolute())

    @pytest.fixture
    def mock_strategy_config(self, mock_strategy_info):
        """Create a mock StrategyConfig object."""
        from qubx.utils.runner.configs import LiveConfig

        # Create exchange config
        exchange_config = ExchangeConfig(connector="ccxt", universe=["BTCUSDT"])

        # Create logging config
        logging_config = LoggingConfig(logger="CsvFileLogsWriter", position_interval="10Sec", portfolio_interval="5Min")

        # Create live config
        live_config = LiveConfig(
            exchanges={"BINANCE.UM": exchange_config},
            logging=logging_config,
        )

        # Create strategy config
        return StrategyConfig(
            strategy=mock_strategy_info.name,
            parameters=mock_strategy_info.parameters,
            live=live_config,
        )

    def mock_create_zip_archive(self, output_dir, release_dir, tag):
        """Mock version of _create_zip_archive that doesn't remove the directory."""
        file_path = os.path.join(output_dir, tag)
        shutil.make_archive(file_path, "zip", release_dir)
        # Don't remove the release_dir so we can check its contents

    @patch("subprocess.run")
    @patch("qubx.cli.release._create_zip_archive")
    @patch("qubx.cli.release._build_strategy_wheel")
    @patch("qubx.cli.release._generate_lock_file")
    def test_create_released_pack_basic(
        self,
        mock_generate_lock,
        mock_build_wheel,
        mock_zip_archive,
        mock_subprocess,
        temp_dir,
        mock_git_info,
        mock_strategy_info,
        mock_strategy_config,
        mock_config_file,
    ):
        """Test basic functionality of create_released_pack."""
        # Mock subprocess (for _bundle_source_overrides)
        mock_subprocess.return_value = MagicMock(returncode=0)

        # Mock the zip archive creation to not delete the directory
        mock_zip_archive.side_effect = self.mock_create_zip_archive

        # Mock wheel build to return a fake wheel name
        mock_build_wheel.return_value = "macd_crossover-0.1.0-cp312-cp312-linux_x86_64.whl"

        # Mock lock file generation (no actual uv lock needed in test)
        mock_generate_lock.return_value = None

        # Get project root using the find_pyproject_root function
        project_root = find_pyproject_root(mock_strategy_info.path)

        # Create a StrategyInfo instance for testing
        strategy_info = StrategyInfo(
            name=mock_strategy_info.name, classes=[mock_strategy_info], config=mock_strategy_config
        )

        # Call the function
        create_released_pack(
            stg_info=strategy_info,
            git_info=mock_git_info,
            pyproject_root=project_root,
            output_dir=temp_dir,
            config_file=mock_config_file,
        )

        # Check that the zip file was created
        zip_path = os.path.join(temp_dir, mock_git_info.tag + ".zip")
        assert os.path.exists(zip_path), f"Zip file not created at {zip_path}"

        # Check that the release directory was created and not removed
        release_dir = os.path.join(temp_dir, mock_git_info.tag)
        assert os.path.exists(release_dir), f"Release directory not created at {release_dir}"

        # Check that the metadata file was created
        metadata_path = os.path.join(release_dir, f"{mock_strategy_info.name}.info")
        assert os.path.exists(metadata_path), f"Metadata file not created at {metadata_path}"

        # Check that the config file was created
        config_path = os.path.join(release_dir, "config.yml")
        assert os.path.exists(config_path), f"Config file not created at {config_path}"

        # Check that pyproject.toml was generated (not copied)
        pyproject_path = os.path.join(release_dir, "pyproject.toml")
        assert os.path.exists(pyproject_path), f"pyproject.toml not created at {pyproject_path}"

        # Verify the wheel build was called
        mock_build_wheel.assert_called_once()

    @patch("qubx.cli.release.process_git_repo")
    @patch("qubx.cli.release._create_zip_archive")
    @patch("subprocess.run")
    @patch("qubx.cli.release.release_strategy")
    def test_release_cli_command(
        self, mock_release_strategy, mock_subprocess, mock_zip_archive, mock_process_git, temp_dir
    ):
        """Test the full flow of the release command using CliRunner."""
        # Setup mocks
        mock_subprocess.return_value = MagicMock(returncode=0)
        mock_zip_archive.side_effect = self.mock_create_zip_archive

        # Mock the git repo processing to avoid actual git operations
        from datetime import datetime

        mock_git_info = ReleaseInfo(
            tag="R_MacdCrossoverStrategy_20240101000000",
            commit="abcdef1234567890",
            user="test_user",
            time=datetime.now(),
            commited_files=["tests/strategies/macd_crossover/models/macd_crossover.py"],
        )
        mock_process_git.return_value = mock_git_info

        # Create a runner
        from qubx.cli.commands import release as release_command

        runner = CliRunner()

        # Create a temporary directory for the output
        output_dir = os.path.join(temp_dir, "releases")
        os.makedirs(output_dir, exist_ok=True)

        # Run the command
        with patch("qubx.cli.release.makedirs", return_value=os.path.join(temp_dir, mock_git_info.tag)):
            result = runner.invoke(
                release_command,
                [
                    "--config",
                    "tests/strategies/macd_crossover/config.yml",
                    "--output-dir",
                    output_dir,
                    "--tag",
                    "test",
                    "--message",
                    "Test release",
                    "tests/strategies",
                ],
            )

        # Check that the command executed successfully
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Verify that release_strategy was called with the correct arguments
        mock_release_strategy.assert_called_once()
        args, kwargs = mock_release_strategy.call_args

        # Check the keyword arguments passed to release_strategy
        assert kwargs.get("directory").endswith("tests" + os.sep + "strategies"), "Directory not passed correctly"
        assert kwargs.get("tag") == "test", "Tag not passed correctly"
        assert kwargs.get("message") == "Test release", "Message not passed correctly"
        assert kwargs.get("output_dir") == output_dir, "Output directory not passed correctly"
        assert kwargs.get("commit") is False, "Commit flag not passed correctly"


class TestBundleSourceOverrides:
    """Verify [tool.uv.sources] git source bundling — including monorepo `subdirectory`.

    `uv build` refuses to run inside uv's own cache dir (where a cache-hit git
    checkout lives), so the git-source path must build from a fresh temp copy
    of the checkout rather than the checkout itself (see issue #398 follow-up).
    """

    def _make_pyproject(self, *, subdirectory: str | None = None) -> dict:
        source: dict = {
            "git": "https://github.com/example/monorepo.git",
            "tag": "pkg/v0.2.0",
        }
        if subdirectory is not None:
            source["subdirectory"] = subdirectory
        return {"tool": {"uv": {"sources": {"sample-pkg": source}}}}

    @staticmethod
    def _build_tmp_root(cwd: str) -> Path:
        """Walk up from the build cwd to the `qubx-release-build-*` temp root."""
        for parent in Path(cwd).parents:
            if parent.name.startswith("qubx-release-build-"):
                return parent
        raise AssertionError(f"cwd {cwd!r} was not built under a qubx-release-build- temp dir")

    @patch("qubx.cli.release._find_uv_git_checkout")
    @patch("subprocess.run")
    def test_git_source_with_subdirectory_builds_from_subdir(self, mock_run, mock_find_checkout, tmp_path):
        """Git source with `subdirectory` must run `uv build` from a temp copy's <subdirectory>."""
        checkout_root = tmp_path / "cache" / "deadbeef"
        (checkout_root / "qubx-xdata").mkdir(parents=True)
        (checkout_root / "qubx-xdata" / "pyproject.toml").write_text('[project]\nname = "sample-pkg"\n')
        mock_find_checkout.return_value = str(checkout_root)

        # The temp copy is cleaned up in a `finally` before _bundle_source_overrides
        # returns, so inspect it from inside the mocked build call itself.
        seen: dict = {}

        def fake_run(cmd, cwd=None, **kwargs):
            seen["cwd"] = cwd
            seen["pyproject_copied"] = os.path.isfile(os.path.join(cwd, "pyproject.toml"))
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _bundle_source_overrides(
            pyproject_data=self._make_pyproject(subdirectory="qubx-xdata"),
            pyproject_root=str(tmp_path),
            release_dir=str(release_dir),
            required_packages={"sample-pkg"},
            lock_versions={"sample_pkg": "0.2.0"},
            git_commits={"sample_pkg": "deadbeefcafebabe"},
        )

        assert mock_run.called, "uv build should be invoked for the git source"

        # Must NOT build from the original uv-cache checkout path.
        assert seen["cwd"] != str(checkout_root / "qubx-xdata")
        assert seen["cwd"].endswith(os.sep + "qubx-xdata")

        # Temp copy must actually contain the subdir's contents (a real copy,
        # not just a matching path).
        assert seen["pyproject_copied"] is True

    @patch("qubx.cli.release._find_uv_git_checkout")
    @patch("subprocess.run")
    def test_git_source_without_subdirectory_builds_from_root_copy(self, mock_run, mock_find_checkout, tmp_path):
        """Without `subdirectory`, `uv build` must run from a temp copy of the checkout root."""
        checkout_root = tmp_path / "cache" / "deadbeef"
        checkout_root.mkdir(parents=True)
        (checkout_root / "pyproject.toml").write_text('[project]\nname = "sample-pkg"\n')
        mock_find_checkout.return_value = str(checkout_root)

        seen: dict = {}

        def fake_run(cmd, cwd=None, **kwargs):
            seen["cwd"] = cwd
            seen["pyproject_copied"] = os.path.isfile(os.path.join(cwd, "pyproject.toml"))
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _bundle_source_overrides(
            pyproject_data=self._make_pyproject(subdirectory=None),
            pyproject_root=str(tmp_path),
            release_dir=str(release_dir),
            required_packages={"sample-pkg"},
            lock_versions={"sample_pkg": "0.2.0"},
            git_commits={"sample_pkg": "deadbeefcafebabe"},
        )

        assert seen["cwd"] != str(checkout_root)
        assert seen["pyproject_copied"] is True

    @patch("qubx.cli.release._find_uv_git_checkout")
    @patch("subprocess.run")
    def test_git_source_build_copies_git_metadata_and_cleans_up(self, mock_run, mock_find_checkout, tmp_path):
        """`.git` must be copied (hatch-vcs-style build backends need it), and the temp
        copy must be removed again once the build finishes."""
        checkout_root = tmp_path / "cache" / "deadbeef"
        checkout_root.mkdir(parents=True)
        (checkout_root / "pyproject.toml").write_text('[project]\nname = "sample-pkg"\n')
        (checkout_root / ".git").mkdir()
        (checkout_root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        mock_find_checkout.return_value = str(checkout_root)

        # copytree runs for real (only subprocess.run for the build itself is
        # mocked) — capture whether .git made it into the copy at the moment
        # `uv build` would have run, before the try/finally cleans it up.
        seen_git_dir_present = {}

        def fake_run(cmd, cwd=None, **kwargs):
            seen_git_dir_present["value"] = os.path.isdir(os.path.join(cwd, ".git"))
            seen_git_dir_present["head"] = os.path.isfile(os.path.join(cwd, ".git", "HEAD"))
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _bundle_source_overrides(
            pyproject_data=self._make_pyproject(subdirectory=None),
            pyproject_root=str(tmp_path),
            release_dir=str(release_dir),
            required_packages={"sample-pkg"},
            lock_versions={"sample_pkg": "0.2.0"},
            git_commits={"sample_pkg": "deadbeefcafebabe"},
        )

        assert seen_git_dir_present.get("value") is True, ".git must be present in the temp build copy"
        assert seen_git_dir_present.get("head") is True

        # The source checkout itself must be untouched.
        assert os.path.isdir(checkout_root / ".git")

        # The temp build root must be cleaned up (try/finally) after the call
        # returns.
        kwargs = mock_run.call_args.kwargs
        build_tmp_root = self._build_tmp_root(kwargs["cwd"])
        assert not build_tmp_root.exists(), f"{build_tmp_root} should have been removed after the build"

    @patch("qubx.cli.release._find_uv_git_checkout")
    @patch("subprocess.run")
    def test_git_source_build_failure_still_cleans_up_temp_copy(self, mock_run, mock_find_checkout, tmp_path):
        """A failed build stops the release and must not leak the temp copy."""
        import subprocess as subprocess_mod

        checkout_root = tmp_path / "cache" / "deadbeef"
        checkout_root.mkdir(parents=True)
        (checkout_root / "pyproject.toml").write_text('[project]\nname = "sample-pkg"\n')
        mock_find_checkout.return_value = str(checkout_root)
        mock_run.side_effect = subprocess_mod.CalledProcessError(1, "uv build", stderr="boom")

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        with pytest.raises(RuntimeError, match="Failed to build wheel for sample-pkg:\nboom"):
            _bundle_source_overrides(
                pyproject_data=self._make_pyproject(subdirectory=None),
                pyproject_root=str(tmp_path),
                release_dir=str(release_dir),
                required_packages={"sample-pkg"},
                lock_versions={"sample_pkg": "0.2.0"},
                git_commits={"sample_pkg": "deadbeefcafebabe"},
            )

        kwargs = mock_run.call_args.kwargs
        build_tmp_root = self._build_tmp_root(kwargs["cwd"])
        assert not build_tmp_root.exists()


class TestReleaseSourceConfigSubdirectory:
    """Tests for the optional `subdirectory` field on ``ReleaseSourceConfig``.

    The field lets monorepo / uv-workspace source repos point ``qubx release
    --from-sources`` at the workspace member that owns the strategy's
    pyproject.toml.
    """

    def test_subdirectory_optional_defaults_to_none(self):
        """Existing single-package configs (no subdirectory) parse unchanged."""
        cfg = ReleaseSourceConfig(repo="xLydianSoftware/foo", ref="main")
        assert cfg.subdirectory is None

    def test_subdirectory_accepts_relative_path(self):
        """Relative subpath is preserved verbatim after normalisation."""
        cfg = ReleaseSourceConfig(
            repo="xLydianSoftware/exchanges",
            ref="main",
            subdirectory="e2e-driver",
        )
        assert cfg.subdirectory == "e2e-driver"

    def test_subdirectory_accepts_nested_relative_path(self):
        cfg = ReleaseSourceConfig(
            repo="xLydianSoftware/exchanges",
            ref="main",
            subdirectory="packages/strategy",
        )
        # normpath uses os.sep; on POSIX this is "/", which is what we expect.
        assert cfg.subdirectory == os.path.normpath("packages/strategy")

    def test_subdirectory_normalises_trailing_slash(self):
        """`e2e-driver/` should be stored as `e2e-driver` via normpath."""
        cfg = ReleaseSourceConfig(
            repo="xLydianSoftware/exchanges",
            ref="main",
            subdirectory="e2e-driver/",
        )
        assert cfg.subdirectory == "e2e-driver"

    def test_subdirectory_rejects_absolute_path(self):
        with pytest.raises(ValueError, match="relative"):
            ReleaseSourceConfig(
                repo="xLydianSoftware/exchanges",
                ref="main",
                subdirectory="/abs/path",
            )

    def test_subdirectory_rejects_dotdot_escape(self):
        with pytest.raises(ValueError, match=r"\.\."):
            ReleaseSourceConfig(
                repo="xLydianSoftware/exchanges",
                ref="main",
                subdirectory="../escape",
            )

    def test_subdirectory_rejects_nested_dotdot_escape(self):
        with pytest.raises(ValueError, match=r"\.\."):
            ReleaseSourceConfig(
                repo="xLydianSoftware/exchanges",
                ref="main",
                subdirectory="ok/../../escape",
            )


class TestWorkspaceHelpers:
    """Tests for `_find_uv_workspace_root` and `_find_workspace_member_for_package`."""

    @staticmethod
    def _write_workspace_root(tmp_path: Path, members: list[str]) -> None:
        members_repr = ", ".join(f'"{m}"' for m in members)
        (tmp_path / "pyproject.toml").write_text(
            f'[project]\nname = "ws-root"\nversion = "0.0.0"\n\n[tool.uv.workspace]\nmembers = [{members_repr}]\n'
        )

    @staticmethod
    def _write_member(member_dir: Path, project_name: str) -> None:
        member_dir.mkdir(parents=True, exist_ok=True)
        (member_dir / "pyproject.toml").write_text(f'[project]\nname = "{project_name}"\nversion = "0.1.0"\n')

    def test_find_uv_workspace_root_walks_up_from_member(self, tmp_path: Path):
        self._write_workspace_root(tmp_path, ["pkg-a"])
        member = tmp_path / "pkg-a"
        self._write_member(member, "pkg-a")

        # Walk up from the member directory
        result = _find_uv_workspace_root(str(member))
        assert result == str(tmp_path.resolve())

    def test_find_uv_workspace_root_walks_up_from_nested_subdir(self, tmp_path: Path):
        self._write_workspace_root(tmp_path, ["pkg-a"])
        member = tmp_path / "pkg-a"
        self._write_member(member, "pkg-a")
        nested = member / "src" / "pkg_a"
        nested.mkdir(parents=True)

        result = _find_uv_workspace_root(str(nested))
        assert result == str(tmp_path.resolve())

    def test_find_uv_workspace_root_returns_none_when_no_workspace(self, tmp_path: Path):
        # A bare pyproject.toml without [tool.uv.workspace] should not match.
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "standalone"\nversion = "0.1.0"\n')
        sub = tmp_path / "src"
        sub.mkdir()
        result = _find_uv_workspace_root(str(sub))
        assert result is None

    def test_find_workspace_member_resolves_by_exact_name(self, tmp_path: Path):
        self._write_workspace_root(tmp_path, ["pkg-a"])
        member = tmp_path / "pkg-a"
        self._write_member(member, "pkg-a")

        result = _find_workspace_member_for_package(str(tmp_path), "pkg-a")
        assert result == str(member.resolve())

    def test_find_workspace_member_handles_underscore_normalisation(self, tmp_path: Path):
        self._write_workspace_root(tmp_path, ["pkg-a"])
        member = tmp_path / "pkg-a"
        self._write_member(member, "pkg-a")

        # Search with underscored name should still resolve
        result = _find_workspace_member_for_package(str(tmp_path), "pkg_a")
        assert result == str(member.resolve())

    def test_find_workspace_member_returns_none_for_unknown_package(self, tmp_path: Path):
        self._write_workspace_root(tmp_path, ["pkg-a"])
        self._write_member(tmp_path / "pkg-a", "pkg-a")

        result = _find_workspace_member_for_package(str(tmp_path), "missing-pkg")
        assert result is None

    def test_find_workspace_member_handles_glob_patterns(self, tmp_path: Path):
        self._write_workspace_root(tmp_path, ["pkgs/*"])
        member = tmp_path / "pkgs" / "sub"
        self._write_member(member, "sub")

        result = _find_workspace_member_for_package(str(tmp_path), "sub")
        assert result == str(member.resolve())

    def test_find_workspace_member_returns_none_when_no_members_listed(self, tmp_path: Path):
        # workspace section but empty members list
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws-root"\nversion = "0.0.0"\n\n[tool.uv.workspace]\nmembers = []\n'
        )
        result = _find_workspace_member_for_package(str(tmp_path), "anything")
        assert result is None


class TestBundleSourceOverridesWorkspace:
    """Verify [tool.uv.sources] `workspace = true` bundling."""

    @patch("qubx.cli.release._version_exists_on_pypi", return_value=False)
    @patch("subprocess.run")
    def test_workspace_source_builds_from_member_dir(self, mock_run, _mock_pypi, tmp_path: Path):
        # Set up a workspace with a member that owns the package being bundled.
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws-root"\nversion = "0.0.0"\n\n[tool.uv.workspace]\nmembers = ["pkg-a", "consumer"]\n'
        )

        member_dir = tmp_path / "pkg-a"
        member_dir.mkdir()
        (member_dir / "pyproject.toml").write_text('[project]\nname = "pkg-a"\nversion = "0.2.0"\n')

        # Consumer is the strategy's own pyproject (the pyproject_root passed to
        # _bundle_source_overrides). It declares pkg-a as a workspace source.
        consumer_dir = tmp_path / "consumer"
        consumer_dir.mkdir()
        (consumer_dir / "pyproject.toml").write_text('[project]\nname = "consumer"\nversion = "0.1.0"\n')

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        bundled = _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"pkg-a": {"workspace": True}}}}},
            pyproject_root=str(consumer_dir),
            release_dir=str(release_dir),
            required_packages={"pkg-a"},
            lock_versions={"pkg_a": "0.2.0"},
            git_commits={},
        )

        assert bundled == ["pkg-a"]
        assert mock_run.called
        kwargs = mock_run.call_args.kwargs
        assert kwargs["cwd"] == str(member_dir.resolve())
        # uv build invoked with wheel + out-dir
        args = mock_run.call_args.args[0]
        assert args[:4] == ["uv", "build", "--wheel", "."]

    @patch("qubx.cli.release._version_exists_on_pypi", return_value=False)
    @patch("subprocess.run")
    def test_workspace_source_skips_when_no_workspace_root(self, mock_run, _mock_pypi, tmp_path: Path):
        # A consumer with no surrounding workspace root.
        consumer_dir = tmp_path / "consumer"
        consumer_dir.mkdir()
        (consumer_dir / "pyproject.toml").write_text('[project]\nname = "consumer"\nversion = "0.1.0"\n')

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        bundled = _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"pkg-a": {"workspace": True}}}}},
            pyproject_root=str(consumer_dir),
            release_dir=str(release_dir),
            required_packages={"pkg-a"},
            lock_versions={"pkg_a": "0.2.0"},
            git_commits={},
        )

        assert bundled == []
        assert not mock_run.called

    @patch("qubx.cli.release._version_exists_on_pypi", return_value=True)
    @patch("subprocess.run")
    def test_workspace_source_skips_when_version_on_public_pypi(self, mock_run, _mock_pypi, tmp_path: Path):
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws-root"\nversion = "0.0.0"\n\n[tool.uv.workspace]\nmembers = ["pkg-a", "consumer"]\n'
        )
        member_dir = tmp_path / "pkg-a"
        member_dir.mkdir()
        (member_dir / "pyproject.toml").write_text('[project]\nname = "pkg-a"\nversion = "0.2.0"\n')
        consumer_dir = tmp_path / "consumer"
        consumer_dir.mkdir()
        (consumer_dir / "pyproject.toml").write_text('[project]\nname = "consumer"\nversion = "0.1.0"\n')

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        bundled = _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"pkg-a": {"workspace": True}}}}},
            pyproject_root=str(consumer_dir),
            release_dir=str(release_dir),
            required_packages={"pkg-a"},
            lock_versions={"pkg_a": "0.2.0"},
            git_commits={},
        )

        # Found on PyPI → resolved from registry, not bundled.
        assert bundled == []
        assert not mock_run.called


class TestResolveSourceLockfile:
    """Tests for `_resolve_source_lockfile` workspace-aware lockfile resolution."""

    def test_single_package_uses_member_local_lock(self, tmp_path: Path):
        # Single-package project: uv.lock at pyproject_root, no workspace.
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "single-pkg"\nversion = "0.1.0"\n')
        member_lock = tmp_path / "uv.lock"
        member_lock.write_text("# placeholder\n")

        result = _resolve_source_lockfile(str(tmp_path))
        assert result == str(member_lock)

    def test_workspace_member_uses_workspace_root_lock(self, tmp_path: Path):
        # Workspace root has uv.lock; member dir does NOT.
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws-root"\nversion = "0.0.0"\n\n[tool.uv.workspace]\nmembers = ["pkg-a"]\n'
        )
        ws_lock = tmp_path / "uv.lock"
        ws_lock.write_text("# placeholder\n")

        member_dir = tmp_path / "pkg-a"
        member_dir.mkdir()
        (member_dir / "pyproject.toml").write_text('[project]\nname = "pkg-a"\nversion = "0.1.0"\n')

        result = _resolve_source_lockfile(str(member_dir))
        # Should pick the workspace-root lock, not the missing member lock.
        assert result == str(ws_lock)
        assert not (member_dir / "uv.lock").exists()

    def test_workspace_member_falls_through_to_generate_then_finds_workspace_lock(self, tmp_path: Path):
        # Both locks missing initially. `uv lock` invocation is mocked to
        # simulate uv writing the lock at the workspace root (typical
        # behaviour for a workspace member).
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws-root"\nversion = "0.0.0"\n\n[tool.uv.workspace]\nmembers = ["pkg-a"]\n'
        )

        member_dir = tmp_path / "pkg-a"
        member_dir.mkdir()
        (member_dir / "pyproject.toml").write_text('[project]\nname = "pkg-a"\nversion = "0.1.0"\n')

        ws_lock = tmp_path / "uv.lock"

        def fake_generate(pyproject_root: str) -> None:
            # Simulate `uv lock` running from the member: writes lock at the
            # workspace root, not the member dir.
            ws_lock.write_text("# placeholder\n")

        with patch("qubx.cli.release._generate_lock_file", side_effect=fake_generate) as mock_gen:
            result = _resolve_source_lockfile(str(member_dir))

        assert mock_gen.called
        # Resolution should still land on the workspace-root lock after generation.
        assert result == str(ws_lock)
        assert not (member_dir / "uv.lock").exists()

    def test_single_package_missing_lock_generates_and_returns_member_lock(self, tmp_path: Path):
        # No workspace. Initial lock missing → generate writes member-local lock.
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "single-pkg"\nversion = "0.1.0"\n')
        member_lock = tmp_path / "uv.lock"

        def fake_generate(pyproject_root: str) -> None:
            member_lock.write_text("# placeholder\n")

        with patch("qubx.cli.release._generate_lock_file", side_effect=fake_generate) as mock_gen:
            result = _resolve_source_lockfile(str(tmp_path))

        assert mock_gen.called
        assert result == str(member_lock)


class TestLockConstraintDependencies:
    """Tests for `_lock_constraint_dependencies` (issue #398).

    Covers the registry-only rule (issue #398 follow-up): git/editable/path
    sources are pinned by ref or bundled wheel already, and an `==` constraint
    for them is unsatisfiable since uv can only satisfy `==` from an index.
    """

    def test_single_version_registry_packages_become_constraints(self, tmp_path: Path):
        lock_path = tmp_path / "uv.lock"
        lock_path.write_text(
            "\n".join(
                [
                    "[[package]]",
                    'name = "foo"',
                    'version = "1.2.3"',
                    'source = { registry = "https://pypi.org/simple" }',
                    "",
                    "[[package]]",
                    'name = "bar"',
                    'version = "0.5.0"',
                    'source = { registry = "https://pypi.org/simple" }',
                    "",
                    # "baz" appears with two versions (e.g. a platform-forked
                    # resolution) — must be skipped entirely.
                    "[[package]]",
                    'name = "baz"',
                    'version = "1.0.0"',
                    'source = { registry = "https://pypi.org/simple" }',
                    "",
                    "[[package]]",
                    'name = "baz"',
                    'version = "2.0.0"',
                    'source = { registry = "https://pypi.org/simple" }',
                ]
            )
        )

        result = _lock_constraint_dependencies(str(lock_path))

        assert result == ["bar==0.5.0", "foo==1.2.3"]

    def test_git_sourced_package_excluded(self, tmp_path: Path):
        """A git-sourced dep (e.g. quantkit pinned by tag) must not get an == constraint."""
        lock_path = tmp_path / "uv.lock"
        lock_path.write_text(
            "\n".join(
                [
                    "[[package]]",
                    'name = "foo"',
                    'version = "1.2.3"',
                    'source = { registry = "https://pypi.org/simple" }',
                    "",
                    "[[package]]",
                    'name = "quantkit"',
                    'version = "4.1.1"',
                    'source = { git = "https://github.com/example/quantkit?tag=v4.1.1#deadbeef" }',
                ]
            )
        )

        result = _lock_constraint_dependencies(str(lock_path))

        assert result == ["foo==1.2.3"]

    def test_editable_sourced_package_excluded(self, tmp_path: Path):
        """An editable/local dep (e.g. the strategy package itself) must not get an == constraint."""
        lock_path = tmp_path / "uv.lock"
        lock_path.write_text(
            "\n".join(
                [
                    "[[package]]",
                    'name = "foo"',
                    'version = "1.2.3"',
                    'source = { registry = "https://pypi.org/simple" }',
                    "",
                    "[[package]]",
                    'name = "factors"',
                    'version = "0.1.0"',
                    'source = { editable = "." }',
                ]
            )
        )

        result = _lock_constraint_dependencies(str(lock_path))

        assert result == ["foo==1.2.3"]

    def test_missing_lock_file_returns_empty_list(self, tmp_path: Path):
        missing_path = tmp_path / "does-not-exist" / "uv.lock"
        assert _lock_constraint_dependencies(str(missing_path)) == []


class TestGenerateReleasePyprojectConstraints:
    """Tests for `constraint_dependencies` wiring in `_generate_release_pyproject` (issue #398)."""

    def test_constraint_dependencies_written_to_pyproject(self, tmp_path: Path):
        import toml

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _generate_release_pyproject(
            release_dir=str(release_dir),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["quantkit>=1.3.0"],
            constraint_dependencies=["foo==1.2.3"],
        )

        with open(release_dir / "pyproject.toml") as f:
            data = toml.load(f)

        assert data["tool"]["uv"]["constraint-dependencies"] == ["foo==1.2.3"]

    def test_no_constraint_dependencies_key_absent(self, tmp_path: Path):
        import toml

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _generate_release_pyproject(
            release_dir=str(release_dir),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["quantkit>=1.3.0"],
            constraint_dependencies=None,
        )

        with open(release_dir / "pyproject.toml") as f:
            data = toml.load(f)

        assert "constraint-dependencies" not in data["tool"]["uv"]

    def test_empty_constraint_dependencies_key_absent(self, tmp_path: Path):
        import toml

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _generate_release_pyproject(
            release_dir=str(release_dir),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["quantkit>=1.3.0"],
            constraint_dependencies=[],
        )

        with open(release_dir / "pyproject.toml") as f:
            data = toml.load(f)

        assert "constraint-dependencies" not in data["tool"]["uv"]


class TestPluginDepsWithExtras:
    """A plugin listed with extras (`qubx-xdata[lake]`) keeps them in the release (PL-88)."""

    @staticmethod
    def _config(*modules: str):
        from types import SimpleNamespace

        return SimpleNamespace(plugins=SimpleNamespace(modules=list(modules)))

    def test_optional_dep_with_extras_is_found(self):
        pyproject = {"project": {"optional-dependencies": {"integration": ["qubx-xdata[lake]>=0.19.0"]}}}
        deps = _get_plugin_deps(self._config("qubx_xdata"), pyproject, {"qubx_xdata": "0.19.0"})
        assert deps == ["qubx-xdata[lake]>=0.19.0"]

    @pytest.mark.parametrize("spec", ["qubx-xdata ~= 0.19", "qubx_xdata!=0.18.0", "Qubx-XData"])
    def test_optional_dep_any_operator_or_spelling_is_found(self, spec: str):
        pyproject = {"project": {"optional-dependencies": {"x": [spec]}}}
        assert _get_plugin_deps(self._config("qubx_xdata"), pyproject, {}) == [spec]

    def test_extras_survive_a_pinned_dep_of_the_same_package(self, tmp_path: Path):
        import toml

        _generate_release_pyproject(
            release_dir=str(tmp_path),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["qubx-xdata==0.19.0"],
            plugin_deps=["qubx-xdata[lake]>=0.19.0"],
        )
        deps = toml.load(tmp_path / "pyproject.toml")["project"]["dependencies"]
        assert "qubx-xdata[lake]>=0.19.0" in deps

    def test_plugin_dep_already_listed_is_not_repeated(self, tmp_path: Path):
        import toml

        _generate_release_pyproject(
            release_dir=str(tmp_path),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["qubx-xdata==0.19.0"],
            plugin_deps=["qubx_xdata>=0.14.0"],
        )
        deps = toml.load(tmp_path / "pyproject.toml")["project"]["dependencies"]
        assert deps == ["qubx-xdata==0.19.0"]


class TestGenerateReleasePyprojectDeployTarget:
    """The wrapper only ever runs inside the deploy image (python:3.12-slim, linux/amd64).

    `uv lock` must resolve for exactly that target, not universally — otherwise
    it fails (or silently drops) on Python versions/platforms the cp312-linux
    bundled wheels were never built for.
    """

    def test_requires_python_pinned_to_deploy_image_version(self, tmp_path: Path):
        import toml

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _generate_release_pyproject(
            release_dir=str(release_dir),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["quantkit>=1.3.0"],
        )

        with open(release_dir / "pyproject.toml") as f:
            data = toml.load(f)

        assert data["project"]["requires-python"] == "==3.12.*"

    def test_environments_scoped_to_linux_x86_64(self, tmp_path: Path):
        import toml

        release_dir = tmp_path / "release"
        release_dir.mkdir()

        _generate_release_pyproject(
            release_dir=str(release_dir),
            strategy_wheel_name=None,
            has_strategy_code=False,
            external_deps=["quantkit>=1.3.0"],
        )

        with open(release_dir / "pyproject.toml") as f:
            data = toml.load(f)

        assert data["tool"]["uv"]["environments"] == ["sys_platform == 'linux' and platform_machine == 'x86_64'"]


def _uv_build_calls(mock_run: MagicMock) -> list[list[str]]:
    return [c.args[0] for c in mock_run.call_args_list if c.args and c.args[0][:2] == ["uv", "build"]]


def _constraint_of(cmd: list[str]) -> str | None:
    return cmd[cmd.index("--build-constraint") + 1] if "--build-constraint" in cmd else None


class TestBuildConstraints:
    """Every `uv build` of a release takes the strategy's lock pins as build constraints."""

    @patch("subprocess.run")
    def test_strategy_wheel_build_takes_the_constraints(self, mock_run, tmp_path: Path):
        def fake_run(cmd, cwd=None, **kwargs):
            out = cmd[cmd.index("--out-dir") + 1]
            Path(out, "stg-0.1.0-py3-none-any.whl").write_text("")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        _build_strategy_wheel(str(tmp_path), str(tmp_path / "release"), "/c/build-constraints.txt")
        assert _constraint_of(_uv_build_calls(mock_run)[0]) == "/c/build-constraints.txt"

    @patch("qubx.cli.release._version_exists_on_pypi", return_value=False)
    @patch("subprocess.run")
    def test_path_source_build_takes_the_constraints(self, mock_run, _pypi, tmp_path: Path):
        (tmp_path / "kit").mkdir()
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"kit": {"path": "kit"}}}}},
            pyproject_root=str(tmp_path),
            release_dir=str(tmp_path / "release"),
            required_packages={"kit"},
            lock_versions={"kit": "0.1.0"},
            build_constraints="/c/build-constraints.txt",
        )
        assert _constraint_of(_uv_build_calls(mock_run)[0]) == "/c/build-constraints.txt"

    @patch("qubx.cli.release._find_uv_git_checkout")
    @patch("subprocess.run")
    def test_git_source_build_takes_the_constraints(self, mock_run, mock_checkout, tmp_path: Path):
        checkout = tmp_path / "cache" / "deadbee"
        checkout.mkdir(parents=True)
        (checkout / "pyproject.toml").write_text('[project]\nname = "kit"\n')
        mock_checkout.return_value = str(checkout)
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"kit": {"git": "https://github.com/example/kit.git"}}}}},
            pyproject_root=str(tmp_path),
            release_dir=str(tmp_path / "release"),
            required_packages={"kit"},
            lock_versions={"kit": "0.1.0"},
            git_commits={"kit": "deadbeefcafe"},
            build_constraints="/c/build-constraints.txt",
        )
        assert _constraint_of(_uv_build_calls(mock_run)[0]) == "/c/build-constraints.txt"

    @patch("qubx.cli.release._version_exists_on_pypi", return_value=False)
    @patch("subprocess.run")
    def test_workspace_member_build_takes_the_constraints(self, mock_run, _pypi, tmp_path: Path):
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws"\nversion = "0"\n\n[tool.uv.workspace]\nmembers = ["kit", "stg"]\n'
        )
        for member in ("kit", "stg"):
            (tmp_path / member).mkdir()
            (tmp_path / member / "pyproject.toml").write_text(f'[project]\nname = "{member}"\nversion = "0.1.0"\n')
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"kit": {"workspace": True}}}}},
            pyproject_root=str(tmp_path / "stg"),
            release_dir=str(tmp_path / "release"),
            required_packages={"kit"},
            lock_versions={"kit": "0.1.0"},
            build_constraints="/c/build-constraints.txt",
        )
        assert _constraint_of(_uv_build_calls(mock_run)[0]) == "/c/build-constraints.txt"

    @patch("qubx.cli.release._version_exists_on_pypi", return_value=False)
    @patch("subprocess.run")
    def test_no_constraints_builds_as_before(self, mock_run, _pypi, tmp_path: Path):
        (tmp_path / "kit").mkdir()
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        _bundle_source_overrides(
            pyproject_data={"tool": {"uv": {"sources": {"kit": {"path": "kit"}}}}},
            pyproject_root=str(tmp_path),
            release_dir=str(tmp_path / "release"),
            required_packages={"kit"},
            lock_versions={"kit": "0.1.0"},
        )
        assert _uv_build_calls(mock_run)[0] == ["uv", "build", "--wheel", ".", "--out-dir", mock.ANY]

    @pytest.mark.parametrize("source", [{"path": "kit"}, {"workspace": True}])
    @patch("qubx.cli.release._version_exists_on_pypi", return_value=False)
    @patch("subprocess.run")
    def test_failed_dependency_build_stops_the_release(self, mock_run, _pypi, source: dict, tmp_path: Path):
        import subprocess as subprocess_mod

        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "ws"\nversion = "0"\n\n[tool.uv.workspace]\nmembers = ["kit", "stg"]\n'
        )
        for member in ("kit", "stg"):
            (tmp_path / member).mkdir()
            (tmp_path / member / "pyproject.toml").write_text(f'[project]\nname = "{member}"\nversion = "0.1.0"\n')
        mock_run.side_effect = subprocess_mod.CalledProcessError(
            1, "uv build", stderr="No solution found when resolving build dependencies"
        )
        root = tmp_path if "path" in source else tmp_path / "stg"

        with pytest.raises(RuntimeError, match="Failed to build wheel for kit:\nNo solution found"):
            _bundle_source_overrides(
                pyproject_data={"tool": {"uv": {"sources": {"kit": source}}}},
                pyproject_root=str(root),
                release_dir=str(tmp_path / "release"),
                required_packages={"kit"},
                lock_versions={"kit": "0.1.0"},
                build_constraints="/c/build-constraints.txt",
            )

    def test_constraints_file_holds_the_pins_and_is_removed(self):
        with _lock_build_constraints(["numpy==2.4.4", "qubx==5.8.0"]) as path:
            assert path is not None
            assert Path(path).read_text().split() == ["numpy==2.4.4", "qubx==5.8.0"]
        assert not os.path.exists(path)

    def test_no_pins_means_no_constraints_file(self):
        with _lock_build_constraints([]) as path:
            assert path is None


class TestCreateReleasedPackLockPins:
    """`create_released_pack` hands the lock's pins to every build and checks compiled wheels import."""

    def _project(self, tmp_path: Path, lock: str | None) -> Path:
        root = tmp_path / "stg"
        root.mkdir()
        (root / "pyproject.toml").write_text(
            '[project]\nname = "stg"\nversion = "0.1.0"\ndependencies = ["qubx", "kit"]\n\n'
            '[tool.uv.sources]\nkit = { path = "../kit" }\n'
        )
        if lock is not None:
            (root / "uv.lock").write_text(lock)
        (root / "config.yml").write_text("strategy: stg.Strategy\n")
        return root

    def _run(self, root: Path, tmp_path: Path) -> dict:
        seen: dict = {}

        def build_strategy(pyproject_root, release_dir, build_constraints=None):
            seen["strategy"] = Path(build_constraints).read_text() if build_constraints else None
            return "stg-0.1.0-py3-none-any.whl"

        def bundle(*args, **kwargs):
            constraints = args[6] if len(args) > 6 else kwargs.get("build_constraints")
            seen["bundle"] = Path(constraints).read_text() if constraints else None
            return []

        stg = StrategyInfo(
            name="stg",
            classes=[
                PyClassInfo(path=str(root / "stg.py"), name="Strategy", docstring="", parameters={}, is_strategy=True)
            ],
            config=StrategyConfig(strategy="stg.Strategy"),
        )
        git_info = ReleaseInfo(tag="stg_release", commit="none", user="u", time=datetime.now(), commited_files=[])
        with (
            patch("qubx.cli.release._build_strategy_wheel", side_effect=build_strategy),
            patch("qubx.cli.release._bundle_source_overrides", side_effect=bundle),
            patch("qubx.cli.release._generate_lock_file"),
            patch("qubx.cli.release._check_compiled_imports") as check,
            patch("qubx.cli.release._create_zip_archive"),
        ):
            create_released_pack(
                stg_info=stg,
                git_info=git_info,
                pyproject_root=str(root),
                output_dir=str(tmp_path / "out"),
                config_file=str(root / "config.yml"),
            )
        seen["checked"] = check.call_args_list
        return seen

    def test_builds_take_the_lock_pins_and_compiled_wheels_are_checked(self, tmp_path: Path):
        lock = (
            '[[package]]\nname = "qubx"\nversion = "5.8.0"\nsource = { registry = "https://pypi.org/simple" }\n\n'
            '[[package]]\nname = "numpy"\nversion = "2.4.4"\nsource = { registry = "https://pypi.org/simple" }\n\n'
            '[[package]]\nname = "stg"\nversion = "0.1.0"\nsource = { editable = "." }\n'
        )
        seen = self._run(self._project(tmp_path, lock), tmp_path)

        assert seen["strategy"] == "numpy==2.4.4\nqubx==5.8.0\n"
        assert seen["bundle"] == "numpy==2.4.4\nqubx==5.8.0\n"
        assert [c.args[0] for c in seen["checked"]] == [os.path.join(str(tmp_path / "out"), "stg_release")]

    def test_missing_lock_builds_unconstrained_and_skips_the_check(self, tmp_path: Path):
        seen = self._run(self._project(tmp_path, lock=None), tmp_path)

        assert seen["strategy"] is None
        assert seen["bundle"] is None
        assert seen["checked"] == []


def _wheel(path: Path, *entries: str) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for e in entries:
            z.writestr(e, "")
    return path


class TestCompiledImportCheck:
    """A bundled compiled wheel that does not import with the locked Qubx fails the release."""

    def test_compiled_modules_lists_extension_modules_only(self, tmp_path: Path):
        whl = _wheel(
            tmp_path / "kit-0.1.0-cp312-cp312-linux_x86_64.whl",
            "kit/__init__.py",
            "kit/fast.cpython-312-x86_64-linux-gnu.so",
            "kit/metals/indicators/skew.cpython-312-x86_64-linux-gnu.so",
            "kit/stable.abi3.so",
            "kit.libs/libgomp-a34b3233.so.1.0.0",
            "kit.libs/libquadmath-96973f99.so",
            "kit-0.1.0.data/platlib/toplevel.cpython-312-x86_64-linux-gnu.so",
            "kit-0.1.0.data/data/share/plugin.so",
            "kit-0.1.0.dist-info/RECORD",
        )
        assert _compiled_modules(str(whl)) == ["kit.fast", "kit.metals.indicators.skew", "kit.stable", "toplevel"]

    def _release_dir(self, tmp_path: Path, *wheels: tuple[str, tuple[str, ...]], locked: dict[str, str]) -> Path:
        release = tmp_path / "release"
        (release / "wheels").mkdir(parents=True)
        for name, entries in wheels:
            _wheel(release / "wheels" / name, *entries)
        (release / "uv.lock").write_text(
            "".join(
                f'[[package]]\nname = "{n}"\nversion = "{v}"\nsource = {{ registry = "wheels" }}\n\n'
                for n, v in locked.items()
            )
        )
        return release

    @patch("subprocess.run")
    def test_pure_python_wheels_need_no_check(self, mock_run, tmp_path: Path):
        release = self._release_dir(
            tmp_path, ("stg-0.1.0-py3-none-any.whl", ("stg/__init__.py",)), locked={"stg": "0.1.0"}
        )
        _check_compiled_imports(str(release))
        assert not mock_run.called

    @patch("subprocess.run")
    def test_compiled_wheel_the_lock_does_not_install_is_not_checked(self, mock_run, tmp_path: Path):
        release = self._release_dir(
            tmp_path,
            ("kit-0.1.0-cp312-cp312-linux_x86_64.whl", ("kit/fast.cpython-312-x86_64-linux-gnu.so",)),
            ("Other.Kit-2.0.0-cp312-cp312-linux_x86_64.whl", ("other_kit/fast.cpython-312-x86_64-linux-gnu.so",)),
            locked={"qubx": "5.8.0", "kit": "0.2.0"},
        )
        _check_compiled_imports(str(release))
        assert not mock_run.called

    @patch("subprocess.run")
    def test_locked_wheel_is_matched_by_normalized_name(self, mock_run, tmp_path: Path):
        release = self._release_dir(
            tmp_path,
            ("Other.Kit-2.0.0-cp312-cp312-linux_x86_64.whl", ("other_kit/fast.cpython-312-x86_64-linux-gnu.so",)),
            locked={"other-kit": "2.0.0"},
        )
        mock_run.return_value = MagicMock(returncode=0, stdout="5.8.0\n", stderr="")
        _check_compiled_imports(str(release))
        assert mock_run.call_args_list[-1].args[0][-1] == "other_kit.fast"

    @patch("subprocess.run")
    def test_check_imports_every_compiled_module_in_the_release_environment(self, mock_run, tmp_path: Path):
        release = self._release_dir(
            tmp_path,
            ("kit-0.1.0-cp312-cp312-linux_x86_64.whl", ("kit/a.cpython-312-x86_64-linux-gnu.so", "kit/b.abi3.so")),
            ("stg-0.1.0-py3-none-any.whl", ("stg/__init__.py",)),
            locked={"kit": "0.1.0", "stg": "0.1.0"},
        )
        mock_run.return_value = MagicMock(returncode=0, stdout="5.8.0\n", stderr="")

        _check_compiled_imports(str(release))

        sync, check = mock_run.call_args_list
        assert sync.args[0] == ["uv", "sync", "--frozen"]
        assert sync.kwargs["cwd"] == str(release)
        assert "VIRTUAL_ENV" not in sync.kwargs["env"]
        # - the check venv lives outside the release dir, which is zipped
        assert not sync.kwargs["env"]["UV_PROJECT_ENVIRONMENT"].startswith(str(release))
        assert check.args[0][0].startswith(sync.kwargs["env"]["UV_PROJECT_ENVIRONMENT"])
        assert check.args[0][-2:] == ["kit.a", "kit.b"]

    @patch("subprocess.run")
    def test_failed_import_names_the_package_and_the_qubx_version(self, mock_run, tmp_path: Path):
        release = self._release_dir(
            tmp_path,
            ("quantkit-5.2.1-cp312-cp312-linux_x86_64.whl", ("quantkit/fast.cpython-312-x86_64-linux-gnu.so",)),
            locked={"quantkit": "5.2.1", "qubx": "5.8.0"},
        )
        size_error = (
            "quantkit.fast: ValueError: qubx.core.series.Indexed size changed, may indicate binary incompatibility. "
            "Expected 40 from C header, got 32 from PyObject"
        )
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="", stderr=""),
            MagicMock(returncode=1, stdout="5.8.0\n", stderr=size_error),
        ]

        with pytest.raises(RuntimeError) as err:
            _check_compiled_imports(str(release))

        assert "qubx 5.8.0" in str(err.value)
        assert "quantkit 5.2.1" in str(err.value)
        assert "Indexed size changed" in str(err.value)

    @patch("subprocess.run")
    def test_release_environment_that_does_not_install_fails(self, mock_run, tmp_path: Path):
        release = self._release_dir(
            tmp_path,
            ("kit-0.1.0-cp312-cp312-linux_x86_64.whl", ("kit/a.cpython-312-x86_64-linux-gnu.so",)),
            locked={"kit": "0.1.0"},
        )
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="no solution")
        with pytest.raises(RuntimeError, match="no solution"):
            _check_compiled_imports(str(release))

    @patch("qubx.cli.release._generate_lock_file")
    @patch("qubx.cli.release._create_zip_archive")
    @patch("qubx.cli.release._check_compiled_imports", side_effect=RuntimeError("kit does not import"))
    @patch("qubx.cli.release._bundle_source_overrides", return_value=[])
    def test_failed_check_leaves_no_zip(self, _bundle, _check, mock_zip, _lock, tmp_path: Path):
        root = tmp_path / "stg"
        root.mkdir()
        (root / "pyproject.toml").write_text('[project]\nname = "stg"\nversion = "0.1.0"\ndependencies = ["kit"]\n')
        (root / "uv.lock").write_text(
            '[[package]]\nname = "qubx"\nversion = "5.8.0"\nsource = { registry = "https://pypi.org/simple" }\n'
        )
        (root / "config.yml").write_text("strategy: kit.Strategy\n")

        with pytest.raises(RuntimeError, match="kit does not import"):
            create_released_pack(
                stg_info=StrategyInfo(name="stg", classes=[], config=StrategyConfig(strategy="kit.Strategy")),
                git_info=ReleaseInfo(tag="t", commit="none", user="u", time=datetime.now(), commited_files=[]),
                pyproject_root=str(root),
                output_dir=str(tmp_path / "out"),
                config_file=str(root / "config.yml"),
            )
        assert not mock_zip.called
