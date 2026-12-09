import ast
import getpass
import os
import platform
import re
import shutil
import tempfile
import urllib.request
import zipfile
from base64 import b64encode
from collections import namedtuple
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Generator
from urllib.parse import urljoin

import yaml
from git import Repo

from qubx import logger
from qubx.utils.misc import (
    cyan,
    generate_name,
    green,
    magenta,
    makedirs,
    red,
    white,
    yellow,
)
from qubx.utils.runner.configs import ExchangeConfig, LoggingConfig, StrategyConfig, load_strategy_config_from_yaml

from .misc import (
    PyClassInfo,
    find_git_root,
    find_pyproject_root,
    scan_py_classes_in_directory,
)

Import = namedtuple("Import", ["module", "name", "alias"])
DEFAULT_CFG_NAME = "config.yml"


class ImportResolutionError(Exception):
    """Raised when import resolution fails."""

    pass


class DependencyResolutionError(Exception):
    """Raised when dependency file resolution fails."""

    pass


@dataclass
class ReleaseInfo:
    tag: str
    commit: str
    user: str
    time: datetime
    commited_files: list[str]


@dataclass
class StrategyInfo:
    name: str
    classes: list[PyClassInfo]
    config: StrategyConfig


def resolve_relative_import(relative_module: str, file_path: str, project_root: str) -> str:
    """
    Resolve a relative import to an absolute module path.

    Args:
        relative_module: The relative module string (e.g., "..utils", ".helper")
        file_path: Absolute path to the file containing the relative import
        project_root: Root directory of the project

    Returns:
        Absolute module path string

    Raises:
        ImportResolutionError: If the relative import cannot be resolved
    """
    # Get the relative path from project root to the file
    rel_file_path = os.path.relpath(file_path, project_root)

    # Get the directory containing the file (remove filename)
    file_dir = os.path.dirname(rel_file_path)

    # Convert file directory path to module path
    if file_dir:
        current_module_parts = file_dir.replace(os.sep, ".").split(".")
        # Remove 'src' prefix if present (common Python project structure)
        if current_module_parts[0] == "src" and len(current_module_parts) > 1:
            current_module_parts = current_module_parts[1:]
    else:
        current_module_parts = []

    # Parse the relative import
    level = 0
    module_name = relative_module

    # Count leading dots to determine level
    while module_name.startswith("."):
        level += 1
        module_name = module_name[1:]

    # Calculate the target module parts
    if level == 0:
        # Not actually a relative import
        return module_name

    # For relative imports, we need to go up from the current package
    # level-1 because level=1 means "same package", level=2 means "parent package"
    if level == 1:
        # from .module -> current package + module
        parent_parts = current_module_parts
    else:
        # from ..module -> parent package + module
        levels_up = level - 1
        if levels_up > len(current_module_parts):
            raise ImportResolutionError(f"Relative import '{relative_module}' goes beyond project root in {file_path}")
        parent_parts = current_module_parts[:-levels_up] if levels_up > 0 else current_module_parts

    # Combine parent with the remaining module name
    if module_name:
        resolved_parts = parent_parts + module_name.split(".")
    else:
        resolved_parts = parent_parts

    return ".".join(resolved_parts) if resolved_parts else ""


def get_imports(
    path: str, what_to_look: list[str] = ["my_strategy"], project_root: str | None = None
) -> Generator[Import, None, None]:
    """
    Get imports from the given file.

    Args:
        path: Path to Python file to analyze
        what_to_look: List of module prefixes to filter for (empty list = no filter)
        project_root: Root directory for resolving relative imports (optional)

    Yields:
        Import namedtuples for each matching import statement

    Raises:
        SyntaxError: If the Python file has syntax errors
        FileNotFoundError: If the file doesn't exist
        ImportResolutionError: If relative imports cannot be resolved
    """
    with open(path) as fh:
        root = ast.parse(fh.read(), path)

    for node in ast.iter_child_nodes(root):
        if isinstance(node, ast.Import):
            # Handle direct imports like: import module, import module.submodule
            for n in node.names:
                module_parts = n.name.split(".")
                # Apply filter if provided
                if not what_to_look or module_parts[0] in what_to_look:
                    yield Import(module_parts, module_parts[-1:], n.asname)

        elif isinstance(node, ast.ImportFrom):
            # Handle from imports like: from module import name
            level = getattr(node, "level", 0)

            if level > 0:
                # This is a relative import (has dots)
                if project_root is None:
                    # Skip relative imports if no project root provided
                    continue

                # Build the relative module string
                relative_module = "." * level
                if node.module:
                    relative_module += node.module

                try:
                    # Resolve relative import to absolute module path
                    resolved_module = resolve_relative_import(relative_module, path, project_root)
                    if resolved_module:
                        module_parts = resolved_module.split(".")
                        # Apply filter if provided
                        if not what_to_look or (module_parts and module_parts[0] in what_to_look):
                            for n in node.names:
                                yield Import(module_parts, n.name.split("."), n.asname)
                except ImportResolutionError as e:
                    # Log the error but don't fail completely
                    logger.warning(f"Failed to resolve relative import: {e}")
                    continue
            else:
                # Regular from import (no dots)
                if node.module:
                    module_parts = node.module.split(".")
                    # Apply filter if provided
                    if not what_to_look or module_parts[0] in what_to_look:
                        for n in node.names:
                            yield Import(module_parts, n.name.split("."), n.asname)


def get_project_package_name(pyproject_root: str) -> str | None:
    """
    Extract package name from pyproject.toml.

    Args:
        pyproject_root: Path to directory containing pyproject.toml

    Returns:
        Package name or None if not found
    """
    try:
        import toml

        pyproject_path = os.path.join(pyproject_root, "pyproject.toml")
        if not os.path.exists(pyproject_path):
            return None

        with open(pyproject_path, "r") as f:
            data = toml.load(f)

        # Try PEP 621 format first
        if "project" in data and "name" in data["project"]:
            return data["project"]["name"]

        # Fall back to Poetry format
        if "tool" in data and "poetry" in data["tool"]:
            return data["tool"]["poetry"].get("name", None)

        return None
    except Exception:
        return None


def extract_external_dependencies(strategy_config: StrategyConfig, current_package: str | None) -> list[str]:
    """
    Extract external package dependencies from strategy config.

    Args:
        strategy_config: The strategy configuration
        current_package: Name of the current project's package (e.g., "my_strategy")

    Returns:
        List of external package names
    """
    strategies = strategy_config.strategy
    if isinstance(strategies, str):
        strategies = [strategies]
    elif not isinstance(strategies, list):
        strategies = []

    external_packages = set()
    for strat in strategies:
        if isinstance(strat, str):
            package = strat.split(".")[0]
            # Only include if it's NOT the current project's package
            # Normalize hyphens/underscores for comparison (PEP 503)
            if package.replace("-", "_") != (current_package or "").replace("-", "_"):
                external_packages.add(package)

    return sorted(external_packages)


def ls_strats(path: str) -> None:
    """
    List all strategies in the given directory.
    """
    classes = scan_py_classes_in_directory(path)
    for si in classes:
        if not si.is_strategy:
            continue
        strs = ""
        descr = (": " + green(si.docstring.replace("\n", " ").strip('" '))) if si.docstring else ""
        _p_str = ""
        if si.parameters:
            _max_l = max(map(len, si.parameters.keys())) + 2
            for k, c in si.parameters.items():
                _p_str += f"\t{red(':')}  {cyan(k.ljust(_max_l))}: {yellow(str(c))}\n"
            strs += f"\t{red('.--(')} {white(si.name)} {descr} \n{_p_str}\n"

        rst = f""" - {magenta(si.path)} -
{strs}"""
        print(rst)


def _find_class_by_name(classes: list[PyClassInfo], class_name: str) -> list[PyClassInfo]:
    """
    Filter classes by name. If there are multiple classes with the same name, the first one is returned.

    Args:
        classes: list[PyClassInfo] - classes to filter
        class_name: str - class name to filter

    Returns:
        list[PyClassInfo] - filtered classes, each tuple contains (path, class info)
    """
    _filt_strats = []

    for si in classes:
        _s_name = si.name
        if _s_name.lower() == class_name.lower():
            _filt_strats.append(si)

    return _filt_strats


def is_config_file(path: str) -> bool:
    """
    Check if the given path is a YAML config file.

    Args:
        path: Path to check

    Returns:
        True if the path is a YAML config file, False otherwise
    """
    config_path = Path(os.path.expanduser(path))
    return config_path.exists() and config_path.is_file() and (config_path.suffix.lower() in [".yml", ".yaml"])


def find_class_by_name(directory: str, class_name: str) -> PyClassInfo:
    """
    Find a class by name in the given directory.

    Args:
        directory: Directory to scan for classes
        class_name: Class name to find

    Returns:
        PyClassInfo for the found class

    Raises:
        ValueError: If no class is found or multiple classes are found
    """
    classes = scan_py_classes_in_directory(directory)
    matching_classes = _find_class_by_name(classes, class_name)

    if not matching_classes:
        raise ValueError(f"Class {class_name} not found in {directory}")

    if len(matching_classes) > 1:
        class_paths = [si.path for si in matching_classes]
        class_paths_str = "\n".join([f"\t - {path}" for path in class_paths])
        raise ValueError(f"Multiple classes found for {class_name}:\n{class_paths_str}")

    return matching_classes[0]


def generate_default_config(
    stg_info: PyClassInfo, exchange: str, connector: str, instruments: list[str]
) -> StrategyConfig:
    """
    Generate a default configuration for the strategy.

    Args:
        stg_info: Strategy information
        exchange: Default exchange
        connector: Default connector
        instruments: Default instruments

    Returns:
        Default StrategyConfig
    """
    # Create exchange config
    exchange_config = ExchangeConfig(connector=connector, universe=instruments)

    # Create logging config
    logging_config = LoggingConfig(logger="CsvFileLogsWriter", position_interval="10Sec", portfolio_interval="5Min")

    # Generate the import path for the strategy
    strategy_path = stg_info.path

    # Get the pyproject root directory
    pyproject_root = find_pyproject_root(strategy_path)
    package_name = os.path.basename(pyproject_root)

    # Get the relative path from the pyproject root to the strategy file
    rel_path = os.path.relpath(strategy_path, pyproject_root)

    # Convert file path to module path
    # Remove .py extension and replace path separators with dots
    module_path = os.path.splitext(rel_path)[0].replace(os.path.sep, ".")

    # Construct the full import path
    import_path = f"{module_path}.{stg_info.name}"

    # If the module path starts with the package name, we don't need to repeat it
    if import_path.startswith(f"{package_name}."):
        import_path = import_path
    else:
        import_path = f"{package_name}.{import_path}"

    # Create strategy config
    strategy_config = StrategyConfig(
        strategy=import_path,
        parameters=stg_info.parameters,
        exchanges={exchange: exchange_config},
        logging=logging_config,
    )

    return strategy_config


def load_strategy_from_config(config_path: Path, directory: str) -> StrategyInfo:
    """
    Load strategy information from a config file.

    Args:
        config_path: Path to the config file
        directory: Directory to scan for strategies

    Returns:
        StrategyInfo object
    """
    try:
        # Load the config without resolving env vars (not needed for release)
        strategy_config = load_strategy_config_from_yaml(os.path.expanduser(config_path), resolve_env=False)

        # Extract strategy name from config
        strategy_class_names = strategy_config.strategy
        if not strategy_class_names:
            raise ValueError("Strategy description not found in config file !")

        strategy_class_names = (
            strategy_class_names if isinstance(strategy_class_names, list) else [strategy_class_names]
        )

        # - get all classes in the specified directory
        classes = scan_py_classes_in_directory(directory)

        # - find all strategy components
        _found_classes = []
        _name_leader = ""
        for s in strategy_class_names:
            s_name = s.split(".")[-1]
            for c in classes:
                if c.name == s_name:
                    _found_classes.append(c)
                    if c.is_strategy and not _name_leader:
                        _name_leader = c.name + "_"

        strat_name = "".join([x.name for x in _found_classes])
        # - cut the name if it's too long and there are multiple components
        if len(strat_name) > 16 and len(_found_classes) > 1:
            strat_name = _name_leader + generate_name(strat_name, 8)

        # - fall back to the config name field when no local classes found
        if not strat_name and strategy_config.name:
            strat_name = strategy_config.name.replace(".", "_").replace(" ", "_")

        return StrategyInfo(name=strat_name, classes=_found_classes, config=strategy_config)

    except Exception as e:
        logger.opt(colors=False).error(f"Error loading strategy from config file: {e}")
        raise


def release_strategy(
    directory: str,
    config_file: str,
    tag: str | None,
    message: str | None,
    commit: bool,
    output_dir: str,
) -> None:
    """
    Release strategy to zip file from given directory or config file

    Args:
        directory: str - directory to scan for strategies
        config_file: str - path to config file
        tag: str - additional tag for this release
        message: str - release message
        commit: bool - commit changes and create tag in repo
        output_dir: str - output directory to put zip file
    """
    from qubx import QubxLogConfig

    QubxLogConfig.set_log_level("INFO")

    try:
        # - determine if strategy_name is a config file or a strategy name
        if not is_config_file(config_file):
            raise ValueError("Try using yaml config file path")

        # - load strategy from config file
        logger.info(f"Loading strategy from config file: {config_file}")
        stg_info = load_strategy_from_config(Path(config_file), directory)

        # - process pyproject.toml and git repo (if available)
        repo_path = None
        if stg_info.classes:
            # Normal path: use class file locations
            repos_paths = set()
            pyproject_roots = set()
            for sc in stg_info.classes:
                try:
                    repos_paths.add(find_git_root(sc.path))
                except ValueError:
                    pass
                pyproject_roots.add(find_pyproject_root(sc.path))

            # - check if all strategy components are in the same repo and pyproject.toml
            if len(repos_paths) > 1:
                raise ValueError(
                    " >>> Multiple repositories found for the strategy - try to put all strategies components into one repository"
                )

            if len(pyproject_roots) > 1:
                raise ValueError(
                    " >>> Multiple pyproject.toml files found for the strategy - try to put all strategies components into one project"
                )

            repo_path = repos_paths.pop() if repos_paths else None
            pyproject_root = pyproject_roots.pop()
        else:
            # Empty classes: use config file location
            logger.info("No custom strategy classes found - using config file location for release")
            config_path = os.path.abspath(os.path.expanduser(config_file))
            try:
                repo_path = find_git_root(config_path)
            except ValueError:
                pass
            pyproject_root = find_pyproject_root(config_path)

        # - process git repo (or create minimal release info if no git)
        if repo_path is not None:
            _skip_tag, _skip_commit = not commit, not commit
            _git_info = process_git_repo(
                repo_path=repo_path,
                subdir=pyproject_root,
                strategy_name_id=stg_info.name,
                tag_sfx=tag,
                message=message,
                skip_tag=_skip_tag,
                skip_commit=_skip_commit,
            )
        else:
            logger.info("No git repository found — skipping git operations")
            _git_info = ReleaseInfo(
                tag=generate_tag(stg_info.name, tag),
                commit="none",
                user=getpass.getuser(),
                time=datetime.now(),
                commited_files=[],
            )

        # - create zipped pack
        create_released_pack(
            stg_info=stg_info,
            git_info=_git_info,
            pyproject_root=pyproject_root,
            output_dir=output_dir,
            config_file=config_file,
        )
    except ValueError as e:
        logger.opt(colors=False).error(str(e))
    except Exception as e:
        logger.opt(colors=False).error(f"Error releasing strategy: {e}")


def prepare_source_checkout(
    config_file: str,
    cache_root: str | Path = ".releases/sources",
    refresh: bool = False,
    install_project: bool = True,
) -> tuple[Path, StrategyConfig]:
    """
    Prepare a source checkout for --from-sources workflows.

    Clones the repo specified in ``config.release.source`` into a cached dir
    (reusing it across invocations) and runs ``uv sync --all-extras`` so
    dependencies are resolved and the strategy package is importable.

    Args:
        config_file: Path to the strategy config YAML (must have release.source).
        cache_root: Root dir for cached checkouts. Relative paths are resolved
            against the current working directory.
        refresh: If True, wipe any existing cached checkout and re-clone.
        install_project: If True (default), install the project package into the
            cloned venv (needed for ``qubx run``). Set to False for release flows
            that only need deps in the uv git cache.

    Returns:
        Tuple of (clone_dir, parsed_strategy_config).
    """
    import subprocess

    config_path = os.path.abspath(os.path.expanduser(config_file))
    if not is_config_file(config_path):
        raise ValueError(f"Not a valid config file: {config_file}")

    stg_config = load_strategy_config_from_yaml(config_path, resolve_env=False)
    if not stg_config.release or not stg_config.release.source:
        raise ValueError("Config must have a release.source section with repo and ref")

    source = stg_config.release.source
    repo_url = f"https://github.com/{source.repo}.git"
    ref = source.ref

    # Cache key: <owner>_<name>_<ref>, with ref sanitized for the filesystem.
    owner, name = source.repo.split("/", 1)
    safe_ref = re.sub(r"[^A-Za-z0-9._-]", "_", ref)
    cache_dir = Path(cache_root).expanduser().resolve() / f"{owner}_{name}_{safe_ref}"

    if refresh and cache_dir.exists():
        logger.info(f"Refreshing cached checkout at <cyan>{cache_dir}</cyan>")
        shutil.rmtree(cache_dir)

    if not cache_dir.exists():
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Cloning <cyan>{source.repo}</cyan> at ref '<yellow>{ref}</yellow>' to {cache_dir}")
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", ref, repo_url, str(cache_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError:
            # --branch doesn't work with commit SHAs; fall back to full clone + checkout.
            logger.info(f"Shallow clone failed for ref '{ref}', trying full clone...")
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", repo_url, str(cache_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", "checkout", ref],
                cwd=str(cache_dir),
                check=True,
                capture_output=True,
                text=True,
            )
    else:
        logger.info(f"Reusing cached checkout at <cyan>{cache_dir}</cyan>")

    # Resolve and install dependencies in the cloned project.
    # --all-extras pulls in optional extras (qubx-lighter, xmetals plugins).
    # Skipping --no-install-project installs the strategy package itself into
    # the cloned venv — required for `qubx run` to import the strategy.
    sync_args = ["uv", "sync", "--all-extras"]
    if not install_project:
        sync_args.insert(2, "--no-install-project")
    logger.info(f"Running <cyan>{' '.join(sync_args)}</cyan> in {cache_dir}")
    result = subprocess.run(sync_args, cwd=str(cache_dir), capture_output=True, text=True)
    if result.returncode != 0:
        logger.opt(colors=False).error(f"uv sync failed:\n{result.stderr}")
        raise subprocess.CalledProcessError(result.returncode, result.args, output=result.stdout, stderr=result.stderr)

    return cache_dir, stg_config


def release_from_source(
    config_file: str,
    output_dir: str,
    tag: str | None = None,
    refresh: bool = False,
) -> str | None:
    """
    Build a release by cloning the source repo specified in ``config.release.source``.

    Thin wrapper around ``prepare_source_checkout`` + the standard release flow.
    Used by ``qubx release --from-sources``.

    Args:
        config_file: Path to the strategy config YAML (must have a release.source section)
        output_dir: Directory to write the release ZIP
        tag: Optional tag suffix for the release name
        refresh: Force re-clone of the source cache

    Returns:
        Path to the created ZIP file, or None on failure
    """
    from qubx import QubxLogConfig

    QubxLogConfig.set_log_level("INFO")

    try:
        config_path = os.path.abspath(os.path.expanduser(config_file))
        # release flow reads source files directly from the clone; no need to install the project.
        clone_dir, stg_config = prepare_source_checkout(
            config_file=config_path,
            refresh=refresh,
            install_project=False,
        )
        assert stg_config.release and stg_config.release.source  # verified in helper
        ref = stg_config.release.source.ref

        # Copy the config into the clone root so the release flow can find it.
        config_basename = os.path.basename(config_path)
        cloned_config = os.path.join(str(clone_dir), config_basename)
        shutil.copy2(config_path, cloned_config)

        logger.info(f"Running release from <cyan>{clone_dir}</cyan>")
        output_dir = os.path.abspath(output_dir)
        stg_info = load_strategy_from_config(Path(cloned_config), str(clone_dir))

        git_info = ReleaseInfo(
            tag=generate_tag(stg_info.name, tag),
            commit=ref,
            user=getpass.getuser(),
            time=datetime.now(),
            commited_files=[],
        )

        # Resolve pyproject_root: if subdirectory is declared in config.release.source,
        # the strategy lives inside a subpath of the clone (monorepo / uv workspace
        # layout). Otherwise the strategy lives at the clone root (single-package layout).
        source = stg_config.release.source
        if source.subdirectory:
            pyproject_root = os.path.join(str(clone_dir), source.subdirectory)
            if not os.path.exists(os.path.join(pyproject_root, "pyproject.toml")):
                raise FileNotFoundError(
                    f"Configured release.source.subdirectory={source.subdirectory!r} "
                    f"does not contain a pyproject.toml: {pyproject_root}"
                )
        else:
            pyproject_root = str(clone_dir)

        create_released_pack(
            stg_info=stg_info,
            git_info=git_info,
            pyproject_root=pyproject_root,
            output_dir=output_dir,
            config_file=cloned_config,
        )

        zip_path = os.path.join(output_dir, f"{git_info.tag}.zip")
        if os.path.exists(zip_path):
            logger.info(f"Release created: {zip_path}")
            return zip_path

        logger.error("Release ZIP not found after build")
        return None

    except Exception as e:
        logger.opt(colors=False).error(f"Error in release_from_source: {e}")
        return None


def _find_source_root(pyproject_root: str, project_name: str) -> str | None:
    """Find the source package directory for a project.

    Searches for src-layout first (e.g. src/my_strategy), then flat layout (e.g. my_strategy/).

    Args:
        pyproject_root: Root directory containing pyproject.toml
        project_name: Project name (e.g. "my_strategy")

    Returns:
        Absolute path to the source package directory, or None if not found.
    """
    src_dir_name = project_name.replace("-", "_")

    # Try src layout first
    candidate = os.path.join(pyproject_root, "src", src_dir_name)
    if os.path.isdir(candidate):
        return candidate

    # Also walk to find nested src/ dirs
    for root, dirs, _files in os.walk(pyproject_root):
        if src_dir_name in dirs:
            c = os.path.join(root, src_dir_name)
            if os.path.sep + "src" + os.path.sep in c:
                return c

    # Try flat layout
    candidate = os.path.join(pyproject_root, src_dir_name)
    if os.path.isdir(candidate):
        return candidate

    return None


def _parse_uv_lock(uv_lock_path: str) -> dict[str, str]:
    """
    Parse uv.lock (TOML format) and return {normalized_name: version} dict.

    Args:
        uv_lock_path: Path to uv.lock file

    Returns:
        Dict mapping package name (lowercase, normalized) to pinned version
    """
    import toml

    if not os.path.exists(uv_lock_path):
        logger.warning(f"uv.lock not found at {uv_lock_path}")
        return {}

    with open(uv_lock_path) as f:
        lock_data = toml.load(f)

    versions: dict[str, str] = {}
    for pkg in lock_data.get("package", []):
        name = pkg.get("name", "")
        version = pkg.get("version", "")
        if name and version:
            versions[name.lower().replace("-", "_")] = version
    return versions


def _parse_uv_lock_git_commits(uv_lock_path: str) -> dict[str, str]:
    """
    Parse uv.lock and return {normalized_name: commit_sha} for git-sourced packages.

    Lock entries look like:
        source = { git = "https://github.com/org/repo?tag=v1.0#abcdef1234..." }
    """
    import toml

    if not os.path.exists(uv_lock_path):
        return {}

    with open(uv_lock_path) as f:
        lock_data = toml.load(f)

    commits: dict[str, str] = {}
    for pkg in lock_data.get("package", []):
        source = pkg.get("source", {})
        git_url = source.get("git", "")
        if git_url and "#" in git_url:
            commit_sha = git_url.split("#")[-1]
            name = pkg.get("name", "").lower().replace("-", "_")
            if name and commit_sha:
                commits[name] = commit_sha
    return commits


def _lock_constraint_dependencies(uv_lock_path: str) -> list[str]:
    """Build `name==version` constraints from the source repo's uv.lock.

    The wrapper's fresh resolution must reproduce the source repo's tested
    resolution — otherwise a same-day PyPI publish of any transitive dep changes
    what bots run (see issue #398). Names that appear with multiple versions in
    the lock (platform-forked resolutions) are skipped: a single == constraint
    could make the wrapper unresolvable.

    Only registry-sourced entries (`source = { registry = ... }`) are eligible.
    Git, editable, path, directory, and URL sources are pinned by their own
    ref / bundled wheel already — emitting an `==` constraint for them is wrong
    and unsatisfiable, since uv can only satisfy a bare `==` constraint from an
    index, and that exact version was never published to one. If ANY lock
    entry for a given name is non-registry, the name is excluded entirely.
    """
    import toml

    if not os.path.exists(uv_lock_path):
        logger.warning(f"uv.lock not found at {uv_lock_path}")
        return []

    with open(uv_lock_path) as f:
        lock_data = toml.load(f)

    versions_by_name: dict[str, set[str]] = {}
    non_registry_names: set[str] = set()
    for pkg in lock_data.get("package", []):
        name = pkg.get("name", "")
        version = pkg.get("version", "")
        if not name or not version:
            continue
        versions_by_name.setdefault(name, set()).add(version)
        if "registry" not in pkg.get("source", {}):
            non_registry_names.add(name)

    skipped_multi = sorted(name for name, versions in versions_by_name.items() if len(versions) > 1)
    if skipped_multi:
        logger.debug(f"Skipping constraint-dependencies for multi-version packages: {skipped_multi}")

    skipped_non_registry = sorted(non_registry_names)
    if skipped_non_registry:
        logger.debug(f"Skipping constraint-dependencies for non-registry-sourced packages: {skipped_non_registry}")

    return sorted(
        f"{name}=={next(iter(versions))}"
        for name, versions in versions_by_name.items()
        if len(versions) == 1 and name not in non_registry_names
    )


@contextmanager
def _lock_build_constraints(pins: list[str]) -> Iterator[str | None]:
    """Path of a build-constraints file holding the lock's pins, None when there are no pins.

    Every `uv build` of the release takes it, so a compiled package is built against the
    strategy's own Qubx and numpy rather than the newest ones on the index.
    """
    if not pins:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="qubx-release-constraints-") as tmp:
        path = os.path.join(tmp, "build-constraints.txt")
        with open(path, "w") as f:
            f.write("\n".join(pins) + "\n")
        yield path


def _uv_build_wheel_cmd(wheels_dir: str, build_constraints: str | None) -> list[str]:
    cmd = ["uv", "build", "--wheel", ".", "--out-dir", wheels_dir]
    if build_constraints:
        cmd += ["--build-constraint", build_constraints]
    return cmd


_IMPORT_CHECK_SCRIPT = """
import importlib, importlib.metadata, sys
try:
    print(importlib.metadata.version("qubx"))
except importlib.metadata.PackageNotFoundError:
    print("(not installed)")
failed = False
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as e:
        failed = True
        print(f"{name}: {type(e).__name__}: {e}", file=sys.stderr)
sys.exit(1 if failed else 0)
"""


def _compiled_modules(wheel_path: str) -> list[str]:
    """Import names of the extension modules a wheel ships (vendored `.libs` shared objects excluded)."""
    modules: list[str] = []
    with zipfile.ZipFile(wheel_path) as whl:
        for entry in whl.namelist():
            if not entry.endswith((".so", ".pyd")):
                continue
            parts = entry.split("/")
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
                    continue
                parts = parts[2:]
            parts[-1] = parts[-1].split(".", 1)[0]
            if all(p.isidentifier() for p in parts):
                modules.append(".".join(parts))
    return sorted(modules)


def _check_compiled_imports(release_dir: str) -> None:
    """Import every extension module of the release's wheels in the environment its uv.lock installs.

    A wheel compiled against another Qubx (or numpy) than the locked one fails here, not at the bot's start.
    Wheels the lock does not install (a bundled dependency the release's packages do not need) are not checked.
    """
    import subprocess

    wheels_dir = os.path.join(release_dir, "wheels")
    locked = _parse_uv_lock(os.path.join(release_dir, "uv.lock"))
    compiled: dict[str, list[str]] = {}
    if os.path.isdir(wheels_dir):
        for whl in sorted(os.listdir(wheels_dir)):
            if not whl.endswith(".whl") or not (modules := _compiled_modules(os.path.join(wheels_dir, whl))):
                continue
            name, version = whl.split("-")[:2]
            if locked.get(re.sub(r"[-_.]+", "_", name).lower()) != version:
                logger.info(f"  {whl}: not installed by the release's uv.lock, import not checked")
                continue
            compiled[whl] = modules
    if not compiled:
        return

    logger.info(f"Checking that {len(compiled)} compiled wheel(s) import with the release's locked versions...")
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    failures: list[str] = []
    qubx_version = "(unknown)"
    with tempfile.TemporaryDirectory(prefix="qubx-release-check-") as tmp:
        venv = os.path.join(tmp, "venv")
        env["UV_PROJECT_ENVIRONMENT"] = venv
        sync = subprocess.run(["uv", "sync", "--frozen"], cwd=release_dir, env=env, capture_output=True, text=True)
        if sync.returncode != 0:
            raise RuntimeError(f"Could not install the release environment for the import check:\n{sync.stderr}")

        python = os.path.join(venv, "Scripts" if os.name == "nt" else "bin", "python")
        for whl, modules in compiled.items():
            res = subprocess.run(
                [python, "-I", "-c", _IMPORT_CHECK_SCRIPT, *modules], cwd=tmp, capture_output=True, text=True
            )
            if lines := res.stdout.splitlines():
                qubx_version = lines[0].strip()
            if res.returncode != 0:
                name, version = whl.split("-")[:2]
                detail = res.stderr.strip() or f"exit code {res.returncode}"
                failures.append(f"  {name} {version}:\n" + "\n".join(f"    {line}" for line in detail.splitlines()))
            else:
                logger.info(f"  {whl}: {len(modules)} compiled module(s) import")

    if failures:
        raise RuntimeError(
            f"Bundled package(s) do not import with qubx {qubx_version}, the version the release installs:\n"
            + "\n".join(failures)
        )


def _find_uv_git_checkout(commit_sha: str) -> str | None:
    """
    Find the uv git cache checkout directory for a given commit SHA.

    uv stores git checkouts at: {cache_dir}/git-v0/checkouts/{url_hash}/{commit[:7]}/
    The cache dir is determined by UV_CACHE_DIR env var, or defaults to ~/.cache/uv.
    """
    import glob
    import subprocess

    short = commit_sha[:7]

    # Ask uv for its actual cache directory (respects UV_CACHE_DIR)
    try:
        result = subprocess.run(
            ["uv", "cache", "dir"],
            capture_output=True,
            text=True,
            check=True,
        )
        uv_cache = os.path.join(result.stdout.strip(), "git-v0", "checkouts")
    except (subprocess.CalledProcessError, FileNotFoundError):
        uv_cache = os.path.expanduser("~/.cache/uv/git-v0/checkouts")

    matches = glob.glob(os.path.join(uv_cache, "*", short))
    for match in matches:
        if os.path.isdir(match):
            return match
    return None


def _build_strategy_wheel(
    pyproject_root: str,
    release_dir: str,
    build_constraints: str | None = None,
) -> str | None:
    """
    Build a compiled wheel from the project's source tree.

    Runs `uv build --wheel .` directly from the project root, using the
    project's own build system (hatchling, setuptools, etc.). The wheel
    includes the entire project package with all its dependencies declared
    in pyproject.toml.

    Args:
        pyproject_root: Root directory of the source project
        release_dir: Release output directory
        build_constraints: build-constraints file with the strategy's lock pins

    Returns:
        Wheel filename (e.g. "my_strategy-0.3.0-cp312-linux_x86_64.whl") or None on failure
    """
    import subprocess

    wheels_dir = os.path.abspath(os.path.join(release_dir, "wheels"))
    os.makedirs(wheels_dir, exist_ok=True)

    logger.info("Building strategy wheel...")
    try:
        result = subprocess.run(
            _uv_build_wheel_cmd(wheels_dir, build_constraints),
            cwd=pyproject_root,
            check=True,
            capture_output=True,
            text=True,
        )
        logger.debug(f"uv build stdout: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logger.opt(colors=False).error(f"Failed to build strategy wheel:\n{e.stderr}")
        return None

    # Find the built wheel
    for fname in os.listdir(wheels_dir):
        if fname.endswith(".whl"):
            logger.info(f"Built strategy wheel: {fname}")
            return fname

    logger.error("Wheel build completed but no wheel file found")
    return None


def _generate_release_pyproject(
    release_dir: str,
    strategy_wheel_name: str | None,
    has_strategy_code: bool,
    plugin_deps: list[str] | None = None,
    external_deps: list[str] | None = None,
    pyproject_data: dict | None = None,
    constraint_dependencies: list[str] | None = None,
) -> None:
    """
    Generate a minimal pyproject.toml for the release package.

    For strategy-code releases:
        dependencies = ["my_strategy==0.3.0"]  (the strategy wheel)

    For external-deps-only releases:
        dependencies = ["quantkit>=1.3.0", ...]  (the external packages)

    Always includes find-links=./wheels and package=false.

    Args:
        release_dir: Release output directory
        strategy_wheel_name: Filename of the strategy wheel (e.g. "my_strategy-0.3.0-cp312-linux.whl")
        has_strategy_code: Whether this release includes custom strategy code
        plugin_deps: Plugin dependency specs to include
        external_deps: External package dependency specs (for no-code configs)
        pyproject_data: Original pyproject data for preserving index config
        constraint_dependencies: `name==version` pins from the source repo's uv.lock,
            written to `tool.uv.constraint-dependencies` so the wrapper's fresh
            resolution reproduces the tested one (see issue #398)
    """
    import toml

    deps: list[str] = []

    if has_strategy_code and strategy_wheel_name:
        # Extract package name and version from wheel filename
        # Wheel format: {name}-{version}(-{build})?-{python}-{abi}-{platform}.whl
        parts = strategy_wheel_name.split("-")
        pkg_name = parts[0].replace("_", "-")
        pkg_version = parts[1]
        deps.append(f"{pkg_name}=={pkg_version}")

    if external_deps:
        deps.extend(external_deps)

    if plugin_deps:
        for pdep in plugin_deps:
            # - a plugin dep that brings extras is kept even beside a pin of the same package: uv merges the two
            already = not _requirement_has_extras(pdep) and any(
                _requirement_name(d) == _requirement_name(pdep) for d in deps
            )
            if not already:
                deps.append(pdep)

    uv_config: dict = {
        "package": False,
        "prerelease": "allow",
    }

    # Only add find-links if wheels/ directory exists and has files
    wheels_dir = os.path.join(release_dir, "wheels")
    if os.path.isdir(wheels_dir) and any(f.endswith(".whl") for f in os.listdir(wheels_dir)):
        uv_config["find-links"] = ["./wheels"]

    if pyproject_data:
        source_uv = pyproject_data.get("tool", {}).get("uv", {})
        source_indexes = source_uv.get("index", [])
        if source_indexes:
            uv_config["index"] = source_indexes

        # Propagate index-based sources for packages in our deps so uv lock can resolve them
        dep_names = {d.split(">=")[0].split("==")[0].split("<")[0].strip().lower() for d in deps}
        sources = source_uv.get("sources", {})
        index_sources = {k: v for k, v in sources.items() if "index" in v and k.lower() in dep_names}
        if index_sources:
            uv_config["sources"] = index_sources

    if constraint_dependencies:
        uv_config["constraint-dependencies"] = constraint_dependencies

    # The wrapper only ever runs inside the deploy image (Dockerfile: FROM
    # python:3.12-slim, linux/amd64) — never resolved for anything else. Pin
    # both requires-python and the resolution environment to exactly that
    # target so `uv lock` doesn't try (and fail) to find candidates for other
    # Python versions/platforms; the bundled first-party wheels are
    # cp312-linux_x86_64-only anyway. Must move together with the Dockerfile.
    uv_config["environments"] = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]

    release_pyproject: dict = {
        "project": {
            "name": "strategy-release",
            "version": "0.1.0",
            "requires-python": "==3.12.*",
            "dependencies": deps,
        },
        "tool": {
            "uv": uv_config,
        },
    }

    pyproject_path = os.path.join(release_dir, "pyproject.toml")
    with open(pyproject_path, "w") as f:
        toml.dump(release_pyproject, f)

    logger.info(f"Generated release pyproject.toml with deps: {deps}")


def create_released_pack(
    stg_info: StrategyInfo,
    git_info: ReleaseInfo,
    pyproject_root: str,
    output_dir: str,
    config_file: str,
):
    """
    Create a release package for a strategy.

    Flow:
    1. Build compiled strategy wheel from the full project (if custom code exists)
    2. Detect plugin deps
    3. Detect external strategy package deps
    4. Bundle private/local dependency wheels
    5. Generate minimal release pyproject.toml
    6. Generate uv.lock, import every compiled wheel in its environment, create zip

    Every `uv build` takes the source uv.lock's pins as build constraints; with no pins
    (missing lock) builds are unconstrained and the import check is skipped.

    Args:
        stg_info: Strategy information
        git_info: Git release information
        pyproject_root: Path to the pyproject.toml root directory
        output_dir: Output directory for the release package
        config_file: Path to the original config file to copy
    """
    import toml

    logger.info(f"Creating release pack for {git_info.tag} ...")

    # Setup directory structure
    stg_name = stg_info.name
    release_dir = makedirs(output_dir, git_info.tag)
    has_strategy_code = bool(stg_info.classes)

    # Read source pyproject.toml once
    pyproject_src = os.path.join(pyproject_root, "pyproject.toml")
    with open(pyproject_src) as f:
        pyproject_data = toml.load(f)

    sources = pyproject_data.get("tool", {}).get("uv", {}).get("sources", {})
    for src_pkg, source in sources.items():
        if "index" in source:
            username, password = _resolve_index_credentials(source["index"])
            if not username or not password:
                idx_env = source["index"].upper().replace("-", "_")
                logger.warning(
                    f"No credentials found for private index '{source['index']}'. "
                    f"Set UV_INDEX_{idx_env}_USERNAME/PASSWORD or {idx_env}_KEY."
                )

    # Parse uv.lock once as the single source of truth for versions.
    # If missing, generate it first.
    uv_lock_path = _resolve_source_lockfile(pyproject_root)
    lock_versions = _parse_uv_lock(uv_lock_path)
    constraint_dependencies = _lock_constraint_dependencies(uv_lock_path)
    logger.info(
        f"Constraining builds and wrapper resolution to {len(constraint_dependencies)} pin(s) from source uv.lock"
    )

    with _lock_build_constraints(constraint_dependencies) as build_constraints:
        # --- Step 1: Build strategy wheel (if custom code) ---
        strategy_wheel_name: str | None = None
        if has_strategy_code:
            strategy_wheel_name = _build_strategy_wheel(pyproject_root, release_dir, build_constraints)
            if not strategy_wheel_name:
                raise RuntimeError("Failed to build strategy wheel")

        # --- Step 2: Detect plugin deps ---
        plugin_deps: list[str] = []
        if stg_info.config:
            plugin_deps = _get_plugin_deps(stg_info.config, pyproject_data, lock_versions)
            if plugin_deps:
                logger.info(f"Plugin dependencies from config: {plugin_deps}")

        # --- Step 3: Detect external strategy package deps ---
        # Always check for external strategy packages (e.g. quantkit.universe.basics.TopNUniverse)
        # These need to be included as dependencies whether or not there's also local strategy code.
        current_package = get_project_package_name(pyproject_root)
        ext_pkgs = extract_external_dependencies(stg_info.config, current_package)
        external_deps: list[str] | None = None
        if ext_pkgs:
            external_deps = []
            for pkg in ext_pkgs:
                pkg_norm = pkg.lower().replace("-", "_")
                ver = lock_versions.get(pkg_norm)
                if ver:
                    external_deps.append(f"{pkg}=={ver}")
                else:
                    logger.warning(f"  {pkg} not found in uv.lock, using unversioned spec")
                    external_deps.append(pkg)
            logger.info(f"External strategy packages: {external_deps}")

        # --- Step 4: Bundle private/local dependency wheels ---
        # Build required_packages from ALL project dependencies (the wheel carries its own deps)
        all_project_deps = list(pyproject_data.get("project", {}).get("dependencies", []))
        required_packages: set[str] = set()
        for dep in all_project_deps:
            name = dep.split(">=")[0].split("==")[0].split("<")[0].split("[")[0].strip().lower()
            required_packages.add(name)
        for pdep in plugin_deps:
            name = pdep.split(">=")[0].split("==")[0].split("<")[0].split("[")[0].strip().lower()
            required_packages.add(name)

        git_commits = _parse_uv_lock_git_commits(uv_lock_path)

        bundled_packages: list[str] = []
        if required_packages:
            logger.info("Resolving private/local source dependencies...")
            bundled_packages = _bundle_source_overrides(
                pyproject_data,
                pyproject_root,
                release_dir,
                required_packages,
                lock_versions,
                git_commits,
                build_constraints,
            )
            if bundled_packages:
                logger.info(f"Bundled {len(bundled_packages)} package(s): {', '.join(bundled_packages)}")

    # Log all wheels included in the release
    wheels_dir = os.path.join(release_dir, "wheels")
    if os.path.isdir(wheels_dir):
        wheel_files = [f for f in os.listdir(wheels_dir) if f.endswith(".whl")]
        if wheel_files:
            logger.info(f"Wheels included in release ({len(wheel_files)}):")
            for whl in sorted(wheel_files):
                logger.info(f"  {whl}")

    _generate_release_pyproject(
        release_dir=release_dir,
        strategy_wheel_name=strategy_wheel_name,
        has_strategy_code=has_strategy_code,
        plugin_deps=plugin_deps,
        external_deps=external_deps,
        pyproject_data=pyproject_data,
        constraint_dependencies=constraint_dependencies,
    )

    # --- Save config + metadata ---
    _save_strategy_config(config_file, release_dir)
    _create_metadata(stg_name, git_info, release_dir)

    # --- Step 6: Generate lock file, check compiled wheels import, zip ---
    _generate_lock_file(release_dir)
    if constraint_dependencies:
        _check_compiled_imports(release_dir)
    _strip_private_index_config(release_dir)
    _create_zip_archive(output_dir, release_dir, git_info.tag)

    logger.info(f"Created release pack: {os.path.join(output_dir, git_info.tag)}.zip")


def _save_strategy_config(config_file: str, release_dir: str) -> None:
    """Copy the strategy config, stripping the release section (not needed at runtime)."""
    config_path = os.path.join(release_dir, "config.yml")

    with open(config_file) as f:
        lines = f.readlines()

    # Remove the top-level 'release:' block to avoid validation errors
    # on older qubx versions that don't know the field.
    filtered: list[str] = []
    in_release_block = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("release:"):
            in_release_block = True
            continue
        if in_release_block:
            # Still inside the release block if indented
            if stripped and not line[0].isspace():
                in_release_block = False
            else:
                continue
        if not in_release_block:
            filtered.append(line)

    with open(config_path, "w") as f:
        f.writelines(filtered)

    logger.debug(f"Saved strategy config to {config_path} (release section stripped)")


def _create_metadata(stg_name: str, git_info: ReleaseInfo, release_dir: str) -> None:
    """Create metadata files for the release."""
    # Create meta info file
    with open(os.path.join(release_dir, f"{stg_name}.info"), "wt") as fs:
        yaml.safe_dump(
            {
                "tag": git_info.tag,
                "date": git_info.time.isoformat(),
                "author": git_info.user,
            },
            fs,
            sort_keys=False,
        )

    # Create a README.md file
    with open(os.path.join(release_dir, "README.md"), "wt") as fs:
        fs.write(f"# {stg_name}\n\n")
        fs.write("## Git Info\n\n")
        fs.write(f"Tag: {git_info.tag}\n")
        fs.write(f"Date: {git_info.time.isoformat()}\n")
        fs.write(f"Author: {git_info.user}\n")
        fs.write(f"Commit: {git_info.commit}\n")


def _version_exists_on_pypi(pkg_name: str, version: str) -> bool:
    """Check if a specific package version is available on public PyPI."""
    try:
        url = f"https://pypi.org/pypi/{pkg_name}/{version}/json"
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


def _get_index_url(index_name: str, pyproject_data: dict) -> str | None:
    """Get URL for a named uv index from [[tool.uv.index]] entries."""
    indexes = pyproject_data.get("tool", {}).get("uv", {}).get("index", [])
    for idx in indexes:
        if idx.get("name") == index_name:
            return idx.get("url")
    return None


def _resolve_index_credentials(index_name: str) -> tuple[str, str]:
    """Resolve credentials for a private index from environment variables.

    Checks UV_INDEX_{NAME}_USERNAME/PASSWORD first, falls back to {NAME}_KEY
    with _json_key_base64 username. Returns (username, password) tuple,
    either or both may be empty if no credentials are found.
    """
    env_name = index_name.upper().replace("-", "_")
    username = os.environ.get(f"UV_INDEX_{env_name}_USERNAME", "")
    password = os.environ.get(f"UV_INDEX_{env_name}_PASSWORD", "")
    if not username or not password:
        key = os.environ.get(f"{env_name}_KEY", "")
        if key:
            return "_json_key_base64", key
    return username, password


def _download_wheel_from_index(
    pkg_name: str,
    pkg_ver: str,
    index_name: str,
    index_url: str,
    wheels_dir: str,
) -> None:
    """Download a wheel from a private Simple API index using HTTP Basic auth.

    Fetches the package's Simple API page, finds the matching wheel link,
    and downloads it to wheels_dir.
    """

    username, password = _resolve_index_credentials(index_name)
    auth_header = None
    if username and password:
        credentials = b64encode(f"{username}:{password}".encode()).decode()
        auth_header = f"Basic {credentials}"

    def _make_request(url: str) -> urllib.request.Request:
        req = urllib.request.Request(url)
        if auth_header:
            req.add_header("Authorization", auth_header)
        return req

    def _wheel_filename(link: str) -> str:
        return link.rsplit("/", 1)[-1].split("#")[0]

    pkg_normalized = re.sub(r"[-_.]+", "-", pkg_name).lower()
    simple_url = f"{index_url.rstrip('/')}/{pkg_normalized}/"

    with urllib.request.urlopen(_make_request(simple_url), timeout=30) as resp:
        page = resp.read().decode()

    wheel_links = re.findall(r'href="([^"]*\.whl[^"]*)"', page, re.IGNORECASE)
    if not wheel_links:
        raise RuntimeError(f"No wheels found at {simple_url}")

    norm_name = re.sub(r"[-_.]+", "[-_.]+", pkg_name.lower())
    norm_ver = re.sub(r"[-_.]+", "[-_.]+", pkg_ver)
    wheel_re = re.compile(rf"{norm_name}-{norm_ver}-.*\.whl", re.IGNORECASE)

    matching = [link for link in wheel_links if wheel_re.search(_wheel_filename(link))]
    if not matching:
        raise RuntimeError(f"No wheel found for {pkg_name}=={pkg_ver} at {simple_url}")

    # Prefer pure Python wheel, then current platform
    machine = platform.machine().lower()
    chosen = None
    for link in matching:
        fname = _wheel_filename(link)
        if "none-any" in fname:
            chosen = link
            break
        if machine in fname or "manylinux" in fname:
            chosen = link
    if not chosen:
        chosen = matching[0]

    wheel_url = urljoin(simple_url, chosen).split("#")[0]
    dest_path = os.path.join(wheels_dir, _wheel_filename(chosen))
    with urllib.request.urlopen(_make_request(wheel_url), timeout=120) as whl_resp:
        with open(dest_path, "wb") as f:
            f.write(whl_resp.read())


def _resolve_local_package_version(local_path: str, pkg_norm: str) -> str | None:
    """Resolve version from a local package's _version.py or pyproject.toml."""
    import re as _re

    import toml

    # Try _version.py (hatch-vcs style)
    src_dir = os.path.join(local_path, "src", pkg_norm)
    if not os.path.isdir(src_dir):
        src_dir = os.path.join(local_path, pkg_norm)
    version_file = os.path.join(src_dir, "_version.py")
    if os.path.exists(version_file):
        with open(version_file) as vf:
            m = _re.search(r"__version__\s*=.*?['\"]([^'\"]+)['\"]", vf.read())
            if m:
                return m.group(1)

    # Try pyproject.toml static version
    pyproject_path = os.path.join(local_path, "pyproject.toml")
    if os.path.exists(pyproject_path):
        with open(pyproject_path) as f:
            data = toml.load(f)
        ver = data.get("project", {}).get("version")
        if ver:
            return ver

    return None


def _resolve_source_lockfile(pyproject_root: str) -> str:
    """Locate the uv.lock for a source project, handling uv workspaces.

    For a single-package project, uv.lock lives at the project root. For a
    workspace member, uv only writes a single workspace-root lock — the member
    directory has no uv.lock of its own. This helper picks the right one:

    1. If `<pyproject_root>/uv.lock` exists, use it.
    2. Otherwise, if `pyproject_root` is inside a uv workspace and the
       workspace root has a uv.lock, use the workspace-root lock.
    3. Otherwise, run `uv lock` from `pyproject_root` (which may write the lock
       at the workspace root if `pyproject_root` is a member). Re-check both
       locations and prefer whichever exists.

    The returned path is what callers should hand to `_parse_uv_lock` /
    `_parse_uv_lock_git_commits`. If neither location ends up populated, the
    member-local path is returned so the caller can surface the missing-lock
    warning via `_parse_uv_lock`.
    """
    member_lock = os.path.join(pyproject_root, "uv.lock")
    if os.path.exists(member_lock):
        return member_lock

    workspace_root = _find_uv_workspace_root(pyproject_root)
    if workspace_root and workspace_root != pyproject_root:
        ws_lock = os.path.join(workspace_root, "uv.lock")
        if os.path.exists(ws_lock):
            logger.debug(f"Using workspace-root uv.lock at {ws_lock}")
            return ws_lock

    logger.info("uv.lock not found in source project, generating...")
    _generate_lock_file(pyproject_root)

    # `uv lock` for a workspace member writes the lock at the workspace root,
    # not the member directory. Re-check both locations.
    if os.path.exists(member_lock):
        return member_lock
    if workspace_root and workspace_root != pyproject_root:
        ws_lock = os.path.join(workspace_root, "uv.lock")
        if os.path.exists(ws_lock):
            logger.debug(f"Using workspace-root uv.lock at {ws_lock}")
            return ws_lock

    return member_lock


def _find_uv_workspace_root(start_dir: str) -> str | None:
    """Walk up from start_dir to find the nearest pyproject.toml with [tool.uv.workspace].

    Returns the directory path, or None if no workspace root is found within the
    parent chain (stops at filesystem root).
    """
    import toml

    cur = os.path.abspath(start_dir)
    while True:
        candidate = os.path.join(cur, "pyproject.toml")
        if os.path.exists(candidate):
            try:
                with open(candidate) as f:
                    data = toml.load(f)
                if data.get("tool", {}).get("uv", {}).get("workspace"):
                    return cur
            except Exception:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def _find_workspace_member_for_package(workspace_root: str, pkg_name: str) -> str | None:
    """Locate the workspace member directory whose pyproject's project.name matches pkg_name.

    Comparison is PEP-503 normalised (lowercase, hyphens/underscores collapsed). Returns
    the absolute member path, or None if no matching member is found.

    Members may be listed as exact paths or glob patterns; we resolve each via
    glob.glob (relative to the workspace root) and check pyproject.toml in each.
    """
    import glob

    import toml

    # Normalise the target package name (PEP 503)
    target = pkg_name.lower().replace("_", "-")

    workspace_pyproject = os.path.join(workspace_root, "pyproject.toml")
    try:
        with open(workspace_pyproject) as f:
            data = toml.load(f)
    except Exception:
        return None

    members = data.get("tool", {}).get("uv", {}).get("workspace", {}).get("members", [])
    if not members:
        return None

    for member_pattern in members:
        # Resolve glob (uv supports `packages/*` patterns)
        for member_path in glob.glob(os.path.join(workspace_root, member_pattern)):
            member_pyproject = os.path.join(member_path, "pyproject.toml")
            if not os.path.isfile(member_pyproject):
                continue
            try:
                with open(member_pyproject) as f:
                    member_data = toml.load(f)
                member_name = (member_data.get("project", {}) or {}).get("name", "")
                if member_name.lower().replace("_", "-") == target:
                    return os.path.abspath(member_path)
            except Exception:
                continue

    return None


def _bundle_source_overrides(
    pyproject_data: dict,
    pyproject_root: str,
    release_dir: str,
    required_packages: set[str],
    lock_versions: dict[str, str],
    git_commits: dict[str, str] | None = None,
    build_constraints: str | None = None,
) -> list[str]:
    """
    For each [tool.uv.sources] entry that is required by this release:
    - path source + version on public PyPI → skip (will resolve from PyPI)
    - path source + NOT on public PyPI → build wheel from local path and bundle in wheels/
    - index source (private registry) → download wheel from that index and bundle in wheels/
    - git source → build wheel from uv's cached checkout and bundle in wheels/

    Uses uv.lock as the single source of truth for package versions. Every build takes
    `build_constraints` (the lock's pins), so it compiles against the strategy's Qubx; a build
    that fails raises, since the release would miss a package it needs.

    Returns list of bundled package names (lowercase).
    """
    import subprocess

    sources = pyproject_data.get("tool", {}).get("uv", {}).get("sources", {})
    if not sources:
        return []

    wheels_dir = os.path.abspath(os.path.join(release_dir, "wheels"))
    bundled: list[str] = []

    for pkg_name, source in sources.items():
        if pkg_name.lower() not in required_packages:
            continue

        pkg_norm = pkg_name.lower().replace("-", "_")
        pkg_ver = lock_versions.get(pkg_norm)

        if "path" in source:
            local_path = os.path.normpath(os.path.join(pyproject_root, source["path"]))

            # For editable/path sources, uv.lock may not store a version.
            # Resolve from the local package's _version.py or pyproject.toml.
            if not pkg_ver:
                pkg_ver = _resolve_local_package_version(local_path, pkg_norm)

            if not pkg_ver:
                logger.warning(f"  {pkg_name} version not found in uv.lock or local package, skipping bundle")
                continue

            if _version_exists_on_pypi(pkg_name, pkg_ver):
                logger.info(f"  {pkg_name}=={pkg_ver} found on public PyPI, will resolve from registry")
                continue

            logger.info(f"  Bundling {pkg_name}=={pkg_ver} from local path {local_path} ...")
            os.makedirs(wheels_dir, exist_ok=True)
            try:
                subprocess.run(
                    _uv_build_wheel_cmd(wheels_dir, build_constraints),
                    cwd=local_path,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                for whl in os.listdir(wheels_dir):
                    if whl.lower().startswith(pkg_norm) and "none-any" not in whl:
                        logger.warning(
                            f"  {whl} is platform-specific. "
                            "Ensure the container architecture matches the build machine."
                        )
                bundled.append(pkg_name.lower())
                logger.info(f"  Bundled {pkg_name}")
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Failed to build wheel for {pkg_name}:\n{e.stderr or e}") from e

        elif "index" in source:
            if not pkg_ver:
                logger.warning(f"  {pkg_name} not found in uv.lock, skipping bundle")
                continue

            index_name = source["index"]
            index_url = _get_index_url(index_name, pyproject_data)
            if not index_url:
                logger.warning(f"  Index '{index_name}' not found in [[tool.uv.index]] (needed for {pkg_name})")
                continue

            if _version_exists_on_pypi(pkg_name, pkg_ver):
                logger.info(f"  {pkg_name}=={pkg_ver} found on public PyPI, will resolve from registry")
                continue

            logger.info(f"  Downloading {pkg_name}=={pkg_ver} from private index '{index_name}' ...")
            os.makedirs(wheels_dir, exist_ok=True)
            try:
                _download_wheel_from_index(pkg_name, pkg_ver, index_name, index_url, wheels_dir)
                bundled.append(pkg_name.lower())
                logger.info(f"  Downloaded {pkg_name}=={pkg_ver}")
            except Exception as e:
                logger.opt(colors=False).warning(f"  Failed to download wheel for {pkg_name}: {e}")

        elif "git" in source:
            if not pkg_ver:
                logger.warning(f"  {pkg_name} not found in uv.lock, skipping bundle")
                continue

            commit_sha = (git_commits or {}).get(pkg_norm)
            if not commit_sha:
                logger.warning(f"  {pkg_name}: no git commit found in uv.lock, skipping bundle")
                continue

            checkout_dir = _find_uv_git_checkout(commit_sha)
            cloned_locally = False
            if not checkout_dir:
                # Cache miss — clone the repo at the exact commit
                git_url = source["git"]
                git_ref = source.get("tag") or source.get("branch") or commit_sha
                logger.info(f"  {pkg_name}: cache miss, cloning {git_url} at {git_ref} ...")
                checkout_dir = os.path.join(os.path.dirname(wheels_dir), f".git-clone-{pkg_norm}")
                cloned_locally = True
                try:
                    subprocess.run(
                        ["git", "clone", "--depth", "1", "--branch", git_ref, git_url, checkout_dir],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except subprocess.CalledProcessError:
                    # --branch doesn't work with commit SHAs
                    shutil.rmtree(checkout_dir, ignore_errors=True)
                    os.makedirs(checkout_dir, exist_ok=True)
                    subprocess.run(["git", "clone", git_url, checkout_dir], check=True, capture_output=True, text=True)
                    subprocess.run(
                        ["git", "checkout", commit_sha], cwd=checkout_dir, check=True, capture_output=True, text=True
                    )

            # Honor [tool.uv.sources] `subdirectory` for monorepo git sources
            subdir = source.get("subdirectory")
            build_cwd = os.path.join(checkout_dir, subdir) if subdir else checkout_dir

            logger.info(f"  Bundling {pkg_name}=={pkg_ver} from {build_cwd} ...")
            os.makedirs(wheels_dir, exist_ok=True)

            # `uv build` refuses to build a project that lives inside uv's own
            # cache dir ("The project directory `.` is inside the cache
            # directory"), which is exactly where a cache-hit git checkout
            # lives. Always build from a fresh temp copy — this also keeps
            # build artifacts out of the shared uv cache checkout. `.git` is
            # copied along with everything else: build backends that derive
            # the version from VCS metadata (e.g. hatch-vcs, as quantkit
            # uses) need it to produce a real version instead of "0.0.0".
            build_tmp_root = tempfile.mkdtemp(prefix="qubx-release-build-")
            try:
                build_copy = os.path.join(build_tmp_root, "src")
                shutil.copytree(checkout_dir, build_copy, dirs_exist_ok=True)
                copy_build_cwd = os.path.join(build_copy, subdir) if subdir else build_copy

                result = subprocess.run(
                    _uv_build_wheel_cmd(wheels_dir, build_constraints),
                    cwd=copy_build_cwd,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                logger.debug(f"uv build stdout: {result.stdout}")
                for whl in os.listdir(wheels_dir):
                    if whl.lower().startswith(pkg_norm) and "none-any" not in whl:
                        logger.warning(
                            f"  {whl} is platform-specific. "
                            "Ensure the container architecture matches the build machine."
                        )
                bundled.append(pkg_name.lower())
                logger.info(f"  Bundled {pkg_name}=={pkg_ver} from git")
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Failed to build wheel for {pkg_name}:\n{e.stderr or e}") from e
            finally:
                shutil.rmtree(build_tmp_root, ignore_errors=True)
                if cloned_locally and os.path.isdir(checkout_dir):
                    shutil.rmtree(checkout_dir, ignore_errors=True)

        elif source.get("workspace") is True:
            if not pkg_ver:
                logger.warning(f"  {pkg_name} not found in uv.lock, skipping bundle")
                continue

            workspace_root = _find_uv_workspace_root(pyproject_root)
            if workspace_root is None:
                logger.warning(
                    f"  {pkg_name}: declared as `workspace = true` but no workspace root "
                    f"found above {pyproject_root}, skipping bundle"
                )
                continue

            member_path = _find_workspace_member_for_package(workspace_root, pkg_name)
            if member_path is None:
                logger.warning(
                    f"  {pkg_name}: declared as `workspace = true` but no workspace member "
                    f"in {workspace_root} matches the package name, skipping bundle"
                )
                continue

            if _version_exists_on_pypi(pkg_name, pkg_ver):
                logger.info(f"  {pkg_name}=={pkg_ver} found on public PyPI, will resolve from registry")
                continue

            logger.info(f"  Bundling {pkg_name}=={pkg_ver} from workspace member {member_path} ...")
            os.makedirs(wheels_dir, exist_ok=True)
            try:
                result = subprocess.run(
                    _uv_build_wheel_cmd(wheels_dir, build_constraints),
                    cwd=member_path,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                logger.debug(f"uv build stdout: {result.stdout}")
                for whl in os.listdir(wheels_dir):
                    if whl.lower().startswith(pkg_norm) and "none-any" not in whl:
                        logger.warning(
                            f"  {whl} is platform-specific. "
                            "Ensure the container architecture matches the build machine."
                        )
                bundled.append(pkg_name.lower())
                logger.info(f"  Bundled {pkg_name}")
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Failed to build wheel for {pkg_name}:\n{e.stderr or e}") from e

    return bundled


_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?")


def _requirement_name(spec: str) -> str:
    """PEP 503 normalized package name of a requirement spec such as `qubx-xdata[lake]>=0.19`."""
    m = _REQUIREMENT_NAME.match(spec)
    return re.sub(r"[-_.]+", "-", m.group(1) if m else spec.strip()).lower()


def _requirement_has_extras(spec: str) -> bool:
    m = _REQUIREMENT_NAME.match(spec)
    return bool(m and m.group(2))


def _get_plugin_deps(
    stg_config: "StrategyConfig",
    pyproject_data: dict,
    lock_versions: dict[str, str],
) -> list[str]:
    """
    Extract package dependency specs for plugin modules listed in the strategy config.

    Maps plugin module names (e.g. qubx_lighter) to package specs
    (e.g. qubx-lighter==0.1.0) by looking in [project.optional-dependencies].
    Falls back to uv.lock version if not found there.

    Returns list of dep specs like ["qubx-lighter==0.1.0"].
    """
    if not stg_config.plugins or not stg_config.plugins.modules:
        return []

    optional_deps: dict[str, list[str]] = pyproject_data.get("project", {}).get("optional-dependencies", {})

    plugin_deps: list[str] = []
    for module_name in stg_config.plugins.modules:
        pkg_name = module_name.replace("_", "-")

        # Search in optional-dependency groups first
        found = False
        for group_name, group_deps in optional_deps.items():
            for dep in group_deps:
                if _requirement_name(dep) == _requirement_name(pkg_name):
                    plugin_deps.append(dep)
                    logger.info(f"  Plugin '{module_name}' -> adding '{dep}' (from optional-deps [{group_name}])")
                    found = True
                    break
            if found:
                break

        if not found:
            pkg_norm = pkg_name.lower().replace("-", "_")
            ver = lock_versions.get(pkg_norm)
            if ver:
                spec = f"{pkg_name}=={ver}"
                plugin_deps.append(spec)
                logger.warning(f"  Plugin '{module_name}' not in optional-deps; adding '{spec}' from uv.lock")
            else:
                logger.warning(
                    f"  Plugin '{module_name}' ({pkg_name}) not found in optional-deps or uv.lock - skipping"
                )

    return plugin_deps


def _generate_lock_file(release_dir: str) -> None:
    """
    Generate a uv.lock file.

    Args:
        release_dir: Directory where the uv.lock file should be generated
    """
    import subprocess

    try:
        logger.info("Generating uv.lock file...")

        # Check if we're already in an active virtual environment
        in_venv = "VIRTUAL_ENV" in os.environ

        lock_cmd = ["uv", "lock"]
        env = os.environ.copy()
        if in_venv:
            # Force uv to use a clean environment even if we're in an active one
            logger.debug("Detected active virtual environment. Using a clean environment for lock generation.")
            for var in ["VIRTUAL_ENV"]:
                if var in env:
                    del env[var]

        result = subprocess.run(lock_cmd, cwd=release_dir, check=False, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            logger.opt(colors=False).error(f"uv lock stderr: {result.stderr}")
            raise subprocess.CalledProcessError(result.returncode, lock_cmd)

    except subprocess.CalledProcessError as e:
        logger.warning(f"Failed to generate uv.lock: {e}")
        raise e


def _strip_private_index_config(release_dir: str) -> None:
    """Remove private index and sources config from release pyproject.toml.

    After uv lock has resolved dependencies, the lock file pins everything.
    Stripping index/sources ensures deploy doesn't require private registry auth —
    bundled wheels in find-links are used instead.
    """
    import toml

    pyproject_path = os.path.join(release_dir, "pyproject.toml")
    with open(pyproject_path) as f:
        data = toml.load(f)

    uv_config = data.get("tool", {}).get("uv", {})
    uv_config.pop("index", None)
    uv_config.pop("sources", None)

    with open(pyproject_path, "w") as f:
        toml.dump(data, f)


def _create_zip_archive(output_dir: str, release_dir: str, tag: str) -> None:
    """Create a zip archive of the release package."""
    logger.debug("Creating zip file...")
    file_path = os.path.join(output_dir, tag)
    shutil.make_archive(file_path, "zip", release_dir)
    shutil.rmtree(release_dir)


def generate_tag(strategy_name_id: str, tag_sfx: str | None) -> str:
    _tn = datetime.now()
    tag_s = f".{tag_sfx}" if tag_sfx else ""
    _strategy_name_id = strategy_name_id.replace(",", "_")
    tag = f"{_tn.strftime('%Y%m%d%H%M%S')}_{_strategy_name_id}{tag_s}"
    return tag


def make_tag_in_repo(repo: Repo, strategy_name_id: str, user: str, tag: str) -> str:
    """
    Create an annotated tag in the repository and push it to the remote.

    Args:
        repo: Git repository object
        strategy_name_id: Strategy name identifier
        user: Username
        tag: Tag name

    Returns:
        str: The tag name
    """
    repo.config_writer().set_value("push", "followTags", "true").release()

    _tn = datetime.now()
    _ = repo.create_tag(
        tag,
        message=f"Release of '{strategy_name_id}' at {_tn.strftime('%Y-%b-%d %H:%M:%S')} by {user}",
    )
    repo.remote("origin").push(f"refs/tags/{tag}")
    return tag


def process_git_repo(
    repo_path: str,
    subdir: str,
    strategy_name_id: str,
    tag_sfx: str | None = None,
    message: str | None = None,
    skip_tag: bool = False,
    skip_commit: bool = False,
) -> ReleaseInfo:
    """
    Process the git repository to get the release information and commit the changes.

    Args:
        repo_path: str - path to the git repository
        subdir: str - subdirectory to scan for changes
        strategy_name_id: str - strategy name id
        tag_sfx: str | None - tag suffix
        message: str | None - message
        skip_tag: bool - skip tag
        skip_commit: bool - skip commit

    Returns:
        ReleaseInfo - release information
    """
    repo = Repo(repo_path)
    _to_add: list[str] = []

    # Convert subdir to absolute path for comparison
    abs_subdir = os.path.abspath(subdir)

    if diffs := repo.index.diff(None):
        logger.info(f"- Found {len(diffs)} modified files in the repo:")
        for d in diffs:
            # Convert the file path to absolute path for comparison
            file_path = str(d.a_path) if d.a_path is not None else ""
            abs_file_path = os.path.abspath(os.path.join(repo_path, file_path))
            # Check if the file is under subdir
            if abs_file_path.startswith(abs_subdir):
                logger.info(f"\t<r>{file_path}</r>")
                _to_add.append(file_path)

    if untr := repo.untracked_files:
        logger.info(f"- Found {len(untr)} untracked files in the repo:")
        for d in untr:
            # Convert the file path to absolute path for comparison
            file_path = str(d)
            abs_file_path = os.path.abspath(os.path.join(repo_path, file_path))
            # Check if the file is under subdir
            if abs_file_path.startswith(abs_subdir):
                logger.info(f"\t<r>{file_path}</r>")
                _to_add.append(file_path)

    user = getpass.getuser()
    tag = None
    commit_sha = None
    _tn = datetime.now()
    if _to_add:
        if not skip_commit:
            # - add changed files
            logger.info(f"Commiting changes for {len(_to_add)} files ... ")
            try:
                repo.index.add(_to_add)
                cmt = repo.index.commit(
                    f"Changes before release of '{strategy_name_id}' at {_tn.strftime('%Y-%b-%d %H:%M:%S')} by {user}."
                    f"{'' + message if message else ''}"
                )
                commit_sha = cmt.hexsha
                _ilist = repo.remotes[0].push()
                for i in _ilist:
                    logger.debug(f"\t{yellow(i.summary)}")
            except Exception as e:
                logger.error(f"Error committing changes: {e}")
                raise e

    if commit_sha is None:
        # get latest commit sha
        commit_sha = repo.head.commit.hexsha
        if _to_add and skip_commit:
            logger.info("<y>Commiting changes is skipped due to --skip-commit option</y>")

    # - add annotated tag
    tag = generate_tag(strategy_name_id, tag_sfx)
    if not skip_tag:
        tag = make_tag_in_repo(repo, strategy_name_id, user, tag)
    else:
        logger.info("<y>Creating git tag is skipped due to --skip-tag option</y>")

    return ReleaseInfo(tag=tag, commit=commit_sha, user=user, time=_tn, commited_files=_to_add)
