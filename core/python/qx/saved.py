"""What a run was, in plain values that a yaml file can hold: settings, code versions and versions of the data."""

import sys
from collections.abc import Mapping
from dataclasses import asdict, fields
from importlib import import_module, metadata
from pathlib import Path
from shutil import which
from subprocess import run as command
from types import ModuleType
from typing import Any

import numpy as np

from qx.data import Fees, Parquet
from qx.market import Instrument
from qx.strategy import AnyStrategy, Base, only_known


def described(run: Any) -> dict[str, Any]:
    """The fields of a `Run`. What a file cannot hold is None here, and named under `not_saved`."""
    lost: list[str] = []
    out = {f.name: _plain(getattr(run, f.name), f.name, lost) for f in fields(run) if f.name != "strategy"}
    kind = type(run.strategy)
    if kind.__module__ == "__main__" or "<locals>" in kind.__qualname__:
        lost.append(f"the class {kind.__qualname__}, which is not in a module")
    parameters = parameters_of(run.strategy, lost)
    about = {"strategy": f"{kind.__module__}:{kind.__qualname__}", "parameters": parameters, **out}
    return about | ({"not_saved": lost} if lost else {})


def parameters_of(strategy: AnyStrategy, lost: list[str]) -> dict[str, Any]:
    """In plain values. What has none is None, and named in `lost`."""
    return {f.name: _plain(getattr(strategy, f.name), f.name, lost) for f in fields(strategy) if f.init}


def restored(about: dict[str, Any]) -> dict[str, Any]:
    """The arguments of the `Run` that was described."""
    about = {name: _frozen(value) for name, value in about.items()}
    if lost := about.pop("not_saved", None):
        raise ValueError(f"this run cannot be made again from its file, which lacks: {', '.join(lost)}")
    module, _, name = about["strategy"].partition(":")
    kind = getattr(import_module(module), name, None)
    if not (isinstance(kind, type) and issubclass(kind, Base)):
        raise ValueError(f"{module} has no strategy {name!r}; write strategy: package.module:Class")
    parameters = about.pop("parameters", {})
    only_known(kind, parameters)
    if fees := about.get("fees"):
        about["fees"] = {exchange: Fees(**fee) for exchange, fee in fees.items()}
    if sources := about.get("sources"):
        about["sources"] = {name: Parquet(s["parquet"], s["stamps"]) for name, s in sources.items()}
    if not isinstance(names := about["universe"], str):
        about["universe"] = tuple(Instrument(**x) if isinstance(x, dict) else x for x in names)
    return about | {"strategy": kind(**parameters)}


def code_of(strategy: AnyStrategy) -> dict[str, str]:
    """The versions of this package and of the strategy's: a commit, or what is installed."""
    modules = (__name__, type(strategy).__module__)
    return {name.partition(".")[0]: _version(sys.modules[name]) for name in modules}


def _version(module: ModuleType) -> str:
    if (file := getattr(module, "__file__", None)) is None:
        return "not in a file"
    path = Path(file).resolve()
    if "site-packages" in path.parts:
        package = module.__name__.partition(".")[0]
        return metadata.version(metadata.packages_distributions()[package][0])
    git = ("git", "-C", str(path.parent))
    if not which("git") or command([*git, "ls-files", "--error-unmatch", path.name], capture_output=True).returncode:
        return "not in git"
    describe = [*git, "describe", "--always", "--dirty", "--exclude=*", "--abbrev=12"]
    return command(describe, capture_output=True, text=True, check=True).stdout.strip()


def _plain(value: object, name: str, lost: list[str]) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Fees):
        value = value._asdict()
    if isinstance(value, Instrument):
        value = {field: v for field, v in asdict(value).items() if v == v}
    if isinstance(value, Parquet):
        value = {"parquet": str(value.folder.resolve()), "stamps": value.stamps}
    if isinstance(value, Mapping):
        return {key: _plain(v, f"{name}.{key}", lost) for key, v in value.items()}
    if isinstance(value, list | tuple) and not hasattr(value, "_fields"):
        return [_plain(v, name, lost) for v in value]
    lost.append(f"{name}, a {type(value).__name__}")
    return None


def _frozen(value: object) -> Any:
    if isinstance(value, dict):
        return {key: _frozen(v) for key, v in value.items()}
    return tuple(map(_frozen, value)) if isinstance(value, list) else value
