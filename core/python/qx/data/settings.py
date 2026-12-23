"""Where the lake, the instrument service, live data and the local cache are."""

import json
import os
from functools import cache
from pathlib import Path

ACCOUNT = "r2"
LIVE = "QUBX_LIVE_DATA__"
# to the lake at once: more do not fill the network better
REQUESTS = 48


@cache
def _file() -> dict:
    path = Path.home() / ".qubx" / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _section(env: str, values: dict, keys: tuple[str, ...]) -> dict[str, str]:
    """Each key from `QUBX_<env>__<KEY>`, else from Qubx's config file."""
    found = {k: v for k in keys if (v := os.environ.get(f"QUBX_{env}__{k.upper()}") or values.get(k))}
    if missing := [k for k in keys if k not in found]:
        raise LookupError(f"set {', '.join(f'QUBX_{env}__{k.upper()}' for k in missing)} or ~/.qubx/config.json")
    return found


def lake() -> dict[str, str]:
    values = _file().get("iceberg", {}).get(ACCOUNT, {})
    return _section(f"ICEBERG__{ACCOUNT.upper()}", values, ("uri", "warehouse", "token"))


def instrument_service() -> dict[str, str]:
    return _section("INSTRUMENT_LOOKUP", _file().get("instrument_lookup", {}), ("url", "token"))


def live_data() -> dict[str, str]:
    """
    All that is set about it, from `QUBX_LIVE_DATA__<KEY>` or else from `live_data` in the file. What the keys mean, the
    provider knows. `env:NAME` stands for what that variable has.
    """
    own = {name.removeprefix(LIVE).lower(): v for name, v in os.environ.items() if name.startswith(LIVE) and v}
    return {key: _told(key, value) for key, value in {**_file().get("live_data", {}), **own}.items()}


def _told(key: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"live_data: {key} is {value!r}, not a text")
    name = value.removeprefix("env:")
    if name == value:
        return value
    if not (found := os.environ.get(name)):
        raise LookupError(f"live_data: {key} is {value}, which is not set")
    return found


def cache_dir() -> Path:
    """Raise the version with any change to what the files hold: branches and releases share the folder."""
    return Path(os.environ.get("QX_CACHE") or Path.home() / ".cache" / "qx") / "v2"


def cache_limit() -> int:
    """Bytes that all runs of this machine share; what was used longest ago goes first."""
    return int(float(os.environ.get("QX_CACHE_GB", "100")) * 1e9)


def memory_limit() -> int | None:
    """Bytes that big arrays may take before they become files; None: half of what there is."""
    limit = os.environ.get("QX_MEMORY_GB")
    return int(float(limit) * 1e9) if limit else None
