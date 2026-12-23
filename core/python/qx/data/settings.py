"""Where the lake, the instrument service and the local cache are."""

import json
import os
from functools import cache
from pathlib import Path

ACCOUNT = "r2"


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
