"""The lake's names of tables: `candles_1h` has intervals of an hour."""

import re


def interval_of(table: str) -> str | None:
    match = re.search(r"_(\d+[mhd])$", table)
    # pandas reads "m" as minutes and warns about "d"
    return match[1].replace("d", "D").replace("m", "min") if match else None


def stem_of(table: str) -> str:
    return re.sub(r"_\d+[mhd]$", "", table)
