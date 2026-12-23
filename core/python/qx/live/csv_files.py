"""The logs of a live run as csv files."""

import csv
from pathlib import Path

from qx.live.logs import logs
from qx.live.rows import Instruments, Row
from qx.live.store import Record


class Csv:
    """A sink. `<strategy>_<account>_<table>.csv` in `folder`; positions and balance hold the latest only."""

    name = "csv"

    def __init__(
        self, folder: str | Path, strategy: str, account: str = "main", run_id: str = "", market: str = "SWAP"
    ):
        self.folder, self.of, self.run_id, self.market = Path(folder), f"{strategy}_{account}", run_id, market
        self.known = Instruments()
        self.folder.mkdir(parents=True, exist_ok=True)

    def write(self, records: list[Record]) -> None:
        for record in records:
            for table, found in logs(record, self.market, self.known).items():
                self._write(table, found, "w" if table in ("positions", "balance") else "a")

    def close(self) -> None:
        pass

    def _write(self, table: str, found: list[Row], mode: str = "a") -> None:
        if not found:
            return
        path = self.folder / f"{self.of}_{table}.csv"
        new = mode == "w" or not path.exists()
        with path.open(mode, newline="") as file:
            to = csv.DictWriter(file, [*found[0], "run_id"])
            if new:
                to.writeheader()
            to.writerows(row | {"run_id": self.run_id} for row in found)
