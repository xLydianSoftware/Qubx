"""The pages in docs: their code runs, their links lead somewhere, and they name all that a callback has."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import qx
from qx.data import instruments
from qx.live.store import Record
from test_data import fake, listing  # noqa: F401
from test_engine import market

DOCS = Path(__file__).parents[1] / "docs"


@pytest.fixture(scope="module")
def extended():
    names = {}
    for block in re.findall(r"```python\n(.*?)```", (DOCS / "extend.md").read_text(), re.DOTALL):
        exec(compile(block, "extend.md", "exec"), names)
    return names


def test_links_lead_somewhere():
    for page in DOCS.glob("*.md"):
        for link in re.findall(r"\]\(([^)#]+)\)", page.read_text()):
            assert (DOCS / link).exists(), f"{page.name}: {link}"


def test_all_that_a_callback_has_is_named():
    text = (DOCS / "orders.md").read_text()
    inner = {"engine", "clock", "worth", "send"}  # for the methods
    has = {*qx.Book._fields, "total", "now"} | {n for n in vars(qx.Orders) if n[0] != "_"} - {*qx.Orders._fields}
    assert not [name for name in has - inner if not re.search(rf"\b{name}\b", text)]


def test_the_indicator(extended):
    x = qx.Panel(np.array([[1.0], [2.0], [3.0], [2.0], [4.0]]), np.arange(1, 6), ("X:A",))
    assert extended["streak"](x)[:, 0].tolist() == [0, 1, 2, 0, 1]


def test_the_order_pattern(extended):
    scale_in = extended["scale_in"]

    class In(qx.Strategy):
        def schedule(self):
            return qx.Every("1min")

        def decide(self, x, book, orders):
            scale_in(orders, book, 0, 3.0, 3)

    fills = qx.simulate(In(), market(10, 1), "2024-01-01", "2024-01-01 00:08").fills
    assert fills.qty.tolist() == [1.0, 1.0, 1.0]


def test_the_source(extended, fake, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(instruments, "_snapshot", lambda: [listing("BINANCE.UM", "AUSDT", "A", "A")])
    days = pd.date_range("2024-01-01", periods=3, unit="ns")
    pd.DataFrame({"date": days, "asset": "A", "rank": [1.0, 2.0, 3.0]}).to_csv(tmp_path / "ranks.csv", index=False)
    source = extended["Folder"](str(tmp_path))
    assert source.tables() == ["ranks"]
    streams = {"rank": qx.Stream("mine:ranks.rank")}
    d = qx.load(streams, ["BINANCE.UM:AUSDT"], "2024-01-01", "2024-01-05", sources={"mine": source}, fills=None)
    known = d.rank.at((days + pd.Timedelta("1D")).asi8)  # a day later, and not before
    assert known[:, 0].tolist() == [1, 2, 3] and np.isnan(d.rank.at(days.asi8)[0, 0])
    with pytest.raises(LookupError, match="the old one is gone"):
        source.describe("ranks", 1)


def test_the_sink(extended, capsys):
    sink = extended["Large"](1000.0)
    sink.write([Record(1, 0, "fill", {"instrument": "X:A", "qty": q, "price": 100.0}) for q in (1.0, -20.0)])
    assert capsys.readouterr().out == "X:A -20.0\n"
