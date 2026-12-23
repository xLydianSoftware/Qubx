"""The README's code runs as written, over random walks for the lake and one paper decision for six hours of them."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qx.data import instruments
from qx.live import binance, loop
from servers import free_port, needs_docker, server
from test_data import fake, listing  # noqa: F401

README = (Path(__file__).parents[1] / "README.md").read_text()
COINS = ("BTC", "ETH", "SOL")
HOUR = pd.Timedelta("1h")


@pytest.fixture
def three_coins(fake, monkeypatch):  # noqa: F811
    """Hourly bars from before the first simulation until now, with columns that the exchange does not send."""
    monkeypatch.setattr(instruments, "_snapshot", lambda: [listing("BINANCE.UM", f"{c}USDT", c, c) for c in COINS])
    hours = pd.date_range(
        "2021-10-01", pd.Timestamp.now("UTC").tz_localize(None).floor("h") - HOUR, freq="1h", inclusive="left"
    )
    frames = []
    for seed, coin in enumerate(COINS):
        close = 100 * np.exp(np.random.default_rng(seed).normal(0, 0.005, len(hours)).cumsum())
        opened = np.append(100.0, close[:-1])
        ends = {"high": np.maximum(opened, close), "low": np.minimum(opened, close)}
        about = {"timestamp": hours, "symbol": f"{coin}USDT", "open": opened, "close": close, "volume": 1e6}
        about |= dict.fromkeys(("quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "vwap"), 1.0)
        frames.append(pd.DataFrame(about | ends))
    del fake.about["binance_perp.candles_1m"]
    fake.write("binance_perp.candles_1h", pd.concat(frames), monthly=True)


async def last_hour(rest, symbol, step, since, until, count):
    """What the exchange answers: the bar that the lake does not have yet."""
    opened = (pd.Timestamp.now("UTC").floor("h") - HOUR).value // 10**6
    return np.array(
        [[opened, 100, 101, 99, 100, 5, opened + 3_599_999, 500, 3, 1, 100, 0]]
        * (since // 10**6 <= opened < until // 10**6)
    )


async def decide_once(self, stop):
    await self.feed.catch_up(None)
    now = pd.Timestamp.now("UTC").floor("h").value
    assert not self.tail.gate.open(now)
    self.session.decide(now)
    self.session.send()


@pytest.fixture
def servers():
    """What the README has on localhost."""
    with server("redis:7-alpine", 6379) as redis, server("questdb/questdb:9.1.0", 9000, memory="1g") as questdb:
        yield {"6379": redis.ports[0], "9000": questdb.ports[0], "8080": free_port()}


@needs_docker
def test_every_block_runs(servers, three_coins, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(loop.Deciding, "trade", decide_once)
    monkeypatch.setattr(binance, "_bars", last_hour)
    strategy, *blocks = re.findall(r"```python\n(.*?)```", README, re.DOTALL)
    (tmp_path / "trend.py").write_text(strategy)
    names = {}
    for block in blocks:
        capsys.readouterr()
        for there, here in servers.items():
            block = block.replace(there, str(here))
        exec(compile(block, "README.md", "exec"), names)
        assert "print(" not in block or capsys.readouterr().out.strip()
    assert len(blocks) == 13
    assert len(names["result"].fills) > 100 and len(names["table"]) == 9
