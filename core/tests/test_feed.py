"""Where live runs get their data: chosen by the settings of the machine, given by any installed package."""

import json
from typing import Any

import pytest
from qx.data import settings
from qx.live.binance_data import Binance
from qx.live.feed import live_data

MADE_UP = """
class MadeUp:
    def __init__(self, settings):
        self.settings = dict(settings)
"""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A home without settings; called, it writes them."""
    for name in ("PROVIDER", "TOKEN", "STREAM"):
        monkeypatch.delenv(f"QUBX_LIVE_DATA__{name}", raising=False)
    monkeypatch.setattr(settings.Path, "home", lambda: tmp_path)
    settings._file.cache_clear()
    (tmp_path / ".qubx").mkdir()
    yield lambda **about: (tmp_path / ".qubx" / "config.json").write_text(json.dumps({"live_data": about}))
    settings._file.cache_clear()


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """An installed package with a provider of its own."""
    about = tmp_path / "made_up-1.0.dist-info"
    about.mkdir()
    (about / "METADATA").write_text("Metadata-Version: 2.1\nName: made-up\nVersion: 1.0\n")
    (about / "entry_points.txt").write_text("[qx.live_data]\nmade_up = made_up_data:MadeUp\n")
    (tmp_path / "made_up_data.py").write_text(MADE_UP)
    monkeypatch.syspath_prepend(tmp_path)


def test_without_settings_it_is_binance(machine):
    live = live_data()
    assert isinstance(live, Binance) and live.exchanges() == {"BINANCE.UM"} and live.history() is None
    offered = live.offers("ohlc")
    assert offered and offered >= {"open", "high", "low", "close", "volume"} and live.offers("funding") is None


def test_a_package_gives_the_data_and_gets_its_own_settings(machine, made_up, monkeypatch):
    machine(provider="made_up", stream="ws://localhost:1", token="env:MADE_UP_TOKEN")
    monkeypatch.setenv("MADE_UP_TOKEN", "secret")
    monkeypatch.setenv("QUBX_LIVE_DATA__STREAM", "ws://localhost:2")
    made: Any = live_data()
    assert made.settings == {"stream": "ws://localhost:2", "token": "secret"}


def test_the_environment_alone_is_enough(machine, made_up, monkeypatch):
    monkeypatch.setenv("QUBX_LIVE_DATA__PROVIDER", "made_up")
    made: Any = live_data()
    assert made.settings == {}


@pytest.mark.parametrize(
    ("about", "why"),
    [
        ({"provider": "nobody"}, "no installed package has the live data 'nobody'; there is: binance"),
        ({"stream": "ws://localhost:1"}, "QUBX_LIVE_DATA__PROVIDER"),
        ({"provider": "binance", "stream": "x"}, "binance has no settings, and got: stream"),
        ({"provider": "binance", "token": "env:NOT_THERE"}, "live_data: token is env:NOT_THERE, which is not set"),
        ({"provider": "binance", "token": 5}, "live_data: token is 5, not a text"),
    ],
)
def test_wrong_settings_are_told(machine, monkeypatch, about, why):
    monkeypatch.delenv("NOT_THERE", raising=False)
    machine(**about)
    with pytest.raises((LookupError, ValueError), match=why):
        live_data()
