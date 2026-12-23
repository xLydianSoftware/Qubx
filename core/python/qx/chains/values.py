"""What an expression is worth, and how values of different times meet."""

from collections.abc import Callable
from typing import Any

import numpy as np

from qx.chains.lengths import bar
from qx.panel import Panel

type Value = Panel | float | bool | str


def together(values: tuple[Value, ...]) -> tuple[Value, ...]:
    """Panels of different bars meet on the times of the finest: each shows its last row that had ended."""
    panels = [v for v in values if isinstance(v, Panel)]
    if all(p.same_times(panels[0]) for p in panels[1:]):
        return values
    finest = min(panels, key=bar)
    return tuple(v if not isinstance(v, Panel) or v.same_times(finest) else v.at(finest.end) for v in values)


def through(how: Callable[..., Any], *values: Value) -> Value:
    """`how` over the plain arrays of what met."""
    values = together(values)
    panels = [v for v in values if isinstance(v, Panel)]
    with np.errstate(divide="ignore", invalid="ignore"):  # unknown cells are ordinary
        out = how(*(v.values if isinstance(v, Panel) else v for v in values))
    return panels[0].widest(*panels[1:]).like(out) if panels else out


def over_time(x: Value, what: str) -> Panel:
    if not isinstance(x, Panel):
        raise ValueError(f"{what} goes along time, and {x!r} is the same at all times")
    return x


def spread(x: Value, over: Panel) -> Panel:
    """A value for each instrument: at the times of `over`, if it has none of its own."""
    if not isinstance(x, Panel):
        return over.like(np.full(over.shape, x))
    if x.shape[1] == over.shape[1]:
        return x
    return Panel(np.repeat(x.values, over.shape[1], axis=1), x.end, over.instruments)
