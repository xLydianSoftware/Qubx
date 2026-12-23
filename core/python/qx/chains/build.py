"""From steps to a strategy: the tactic says of which class."""

from dataclasses import dataclass
from typing import overload

from qx.chains.at_ladder import LadderChain
from qx.chains.at_market import MarketChain
from qx.chains.chain import Chain
from qx.chains.expression import Expr
from qx.chains.steps import Step, entry_by, follow, ladder, universe

# this is named before there is such a class
type Unfinished = Begun


@dataclass(frozen=True, eq=False)
class Begun:
    """The first steps, up to `entry_by`."""

    steps: tuple[Step, ...]

    @overload
    def __rshift__(self, step: entry_by) -> Chain: ...

    @overload
    def __rshift__(self, step: Step) -> Unfinished: ...

    def __rshift__(self, step: Step) -> Chain | Unfinished:
        steps = follow(self.steps, step)
        return build(steps) if isinstance(step, entry_by) else Begun(steps)

    def __repr__(self) -> str:
        return f"{' >> '.join(map(str, self.steps))}, which needs entry_by(...) to be a strategy"


def begin(of: Expr, step: Step) -> Chain | Begun:
    return Begun((universe(of),)) >> step


def build(steps: tuple[Step, ...]) -> Chain:
    tactic = next(one.tactic for one in steps if isinstance(one, entry_by))
    return LadderChain(steps) if isinstance(tactic, ladder) else MarketChain(steps)
