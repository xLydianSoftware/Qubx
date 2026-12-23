"""
A strategy as a sentence, read from left to right:

    U = exchanges.perps("BINANCE.UM", bars="1h")
    rate = U.funding_rate
    side = iff(rate.rank(across="symbols", desc=True) <= 5, -1, 0)
    chain = (
        U
        >> at("8h +1s")
        >> entry_by(market(side * FixedLeverage(0.1)))
        >> exit_by(after("59min"))
        >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())
    )
    print(chain)                                    # what it does, in English
    run = chain.run(capital=100_000)                # a qx.Run
    chain.replace(target=side * FixedLeverage(0.2)) # a variant

It is an ordinary strategy: simulated, audited, swept and run live like any other.
"""

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal, Self

from qx.chains import lengths
from qx.chains.expression import Expr
from qx.chains.fields import Home, called, home
from qx.chains.moments import Moments, entries
from qx.chains.needs import every_part, homes, streams
from qx.chains.reading import Reading
from qx.chains.sets import POLICIES, Members
from qx.chains.steps import Exits, Part, Step, at, costs, entry_by, exit_by, follow, hedge, universe
from qx.chains.text import Telling
from qx.data import Fees
from qx.market import Market, Stream
from qx.panel import Panel
from qx.schedule import DAY
from qx.strategy import StatefulStrategy

if TYPE_CHECKING:
    from qx.runs import Run

# these are named before there is such a class
type ARun = Run
type AnyChain = Chain


@dataclass(frozen=True)
class Chain[Seen, State](StatefulStrategy[Seen, State]):
    """What every chain has; how it trades is up to its tactic, in a class of its own."""

    steps: tuple[Step, ...]

    def __post_init__(self):
        for x, _ in every_part(x for step in self.steps for x in step.expressions()):
            if isinstance(x, Members) and x is not self.trades:
                raise ValueError(f"{x!r} is about the universe of the chain: put it last there")
        paid = self.step(costs)
        if paid and paid.of.funding != (self.home.kind == "SWAP"):
            much = "perpetuals pay funding: costs(U.fees(maker=, taker=) + funding())"
            raise ValueError(much if self.home.kind == "SWAP" else "only perpetuals pay funding: leave out funding()")
        self.moments()

    def __rshift__(self, step: Step) -> Self:
        return type(self)(follow(self.steps, step))

    def step[S: Step](self, kind: type[S]) -> S | None:
        return next((one for one in self.steps if isinstance(one, kind)), None)

    @property
    def trades(self) -> Expr:
        """The universe."""
        of = self.steps[0]
        assert isinstance(of, universe)
        return of.of

    @property
    def home(self) -> Home:
        return home(self.trades)

    @property
    def entries(self) -> entry_by:
        step = self.step(entry_by)
        assert step is not None
        return step

    @property
    def exits(self) -> Exits:
        step = self.step(exit_by)
        return step.exits if step else Exits()

    def moments(self) -> Moments:
        grid, hedged = self.home.grid, self.step(hedge)
        traded = entries(at(hedged.at), grid) if hedged and hedged.at else None
        return Moments(entries(self.step(at), grid), self.exits.age, bool(self.exits.expressions()), traded)

    def expressions(self) -> list[Expr]:
        return [x for step in self.steps for x in step.expressions()]

    def data(self) -> dict[str, Stream]:
        return streams([*self.expressions(), self.home])

    def schedule(self) -> Moments:
        return self.moments()

    def members(self, d: Market) -> Panel:
        return Reading(d).holds(self.trades)

    def leaves(self) -> Literal["close", "wait", "change"]:
        return POLICIES[self.trades.policy if isinstance(self.trades, Members) else "wait_for_change"]

    def replace(self, **changes: Any) -> AnyChain:
        """
        The same chain with another step, `at=at("4h +1s")`, or another argument of whatever has one of that name,
        `leverage=0.2`. It is what a grid of a sweep names.
        """
        from qx.chains.build import build

        steps = self.steps
        for name, value in changes.items():
            path = _find(steps, name)
            steps = tuple(_changed(one, path, name, value) if one is path[0] else one for one in steps)
        return build(steps)

    def __getattr__(self, name: str) -> Any:
        """A step or an argument by its name: `chain.leverage`."""
        if name.startswith("_") or "steps" not in self.__dict__:
            raise AttributeError(name)
        *_, last = _find(self.steps, name)
        return last if _is(last, name) else getattr(last, name)

    def fees(self) -> dict[str, Fees] | None:
        step = self.step(costs)
        return step.of.fees if step else None

    def names(self, start: str, stop: str) -> tuple[str, ...]:
        """Every instrument that it reads or may trade at a time between."""
        found = [name for one in homes([*self.expressions(), self.home]) for name in one.names(start, stop)]
        return tuple(dict.fromkeys(found))

    def run(self, capital: float = 100_000.0, **more: Any) -> ARun:
        """
        A `qx.Run` with its own instruments and fees; `more` as there. Its universe is the exchange, so what is listed
        later joins a live run, and `members` says who may be opened. `universe=names_of` loads less for a simulation.
        """
        from qx.runs import Run

        fixed = [one.traded(self.fees() or {}) for one in homes([*self.expressions(), self.home])]
        markets = {one.market for one in homes([*self.expressions(), self.home])}
        if all(fixed):
            some = tuple(dict.fromkeys(name for names in fixed for name in names))
        else:
            some = markets.pop() if len(markets) == 1 else names_of
        own = {"fills": called(self.home.stream)} if ":" in self.home.prices else {}
        terms: dict[str, Any] = {"universe": some, "fees": self.fees(), **own, **more}
        return Run(self, capital=capital, **terms)

    def __str__(self) -> str:
        reads = [f"{s.name} of {s.every} from {_days(s.history)} before" for s in self.data().values()]
        left = {"close": "closed at once", "wait": "left to its exits", "change": "closed at its next signal"}
        say = Telling(self.expressions())
        told = lambda kind, instead: step.told(say) if (step := self.step(kind)) else instead
        lines = {
            "Reads": ", ".join(reads),
            "Trades": f"{say(self.trades)}; a position whose instrument leaves is {left[self.leaves()]}",
            "Decides": told(at, f"the end of each bar of {self.home.grid}"),
            "Enters": told(entry_by, ""),
            "Hedges": told(hedge, ""),
            "Exits": ", or ".join(["a signal of 0 or of the other side", *filter(None, [told(exit_by, "")])]),
            "Pays": told(costs, "what the run says"),
        }
        lines = {name: text for name, text in lines.items() if text}
        # after the others, which give the letters
        lines |= {f"  {name}": f"= {text}" for name, text in say.where.items()}
        return "\n".join(f"{name + ('' if name[0] == ' ' else ':'):9}{text}" for name, text in lines.items())


def names_of(chain: Chain, start: str, stop: str) -> tuple[str, ...]:
    """
    The universe of a run that is only simulated: what conditions on things that never change, such as `U.base`, leave
    of an exchange.
    """
    return chain.names(start, stop)


def _days(length: str) -> str:
    return f"{lengths.ns(length) / DAY:.3g} days"


def _is(part: object, name: str) -> bool:
    return isinstance(part, Part) and part.called == name


def _find(steps: tuple[Step, ...], name: str) -> list[Any]:
    """The way to what is called so or has such an argument: a step, its tactic, what that holds."""
    found: list[list[Any]] = []
    names: list[str] = []

    def look(way: list[Any]) -> None:
        part = way[-1]
        own = [f.name for f in fields(part) if f.init]
        if isinstance(part, Part):
            names.append(part.called)
            names.extend(own)
        if _is(part, name) or name in own:
            found.append(way)
        for held in own:
            value = getattr(part, held)
            if isinstance(value, Part) or type(value).__name__ == "Sized":
                look([*way, value])

    for step in steps:
        look([step])
    exact = [way for way in found if _is(way[-1], name)] or found
    if len(exact) != 1:
        many = " and ".join(way[-1].called for way in exact)
        why = f"{many} have it" if exact else f"it has: {', '.join(dict.fromkeys(names))}"
        raise AttributeError(f"this chain has no one {name!r}; {why}")
    return exact[0]


def _changed(part: Any, way: list[Any], name: str, value: Any) -> Any:
    """`part`, the first of `way`, with a new value at its end."""
    if len(way) == 1:
        return value if _is(part, name) else _with(part, name, value)
    held = next(f.name for f in fields(part) if getattr(part, f.name) is way[1])
    return _with(part, held, _changed(way[1], way[1:], name, value))


def _with(part: Any, name: str, value: Any) -> Any:
    if isinstance(part, at):
        given = {f.name: getattr(part, f.name) for f in fields(part)} | {name: value}
        return at(*given.pop("times"), **given)
    return replace(part, **{name: value})
