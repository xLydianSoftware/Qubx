"""What people can ask of a live run: methods of the strategy that `@qx.action` marks, and those that every run has."""

from collections.abc import Callable
from dataclasses import dataclass
from inspect import Parameter, get_annotations, signature
from typing import Any, NamedTuple

# what an action gets when it asks for it by name; anything else is a parameter of its own
GIVEN = ("self", "book", "orders", "state", "names", "run")
TYPES: dict[Any, str] = {str: "string", float: "number", int: "integer", bool: "boolean", list[str]: "array"}


class Asked(NamedTuple):
    """A parameter."""

    type: Any
    default: Any  # `Parameter.empty`: it must be given


@dataclass(frozen=True)
class Action:
    function: Any
    about: str
    read_only: bool = False
    dangerous: bool = False
    category: str = "custom"

    def __post_init__(self):
        if self.read_only and "orders" in self.gets:
            raise TypeError(f"{self.name} is read_only, so it cannot ask for orders")
        for name, asked in self.asks.items():
            if asked.type not in TYPES:
                have = ", ".join(getattr(t, "__name__", str(t)) for t in TYPES)
                raise TypeError(f"{self.name}: say the type of {name}, one of {have}")

    @property
    def name(self) -> str:
        return self.function.__name__

    @property
    def gets(self) -> set[str]:
        return {name for name in signature(self.function).parameters if name in GIVEN}

    @property
    def asks(self) -> dict[str, Asked]:
        types, own = get_annotations(self.function, eval_str=True), signature(self.function).parameters
        return {name: Asked(types.get(name, type(None)), p.default) for name, p in own.items() if name not in GIVEN}

    def described(self) -> dict[str, Any]:
        """As the control server lists it."""
        params = []
        for name, asked in self.asks.items():
            needed = asked.default is Parameter.empty
            about = {"name": name, "type": TYPES[asked.type], "description": f"Parameter: {name}", "required": needed}
            about |= {} if needed else {"default": asked.default}
            params.append(about | ({"items_type": "string"} if asked.type == list[str] else {}))
        return {
            "name": self.name,
            "description": self.about,
            "category": self.category,
            "read_only": self.read_only,
            "dangerous": self.dangerous,
            "params": params,
        }

    def checked(self, given: dict[str, Any]) -> dict[str, Any]:
        """The values that somebody sent, or what is wrong with them."""
        asks = self.asks
        if unknown := given.keys() - asks.keys():
            raise ValueError(f"{self.name} has no parameter {', '.join(sorted(unknown))}; it has: {', '.join(asks)}")
        if missing := [n for n, a in asks.items() if a.default is Parameter.empty and n not in given]:
            raise ValueError(f"{self.name} needs {', '.join(missing)}")
        for name, value in given.items():
            if not _is(value, asks[name].type):
                raise ValueError(f"{self.name}: {name} is {value!r} and should be of type {TYPES[asks[name].type]}")
        return {name: float(value) if asks[name].type is float else value for name, value in given.items()}


def action(about: str, read_only: bool = False, dangerous: bool = False) -> Callable[[Callable], Callable]:
    """
        @qx.action("Close one instrument", dangerous=True)
        def close(self, orders, names, symbol: str) -> str:
            orders.target(names.index(symbol), 0.0)
            return f"{symbol} is being closed"

    A method that people call while the strategy trades live, between two decisions. It is plain Python. By these names
    it gets, if it asks: `book` and `orders`, as `decide` has them; `state`, which it may change; `names`, those of the
    instruments.
    Its other arguments, with a type each, are what the caller sends. What it returns is the answer. A call and its
    orders are in the journal; one that raises changes nothing. `read_only`: it only looks, and is not written down.
    """

    def mark(method: Callable) -> Callable:
        method.__dict__["action"] = Action(method, about, read_only, dangerous)
        return method

    return mark


def actions_of(strategy: Any) -> list[Action]:
    kind = type(strategy)
    found = [getattr(getattr(kind, name), "action", None) for name in dir(kind)]
    return [one for one in found if isinstance(one, Action)]


def _is(value: Any, kind: Any) -> bool:
    if kind == list[str]:
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if kind is float:
        return isinstance(value, int | float) and not isinstance(value, bool) and value == value
    return type(value) is kind
