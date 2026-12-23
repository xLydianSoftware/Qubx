"""A chain in words. What is used twice gets a letter, and is told once below."""

from collections import Counter
from collections.abc import Iterable
from string import ascii_uppercase

from qx.chains.expression import Expr
from qx.chains.fields import Home

# what is shorter than this is told again
SHORT = 20


class Telling:
    """Gives letters to the parts that several places of these expressions use."""

    def __init__(self, some: Iterable[Expr]):
        self._uses: Counter[int] = Counter()
        self._known: list[Expr] = []
        for x in some:
            self._count(x)
        self._letters: dict[int, str] = {}
        self.where: dict[str, str] = {}

    def _count(self, x: Expr) -> None:
        self._uses[id(x)] += 1
        if self._uses[id(x)] == 1:
            self._known.append(x)
            for part in x.parts():
                self._count(part)

    def __call__(self, x: Expr) -> str:
        if letter := self._letters.get(id(x)):
            return letter
        text = x.told(self)
        if self._uses[id(x)] < 2 or (len(text) < SHORT and not (isinstance(x, Home) and x.condition)):
            return text
        # two that read the same are the same
        letter = next((name for name, told in self.where.items() if told == text), None) or self._next()
        self._letters[id(x)] = letter
        self.where[letter] = text
        return letter

    def _next(self) -> str:
        round_, k = divmod(len(self.where), len(ascii_uppercase))
        return ascii_uppercase[k] + (str(round_) if round_ else "")
