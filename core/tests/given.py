"""What a strategy of a test returns from `signals` or `state`, without a class for each."""

from collections import namedtuple


def given(**values):
    return namedtuple("Given", values)(**values)
