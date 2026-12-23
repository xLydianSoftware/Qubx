"""Panel operations: `ts` works along time, `cs` across instruments.

    cs.rank(cs.winsorize(ts.ewm(-ts.change(close.log(), "420d"), "100d")))

Both take and return Panels. NaN and infinity mean unknown: an unknown cell is skipped and never counted as zero.
A statistic of a whole row, such as `cs.mean(x)`, is a Panel of one column: `x - cs.mean(x)` and
`ts.std(cs.mean(x), 20)` both work.
"""

from qx.ops import cs, ts

__all__ = ["cs", "ts"]
