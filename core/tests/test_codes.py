"""The numbers that the engine and Python share."""

from qx import _kernel
from qx.orders import ENDED, LIQUIDATED, REFUSALS, RESTING, SETTLED


def test_a_number_of_one_kind_means_nothing_in_another():
    news = [RESTING, ENDED, *REFUSALS]
    assert len(set(news)) == len(news)
    assert not {SETTLED, LIQUIDATED} & {0, *news}
    assert len(set(REFUSALS.values())) == len(REFUSALS)


def test_commands_leave_room_for_what_is_added_to_them():
    commands = [_kernel.MARKET, _kernel.LIMIT, _kernel.STOP, _kernel.TARGET, _kernel.CANCEL, _kernel.CANCEL_ALL]
    commands += [_kernel.CANCEL_TAG, _kernel.TRANSFER, _kernel.QUOTE_BID, _kernel.QUOTE_ASK, _kernel.AMEND]
    assert len(set(commands)) == len(commands) and max(commands) < _kernel.REDUCE_ONLY
    added = [_kernel.REDUCE_ONLY, _kernel.POST_ONLY, _kernel.IMMEDIATE]
    assert len({sum(added[:k]) for k in range(4)}) == 4
