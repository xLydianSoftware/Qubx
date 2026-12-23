import numpy as np
import pandas as pd
from qx.schedule import At, Every, Session, moment


def stamps(schedule, start, stop):
    times = schedule.times(pd.Timestamp(start), pd.Timestamp(stop))
    return [f"{t:%m-%d %H:%M}" for t in pd.DatetimeIndex(times)]


def test_every_excludes_the_start_and_includes_the_stop():
    assert stamps(Every("8h"), "2024-01-01", "2024-01-02") == ["01-01 08:00", "01-01 16:00", "01-02 00:00"]
    assert stamps(Every("8h", "5min"), "2024-01-01", "2024-01-01 09:00") == ["01-01 00:05", "01-01 08:05"]


def test_local_time_follows_daylight_saving():
    assert stamps(At("16:00", "America/New_York"), "2024-03-09", "2024-03-11") == ["03-09 21:00", "03-10 20:00"]


def test_session_knows_holidays_and_early_closes():
    close = Session("XNYS").close("-5min")
    # Thanksgiving is closed, the day after ends at 13:00 New York
    assert stamps(close, "2024-11-27", "2024-11-30") == ["11-27 20:55", "11-29 17:55"]


def test_is_open_is_about_bar_ends():
    ends = pd.DatetimeIndex(["2024-11-27 14:30", "2024-11-27 14:31", "2024-11-27 21:00", "2024-11-27 21:01"])
    np.testing.assert_array_equal(Session("XNYS").is_open(ends.as_unit("ns").asi8), [False, True, True, False])


def test_the_first_bar_of_a_session():
    ends = pd.date_range("2024-11-27 14:00", "2024-11-29 15:00", freq="30min").as_unit("ns")
    first = Session("XNYS").first(ends.asi8)
    # opens at 14:30 New York winter time, so its first half hour ends at 15:00; the night belongs to the day before
    assert {str(t) for t in ends[first[2:]]} == {"2024-11-27 15:00:00", "2024-11-29 15:00:00"}
    assert ends[first[-2]].day == 27 and ends[first[-1]].day == 29


def test_a_long_grid_keeps_its_last_time():
    times = Every("1D").times(moment("2022-12-01"), moment("2026-12-01"))
    assert len(times) == 1461 and times[-1] == pd.Timestamp("2026-12-01").value
