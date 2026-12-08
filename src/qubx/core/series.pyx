import pandas as pd
import numpy as np
cimport numpy as np
from libc.math cimport isnan, NAN
from cython cimport abs
from typing import Union
from qubx.core.utils import time_to_str, time_delta_to_str, recognize_timeframe
from qubx.utils.time import infer_series_frequency


cdef extern from "math.h":
    float INFINITY


cdef np.ndarray nans(int dims):
    """
    nans(n) is an n length array of NaNs.
    
    :param dims: array size
    :return: nans matrix 
    """
    return NAN * np.ones(dims)


cdef inline long long floor_t64(long long time, long long dt):
    """
    Floor timestamp by dt
    """
    return time - time % dt


cdef inline long long ceil_t64(long long time, long long dt):
    """
    Ceil timestamp by dt
    """
    return time - time % dt + dt


cpdef long long time_as_nsec(time):
    """
    Tries to recognize input time and convert it to nanosec
    """
    if isinstance(time, np.datetime64):
        return time.astype('<M8[ns]').item()
    elif isinstance(time, pd.Timestamp):
        return time.value
    elif isinstance(time, str):
        return np.datetime64(time).astype('<M8[ns]').item()
    return time


cdef class RollingSum:
    """
    Rolling fast summator
    """

    def __init__(self, int period):
        self.period = period
        self.__s = np.zeros(period)
        self.__i = 0
        self.rsum = 0.0
        self.is_init_stage = 1

    cpdef double update(self, double value, short new_item_started):
        if isnan(value):
            return NAN
        sub = self.__s[self.__i]
        if new_item_started:
            self.__i += 1
            if self.__i >= self.period:
                self.__i = 0
                self.is_init_stage = 0
            sub = self.__s[self.__i]
        self.__s[self.__i] = value
        self.rsum -= sub
        self.rsum += value 
        return self.rsum

    def __str__(self):
        return f"rs[{self.period}] = {self.__s} @ {self.__i} -> {self.is_init_stage}"


cdef class Indexed:

    def __init__(self, max_series_length=INFINITY):
        self.max_series_length = max_series_length
        self.values = list()
        self._is_empty = 1

    def __len__(self) -> int:
        return len(self.values)

    def empty(self) -> bool:
        return self._is_empty

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self.values[self._get_index(i)] for i in range(*idx.indices(len(self.values)))]
        return self.values[self._get_index(idx)]

    cdef Py_ssize_t _get_index(self, Py_ssize_t idx) except -1:
        cdef Py_ssize_t n_len = len(self.values)
        if n_len == 0 or (idx > 0 and idx > (n_len - 1)) or (idx < 0 and -idx > n_len):
            raise IndexError(f"Can't find record at index {idx}")
        return (n_len - idx - 1) if idx >= 0 else -(1 + idx)

    cpdef add(self, object v):
        self.values.append(v)
        self._is_empty = 0
        if len(self.values) >= self.max_series_length:
            self.values.pop(0)

    cpdef update_last(self, object v):
        if self.values:
            self.values[-1] = v
        else:
            self.values.append(v)
        self._is_empty = 0

    def set_values(self, new_values: list):
        self._is_empty = False
        self.values = new_values

    def clear(self):
        self.values.clear()
        self._is_empty = 1

    def lookup_idx(self, value, str method) -> int:
        """
        Find value's index in series using specified method.

        - ffill: previous index — equivalent to np.searchsorted(side='right') - 1.
                 Returns -1 if value is below all stored items.
        - bfill: next index — equivalent to np.searchsorted(side='left').
                 Returns -1 if value is above all stored items.

        Implementation note: this is a pure-Cython binary search over the Python
        list `self.values`. It replaces a previous `np.searchsorted` call which
        spent the bulk of its time in `np.asarray(list)` conversion (O(n) per
        call) — `_wrapit` was the dominant hotspot in profiles. Element
        comparisons here go through Python rich comparison, which is fast for
        the int/float scalars actually stored. Behavior matches the original
        for sorted ascending input (the only contract the rest of the codebase
        relies on).
        """
        cdef int n = len(self.values)
        cdef int lo, hi, mid
        cdef int i0

        if method == 'ffill':
            # - rightmost insertion point, then -1
            lo = 0
            hi = n
            while lo < hi:
                mid = (lo + hi) >> 1
                if self.values[mid] <= value:
                    lo = mid + 1
                else:
                    hi = mid
            i0 = lo
            return max(-1, i0 - 1)
        elif method == 'bfill':
            # - leftmost insertion point
            lo = 0
            hi = n
            while lo < hi:
                mid = (lo + hi) >> 1
                if self.values[mid] < value:
                    lo = mid + 1
                else:
                    hi = mid
            i0 = lo
            return -1 if i0 >= n else i0
        else:
            raise ValueError(f"Unsupported method {method}")


global _plot_func


cdef class Locator:
    """
    Locator service class for TimeSeries
    """

    def __init__(self, TimeSeries series):
        self._series = series 

    def __getitem__(self, idx):
        cdef int _nlen = len(self._series)
        cdef int _ix

        if isinstance(idx, slice):

            # - check slice has the same type or None
            if not ((type(idx.start) == type(idx.stop)) or idx.start is None or idx.stop is None):
                raise TypeError(f"Cannot do slice indexing with indexers of different types: [{idx.start} : {idx.stop}]")

            start_idx = 0 if idx.start is None else idx.start

            if isinstance(idx.start, str):
                # - even if start is not found we still want to start from first record
                start_idx = max(self._series.times.lookup_idx(np.datetime64(start_idx, 'ns').item(), 'ffill'), 0)

            if idx.stop is None:
                stop_idx = _nlen
            else: 
                if isinstance(idx.stop, str):
                    _ix = self._series.times.lookup_idx(np.datetime64(idx.stop, 'ns').item(), 'ffill')

                    if _ix < 0 or _ix < start_idx:
                        raise IndexError(f"Stop index {idx.stop} is not found or before start index {idx.start}")
                    
                    stop_idx = min(max(_ix, 0) + 1, _nlen)
                else:
                    stop_idx = min(idx.stop, _nlen)
            
            # print(f" >>>> LOC[{start_idx} : {stop_idx}] stop={stop_idx}")
            return self._series.copy(start_idx, stop_idx)

        elif isinstance(idx, str):
            # - handle single timestamp string
            return self.find(idx)

        return self._series.values[idx]

    def find(self, t: str):
        ix = self._series.times.lookup_idx(np.datetime64(t, 'ns').item(), 'ffill')
        return np.datetime64(self._series.times.values[ix], 'ns'), self._series.values.values[ix]


cdef class TimeSeries:

    def __init__(
        self, str name, timeframe, max_series_length=INFINITY, 
        process_every_update=True, # calculate indicators on every update (tick) - by default
    ) -> None:
        self.name = name
        self.max_series_length = max_series_length
        self.timeframe = recognize_timeframe(timeframe)
        self.times = Indexed(max_series_length)
        self.values = Indexed(max_series_length)
        self.indicators = dict()
        self.calculation_order = []
        # - locator service
        self.loc = Locator(self)

        # - processing every update
        self._process_every_update = process_every_update
        self._last_bar_update_value = NAN
        self._last_bar_update_time = -1

    def __len__(self) -> int:
        return len(self.times)

    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        """
        Make empty TimeSeries instance (no data and indicators)
        """
        return TimeSeries(name, timeframe, max_series_length)

    def copy(self, int start, int stop):
        ts_copy = self._clone_empty(self.name, self.timeframe, self.max_series_length)
        for i in range(start, stop):
            ts_copy._add_new_item(self.times.values[i], self.values.values[i])
        return ts_copy

    def clone(self):
        """
        Clone TimeSeries instance with data without indcators attached
        """
        return self.loc[:]

    def _on_attach_indicator(self, indicator: Indicator, indicator_input: TimeSeries):
        self.calculation_order.append((
            id(indicator_input), indicator, id(indicator)
        ))

    def __getitem__(self, idx):
        return self.values[idx]

    cpdef _add_new_item(self, long long time, object value):
        cdef double v = value
        self.times.add(time)
        self.values.add(v)
        self._is_new_item = True

    cpdef _update_last_item(self, long long time, object value):
        cdef double v = value
        self.times.update_last(time)
        self.values.update_last(v)
        self._is_new_item = False

    def update(self, long long time, double value) -> bool:
        return self._update(time, value)

    cdef int _update(self, long long time, double value) except -1:
        cdef long long item_start_time = floor_t64(time, self.timeframe)
        cdef long long dt

        if not self.times.values:
            self._add_new_item(item_start_time, value)

            # - disable first notification because first item may be incomplete
            self._is_new_item = False
        else:
            dt = time - <long long>self.times.values[-1]
            if dt >= self.timeframe:
                # - add new item
                self._add_new_item(item_start_time, value)

                # - if it's needed to process every tick in indicator
                if self._process_every_update:
                    self._update_indicators(item_start_time, value, True)
                else:
                    # - it's required to update indicators only on closed (formed) bar
                    self._update_indicators(self._last_bar_update_time, self._last_bar_update_value, True)

                # - store last data
                self._last_bar_update_time = item_start_time
                self._last_bar_update_value = value

                return self._is_new_item

            if dt < 0:
                raise ValueError(f"{self.name}.{self.timeframe}: Attempt to update past data at {time_to_str(time)} !")
            self._update_last_item(item_start_time, value)

        # - update indicators by new data
        if self._process_every_update:
            self._update_indicators(item_start_time, value, False)

        # - store last data
        self._last_bar_update_time = item_start_time
        self._last_bar_update_value = value

        return self._is_new_item

    cdef _update_indicators(self, long long time, value, short new_item_started):
        if not self.calculation_order:
            return
        mem = dict()              # store calculated values during this update
        mem[id(self)] = value     # initail value - new data from itself
        for input, indicator, iid in self.calculation_order:
            if input not in mem:
                raise ValueError("> No input data - something wrong in calculation order !")
            # - an Indicator is updated through its C method, other series (Resampler, ...) through Python
            if isinstance(indicator, Indicator):
                mem[iid] = (<Indicator>indicator).update(time, mem[input], new_item_started)
            else:
                mem[iid] = indicator.update(time, mem[input], new_item_started)

    def shift(self, int period):
        """
        Returns shifted series by period
        """
        if period < 0:
            raise ValueError("Only positive shift (from past) period is allowed !")
        return lag(self, period)

    def resample(self, timeframe: str, max_series_length=INFINITY, process_every_update=True) -> TimeSeries:
        """
        Returns resampled series object. This object is linked to original series so all updates in original series will be propagated to resampled one.
        """

        # - check resampling timeframe
        r_timeframe = recognize_timeframe(timeframe)
        if r_timeframe < self.timeframe:
            raise ValueError("Can't resample to lower timeframe !")

        # - check if series already has this resampler
        name = self.name + "." + time_delta_to_str(r_timeframe).lower()
        if name in self.indicators:
            return self.indicators[name]

        return Resampler(name, self, timeframe, max_series_length, process_every_update)

    def diff(self, int period=1):
        """
        Returns differenced series: series[t] - series[t-period]

        Equivalent to: series - series.shift(period)

        :param period: Number of periods to shift for differencing (default 1)
        :return: TimeSeries with differenced values

        Example:
            >>> close_prices.diff()      # First-order differencing
            >>> close_prices.diff(2)     # Second-order differencing
        """
        if period < 1:
            raise ValueError("Period must be positive and greater than zero !")
        return self - self.shift(period)

    def __add__(self, other: Union[TimeSeries, float, int]):
        return plus(self, other)

    def __sub__(self, other: Union[TimeSeries, float, int]):
        return minus(self, other)

    def __mul__(self, other: Union[TimeSeries, float, int]):
        return mult(self, other)

    def __truediv__(self, other: Union[TimeSeries, float, int]):
        return divide(self, other)

    def __lt__(self, other: Union[TimeSeries, float, int]):
        return lt(self, other)

    def __le__(self, other: Union[TimeSeries, float, int]):
        return le(self, other)

    def __gt__(self, other: Union[TimeSeries, float, int]):
        return gt(self, other)

    def __ge__(self, other: Union[TimeSeries, float, int]):
        return ge(self, other)

    def __eq__(self, other: Union[TimeSeries, float, int]):
        return eq(self, other)

    def __ne__(self, other: Union[TimeSeries, float, int]):
        return ne(self, other)

    def __neg__(self):
        return neg(self)

    def __abs__(self):
        return series_abs(self)

    def to_records(self) -> dict:
        ts = [np.datetime64(t, 'ns') for t in self.times[::-1]]
        return dict(zip(ts, self.values[::-1]))

    def to_series(self, length: int | None = None):
        if length is not None:
            # Efficiently extract only the last 'length' values
            total_length = len(self.values)
            if total_length == 0:
                return pd.Series([], index=pd.DatetimeIndex([]), name=self.name, dtype=float)
            
            start_idx = max(0, total_length - length)
            
            # Direct array slicing - no full series creation
            values_subset = self.values.values[start_idx:]
            times_subset = self.times.values[start_idx:]
            
            return pd.Series(
                values_subset, 
                index=pd.DatetimeIndex(times_subset), 
                name=self.name, 
                dtype=float
            )
        else:
            # Current behavior for backward compatibility
            return pd.Series(self.values.values, index=pd.DatetimeIndex(self.times.values), name=self.name, dtype=float)

    def pd(self, length: int | None = None):
        return self.to_series(length)

    def get_indicators(self) -> dict:
        return self.indicators

    def plot(self, *args, **kwargs):
        _timeseries_plot_func(self, *args, **kwargs)

    def __str__(self):
        nl = len(self)
        r = f"{self.name}[{time_delta_to_str(self.timeframe)}] | {nl} records\n"
        hd, tl = 3, 3 
        if nl <= hd + tl:
            hd, tl = nl, 0
        
        for n in range(hd):
            r += f"  {time_to_str(self.times[n], 'ns')} {str(self[n])}\n"
        
        if tl > 0:
            r += "   .......... \n"
            for n in range(-tl, 0):
                r += f"  {time_to_str(self.times[n], 'ns')} {str(self[n])}\n"

        return r

    def __repr__(self):
        return repr(self.pd())


def _wrap_indicator(series: TimeSeries, clz, *args, **kwargs):
    aw = ','.join([a.name if isinstance(a, TimeSeries) else str(a) for a in args])
    if kwargs:
        aw += ',' + ','.join([f"{k}={str(v)}" for k,v in kwargs.items()])
    nn = clz.__name__.lower() + "(" + aw + ")"
    inds = series.get_indicators()
    if nn in inds:
        return inds[nn]
    return clz(nn, series, *args, **kwargs) 


cdef class Indicator(TimeSeries):
    """
    Basic class for indicator that can be attached to TimeSeries
    """

    def __init__(self, str name, TimeSeries series):
        if not name:
            raise ValueError(f" > Name must not be empty for {self.__class__.__name__}!")
        super().__init__(name, series.timeframe, series.max_series_length)
        series.indicators[name] = self
        self.name = name

        # - initialize the initial recalculation flag
        self._is_initial_recalculate = 0

        # - we need to make a empty copy and fill it 
        self.series = self._clone_empty(series.name, series.timeframe, series.max_series_length)
        self.parent = series 
        
        # - notify the parent series that indicator has been attached
        self._on_attach_indicator(self, series)

        # - recalculate indicator on data as if it would being streamed
        self._is_initial_recalculate = 1
        self._initial_data_recalculate(series)
        self._is_initial_recalculate = 0

    def _on_attach_indicator(self, indicator: Indicator, indicator_input: TimeSeries):
        self.parent._on_attach_indicator(indicator, indicator_input)

    def _initial_data_recalculate(self, TimeSeries series):
        for t, v in zip(series.times[::-1], series.values[::-1]):
            self.update(t, v, True)

    cpdef object update(self, long long time, object value, short new_item_started):
        if new_item_started or len(self) == 0:
            self.series._add_new_item(time, value)
            iv = self.calculate(time, value, new_item_started)
            self._add_new_item(time, iv)
        else:
            self.series._update_last_item(time, value)
            iv = self.calculate(time, value, new_item_started)
            self._update_last_item(time, iv)

        return iv

    def calculate(self, long long time, value, short new_item_started) -> object:
        raise ValueError("Indicator must implement calculate() method")

    @classmethod
    def wrap(clz, series:TimeSeries, *args, **kwargs):
        return _wrap_indicator(series, clz, *args, **kwargs)

    @property
    def is_initial_recalculate(self) -> bool:
        """
        Returns True if the indicator is currently in the initial data recalculation phase,
        False otherwise.
        """
        return self._is_initial_recalculate == 1


cdef class IndicatorOHLC(Indicator):
    """
    Extension of indicator class to be used for OHLCV series
    """
    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        return OHLCV(name, timeframe, max_series_length)

    def _copy_internal_series(self, int start, int stop, *origins):
        """
        Helper method to copy internal series data
        """
        t0, t1 = self.times.values[start], self.times.values[stop - 1]
        return [
            o.loc[
                o.times.lookup_idx(t0, 'bfill') : o.times.lookup_idx(t1, 'ffill') + 1
            ] for o in origins
        ]

    def calculate(self, long long time, Bar value, short new_item_started) -> object:
        raise ValueError("Indicator must implement calculate() method")


cdef class Resampler(TimeSeries):
    """
    Resampled timeseries helper - convert all updates from underlying series into higher timeframe series (applying 'last' aggreagation logic)
    """

    def __init__(
        self, str name, TimeSeries series, timeframe, max_series_length=INFINITY, process_every_update=True
    ):
        super().__init__(name, timeframe, max_series_length, process_every_update)

        # - store in indicators dict for caching/lookup
        series.indicators[name] = self

        # - properly attach to calculation chain (propagate to root series)
        # This ensures the Resampler receives updates even when attached to an Indicator
        # We manually propagate up the chain since _on_attach_indicator expects Indicator type
        self._attach_to_calculation_chain(series)

        self._initial_data_recalculate(series)

    def _attach_to_calculation_chain(self, TimeSeries series):
        """Propagate up to root series to ensure updates are received."""
        self._attach_to_root(series, series)

    def _attach_to_root(self, TimeSeries current, TimeSeries input_series):
        """Recursively find root and attach with correct input reference."""
        # If current is an Indicator, go up to its parent
        if isinstance(current, Indicator):
            self._attach_to_root((<Indicator>current).parent, input_series)
        else:
            # Reached root TimeSeries, add entry with input_series as the input source
            current.calculation_order.append((id(input_series), self, id(self)))

    def _initial_data_recalculate(self, TimeSeries series):
        for t, v in zip(series.times[::-1], series.values[::-1]):
            self.update(t, v, True)

    def update(self, long long time, value, short new_item_started) -> object:
        super().update(time, value)


cdef class SeriesCachedValue:
    def __init__(self, TimeSeries ser):
        # - initialize series cache
        self.cached_ser_value = NAN
        self.cached_ser_time = -1
        self.cached_ser_idx = -1
        self.ser = ser

    cdef double value(self, long long time):
        cdef double ser_value
        cdef long long ser_period_start
        cdef int idx

        if len(self.ser) > 0:
            # - calculate period start for volatility timeframe
            ser_period_start = floor_t64(time, self.ser.series.timeframe)

            # - only do lookup when period changes (cache within same period)
            if ser_period_start != self.cached_ser_time:
                idx = self.ser.times.lookup_idx(time, 'ffill')
                if idx >= 0:
                    self.cached_ser_value = self.ser.values.values[idx]
                    self.cached_ser_idx = idx
                else:
                    self.cached_ser_value = NAN
                    self.cached_ser_idx = -1
                self.cached_ser_time = ser_period_start

            ser_value = self.cached_ser_value
        else:
            ser_value = NAN

        return ser_value


cdef class Lag(Indicator):
    cdef int period

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        if len(self.series) <= self.period:
            return NAN
        return self.series[self.period]
     
     
def lag(series:TimeSeries, period: int):
    return Lag.wrap(series, period)


cdef class Abs(Indicator):

    def __init__(self, str name, TimeSeries series):
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        return abs(self.series[0])


def series_abs(series:TimeSeries):
    return Abs.wrap(series)


cdef class Compare(Indicator):
    cdef TimeSeries to_compare 
    cdef double comparable_scalar
    cdef short _cmp_to_series

    def __init__(self, name: str,  original: TimeSeries, comparable: Union[TimeSeries, float, int]):
        if isinstance(comparable, TimeSeries):
            if comparable.timeframe != original.timeframe:
                raise ValueError("Series must be of the same timeframe for performing operation !")
            self.to_compare = comparable
            self._cmp_to_series = 1
        else:
            self.comparable_scalar = comparable
            self._cmp_to_series = 0
        super().__init__(name, original)

    cdef double _operation(self, double a, double b):
        if isnan(a) or isnan(b):
            return NAN
        return +1 if a > b else -1 if a < b else 0

    def _initial_data_recalculate(self, TimeSeries series):
        if self._cmp_to_series:
            r = pd.concat((series.to_series(), self.to_compare.to_series()), axis=1)
            for t, (a, b) in zip(r.index, r.values):
                self.series._add_new_item(t.asm8, a)
                self._add_new_item(t.asm8, self._operation(a, b))
        else:
            r = series.to_series()
            for t, a in zip(r.index, r.values):
                self.series._add_new_item(t.asm8, a)
                self._add_new_item(t.asm8, self._operation(a, self.comparable_scalar))

    cpdef double calculate(self, long long time, double value, short new_item_started):
        if self._cmp_to_series:
            if len(self.to_compare) == 0 or len(self.series) == 0 or time != self.to_compare.times[0]:
                return NAN
            return self._operation(value, self.to_compare[0])
        else:
            if len(self.series) == 0:
                return NAN
            return self._operation(value, self.comparable_scalar)


def compare(series0:TimeSeries, series1:TimeSeries):
    return Compare.wrap(series0, series1)


cdef class Plus(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a + b


cdef class Minus(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a - b


cdef class Mult(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a * b


cdef class Divide(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a / b


cdef class EqualTo(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a == b


cdef class NotEqualTo(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a != b


cdef class LessThan(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a < b


cdef class LessEqualThan(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a <= b


cdef class GreaterThan(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a > b


cdef class GreaterEqualThan(Compare):

    def __init__(self, name: str, original:TimeSeries, comparable: Union[TimeSeries, float, int]):
        super().__init__(name, original, comparable)

    cdef double _operation(self, double a, double b):
        return a >= b


cdef class Neg(Indicator):

    def __init__(self, name: str, series:TimeSeries):
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        return -value


def plus(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return Plus.wrap(series0, series1)


def minus(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return Minus.wrap(series0, series1)


def mult(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return Mult.wrap(series0, series1)


def divide(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return Divide.wrap(series0, series1)


def eq(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return EqualTo.wrap(series0, series1)
    

def ne(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return NotEqualTo.wrap(series0, series1)


def lt(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return LessThan.wrap(series0, series1)


def le(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return LessEqualThan.wrap(series0, series1)


def gt(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return GreaterThan.wrap(series0, series1)


def ge(series0:TimeSeries, series1:Union[TimeSeries, float, int]):
    return GreaterEqualThan.wrap(series0, series1)


def neg(series: TimeSeries):
    return Neg.wrap(series)


cdef class Trade:
    def __init__(self, time, double price, double size, short side=0, long long trade_id=0):
        self.time = time_as_nsec(time)
        self.price = price
        self.size = size
        self.side = side
        self.trade_id = trade_id

    def __repr__(self):
        return "[%s]\t%.5f (%.2f) %s %s" % ( 
            time_to_str(self.time, 'ns'), self.price, self.size, 
            'buy' if self.side == 1 else 'sell' if self.side == -1 else '???',
            str(self.trade_id) if self.trade_id > 0 else ''
        ) 


cdef class Quote:
    def __init__(self, time, double bid, double ask, double bid_size, double ask_size):
        self.time = time_as_nsec(time)
        self.bid = bid
        self.ask = ask
        self.bid_size = bid_size
        self.ask_size = ask_size

    cpdef double mid_price(self):
        return 0.5 * (self.ask + self.bid)

    def __repr__(self):
        return "[%s]\t%.5f (%.2f) | %.5f (%.2f)" % (
            time_to_str(self.time, 'ns'), self.bid, self.bid_size, self.ask, self.ask_size
        )


cdef inline Bar _new_bar(long long time, double open, double high, double low, double close, double volume,
                         double bought_volume, double volume_quote, double bought_volume_quote, int trade_count):
    # - Bar(...) without its Python call: the fields Bar.__init__ sets, from a time already in ns
    cdef Bar b = Bar.__new__(Bar)
    b.time = time
    b.open = open
    b.high = high
    b.low = low
    b.close = close
    b.volume = volume
    b.bought_volume = bought_volume
    b.volume_quote = volume_quote
    b.bought_volume_quote = bought_volume_quote
    b.trade_count = trade_count
    return b


cdef class Bar:

    def __init__(
        self, long long time, double open, double high, double low, double close, 
        double volume, 
        double bought_volume=0.0, 
        double volume_quote=0.0, 
        double bought_volume_quote=0.0, 
        int trade_count=0
    ) -> None:
        self.time = time_as_nsec(time)
        self.open = open
        self.high = high
        self.low = low
        self.close = close
        self.volume = volume
        self.bought_volume = bought_volume
        self.volume_quote = volume_quote
        self.bought_volume_quote = bought_volume_quote
        self.trade_count = trade_count

    cpdef Bar update(self, double price, double volume, double bought_volume=0, double volume_quote=0, double bought_volume_quote=0, int trade_count=0):
        self.close = price
        self.high = max(price, self.high)
        self.low = min(price, self.low)
        self.volume += volume
        self.bought_volume += bought_volume
        self.volume_quote += volume_quote
        self.bought_volume_quote += bought_volume_quote
        self.trade_count += trade_count  # Increment trade count
        return self

    cpdef dict to_dict(self, unsigned short skip_time=0):
        if skip_time:
            return {
                'open': self.open, 'high': self.high, 'low': self.low, 'close': self.close,
                'volume': self.volume, 'bought_volume': self.bought_volume, 
                'volume_quote': self.volume_quote, 'bought_volume_quote': self.bought_volume_quote,
                'trade_count': self.trade_count,
            }
        return {
            'timestamp': np.datetime64(self.time, 'ns'), 
            'open': self.open, 'high': self.high, 'low': self.low, 'close': self.close, 
            'volume': self.volume,
            'bought_volume': self.bought_volume,
            'volume_quote': self.volume_quote,
            'bought_volume_quote': self.bought_volume_quote,
            'trade_count': self.trade_count,
        }

    def __repr__(self):
        return "[%s] {o:%f | h:%f | l:%f | c:%f | v:%f}" % (
            time_to_str(self.time, 'ns'), self.open, self.high, self.low, self.close, self.volume
        )


cdef class OrderBook:

    def __init__(self, long long time, top_bid: float, top_ask: float, tick_size: float, bids: np.ndarray, asks: np.ndarray):
        self.time = time_as_nsec(time)
        self.top_bid = top_bid
        self.top_ask = top_ask
        self.tick_size = tick_size
        self.bids = bids
        self.asks = asks
    
    def __repr__(self):
        return f"[{time_to_str(self.time, 'ns')}] {self.top_bid} ({self.bids[0]}) | {self.top_ask} ({self.asks[0]})"
    
    cpdef Quote to_quote(self):
        cdef double bid_size = self.bids[0]
        cdef double ask_size = self.asks[0]
        return Quote(self.time, self.top_bid, self.top_ask, bid_size, ask_size)
    
    cpdef double mid_price(self):
        return 0.5 * (self.top_ask + self.top_bid)


cdef class TradeArray:
    """
    Array-based container for trades with efficient statistics tracking.
    """
    
    def __init__(self, data=None, int initial_capacity=1000):
        # Statistics fields
        self.time = 0                    # last trade time
        self.total_size = 0.0           # total traded volume
        self.buy_size = 0.0            # total buy volume
        self.sell_size = 0.0           # total sell volume
        self.min_buy_price = INFINITY   # minimum buy price
        self.max_buy_price = -INFINITY  # maximum buy price
        self.min_sell_price = INFINITY  # minimum sell price
        self.max_sell_price = -INFINITY # maximum sell price

        # Initialize from numpy array if provided
        if data is not None:
            if not isinstance(data, np.ndarray):
                raise TypeError("data must be a numpy array")
            
            expected_dtype = np.dtype([
                ('timestamp', 'i8'),      # timestamp in nanoseconds
                ('price', 'f8'),     # trade price
                ('size', 'f8'),      # trade size
                ('side', 'i1'),      # trade side (1: buy, -1: sell)
            ])
            
            if data.dtype != expected_dtype:
                # Try to convert the input array to our dtype
                try:
                    data = data.astype(expected_dtype)
                except:
                    raise ValueError(f"Cannot convert input array to required dtype: {expected_dtype}")
            
            self.trades = data
            self.size = len(data)
            self._capacity = len(data)
            
            # Calculate initial statistics using optimized C method
            self._calculate_statistics(0, self.size)
            
        else:
            # Create new array only if no data provided
            self.trades = np.zeros(initial_capacity, dtype=[
                ('timestamp', 'i8'),      # timestamp in nanoseconds
                ('price', 'f8'),     # trade price
                ('size', 'f8'),      # trade size
                ('side', 'i1'),      # trade side (1: buy, -1: sell)
            ])
            self.size = 0
            self._capacity = initial_capacity

    cdef void _calculate_statistics(self, int start_idx, int end_idx):
        """
        Calculate statistics for trades in range [start_idx, end_idx)
        Using pure C types for maximum performance
        """
        cdef int i
        cdef double price, size
        cdef char side
        cdef long long t
        
        # Reset statistics if starting from beginning
        if start_idx == 0:
            self.total_size = 0.0
            self.buy_size = 0.0
            self.sell_size = 0.0
            self.min_buy_price = INFINITY
            self.max_buy_price = -INFINITY
            self.min_sell_price = INFINITY
            self.max_sell_price = -INFINITY
            self.time = 0
        
        for i in range(start_idx, end_idx):
            t = self.trades[i]['timestamp']
            price = self.trades[i]['price']
            size = self.trades[i]['size']
            side = self.trades[i]['side']
            
            self.total_size += size
            
            if side > 0:  # Buy trade
                self.buy_size += size
                if price < self.min_buy_price:
                    self.min_buy_price = price
                if price > self.max_buy_price:
                    self.max_buy_price = price
            else:  # Sell trade
                self.sell_size += size
                if price < self.min_sell_price:
                    self.min_sell_price = price
                if price > self.max_sell_price:
                    self.max_sell_price = price
        
        if end_idx > start_idx:
            self.time = self.trades[end_idx - 1]['timestamp']

    cpdef tuple traded_range_from(self, long long time):
        """
        Calculate min and max prices for trades from given time
        Returns tuple of (min_buy_price, max_buy_price, min_sell_price, max_sell_price)
        """
        cdef int i
        cdef char side
        cdef float price
        cdef float min_buy_price = INFINITY
        cdef float max_buy_price = -INFINITY
        cdef float min_sell_price = INFINITY
        cdef float max_sell_price = -INFINITY

        # - speedup if time is before first trade
        if time <= self.trades[0]['timestamp']:
            return self.min_buy_price, self.max_buy_price, self.min_sell_price, self.max_sell_price

        if time <= self.trades[self.size - 1]['timestamp']:
            for i in range(0, self.size):
                t = self.trades[i]['timestamp']
                if t < time:
                    continue

                price = self.trades[i]['price']
                side = self.trades[i]['side']
                if side > 0:  # buy trade
                    min_buy_price = min(min_buy_price, price)
                    max_buy_price = max(max_buy_price, price)
                else:  # sell trade
                    min_sell_price = min(min_sell_price, price)
                    max_sell_price = max(max_sell_price, price)

        return min_buy_price, max_buy_price, min_sell_price, max_sell_price

    cdef void _ensure_capacity(self, int required_size):
        if required_size >= self._capacity:
            new_capacity = max(self._capacity * 2, required_size + 1)
            new_trades = np.zeros(new_capacity, dtype=self.trades.dtype)
            new_trades[:self.size] = self.trades[:self.size]
            self.trades = new_trades
            self._capacity = new_capacity
    
    cpdef void add(self, long long time, double price, double size, short side):
        self._ensure_capacity(self.size + 1)
        
        # Add trade to array
        self.trades[self.size] = (time, price, size, side)
        self.size += 1
        
        # Update statistics using the optimized method for single trade
        self._calculate_statistics(self.size - 1, self.size)

    cpdef void clear(self):
        """Reset the trade array and all statistics"""
        self.size = 0
        self.time = 0
        self.total_size = 0.0
        self.buy_size = 0.0
        self.sell_size = 0.0
        self.min_buy_price = INFINITY
        self.max_buy_price = -INFINITY
        self.min_sell_price = INFINITY
        self.max_sell_price = -INFINITY
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        """Get a single trade by index. For array/slice access, use the trades attribute directly."""
        if isinstance(idx, slice):
            raise TypeError("Slice access not supported. Use trades attribute for array access.")
        if idx < 0:
            idx = self.size + idx
        if idx >= self.size:
            raise IndexError("Trade index out of range")
        # Convert numpy record to Trade object
        record = self.trades[idx]
        return Trade(record['timestamp'], record['price'], record['size'], record['side'])
    
    def __repr__(self):
        _s = time_to_str(self.trades[0][0]) if len(self.trades) > 0 else ''
        _e = time_to_str(self.trades[self.size - 1][0]) if len(self.trades) > 0 else ''
        return f"TradeArray({_s} - {_e}, size={self.size}, volume={self.total_size:.1f}, buys={self.buy_size:.1f}, sells={self.sell_size:.1f})"

    
cdef long long _bar_time_key(Bar bar):
    return bar.time

# TODO: move OHLC series and IndocatorOHLC under new GenericSeries API
cdef class OHLCV(TimeSeries):

    def __init__(self, str name, timeframe, max_series_length=INFINITY) -> None:
        super().__init__(name, timeframe, max_series_length)
        self.open = TimeSeries('open', timeframe, max_series_length)
        self.high = TimeSeries('high', timeframe, max_series_length)
        self.low = TimeSeries('low', timeframe, max_series_length)
        self.close = TimeSeries('close', timeframe, max_series_length)
        self.volume = TimeSeries('volume', timeframe, max_series_length)
        self.bvolume = TimeSeries('bvolume', timeframe, max_series_length)
        self.volume_quote = TimeSeries('volume_quote', timeframe, max_series_length)
        self.bvolume_quote = TimeSeries('bvolume_quote', timeframe, max_series_length)
        self.trade_count = TimeSeries('trade_count', timeframe, max_series_length)
        self.columns = {
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "bvolume": self.bvolume,
            "volume_quote": self.volume_quote,
            "bvolume_quote": self.bvolume_quote,
            "trade_count": self.trade_count,
        }

    def __getitem__(self, idx):
        if isinstance(idx, str):
            return self.columns[idx]
        return super().__getitem__(idx)

    cpdef object append_data(self, 
                    np.ndarray times, 
                    np.ndarray opens,
                    np.ndarray highs,
                    np.ndarray lows,
                    np.ndarray closes,
                    np.ndarray volumes,
                    np.ndarray bvolumes,
                    np.ndarray volume_quotes,
                    np.ndarray bought_volume_quotes,
                    np.ndarray trade_counts
                ):
        cdef long long t
        cdef short _conv
        cdef short _upd_inds, _has_vol, _has_vol_quote, _has_bvol_quote, _has_trade_count
        cdef Bar b 

        # - check if volume data presented
        _has_vol = len(volumes) > 0
        _has_bvol = len(bvolumes) > 0
        _has_vol_quote = len(volume_quotes) > 0
        _has_bvol_quote = len(bought_volume_quotes) > 0
        _has_trade_count = len(trade_counts) > 0

        # - check if need to convert time to nanosec
        _conv = 0
        if not isinstance(times[0].item(), long):
            _conv = 1

        # - check if need to update any indicators
        _upd_inds = 0
        if (
            len(self.indicators) > 0 or 
            len(self.open.indicators) > 0 or 
            len(self.high.indicators) > 0 or
            len(self.low.indicators) > 0 or 
            len(self.close.indicators) > 0 or
            len(self.volume.indicators) > 0
        ):
            _upd_inds = 1

        for i in range(len(times)):
            if _conv:
                t = times[i].astype('datetime64[ns]').item()
            else:
                t = times[i].item()

            b = Bar(
                t, opens[i], highs[i], lows[i], closes[i], 
                volume=volumes[i] if _has_vol else 0, 
                bought_volume=bvolumes[i] if _has_bvol else 0,
                volume_quote=volume_quotes[i] if _has_vol_quote else 0,
                bought_volume_quote=bought_volume_quotes[i] if _has_bvol_quote else 0,
                trade_count=trade_counts[i] if _has_trade_count else 0
            )
            self._add_new_item(t, b)

            if _upd_inds:
                self._update_indicators(t, b, True)

        return self

    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        return OHLCV(name, timeframe, max_series_length)

    cpdef _add_new_item(self, long long time, object bar):
        cdef Bar value = <Bar?>bar
        self.times.add(time)
        self.values.add(value)
        self.open._add_new_item(time, value.open)
        self.high._add_new_item(time, value.high)
        self.low._add_new_item(time, value.low)
        self.close._add_new_item(time, value.close)
        self.volume._add_new_item(time, value.volume)
        self.bvolume._add_new_item(time, value.bought_volume)
        self.volume_quote._add_new_item(time, value.volume_quote)
        self.bvolume_quote._add_new_item(time, value.bought_volume_quote)
        self.trade_count._add_new_item(time, value.trade_count)
        self._is_new_item = True

    cpdef _update_last_item(self, long long time, object bar):
        cdef Bar value = <Bar?>bar
        self.times.update_last(time)
        self.values.update_last(value)
        self.open._update_last_item(time, value.open)
        self.high._update_last_item(time, value.high)
        self.low._update_last_item(time, value.low)
        self.close._update_last_item(time, value.close)
        self.volume._update_last_item(time, value.volume)
        self.bvolume._update_last_item(time, value.bought_volume)
        self.volume_quote._update_last_item(time, value.volume_quote)
        self.bvolume_quote._update_last_item(time, value.bought_volume_quote)
        self.trade_count._update_last_item(time, value.trade_count)
        self._is_new_item = False

    cpdef short update(self, long long time, double price, double volume=0.0, double bvolume=0.0,
                      double volume_quote=0.0, double bought_volume_quote=0.0, int trade_count=0):
        cdef Bar b
        cdef long long bar_start_time = floor_t64(time, self.timeframe)
        cdef long long _dt = 0

        if not self.times.values:
            self._add_new_item(bar_start_time, _new_bar(bar_start_time, price, price, price, price, volume, bvolume,
                                                        volume_quote, bought_volume_quote, trade_count))

            # Here we disable first notification because first item may be incomplete
            self._is_new_item = False

        elif (_dt := time - <long long>self.times.values[-1]) >= self.timeframe:
            b = _new_bar(bar_start_time, price, price, price, price, volume, bvolume, volume_quote, bought_volume_quote,
                         trade_count)

            # - add new item
            self._add_new_item(bar_start_time, b)

            # - update indicators
            self._update_indicators(bar_start_time, b, True)

            return self._is_new_item
        else:
            if _dt < 0:
                raise ValueError(f"Attempt to update past data at {time_to_str(time)} !")

            self._update_last_item(bar_start_time, (<Bar>self.values.values[-1]).update(price, volume, bvolume,
                                                                  volume_quote, bought_volume_quote,
                                                                  trade_count))

        # - update indicators by new data
        self._update_indicators(bar_start_time, self.values.values[-1], False)

        return self._is_new_item

    cpdef short update_by_bar(
        self, long long time, double open, double high, double low, double close, 
        double vol_incr=0.0, double b_vol_incr=0.0, double volume_quote=0.0, double bought_volume_quote=0.0, int trade_count=0, short is_incremental=1
    ):
        cdef Bar b
        cdef Bar l_bar
        cdef long long bar_start_time = floor_t64(time, self.timeframe)

        if not self.times.values:
            self._add_new_item(bar_start_time, _new_bar(bar_start_time, open, high, low, close, vol_incr, b_vol_incr, volume_quote, bought_volume_quote, trade_count))

            # Here we disable first notification because first item may be incomplete
            self._is_new_item = False

        elif time - <long long>self.times.values[-1] >= self.timeframe:
            b = _new_bar(bar_start_time, open, high, low, close, vol_incr, b_vol_incr, volume_quote, bought_volume_quote, trade_count)

            # - add new item
            self._add_new_item(bar_start_time, b)

            # - update indicators
            self._update_indicators(bar_start_time, b, True)

            return self._is_new_item
        else:
            # - skip past-data bars: when live feed sends a final closed bar after
            # - the series has already advanced to a newer bar (e.g. via update_by_bars)
            if time - <long long>self.times.values[-1] < 0:
                return False

            l_bar = <Bar>self.values.values[-1]
            l_bar.high = max(high, l_bar.high)
            l_bar.low = min(low, l_bar.low)
            l_bar.close = close
            if is_incremental:
                l_bar.volume += vol_incr
                l_bar.volume_quote += volume_quote
                l_bar.bought_volume += b_vol_incr
                l_bar.bought_volume_quote += bought_volume_quote
                l_bar.trade_count += trade_count
            else:
                l_bar.volume = vol_incr
                l_bar.volume_quote = volume_quote
                l_bar.bought_volume = b_vol_incr
                l_bar.bought_volume_quote = bought_volume_quote
                l_bar.trade_count = trade_count

            self._update_last_item(bar_start_time, l_bar)

        # # - update indicators by new data
        self._update_indicators(bar_start_time, self.values.values[-1], False)

        return self._is_new_item
    
    def insert(self, Bar bar) -> bool:
        """
        Write `bar` as it is, without merging it into a bar already there. A bar starting where the last
        bar starts replaces it in every field, and the indicators recompute their last value from it; a
        later bar is added; an earlier one is ignored.

        Returns:
            True if a new bar was added
        """
        cdef long long bar_start_time = floor_t64(bar.time, self.timeframe)
        cdef Bar b
        if not self.times or bar_start_time != self.times[0]:
            return bool(self.update_by_bar(
                bar.time, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.bought_volume,
                bar.volume_quote, bar.bought_volume_quote, bar.trade_count,
            ))

        b = Bar(
            bar_start_time, bar.open, bar.high, bar.low, bar.close, volume=bar.volume, bought_volume=bar.bought_volume,
            volume_quote=bar.volume_quote, bought_volume_quote=bar.bought_volume_quote, trade_count=bar.trade_count,
        )
        self._update_last_item(bar_start_time, b)
        # - _update_indicators feeds the open series only when a bar starts
        self.open._update_indicators(bar_start_time, b.open, False)
        self._update_indicators(bar_start_time, b, False)
        return False

    cpdef object update_by_bars(self, list bars):
        """
        Update the OHLCV series with a list of bars, handling both new bars and updates to existing bars.
        
        This method efficiently handles historical data by:
        1. For non-historical data: simply using update_by_bar for each bar
        2. For historical data:
           a. Separating bars into historical (before newest existing) and future (after newest existing)
           b. Creating a new temporary series with historical + existing bars
           c. Replacing the original series buffers with the temporary series buffers
           d. Updating the original series with future bars to ensure indicators are updated
        
        This approach avoids the need to clone indicators and recalculate them from scratch.
        
        Args:
            bars: List of Bar objects to add or update
        
        Returns:
            self: Returns self for method chaining
        """
        if not bars:
            return self
        
        # Sort bars by time (oldest first)
        cdef list new_bars = sorted(bars, key=_bar_time_key)
        cdef Bar bar
        
        # If no new bars, return early
        if not new_bars:
            return self
        
        if len(self.times) == 0:
            for bar in new_bars:
                self.update_by_bar(bar.time, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.bought_volume, bar.volume_quote, bar.bought_volume_quote, bar.trade_count)
            return self
        
        # Check if we have historical bars (bars older than our newest data)
        cdef bint has_historical_bars = False

        cdef long long newest_time = self.times[0]
        cdef long long oldest_time = self.times[-1]

        for bar in new_bars:
            if bar.time < newest_time:
                has_historical_bars = True
                break
        
        # If we don't have historical bars, use the standard update method for efficiency
        if not has_historical_bars:
            for bar in new_bars:
                self.update_by_bar(bar.time, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.bought_volume, bar.volume_quote, bar.bought_volume_quote, bar.trade_count)
            return self
        
        # We have historical bars, so we need a more complex approach
        
        # 1. Separate historical bars from future bars
        cdef list historical_bars = []
        cdef list future_bars = []
        
        for bar in new_bars:
            if len(self.times) == 0 or bar.time < oldest_time:
                historical_bars.append(bar)
            elif bar.time >= newest_time:
                future_bars.append(bar)
        
        # 2. Create a new temporary series
        cdef OHLCV temp_series = OHLCV(self.name, self.timeframe, self.max_series_length)
        
        # 3. Add historical bars to the temporary series
        for bar in historical_bars:
            temp_series.update_by_bar(
                bar.time, bar.open, bar.high, bar.low, bar.close, 
                bar.volume, 
                bar.bought_volume,
                bar.volume_quote,
                bar.bought_volume_quote,
                bar.trade_count
            )
        
        # 4. Add existing bars to the temporary series
        df = self.to_series()
        temp_series.append_data(
            df.index.values,
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values,
            df['volume'].values,
            df['bought_volume'].values,
            df['volume_quote'].values,
            df['bought_volume_quote'].values,
            df['trade_count'].values
        )
        
        # 5. Replace the original series buffers with the temporary series buffers
        for field in [
            self, self.open, self.high, self.low, self.close, 
            self.volume, self.bvolume, self.volume_quote, self.bvolume_quote, self.trade_count
        ]:
            field.times.clear()
            field.values.clear()
        
        # Set the new data using a loop for all fields
        for field, temp_field in [
            (self, temp_series),
            (self.open, temp_series.open),
            (self.high, temp_series.high),
            (self.low, temp_series.low),
            (self.close, temp_series.close),
            (self.volume, temp_series.volume),
            (self.bvolume, temp_series.bvolume),
            (self.volume_quote, temp_series.volume_quote),
            (self.bvolume_quote, temp_series.bvolume_quote),
            (self.trade_count, temp_series.trade_count),
        ]:
            field.times.set_values(temp_field.times.values)
            field.values.set_values(temp_field.values.values)
        
        # 6. Update with future bars to ensure indicators are updated
        for bar in future_bars:
            # Use is_incremental=0 for bars matching newest_time to avoid double-counting (they're already in temp_series)
            # Use is_incremental=1 for bars newer than newest_time to allow proper aggregation from lower timeframes
            is_incremental = 0 if bar.time == newest_time else 1
            self.update_by_bar(bar.time, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.bought_volume, bar.volume_quote, bar.bought_volume_quote, bar.trade_count, is_incremental=is_incremental)
        
        return self

    # - TODO: need to check if it's safe to drop value series (series of Bar) to avoid duplicating data
    # def __getitem__(self, idx):
    #     if isinstance(idx, slice):
    #         return [
    #             Bar(self.times[i], self.open[i], self.high[i], self.low[i], self.close[i], self.volume[i])
    #         for i in range(*idx.indices(len(self.times)))
    #     ]
    #     return Bar(self.times[idx], self.open[idx], self.high[idx], self.low[idx], self.close[idx], self.volume[idx])

    cpdef _update_indicators(self, long long time, value, short new_item_started):
        TimeSeries._update_indicators(self, time, value, new_item_started)
        if new_item_started:
            self.open._update_indicators(time, value.open, new_item_started)
        self.close._update_indicators(time, value.close, new_item_started)
        self.high._update_indicators(time, value.high, new_item_started)
        self.low._update_indicators(time, value.low, new_item_started)
        self.volume._update_indicators(time, value.volume, new_item_started)
        self.bvolume._update_indicators(time, value.bought_volume, new_item_started)
        self.volume_quote._update_indicators(time, value.volume_quote, new_item_started)
        self.bvolume_quote._update_indicators(time, value.bought_volume_quote, new_item_started)
        self.trade_count._update_indicators(time, value.trade_count, new_item_started)

    def resample(self, timeframe: str, max_series_length=INFINITY) -> OHLCV:
        """
        Returns resampled OHLCV series.
        """
        # - check resampling timeframe
        r_timeframe = recognize_timeframe(timeframe)
        if r_timeframe < self.timeframe:
            raise ValueError("Can't resample OHLCV series to lower timeframe !")

        # - check if series already has this resampler
        name = self.name + "." + time_delta_to_str(r_timeframe).lower() + "_wrapper"
        if name in self.indicators:
            return self.indicators[name]

        return ResamplerOHLC(name, self, timeframe, max_series_length)

    def to_series(self, length: int | None = None) -> pd.DataFrame:
        df = pd.DataFrame({
            'open': self.open.to_series(length),                         # Each handles its own slicing
            'high': self.high.to_series(length),
            'low': self.low.to_series(length),
            'close': self.close.to_series(length),
            'volume': self.volume.to_series(length),                     # total volume
            'bought_volume': self.bvolume.to_series(length),             # bought volume
            'volume_quote': self.volume_quote.to_series(length),         # quote asset volume
            'bought_volume_quote': self.bvolume_quote.to_series(length), # bought quote volume
            'trade_count': self.trade_count.to_series(length),           # number of trades
        })
        df.index.name = 'timestamp'
        return df

    def pd(self, length: int | None = None) -> pd.DataFrame:
        return self.to_series(length)

    @staticmethod
    def from_dataframe(object df_p, str name="ohlc"):
        if not isinstance(df_p, pd.DataFrame):
            ValueError(f"Input must be a pandas DataFrame, got {type(df_p).__name__}")

        _ohlc = OHLCV(name, infer_series_frequency(df_p).item())
        _has_count = "count" in df_p.columns
        for t in df_p.itertuples():
            _ohlc.update_by_bar(
                time=t.Index.asm8, open=t.open, high=t.high, low=t.low, close=t.close, 
                vol_incr=getattr(t, "volume", 0.0), 
                b_vol_incr=getattr(t, "taker_buy_volume", 0.0), 
                volume_quote=getattr(t, "quote_volume", 0.0), 
                bought_volume_quote=getattr(t, "taker_buy_quote_volume", 0.0), 
                trade_count=t.count if _has_count else 0,
            )
        return _ohlc

    def to_records(self) -> dict:
        ts = [np.datetime64(t, 'ns') for t in self.times[::-1]]
        bs = [v.to_dict(skip_time=True) for v in self.values[::-1]]
        return dict(zip(ts, bs))


cdef class ResamplerOHLC(OHLCV):
    """
    Derived resampled OHLCV timeseries - convert all updates from underlying series into higher timeframe (apply 'last' aggregation logic)

    Note: This class uses a custom wrapper indicator to receive Bar updates from parent OHLCV series.
    """

    def __init__(
        self, str name, OHLCV ohlc, timeframe, max_series_length=INFINITY
    ):
        super().__init__(name, timeframe, max_series_length)

        # - attach a wrapper indicator that will forward Bar updates to this series
        wrapper = _ResampleOHLCWrapper(name + "_wrapper", ohlc, self)
        ohlc.indicators[name] = wrapper
        ohlc.calculation_order.append((id(ohlc), wrapper, id(wrapper)))

        # - initial recalc
        self.update_by_bars(ohlc[::-1])


cdef class _ResampleOHLCWrapper:
    """
    Internal wrapper indicator that receives Bar objects from parent OHLCV
    and forwards them to ResampleOHLC via update_by_bar.
    """
    cdef public str name
    cdef public OHLCV source
    cdef public ResamplerOHLC target

    def __init__(self, str name, OHLCV source, ResamplerOHLC target):
        self.name = name
        self.source = source
        self.target = target

    def update(self, long long time, Bar value, short new_item_started):
        """
        Called by indicator system with Bar objects from parent OHLCV.
        """
        return self.target.update_by_bar(
            value.time, value.open, value.high, value.low, value.close,
            value.volume, value.bought_volume,
            value.volume_quote, value.bought_volume_quote,
            value.trade_count
        )


cdef class GenericSeries(TimeSeries):
    """
    Generic series for storing any Timestamped data type (Quote, Trade, FundingRate, etc.).
    Unlike OHLCV which decomposes Bar into component series, this stores complete objects.

    Example usage:
        ser = GenericSeries("BTCUSDT", "5Min")
        ser.update(Quote(time, bid=100, ask=101, bid_size=10, ask_size=10))
        ser.update(Quote(time2, bid=102, ask=103, bid_size=12, ask_size=11))
        print(ser[0])  # - latest quote
    """

    def __init__(self, str name, timeframe, max_series_length=INFINITY) -> None:
        super().__init__(name, timeframe, max_series_length)

    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        """
        Make empty GenericSeries instance (no data and indicators)
        """
        return GenericSeries(name, timeframe, max_series_length)

    cpdef _add_new_item(self, long long time, object value):
        self.times.add(time)
        self.values.add(value)
        self._is_new_item = True

    cpdef _update_last_item(self, long long time, object value):
        self.times.update_last(time)
        self.values.update_last(value)
        self._is_new_item = False

    cpdef short update(self, object timestamped_obj):
        """
        Update series with a Timestamped object.

        Args:
            timestamped_obj: Any object with a .time attribute (Quote, Trade, FundingRate, etc.)

        Returns:
            True if a new item was started, False if existing item was updated
        """
        cdef long long time = time_as_nsec(timestamped_obj.time)
        cdef long long item_start_time = floor_t64(time, self.timeframe)

        if not self.times:
            self._add_new_item(item_start_time, timestamped_obj)

            # - disable first notification because first item may be incomplete
            self._is_new_item = False

        elif (_dt := time - self.times[0]) >= self.timeframe:
            # - add new item
            self._add_new_item(item_start_time, timestamped_obj)

            # - update indicators
            self._update_indicators(item_start_time, timestamped_obj, True)

            return self._is_new_item
        else:
            if _dt < 0:
                raise ValueError(f"{self.name}.{self.timeframe}: Attempt to update past data at {time_to_str(time)} !")

            self._update_last_item(item_start_time, timestamped_obj)

        # - update indicators by new data
        self._update_indicators(item_start_time, timestamped_obj, False)

        return self._is_new_item

    def to_series(self, length: int | None = None):
        if len(self.values.values) == 0:
            return pd.DataFrame()

        q0 = self.values.values[0]
        cols = []
        _s_dict = q0.__class__.__dict__ | getattr(q0, "__dict__", {})
        for k,v in _s_dict.items():
            if not k.startswith("__") and k!="time" and not callable(v):
                cols.append(k)
        df = {}
        for q in self.values.values:
            df[pd.Timestamp(q.time)] = {k: getattr(q, k) for k in cols}

        df = pd.DataFrame.from_dict(df, orient="index")
        df.index.name = "time"
        return df


cdef class ColumnarSeries(GenericSeries):
    """
    Series that decomposes objects into column TimeSeries (like OHLCV but with dynamic columns).

    When update() is called with an object:
    1. Store the complete object (like GenericSeries)
    2. Also update child TimeSeries for each column

    Use attribute access to get child TimeSeries by column name.

    Example usage:
        ser = ColumnarSeries("BTCUSDT", "1h", ["buy_volume", "sell_volume", "ratio"])
        ser.update(TimestampedDict(time=t, data={"buy_volume": 100, "sell_volume": 80, "ratio": 1.25}))

        # Access column as TimeSeries
        ratio_ts = ser.ratio  # Returns TimeSeries
        sma = ta.Sma.wrap(ser.ratio, 20)  # Attach indicator to column
    """

    def __init__(self, str name, timeframe, list columns, max_series_length=INFINITY) -> None:
        super().__init__(name, timeframe, max_series_length)
        self._column_names = columns
        self._columns = {}

        # Create child TimeSeries for each column (like OHLCV does)
        for col in columns:
            self._columns[col] = TimeSeries(col, timeframe, max_series_length)

    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        """Make empty ColumnarSeries instance (no data and indicators)"""
        return ColumnarSeries(name, timeframe, self._column_names, max_series_length)

    cdef double _get_column_value(self, object value, str col):
        """Extract column value from the object."""
        cdef object data

        # TimestampedDict style: has .data dict attribute
        if hasattr(value, 'data'):
            data = value.data
            if isinstance(data, dict):
                return float(data.get(col, NAN))

        # Object with direct attributes
        if hasattr(value, col):
            return float(getattr(value, col))

        # Plain dict
        if isinstance(value, dict):
            return float(value.get(col, NAN))

        return NAN

    cpdef _add_new_item(self, long long time, object value):
        """Override to propagate to child series."""
        # Call parent to store complete object
        GenericSeries._add_new_item(self, time, value)

        # Propagate to child TimeSeries
        cdef str col
        cdef TimeSeries ts
        cdef double v
        for col, ts in self._columns.items():
            v = self._get_column_value(value, col)
            ts._add_new_item(time, v)

    cpdef _update_last_item(self, long long time, object value):
        """Override to propagate to child series."""
        # Call parent
        GenericSeries._update_last_item(self, time, value)

        # Propagate to child TimeSeries
        cdef str col
        cdef TimeSeries ts
        cdef double v
        for col, ts in self._columns.items():
            v = self._get_column_value(value, col)
            ts._update_last_item(time, v)

    cpdef _update_indicators(self, long long time, object value, short new_item_started):
        """Override to propagate indicator updates to child series (like OHLCV does)."""
        # Update indicators on self
        GenericSeries._update_indicators(self, time, value, new_item_started)

        # Propagate to child series
        cdef str col
        cdef TimeSeries ts
        cdef double v
        for col, ts in self._columns.items():
            v = self._get_column_value(value, col)
            ts._update_indicators(time, v, new_item_started)

    def __getattr__(self, str name):
        """Return child TimeSeries for column access."""
        if name.startswith('_'):
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

        if name in self._columns:
            return self._columns[name]

        raise AttributeError(f"'{type(self).__name__}' has no column '{name}'")

    def __getitem__(self, idx):
        """Support both index access and column name access."""
        if isinstance(idx, str):
            if idx in self._columns:
                return self._columns[idx]
            raise KeyError(f"No column named '{idx}'")
        return GenericSeries.__getitem__(self, idx)

    def get_indicators(self):
        """Return indicators from self and all child series."""
        cdef dict all_indicators = dict(GenericSeries.get_indicators(self))
        cdef str col
        cdef TimeSeries ts
        cdef str k
        for col, ts in self._columns.items():
            for k, v in ts.get_indicators().items():
                all_indicators[f"{col}.{k}"] = v
        return all_indicators

    @property
    def columns(self):
        """Return dict of column name -> TimeSeries."""
        return self._columns

    @property
    def column_names(self):
        """Return list of column names."""
        return self._column_names


cdef class BundledSeries(TimeSeries):
    """
    Virtual series that bundles fields from multiple source TimeSeries.
    Subscribes to ALL source series - triggers indicators when ANY source updates.

    When any source updates, gathers latest values from all sources into a dict
    and triggers attached indicators with this bundled value.

    Example usage:
        # Create source series
        vtwap_series = ColumnarSeries("vtwap", "1m", ["twap", "vwap"])
        ohlcv_series = OHLCV("ohlcv", "1m")

        # Bundle specific fields from multiple sources
        bundle = BundledSeries("vwap_close", "1m", {
            "vwap": vtwap_series.vwap,
            "close": ohlcv_series.close
        })

        # Attach indicator that receives dict with all fields
        class VwapSpread(IndicatorGeneric):
            def calculate(self, time, values, new_item_started):
                return (values["close"] - values["vwap"]) / values["close"]

        spread = VwapSpread("spread", bundle)

        # When either vtwap or ohlcv updates, bundle gathers values and triggers spread
    """

    def __init__(self, str name, timeframe, dict fields, align_timeframe=None, max_series_length=INFINITY):
        """
        Args:
            name: Name of this bundled series
            timeframe: Timeframe string (e.g., "1m", "1h")
            fields: Dict mapping field names to TimeSeries
                    e.g., {"vwap": vtwap_ts, "close": close_ts}
            align_timeframe: Optional timeframe string used to bin-align source
                timestamps before joining (floor_t64(t, align_timeframe)).
                Defaults to `timeframe` when None. Use this when source series
                have timestamps offset within the same logical bar (e.g. OHLC
                at bar-open x:00:00 vs vendor data shifted to bar-close x:14:55
                for a 15-minute timeframe) — both floor to the same bin.
            max_series_length: Maximum number of values to store
        """
        super().__init__(name, timeframe, max_series_length)
        self._fields = fields
        self._field_names = list(fields.keys())
        # - alignment bin: explicit align_timeframe if provided, else self.timeframe (already ns after super().__init__)
        self._align_timeframe = recognize_timeframe(align_timeframe) if align_timeframe is not None else self.timeframe

        # Attach to each source series' calculation chain
        for field_name, series in fields.items():
            self._attach_to_source(series, field_name)

        # Initial data recalculation - align all sources by timestamp
        self._initial_data_recalculate_bundled()

    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        """Make empty BundledSeries instance (no data and indicators)."""
        return GenericSeries(name, timeframe, max_series_length)

    def _attach_to_source(self, TimeSeries series, str field_name):
        """Attach to a source series' calculation chain."""
        # Find root series (walk up if it's an Indicator)
        root = self._find_root(series)
        # Register ourselves to receive updates when this series updates
        root.calculation_order.append((id(series), self, id(self)))

    cdef TimeSeries _find_root(self, TimeSeries series):
        """Walk up parent chain to find root series."""
        if isinstance(series, Indicator):
            return self._find_root((<Indicator>series).parent)
        return series

    def _initial_data_recalculate_bundled(self):
        """
        Align all sources by timestamp for initial calculation.

        Each source's timestamps are floored to self._align_timeframe first, then
        outer-joined and forward-filled so mixed-cadence sources (e.g. 15m OHLC +
        1h OI) and offset-stamped sources (e.g. open-stamped OHLC x:00:00 +
        close-stamped vendor x:14:55 within the same 15m bin) all land in the
        same row. Rows where any field is still NaN after ffill are dropped —
        this handles warm-up bars where the slow-cadence source hasn't ticked yet.
        """
        cdef list dfs = []
        cdef str name
        cdef TimeSeries series
        cdef long long tf_ns = self._align_timeframe

        for name, series in self._fields.items():
            s = series.to_series()
            if len(s) > 0:
                # - floor each timestamp to the align bin, keep last value within each bin
                floored = pd.DatetimeIndex(
                    [pd.Timestamp(floor_t64(<long long> t.value, tf_ns)) for t in s.index]
                )
                s = s.copy()
                s.index = floored
                s = s[~s.index.duplicated(keep='last')]
                dfs.append(s.rename(name))

        if not dfs:
            return

        # - outer-join on floored timestamps, ffill to carry slow-cadence sources forward,
        # - then drop leading rows where any field is still NaN (warm-up)
        aligned = pd.concat(dfs, axis=1).sort_index().ffill().dropna()

        # Process each aligned row
        for t in aligned.index:
            time_ns = t.value if hasattr(t, 'value') else t
            bundle = aligned.loc[t].to_dict()

            # Store the bundled value
            self._add_new_item_bundle(time_ns, bundle)

            # Trigger indicators
            self._update_indicators(time_ns, bundle, True)

    cdef double _lookup_value(self, TimeSeries series, long long time):
        """Look up value from a series at given timestamp."""
        cdef int idx
        if len(series) == 0:
            return NAN

        idx = series.times.lookup_idx(time, 'ffill')
        if idx >= 0:
            return series.values.values[idx]
        return NAN

    def _add_new_item_bundle(self, long long time, object value):
        """Add a new item storing dict value."""
        self.times.add(time)
        self.values.add(value)
        self._is_new_item = True

    def _update_last_item_bundle(self, long long time, object value):
        """Update last item with dict value."""
        self.times.update_last(time)
        self.values.update_last(value)
        self._is_new_item = False

    def update(self, long long time, value, short new_item_started) -> object:
        """
        Called when ANY source series updates.
        Gathers latest values from all sources and triggers our indicators.

        Args:
            time: Timestamp in nanoseconds
            value: Value from the source that triggered this update (may not be used)
            new_item_started: Whether a new bar started in the triggering source
        """
        cdef dict bundle = {}
        cdef str field_name
        cdef TimeSeries series
        cdef double v

        # Gather latest values from all sources
        for field_name, series in self._fields.items():
            v = self._lookup_value(series, time)
            bundle[field_name] = v

        # Floor time to our timeframe
        cdef long long item_start_time = floor_t64(time, self.timeframe)
        cdef long long dt

        # Determine if this is a new item for us
        if not self.times:
            self._add_new_item_bundle(item_start_time, bundle)
            self._is_new_item = False  # First item may be incomplete
        else:
            dt = time - self.times[0]
            if dt >= self.timeframe:
                # New bar
                self._add_new_item_bundle(item_start_time, bundle)
                self._update_indicators(item_start_time, bundle, True)
                return bundle
            elif dt < 0:
                # Past data from a lagging source - skip silently
                # This can happen when sources are slightly out of sync
                return None
            else:
                # Update existing bar
                self._update_last_item_bundle(item_start_time, bundle)

        # Update indicators
        self._update_indicators(item_start_time, bundle, False)
        return bundle

    def to_series(self, length: int | None = None):
        """Convert to pandas DataFrame."""
        if len(self.values.values) == 0:
            return pd.DataFrame()

        data = {}
        for i, t in enumerate(self.times.values):
            data[pd.Timestamp(t)] = self.values.values[i]

        df = pd.DataFrame.from_dict(data, orient="index")
        df.index.name = "timestamp"

        if length is not None:
            df = df.iloc[-length:]

        return df

    @property
    def fields(self):
        """Return dict of field_name -> TimeSeries."""
        return self._fields

    @property
    def field_names(self):
        """Return list of field names."""
        return self._field_names


cdef class IndicatorGeneric(Indicator):
    """
    Base class for indicators that work with GenericSeries containing arbitrary Timestamped objects.

    Example usage:
        class BidAskSpread(IndicatorGeneric):
            def calculate(self, time, quote, new_item_started):
                return quote.ask - quote.bid

        ser = GenericSeries("BTCUSDT", "5Min")
        spread = BidAskSpread("spread", ser)
        ser.update(Quote(...))
        print(spread[0])  # - latest spread value
    """

    def _clone_empty(self, str name, long long timeframe, float max_series_length):
        return GenericSeries(name, timeframe, max_series_length)

    def calculate(self, long long time, object value, short new_item_started) -> object:
        """
        Calculate indicator value based on the timestamped object.

        Args:
            time: Timestamp in nanoseconds
            value: The Timestamped object (Quote, Trade, FundingRate, etc.)
            new_item_started: True if this is a new bar, False if updating existing

        Returns:
            Calculated indicator value
        """
        raise ValueError("IndicatorGeneric must implement calculate() method")


# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# - this should be done in separate module -
def _plot_mpl(series: TimeSeries, *args, **kwargs):
    import matplotlib.pyplot as plt
    include_indicators = kwargs.pop('with_indicators', False)
    no_labels = kwargs.pop('no_labels', False)

    plt.plot(series.pd(), *args, **kwargs, label=series.name)
    if include_indicators:
        for k, vi in series.get_indicators().items():
            plt.plot(vi.pd(), label=k)
    if not no_labels:
        plt.legend(loc=2)

_timeseries_plot_func = _plot_mpl
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 