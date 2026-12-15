import numpy as np
import pandas as pd
cimport numpy as np
from libc.math cimport isnan, NAN
from libc.math cimport log as c_log, exp as c_exp, sqrt as c_sqrt, isnan as c_isnan
from scipy.special.cython_special import ndtri, stdtrit, gamma
from collections import deque

from qubx.core.series cimport TimeSeries, Indicator, IndicatorOHLC, RollingSum, nans, OHLCV, Bar, SeriesCachedValue, Indexed
from qubx.core.utils import time_to_str
from qubx.pandaz.utils import scols, srows


cdef extern from "math.h":
    float INFINITY


cdef inline long long floor_t64(long long time, long long dt):
    """
    Floor timestamp by dt
    """
    return time - time % dt


# - price calculation functions (static)
cdef inline double _price_close(Bar bar) nogil:
    return bar.close


cdef inline double _price_hl2(Bar bar) nogil:
    return (bar.high + bar.low) * 0.5


cdef inline double _price_hlc3(Bar bar) nogil:
    return (bar.high + bar.low + bar.close) / 3.0


cdef inline double _price_ohlc4(Bar bar) nogil:
    return (bar.open + bar.high + bar.low + bar.close) * 0.25


# - function pointer type for price sources
ctypedef double (*price_func_t)(Bar) nogil


# - price source mapping
cdef dict _PRICE_SOURCES = {
    'close': _price_close,
    'hl2': _price_hl2,
    'hlc3': _price_hlc3,
    'ohlc4': _price_ohlc4,
}


cdef class Sma(Indicator):
    """
    Simple Moving Average indicator
    """

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self.summator = RollingSum(period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double r = self.summator.update(value, new_item_started)
        return NAN if self.summator.is_init_stage else r / self.period


def sma(series:TimeSeries, period: int): 
    return Sma.wrap(series, period)


cdef class Ema(Indicator):
    """
    Exponential moving average
    """

    def __init__(self, str name, TimeSeries series, int period, init_mean=True):
        self.period = period

        # when it's required to initialize this ema by mean on first period
        self.init_mean = init_mean
        if init_mean:
            self.__s = nans(period)
            self.__i = 0

        self._init_stage = 1
        self.alpha = 2.0 / (1.0 + period)
        self.alpha_1 = (1 - self.alpha)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef int prev_bar_idx = 0 if new_item_started else 1 

        if self._init_stage:
            if isnan(value): return NAN

            if new_item_started:
                self.__i += 1
                if self.__i > self.period - 1:
                    self._init_stage = False
                    return self.alpha * value + self.alpha_1 * self[prev_bar_idx]

            if self.__i == self.period - 1:
                self.__s[self.__i] = value 
                return np.nansum(self.__s) / self.period

            self.__s[self.__i] = value 
            return NAN

        if len(self) == 0:
            return value

        return self.alpha * value + self.alpha_1 * self[prev_bar_idx]


def ema(series:TimeSeries, period: int, init_mean: bool = True):
    return Ema.wrap(series, period, init_mean=init_mean)


cdef class Rma(Indicator):
    """
    RMA (Relative/Running Moving Average) — Pine Script ta.rma() compatible.

    Matches Pine Script's ta.rma(src, length) which is used internally by
    ta.rsi() and ta.atr() in TradingView. Differs from EMA in alpha only:
        - alpha = 1/period      (EMA uses 2/(period+1))
        - SMA initialization over first `period` values (identical to EMA)

    Formula:
        Init:  SMA of first N values
        Then:  rma[i] = alpha * src[i] + (1 - alpha) * rma[i-1]
    """

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self.__s = nans(period)
        self.__i = 0
        self._init_stage = 1
        # - RMA alpha: 1/N (vs EMA's 2/(N+1))
        self.alpha = 1.0 / period
        self.alpha_1 = 1.0 - self.alpha
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef int prev_bar_idx = 0 if new_item_started else 1

        if self._init_stage:
            if isnan(value): return NAN

            if new_item_started:
                self.__i += 1
                if self.__i > self.period - 1:
                    # - first bar after SMA init: switch to exponential
                    self._init_stage = False
                    return self.alpha * value + self.alpha_1 * self[prev_bar_idx]

            if self.__i == self.period - 1:
                # - last init bar: seed value is SMA of collected values
                self.__s[self.__i] = value
                return np.nansum(self.__s) / self.period

            # - still collecting init values
            self.__s[self.__i] = value
            return NAN

        if len(self) == 0:
            return value

        return self.alpha * value + self.alpha_1 * self[prev_bar_idx]


def rma(series: TimeSeries, period: int):
    """
    RMA (Relative Moving Average) — Pine Script ta.rma() compatible.

    Matches Pine Script's ta.rma(src, length):
        - alpha = 1/period  (vs EMA's 2/(period+1))
        - SMA initialization over first period values
        - Used internally by Pine's ta.rsi() and ta.atr()

    :param series: Input time series
    :param period: Lookback period
    :return: RMA indicator
    """
    return Rma.wrap(series, period)


cdef class Tema(Indicator):

    def __init__(self, str name, TimeSeries series, int period, init_mean=True):
        self.period = period
        self.init_mean = init_mean
        self.ser0 = TimeSeries('ser0', series.timeframe, series.max_series_length)
        self.ema1 = ema(self.ser0, period, init_mean)
        self.ema2 = ema(self.ema1, period, init_mean)
        self.ema3 = ema(self.ema2, period, init_mean)
        super().__init__(name, series)
        
    cpdef double calculate(self, long long time, double value, short new_item_started):
        (<TimeSeries?>self.ser0)._update(time, value)
        return 3 * self.ema1[0] - 3 * self.ema2[0] + self.ema3[0]


def tema(series:TimeSeries, period: int, init_mean: bool = True):
    return Tema.wrap(series, period, init_mean=init_mean)


cdef class Dema(Indicator):

    def __init__(self, str name, TimeSeries series, int period, init_mean=True):
        self.period = period
        self.init_mean = init_mean
        self.ser0 = TimeSeries('ser0', series.timeframe, series.max_series_length)
        self.ema1 = ema(self.ser0, period, init_mean)
        self.ema2 = ema(self.ema1, period, init_mean)
        super().__init__(name, series)
        
    cpdef double calculate(self, long long time, double value, short new_item_started):
        (<TimeSeries?>self.ser0)._update(time, value)
        return 2 * self.ema1[0] - self.ema2[0]


def dema(series:TimeSeries, period: int, init_mean: bool = True):
    return Dema.wrap(series, period, init_mean=init_mean)


cdef class Kama(Indicator):
    # cdef int period
    # cdef int fast_span
    # cdef int slow_span
    # cdef double _S1 
    # cdef double _K1 
    # cdef _x_past
    # cdef RollingSum summator

    def __init__(self, str name, TimeSeries series, int period, int fast_span=2, int slow_span=30):
        self.period = period
        self.fast_span = fast_span
        self.slow_span = slow_span
        self._S1 = 2.0 / (slow_span + 1)
        self._K1 = 2.0 / (fast_span + 1) - self._S1
        self._x_past = deque(nans(period+1), period+1)
        self.summator = RollingSum(period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        if new_item_started:
            self._x_past.append(value)
        else:
            self._x_past[-1] = value

        cdef double rs = self.summator.update(abs(value - self._x_past[-2]), new_item_started)
        cdef double er = (abs(value - self._x_past[0]) / rs) if rs != 0.0 else 1.0
        cdef double sc = (er * self._K1 + self._S1) ** 2

        if self.summator.is_init_stage:
            if not isnan(self._x_past[1]):
                return value
            return NAN

        return sc * value + (1 - sc) * self[0 if new_item_started else 1]


def kama(series:TimeSeries, period: int, fast_span:int=2, slow_span:int=30):
    return Kama.wrap(series, period, fast_span, slow_span)


cdef class Highest(Indicator):

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self.queue = deque([NAN] * period, maxlen=period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        """
        Not a most effictive algo but simplest and can handle updated last value
        """
        cdef double r = NAN

        if not isnan(value):
            if new_item_started:
                self.queue.append(value)
            else:
                self.queue[-1] = value

        if not isnan(self.queue[0]):
            r = max(self.queue)

        return r


def highest(series:TimeSeries, period:int):
    return Highest.wrap(series, period)


cdef class Lowest(Indicator):

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self.queue = deque([NAN] * period, maxlen=period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        """
        Not a most effictive algo but simplest and can handle updated last value
        """
        cdef double r = NAN

        if not isnan(value):
            if new_item_started:
                self.queue.append(value)
            else:
                self.queue[-1] = value

        if not isnan(self.queue[0]):
            r = min(self.queue)

        return r


def lowest(series:TimeSeries, period:int):
    return Lowest.wrap(series, period)


cdef class Std(Indicator):
    """
    Streaming Standard Deviation indicator (uses population std by default)
    Supports min_periods for early estimates like pandas rolling().std()
    """

    def __init__(self, str name, TimeSeries series, int period, int ddof=0, min_periods=None):
        self.period = period
        self.ddof = ddof  # degrees of freedom (0 for population, 1 for sample)
        # If min_periods not specified, use period (default behavior)
        self.min_periods = min_periods if min_periods is not None else period
        # Ensure min_periods is at least ddof + 1 to avoid division by zero
        if self.min_periods < self.ddof + 1:
            self.min_periods = self.ddof + 1

        # Use deque to track values for proper calculation
        self.values_deque = deque(maxlen=period)
        self.count = 0
        self._sum = 0.0
        self._sum_sq = 0.0
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double old_value
        cdef double _variance
        cdef double _mean
        cdef int n

        if new_item_started:
            # New bar: add value to deque
            if len(self.values_deque) == self.period:
                # Remove oldest value from sums
                old_value = self.values_deque[0]
                if not isnan(old_value):
                    self._sum -= old_value
                    self._sum_sq -= old_value * old_value
                    self.count -= 1

            # Add new value
            self.values_deque.append(value)
            if not isnan(value):
                self._sum += value
                self._sum_sq += value * value
                self.count += 1
        else:
            # Update current bar: replace last value
            if len(self.values_deque) > 0:
                old_value = self.values_deque[-1]
                if not isnan(old_value):
                    self._sum -= old_value
                    self._sum_sq -= old_value * old_value
                    self.count -= 1

                self.values_deque[-1] = value
                if not isnan(value):
                    self._sum += value
                    self._sum_sq += value * value
                    self.count += 1

        # Check if we have enough values
        n = len(self.values_deque)
        # We need at least min_periods values in the deque and enough non-NaN values for calculation
        if n < self.min_periods or self.count < max(self.min_periods, self.ddof + 1):
            return NAN

        # Use actual count of non-NaN values for calculation
        if self.count == 0:
            return NAN

        _mean = self._sum / self.count

        # Calculate variance
        if self.ddof == 0:
            # Population variance
            _variance = self._sum_sq / self.count - _mean * _mean
        else:
            # Sample variance (Bessel's correction)
            if self.count <= self.ddof:
                return NAN
            _variance = (self._sum_sq - self._sum * self._sum / self.count) / (self.count - self.ddof)

        # Handle numerical errors that might make variance negative
        if _variance < 0:
            _variance = 0

        # Return the square root of the variance (standard deviation)
        return np.sqrt(_variance)


def std(series: TimeSeries, period: int, ddof: int = 0, min_periods=None):
    return Std.wrap(series, period, ddof, min_periods)


cdef double norm_pdf(double x):
    return np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)


cdef double lognorm_pdf(double x, double s):
    return np.exp(-np.log(x) ** 2 / (2 * s ** 2)) / (x * s * np.sqrt(2 * np.pi))


cdef double student_t_pdf(double x, double df):
    """Compute the PDF of the Student's t-distribution."""
    gamma_df = gamma(df / 2.0)
    gamma_df_plus_1 = gamma((df + 1) / 2.0)
    
    # Normalization constant
    normalization = gamma_df_plus_1 / (np.sqrt(df * np.pi) * gamma_df)
    
    # PDF calculation
    term = (1 + (x ** 2) / df) ** (-(df + 1) / 2.0)
    pdf_value = normalization * term
    
    return pdf_value


cdef class Pewma(Indicator):

    def __init__(self, str name, TimeSeries series, double alpha, double beta, int T):
        self.alpha = alpha 
        self.beta = beta
        self.T = T

        # - local variables
        self._i = 0
        self.std = TimeSeries('std', series.timeframe, series.max_series_length)
        super().__init__(name, series)

    def _store(self):
        self.mean = self._mean
        self.vstd = self._vstd
        self.var = self._var

    def _restore(self):
        self._mean = self.mean
        self._vstd = self.vstd
        self._var = self.var

    def _get_alpha(self, p_t):
        if self._i - 1 > self.T:
            return self.alpha * (1.0 - self.beta * p_t)
        return 1.0 - 1.0 / self._i

    cpdef double calculate(self, long long time, double x, short new_item_started):
        cdef double diff, p_t, a_t, incr

        if len(self.series) <= 1:
            self._mean = x
            self._vstd = 0.0
            self._var = 0.0
            self._store()
            (<TimeSeries?>self.std)._update(time, self.vstd)
            return self.mean

        if new_item_started:
            self._i += 1
            self._restore()
        else:
            self._store()

        diff = x - self.mean
        # prob of observing diff
        p_t = norm_pdf(diff / self.vstd) if self.vstd != 0.0 else 0.0  

        # weight to give to this point
        a_t = self._get_alpha(p_t)  
        incr = (1.0 - a_t) * diff
        self.mean += incr
        self.var = a_t * (self.var + diff * incr)
        self.vstd = np.sqrt(self.var)
        (<TimeSeries?>self.std)._update(time, self.vstd)

        return self.mean


def pewma(series:TimeSeries, alpha: float, beta: float, T:int=30):
    """
    Implementation of probabilistic exponential weighted ma (https://sci-hub.shop/10.1109/SSP.2012.6319708)
    See pandas version here: qubx.pandaz.ta::pwma 
    """
    return Pewma.wrap(series, alpha, beta, T)


cdef class PewmaOutliersDetector(Indicator):

    def __init__(
        self,
        str name,
        TimeSeries series,
        double alpha,
        double beta,
        int T,
        double threshold,
        str dist = "normal",
        double student_t_df = 3.0
    ):
        self.alpha = alpha 
        self.beta = beta
        self.T = T
        self.threshold = threshold
        self.dist = dist
        self.student_t_df = student_t_df

        # - series
        self.upper = TimeSeries('uba', series.timeframe, series.max_series_length)
        self.lower = TimeSeries('lba', series.timeframe, series.max_series_length)
        self.std = TimeSeries('std', series.timeframe, series.max_series_length)
        self.outliers = TimeSeries('outliers', series.timeframe, series.max_series_length)

        # - local variables
        self._i = 0
        self._z_thr = self._get_z_thr()

        super().__init__(name, series)

    def _store(self):
        self.mean = self._mean
        self.vstd = self._vstd
        self.variance = self._variance

    def _restore(self):
        self._mean = self.mean
        self._vstd = self.vstd
        self._variance = self.variance
    
    cdef double _get_z_thr(self):
        if self.dist == 'normal':
            return ndtri(1 - self.threshold / 2)
        elif self.dist == 'student_t':
            return stdtrit(self.student_t_df, 1 - self.threshold / 2)
        else:
            raise ValueError('Invalid distribution type')

    cdef double _get_alpha(self, double p_t):
        if self._i + 1 >= self.T:
            return self.alpha * (1.0 - self.beta * p_t)
        return 1.0 - 1.0 / (self._i + 1.0)

    cdef double _get_mean(self, double x, double alpha_t):
        return alpha_t * self.mean + (1.0 - alpha_t) * x

    cdef double _get_variance(self, double x, double alpha_t):
        return alpha_t * self.variance + (1.0 - alpha_t) * np.square(x)

    cdef double _get_std(self, double variance, double mean):
        return np.sqrt(max(variance - np.square(mean), 0.0))

    cdef double _get_p(self, double x):
        cdef double z_t = ((x - self.mean) / self.vstd) if (self.vstd != 0 and not isnan(x)) else 0.0
        if self.dist == 'normal':
            p_t = norm_pdf(z_t)
        elif self.dist == 'student_t':
            p_t = student_t_pdf(z_t, self.student_t_df)
        # elif self.dist == 'cauchy':
        #     p_t = (1 / (np.pi * (1 + np.square(z_t))))
        else:
            raise ValueError('Invalid distribution type')
        return p_t

    cpdef double calculate(self, long long time, double x, short new_item_started):
        # - first bar - just use it as initial value
        if len(self.series) <= 1:
            self._mean = x
            self._variance = x ** 2
            self._vstd = 0.0
            self._store()
            (<TimeSeries?>self.std)._update(time, self.vstd)
            (<TimeSeries?>self.upper)._update(time, x)
            (<TimeSeries?>self.lower)._update(time, x)
            return self._mean

        # - new bar is started use n-1 values for calculate innovations
        if new_item_started:
            self._i += 1
            self._restore()
        else:
            self._store()

        cdef double p_t = self._get_p(x)
        cdef double alpha_t = self._get_alpha(p_t)
        self.mean = self._get_mean(x, alpha_t)
        self.variance = self._get_variance(x, alpha_t)
        self.vstd = self._get_std(self.variance, self.mean)
        cdef double ub = self.mean + self._z_thr * self.vstd
        cdef double lb = self.mean - self._z_thr * self.vstd

        (<TimeSeries?>self.upper)._update(time, ub)
        (<TimeSeries?>self.lower)._update(time, lb)
        (<TimeSeries?>self.std)._update(time, self.vstd)

        # - check if it's outlier
        if p_t < self.threshold:
            (<TimeSeries?>self.outliers)._update(time, x)
        else:
            (<TimeSeries?>self.outliers)._update(time, NAN)
        return self.mean


def pewma_outliers_detector(
    series: TimeSeries,
    alpha: float,
    beta: float,
    T:int=30,
    threshold=0.05,
    dist: str = "normal",
    **kwargs
):
    """
    Outliers detector based on pwma
    """
    return PewmaOutliersDetector.wrap(series, alpha, beta, T, threshold, dist=dist, **kwargs)


cdef double _TWO_PI_INV_SQRT = 0.3989422804014327   # - 1 / sqrt(2π)


cdef inline double _norm_pdf(double x) nogil:
    return _TWO_PI_INV_SQRT * c_exp(-0.5 * x * x)


cdef double _student_t_pdf(double x, double df):
    """PDF of Student's t at x with df degrees of freedom."""
    cdef double g_half_df_p1 = gamma((df + 1.0) * 0.5)
    cdef double g_half_df    = gamma(df * 0.5)
    cdef double norm         = g_half_df_p1 / (c_sqrt(df * 3.14159265358979323846) * g_half_df)
    return norm * (1.0 + x * x / df) ** (-(df + 1.0) * 0.5)


cdef class PewmaRobust(Indicator):
    """
    Robust PEWMA-based mean estimator with outlier detection.

    Fixes over qubx baseline PewmaOutliersDetector:
      - Welford-style variance (eliminates variance-collapse after spikes)
      - Normalized P_t ∈ [0,1] → beta is directly interpretable
      - Optional log-transform for TR/ATR series
      - Clean NaN handling (skips NaN, no silent substitution)

    Parameters
    ----------
    alpha : float
        Base smoothing in (0, 1). Higher = more memory.
    beta : float
        Outlier suppression in [0, 1].
    T : int
        Warm-up bars before formula activates.
    threshold : float
        Tail probability for outlier flag / band z-score (default 0.05).
    dist : str
        'normal' or 'student_t'.
    student_t_df : float
        Degrees of freedom for Student-t (ignored when dist='normal').
    log_transform : bool
        Feed log(x) into PEWMA. Main output = lognormal mean.
        Strongly recommended for TR/ATR.

    Outputs
    -------
    main series : smooth mean (back-transformed when log_transform=True)
    .std        : running σ in transformed space
    .upper      : upper band (mean + z_thr × std)
    .lower      : lower band (mean − z_thr × std)
    .outliers   : NaN for normal bars, x for flagged outlier bars
    """

    def __init__(
        self,
        str name,
        TimeSeries series,
        double alpha,
        double beta,
        int T,
        double threshold,
        str dist = "normal",
        double student_t_df = 4.0,
        bint log_transform = False,
    ):
        self.alpha         = alpha
        self.beta          = beta
        self.T             = T
        self.threshold     = threshold
        self.dist          = dist
        self.student_t_df  = student_t_df
        self.log_transform = log_transform

        self._i           = 0
        self._initialized = False

        self._z_thr   = self._get_z_thr()
        self._pdf_max = self._pdf_normalization()

        self.upper    = TimeSeries('upper',    series.timeframe, series.max_series_length)
        self.lower    = TimeSeries('lower',    series.timeframe, series.max_series_length)
        self.std      = TimeSeries('std',      series.timeframe, series.max_series_length)
        self.outliers = TimeSeries('outliers', series.timeframe, series.max_series_length)

        super().__init__(name, series)

    # ── state management ──────────────────────────────────────────────────────

    def _store(self):
        self.mean     = self._mean
        self.vstd     = self._vstd
        self.variance = self._variance

    def _restore(self):
        self._mean     = self.mean
        self._vstd     = self.vstd
        self._variance = self.variance

    # ── internal helpers ──────────────────────────────────────────────────────

    cdef double _get_z_thr(self):
        if self.dist == 'normal':
            return ndtri(1.0 - self.threshold * 0.5)
        elif self.dist == 'student_t':
            return stdtrit(self.student_t_df, 1.0 - self.threshold * 0.5)
        else:
            raise ValueError(f"Unknown dist '{self.dist}': use 'normal' or 'student_t'")

    cdef double _pdf_normalization(self):
        if self.dist == 'normal':
            return _norm_pdf(0.0)
        elif self.dist == 'student_t':
            return _student_t_pdf(0.0, self.student_t_df)
        else:
            raise ValueError(f"Unknown dist '{self.dist}'")

    cdef double _get_alpha(self, double p_t):
        if self._i + 1 >= self.T:
            return self.alpha * (1.0 - self.beta * p_t)
        return 1.0 - 1.0 / (<double>(self._i + 1))

    cdef double _get_p(self, double x_in):
        cdef double z_t
        if self._vstd == 0.0:
            return 1.0
        z_t = (x_in - self._mean) / self._vstd
        if self.dist == 'normal':
            return _norm_pdf(z_t) / self._pdf_max
        elif self.dist == 'student_t':
            return _student_t_pdf(z_t, self.student_t_df) / self._pdf_max
        else:
            raise ValueError(f"Unknown dist '{self.dist}'")

    cdef double _transform(self, double x):
        if self.log_transform:
            return c_log(x)
        return x

    cdef double _back_transform_mean(self):
        if self.log_transform:
            return c_exp(self._mean + 0.5 * self._variance)
        return self._mean

    # ── main calculation ──────────────────────────────────────────────────────

    cpdef double calculate(self, long long time, double x, short new_item_started):
        cdef double x_in, p_t, alpha_t, new_mean, delta_old, delta_new
        cdef double ub, lb, smooth_val

        if c_isnan(x) or (self.log_transform and x <= 0.0):
            if not self._initialized:
                self.std.update(time, np.nan)
                self.upper.update(time, np.nan)
                self.lower.update(time, np.nan)
                self.outliers.update(time, np.nan)
                return np.nan
            smooth_val = self._back_transform_mean()
            ub = c_exp(self.mean + self._z_thr * self.vstd) if self.log_transform else smooth_val + self._z_thr * self.vstd
            lb = c_exp(self.mean - self._z_thr * self.vstd) if self.log_transform else smooth_val - self._z_thr * self.vstd
            self.std.update(time, self.vstd)
            self.upper.update(time, ub)
            self.lower.update(time, lb)
            self.outliers.update(time, np.nan)
            return smooth_val

        x_in = self._transform(x)

        if not self._initialized:
            self.mean        = x_in
            self.variance    = 0.0
            self.vstd        = 0.0
            self._initialized = True
            self._restore()
            self.std.update(time, 0.0)
            self.upper.update(time, x)
            self.lower.update(time, x)
            self.outliers.update(time, np.nan)
            return x

        if new_item_started:
            # - commit previous bar's final state as the new baseline
            self._store()
            self._i += 1
        else:
            # - restore to bar-start baseline so each intra-bar update is independent
            self._restore()

        p_t     = self._get_p(x_in)
        alpha_t = self._get_alpha(p_t)

        new_mean      = alpha_t * self._mean + (1.0 - alpha_t) * x_in
        delta_old     = x_in - self._mean
        delta_new     = x_in - new_mean
        self._variance = alpha_t * self._variance + (1.0 - alpha_t) * delta_old * delta_new

        if self._variance < 0.0:
            self._variance = 0.0

        # - update only working state; backup (self.mean etc.) only changes via _store()
        self._mean = new_mean
        self._vstd = c_sqrt(self._variance)

        smooth_val = self._back_transform_mean()

        if self.log_transform:
            ub = c_exp(self._mean + self._z_thr * self._vstd)
            lb = c_exp(self._mean - self._z_thr * self._vstd)
        else:
            ub = smooth_val + self._z_thr * self._vstd
            lb = smooth_val - self._z_thr * self._vstd

        self.upper.update(time, ub)
        self.lower.update(time, lb)
        self.std.update(time, self._vstd)

        if p_t < self.threshold:
            self.outliers.update(time, x)
        else:
            self.outliers.update(time, np.nan)

        return smooth_val


def pewma_robust(
    series: TimeSeries,
    alpha: float,
    beta: float,
    T: int = 30,
    threshold: float = 0.05,
    dist: str = "normal",
    student_t_df: float = 4.0,
    log_transform: bool = False,
) -> PewmaRobust:
    """
    Robust PEWMA mean estimator.

    Parameters
    ----------
    series : TimeSeries
        Input series (e.g. close, ATR).
    alpha : float
        Base smoothing in (0, 1). Try 0.97–0.99 for 15m/1h bars.
    beta : float
        Outlier suppression in [0, 1]. Try 0.3–0.5.
    T : int
        Warm-up bars. Default 30.
    threshold : float
        Tail probability for outlier flag. Default 0.05.
    dist : str
        'normal' or 'student_t'. Prefer 'student_t' for crypto.
    student_t_df : float
        Degrees of freedom for Student-t. Default 4.
    log_transform : bool
        Feed log(x) into PEWMA. Recommended for TR/ATR. Default False.

    Returns
    -------
    PewmaRobust
        Main output = robust smooth mean.
        Sub-series: .std, .upper, .lower, .outliers.
    """
    return PewmaRobust.wrap(
        series, alpha, beta, T, threshold,
        dist=dist,
        student_t_df=student_t_df,
        log_transform=log_transform,
    )


cdef class Psar(IndicatorOHLC):

    def __init__(self, name, series, iaf, maxaf):
        self.iaf = iaf
        self.maxaf = maxaf
        self.upper = TimeSeries('upper', series.timeframe, series.max_series_length)
        self.lower = TimeSeries('lower', series.timeframe, series.max_series_length)
        super().__init__(name, series)

    cdef _store(self):
        self.bull = self._bull
        self.af = self._af
        self.psar = self._psar
        self.lp = self._lp
        self.hp = self._hp

    cdef _restore(self):
        self._bull = self.bull
        self._af = self.af
        self._psar = self.psar
        self._lp = self.lp
        self._hp = self.hp

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        cdef short reverse = 1

        if len(self.series) <= 2:
            self._bull = 1
            self._af = self.iaf
            self._psar = bar.close

            if len(self.series) == 1:
                self._lp = bar.low
                self._hp = bar.high
            self._store()
            return self._psar

        if not new_item_started:
            self._store()
        else:
            self._restore()

        bar1 = self.series[1]
        bar2 = self.series[2]
        cdef double h0 = bar.high
        cdef double l0 = bar.low
        cdef double h1 = bar1.high
        cdef double l1 = bar1.low
        cdef double h2 = bar2.high
        cdef double l2 = bar2.low

        if self.bull:
            self.psar += self.af * (self.hp - self.psar)
        else:
            self.psar += self.af * (self.lp - self.psar)

        reverse = 0
        if self.bull:
            if l0 < self.psar:
                self.bull = 0
                reverse = 1
                self.psar = self.hp
                self.lp = l0
                self.af = self.iaf
        else:
            if h0 > self.psar:
                self.bull = 1
                reverse = 1
                self.psar = self.lp
                self.hp = h0
                self.af = self.iaf

        if not reverse:
            if self.bull:
                if h0 > self.hp:
                    self.hp = h0
                    self.af = min(self.af + self.iaf, self.maxaf)
                if l1 < self.psar:
                    self.psar = l1
                if l2 < self.psar:
                    self.psar = l2
            else:
                if l0 < self.lp:
                    self.lp = l0
                    self.af = min(self.af + self.iaf, self.maxaf)
                if h1 > self.psar:
                    self.psar = h1
                if h2 > self.psar:
                    self.psar = h2

        if self.bull:
            (<TimeSeries?>self.lower)._update(time, self.psar)
            (<TimeSeries?>self.upper)._update(time, NAN)
        else:
            (<TimeSeries?>self.upper)._update(time, self.psar)
            (<TimeSeries?>self.lower)._update(time, NAN)

        return self.psar


def psar(series: OHLCV, iaf: float=0.02, maxaf: float=0.2):
    if not isinstance(series, OHLCV):
        raise ValueError('Series must be OHLCV !')

    return Psar.wrap(series, iaf, maxaf)


cdef class Atr(IndicatorOHLC):

    def __init__(self, str name, OHLCV series, int period, str smoother, short percentage):
        self.percentage = percentage
        self.tr = TimeSeries("tr", series.timeframe, series.max_series_length)
        self.ma = smooth(self.tr, smoother, period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        if len(self.series) <= 1:
            return NAN

        cdef double c1 = self.series[1].close
        cdef double h_l = abs(bar.high - bar.low)
        cdef double h_pc = abs(bar.high - c1)
        cdef double l_pc = abs(bar.low - c1)
        (<TimeSeries?>self.tr)._update(time, max(h_l, h_pc, l_pc))
        return (100 * self.ma[0] / c1) if self.percentage else self.ma[0]


def atr(series: OHLCV, period: int = 14, smoother="sma", percentage: bool = False):
    if not isinstance(series, OHLCV):
        raise ValueError("Series must be OHLCV !")
    return Atr.wrap(series, period, smoother, percentage)


cdef class Zscore(Indicator):
    """
    Z-score normalization using rolling SMA and Std
    """

    def __init__(self, str name, TimeSeries series, int period, str smoother):
        self.tr = TimeSeries("tr", series.timeframe, series.max_series_length)
        self.ma = smooth(self.tr, smoother, period)
        self.std = std(self.tr, period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        (<TimeSeries?>self.tr)._update(time, value)
        if len(self.ma) < 1 or len(self.std) < 1 or isnan(self.ma[0]) or isnan(self.std[0]) or self.std[0] == 0:
            return NAN
        return (value - self.ma[0]) / self.std[0]


def zscore(series: TimeSeries, period: int = 20, smoother="sma"):
    return Zscore.wrap(series, period, smoother)


cdef class BollingerBands(Indicator):
    """
    Bollinger Bands indicator using rolling SMA/other smoother and Std
    """

    def __init__(self, str name, TimeSeries series, int period, double nstd, str smoother):
        self.period = period
        self.nstd = nstd
        self.smoother = smoother
        
        # Create temporary series for tracking values
        self.tr = TimeSeries("tr", series.timeframe, series.max_series_length)
        
        # Create the moving average based on smoother type
        self.ma = smooth(self.tr, smoother, period)
        
        # Create standard deviation indicator with ddof=1 for sample std (matching pandas)
        self.std = std(self.tr, period, ddof=1)
        
        # Create upper and lower band series
        self.upper = TimeSeries("upper", series.timeframe, series.max_series_length)
        self.lower = TimeSeries("lower", series.timeframe, series.max_series_length)
        
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        # Update the tracking series
        (<TimeSeries?>self.tr)._update(time, value)
        
        # Get the current moving average
        cdef double ma_value = self.ma[0] if len(self.ma) > 0 else NAN
        
        # Get the current standard deviation
        cdef double std_value = self.std[0] if len(self.std) > 0 else NAN
        
        # Declare band variables
        cdef double upper_band
        cdef double lower_band
        
        # Calculate bands if we have valid values
        if not isnan(ma_value) and not isnan(std_value):
            upper_band = ma_value + self.nstd * std_value
            lower_band = ma_value - self.nstd * std_value
            
            # Update the band series
            (<TimeSeries?>self.upper)._update(time, upper_band)
            (<TimeSeries?>self.lower)._update(time, lower_band)
            
            # Return the middle band (moving average)
            return ma_value
        else:
            # Update with NaN if we don't have enough data
            (<TimeSeries?>self.upper)._update(time, NAN)
            (<TimeSeries?>self.lower)._update(time, NAN)
            return NAN


def bollinger_bands(series: TimeSeries, period: int = 20, nstd: float = 2.0, smoother: str = "sma"):
    """
    Bollinger Bands indicator
    
    :param series: Input time series
    :param period: Period for moving average and standard deviation (default 20)
    :param nstd: Number of standard deviations for bands (default 2.0)
    :param smoother: Type of smoother to use for middle band (default "sma")
    :return: BollingerBands indicator with middle, upper, and lower bands
    """
    return BollingerBands.wrap(series, period, nstd, smoother)


cdef class Swings(IndicatorOHLC):

    def __init__(self, str name, OHLCV series, trend_indicator, **indicator_args):
        self.base = OHLCV("base", series.timeframe, series.max_series_length)
        self.trend = trend_indicator(self.base, **indicator_args)

        self.tops = TimeSeries("tops", series.timeframe, series.max_series_length)
        self.tops_detection_lag = TimeSeries("tops_lag", series.timeframe, series.max_series_length)

        self.bottoms = TimeSeries("bottoms", series.timeframe, series.max_series_length)
        self.bottoms_detection_lag = TimeSeries("bottoms_lag", series.timeframe, series.max_series_length)

        self.middles = TimeSeries("middles", series.timeframe, series.max_series_length)
        self.deltas = TimeSeries("deltas", series.timeframe, series.max_series_length)

        # - store parameters for copying
        self._trend_indicator = trend_indicator
        self._indicator_args = indicator_args

        self._min_l = +INFINITY
        self._max_h = -INFINITY
        self._max_t = 0
        self._min_t = 0
        self._store()
        self._top_written = 0
        self._bottom_written = 0
        self._middle_written = 0
        super().__init__(name, series)

    cdef void _store(self):
        """
        Keeps the state the bar starts with.
        """
        self._s_min_l = self._min_l
        self._s_min_t = self._min_t
        self._s_max_h = self._max_h
        self._s_max_t = self._max_t

    cdef void _restore(self):
        """
        Back to the state the bar started with: each update of a bar is processed from there, so the bar's last update
        gives what the whole bar gives.
        """
        self._min_l = self._s_min_l
        self._min_t = self._s_min_t
        self._max_h = self._s_max_h
        self._max_t = self._s_max_t

    cdef short _write(self, TimeSeries series, short written, short wanted, long long time, double value):
        """
        Puts (time, value) in `series` as the item this bar gives it.

          1. An item an earlier update of the bar put there is replaced, or taken out when the bar gives none now.
          2. Returns whether `series` holds an item from this bar.
        """
        if written and wanted:
            if time == <long long>series.times.values[-1]:
                series._update(time, value)
            else:
                series._update_last_item(time, value)
        elif written:
            series.times.values.pop()
            series.values.values.pop()
            if not series.times.values:
                series.times._is_empty = 1
                series.values._is_empty = 1
        elif wanted:
            series._update(time, value)
        return wanted

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        cdef int _t = 0
        cdef short top = 0, bottom = 0
        cdef long long top_t = 0, bottom_t = 0
        cdef double top_v = NAN, bottom_v = NAN

        self.base.update_by_bar(time, bar.open, bar.high, bar.low, bar.close, bar.volume)
        if new_item_started:
            self._store()
            self._top_written = 0
            self._bottom_written = 0
            self._middle_written = 0
        else:
            self._restore()

        if len(self.trend.upper) > 0:
            _u = self.trend.upper[0]
            _d = self.trend.lower[0]

            if not isnan(_u):
                if self._max_t > 0:
                    # - the bar the trend turns down on counts: its high can be the top
                    if bar.high >= self._max_h:
                        self._max_h = bar.high
                        self._max_t = time
                    top, top_t, top_v = 1, self._max_t, self._max_h

                if bar.low <= self._min_l:
                    self._min_l = bar.low
                    self._min_t = time

                self._max_h = -INFINITY
                self._max_t = 0
                _t = -1
            elif not isnan(_d):
                if self._min_t > 0:
                    # - the bar the trend turns up on counts: its low can be the bottom
                    if bar.low <= self._min_l:
                        self._min_l = bar.low
                        self._min_t = time
                    bottom, bottom_t, bottom_v = 1, self._min_t, self._min_l

                if bar.high >= self._max_h:
                    self._max_h = bar.high
                    self._max_t = time

                self._min_l = +INFINITY
                self._min_t = 0
                _t = +1

        self._write(self.tops_detection_lag, self._top_written, top, top_t, time - top_t)
        self._top_written = self._write(self.tops, self._top_written, top, top_t, top_v)
        self._write(self.bottoms_detection_lag, self._bottom_written, bottom, bottom_t, time - bottom_t)
        self._bottom_written = self._write(self.bottoms, self._bottom_written, bottom, bottom_t, bottom_v)

        # - middle and delta of the last top and bottom, when this bar gives one of them and the other exists
        middle = (top and len(self.bottoms) > 0) or (bottom and len(self.tops) > 0)
        mid_v = (self.tops[0] + self.bottoms[0]) / 2 if middle else NAN
        delta_v = self.tops[0] - self.bottoms[0] if middle else NAN
        self._write(self.deltas, self._middle_written, middle, time, delta_v)
        self._middle_written = self._write(self.middles, self._middle_written, middle, time, mid_v)
        return _t

    def get_current_trend_end(self):
        if np.isfinite(self._min_l):
            return pd.Timestamp(self._min_t, 'ns'), self._min_l
        elif np.isfinite(self._max_h):
            return pd.Timestamp(self._max_t, 'ns'), self._max_h
        return (None, None)

    def copy(self, int start, int stop):
        n_ts = Swings(self.name, OHLCV("base", self.series.timeframe), self._trend_indicator, **self._indicator_args)

        # - copy main series
        for i in range(start, stop):
            n_ts._add_new_item(self.times.values[i], self.values.values[i])
            n_ts.trend._add_new_item(self.trend.times.values[i], self.trend.values.values[i])

        # - copy internal series
        (
            n_ts.tops, 
            n_ts.tops_detection_lag,
            n_ts.bottoms,
            n_ts.bottoms_detection_lag,
            n_ts.middles,
            n_ts.deltas
        ) = self._copy_internal_series(start, stop, 
            self.tops, 
            self.tops_detection_lag,
            self.bottoms,
            self.bottoms_detection_lag,
            self.middles,
            self.deltas
        )

        return n_ts

    def pd(self) -> pd.DataFrame:
        """
        Trends between the swing points, indexed by their start.

          1. DownTrends: from each top to the bottom after it. UpTrends: from each bottom to the top after it.
          2. The extreme of the trend still running ends the last trend. It is spotted when asked (lag 0).
          3. A bar that is both a top and a bottom starts a trend of each kind. The point spotted first ends the move
             before it and starts the trend to the other point.
        """
        times = [np.asarray(x.times.values, dtype=np.int64) for x in (self.tops, self.bottoms)]
        prices = [np.asarray(x.values.values, dtype=np.float64) for x in (self.tops, self.bottoms)]
        lags = [np.asarray(x.values.values, dtype=np.float64) for x in (self.tops_detection_lag, self.bottoms_detection_lag)]
        _t, _d = self.get_current_trend_end()
        if _t is not None:
            k = 1 if np.isfinite(self._min_l) else 0
            times[k] = np.append(times[k], _t.value)
            prices[k] = np.append(prices[k], _d)
            lags[k] = np.append(lags[k], 0.0)

        is_top = np.concatenate([np.ones(len(times[0]), dtype=bool), np.zeros(len(times[1]), dtype=bool)])
        t, price = np.concatenate(times), np.concatenate(prices)
        spotted = t + np.concatenate(lags).astype(np.int64)
        order = np.lexsort((spotted, t))
        t, price, spotted, is_top = t[order], price[order], spotted[order], is_top[order]

        # - each point's trend ends at the next point, when that point is of the other kind
        ends = np.append(is_top[1:] != is_top[:-1], False) if len(t) else np.zeros(0, dtype=bool)
        end_price = np.where(ends, np.append(price[1:], np.nan), np.nan)
        end_time = np.where(ends, np.append(t[1:], 0), np.iinfo(np.int64).min)

        def trends(mask):
            return pd.DataFrame(
                {
                    "start_price": price[mask],
                    "end_price": end_price[mask],
                    "end": end_time[mask].view("datetime64[ns]"),
                    "delta": end_price[mask] - price[mask],
                    "spotted": spotted[mask].view("datetime64[ns]"),
                },
                index=pd.DatetimeIndex(t[mask].view("datetime64[ns]")),
            )

        return scols(trends(is_top), trends(~is_top), keys=["DownTrends", "UpTrends"])


def swings(series: OHLCV, trend_indicator, **indicator_args):
    """
    Swing detector based on provided trend indicator.
    """
    if not isinstance(series, OHLCV):
        raise ValueError("Series must be OHLCV !")
    return Swings.wrap(series, trend_indicator, **indicator_args)


cdef class Pivots(IndicatorOHLC):
    """
    Pivot points detector that identifies local highs and lows using
    lookback (before) and lookahead (after) windows.
    """

    def __init__(self, str name, OHLCV series, int before, int after):
        self.before = before
        self.after = after
        
        # Deque to store completed bars for pivot detection
        self.bars_buffer = deque(maxlen=before + after + 1)
        
        # Keep track of the current unfinished bar separately
        self.current_bar = None
        self.current_bar_time = 0
        
        # TimeSeries for pivot points
        self.tops = TimeSeries("tops", series.timeframe, series.max_series_length)
        self.bottoms = TimeSeries("bottoms", series.timeframe, series.max_series_length)
        self.tops_detection_lag = TimeSeries("tops_lag", series.timeframe, series.max_series_length)
        self.bottoms_detection_lag = TimeSeries("bottoms_lag", series.timeframe, series.max_series_length)
        self._value = NAN
        
        super().__init__(name, series)
    
    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        cdef int pivot_idx, i
        cdef double pivot_high, pivot_low
        cdef long long pivot_time
        cdef short is_pivot_high, is_pivot_low
        
        if new_item_started:
            # If we have a previous bar that was being updated, add it to the buffer as completed
            if self.current_bar is not None and self.current_bar_time > 0:
                self.bars_buffer.append((self.current_bar_time, self.current_bar))
            
            # Start tracking the new unfinished bar
            self.current_bar = bar
            self.current_bar_time = time
            
            # Check if we have enough completed bars to detect a pivot
            # We need exactly before + after + 1 bars in the buffer
            if len(self.bars_buffer) < self.before + self.after + 1:
                self._value = NAN
                return NAN
            
            # The pivot candidate is at index 'before'
            pivot_idx = self.before
            pivot_time = self.bars_buffer[pivot_idx][0]
            pivot_bar = self.bars_buffer[pivot_idx][1]
            pivot_high = pivot_bar.high
            pivot_low = pivot_bar.low
            
            # Check for pivot high: pivot high must be > all other highs in window
            is_pivot_high = 1
            for i in range(len(self.bars_buffer)):
                if i != pivot_idx:
                    if self.bars_buffer[i][1].high >= pivot_high:
                        is_pivot_high = 0
                        break
            
            # Check for pivot low: pivot low must be < all other lows in window
            is_pivot_low = 1
            for i in range(len(self.bars_buffer)):
                if i != pivot_idx:
                    if self.bars_buffer[i][1].low <= pivot_low:
                        is_pivot_low = 0
                        break
            
            # Record pivot high if found
            if is_pivot_high:
                self.tops._update(pivot_time, pivot_high)
                # Detection time is now (when we actually detect it)
                self.tops_detection_lag._update(pivot_time, time - pivot_time)
            
            # Record pivot low if found
            if is_pivot_low:
                self.bottoms._update(pivot_time, pivot_low)
                # Detection time is now (when we actually detect it)
                self.bottoms_detection_lag._update(pivot_time, time - pivot_time)
            
            # Return 1 for pivot high, -1 for pivot low, 0 for both, nan for neither
            if is_pivot_high and is_pivot_low:
                self._value = 0
            elif is_pivot_high:
                self._value = 1
            elif is_pivot_low:
                self._value = -1
            else:
                self._value = NAN
            return self._value
        else:
            # Just update the current unfinished bar
            self.current_bar = bar
            # - a series' first bar arrives as an update, not a new bar: it starts the bar being tracked
            if self.current_bar_time == 0:
                self.current_bar_time = time
            # - the pivot is decided from completed bars only: the value given at the bar's start stays
            return self._value

    def pd(self) -> pd.DataFrame:
        """
        Return DataFrame with pivot points and detection lags.
        
        Returns a multi-column DataFrame with:
        - Tops: price, detection_lag, spotted (time when pivot was detected)
        - Bottoms: price, detection_lag, spotted
        """
        from qubx.pandaz.utils import scols
        
        tps = self.tops.pd()
        bts = self.bottoms.pd()
        tpl = self.tops_detection_lag.pd()
        btl = self.bottoms_detection_lag.pd()
        
        # Convert lags to timedeltas
        if len(tpl) > 0:
            tpl = tpl.apply(lambda x: pd.Timedelta(x, unit='ns'))
        if len(btl) > 0:
            btl = btl.apply(lambda x: pd.Timedelta(x, unit='ns'))
        
        # Create DataFrames for tops and bottoms
        if len(tps) > 0:
            tops_df = pd.DataFrame({
                'price': tps,
                'detection_lag': tpl,
                'spotted': pd.Series(tps.index + tpl.values, index=tps.index)
            })
        else:
            tops_df = pd.DataFrame(columns=['price', 'detection_lag', 'spotted'])
        
        if len(bts) > 0:
            bottoms_df = pd.DataFrame({
                'price': bts,
                'detection_lag': btl,
                'spotted': pd.Series(bts.index + btl.values, index=bts.index)
            })
        else:
            bottoms_df = pd.DataFrame(columns=['price', 'detection_lag', 'spotted'])
        
        return scols(tops_df, bottoms_df, keys=["Tops", "Bottoms"])


def pivots(series: OHLCV, before: int = 5, after: int = 5):
    """
    Pivot points detector using lookback/lookahead windows.

    :param series: OHLCV series
    :param before: Number of bars to look back
    :param after: Number of bars to look ahead
    :return: Pivots indicator with tops and bottoms
    """
    if not isinstance(series, OHLCV):
        raise ValueError("Series must be OHLCV!")
    return Pivots.wrap(series, before, after)


cdef class PctChange(Indicator):
    """
    Percentage change indicator that calculates the percentage change
    between current value and value from n periods ago.

    Note: Returns percentage as a decimal (0.01 for 1%), matching pandas behavior.
    """
    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        if period <= 0:
            raise ValueError("Period must be positive and greater than zero")

        # Buffer to store past values for the specified period
        self.past_values = deque(maxlen=period + 1)
        self._count = 0

        # - store/restore pattern for handling bar updates
        self.stored_past_values = None
        self.stored_count = 0

        super().__init__(name, series)

    cdef void _store(self):
        """Store current state before bar update"""
        self.stored_past_values = deque(self.past_values, maxlen=self.period + 1)
        self.stored_count = self._count

    cdef void _restore(self):
        """Restore state for bar update"""
        if self.stored_past_values is not None:
            self.past_values = deque(self.stored_past_values, maxlen=self.period + 1)
            self._count = self.stored_count

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double prev_value
        cdef double result

        # - If this is the very first value (indicator created on empty series),
        # - treat it as a new item regardless of new_item_started flag
        if len(self.past_values) == 0:
            new_item_started = True

        # - store/restore pattern for bar updates
        if not new_item_started:
            self._restore()

        if new_item_started:
            # New bar started, add value to history
            self.past_values.append(value)
            self._count += 1
            # Store state for potential bar updates
            self._store()
        else:
            # Updating existing bar - update the last value
            if len(self.past_values) > 0:
                self.past_values[-1] = value

        # Calculate percentage change if we have enough history
        if len(self.past_values) > self.period:
            # Get the value from 'period' bars ago
            prev_value = self.past_values[-(self.period + 1)]

            # Handle zero or NaN previous value
            if isnan(prev_value) or prev_value == 0:
                return NAN

            # Calculate percentage change (as decimal, like pandas)
            result = (value - prev_value) / prev_value
            return result
        else:
            # Not enough history yet
            return NAN


def pct_change(series: TimeSeries, period: int = 1):
    """
    Calculate percentage change between current value and value from n periods ago.

    Returns the percentage change as a decimal (e.g., 0.01 for 1% increase),
    matching the behavior of pandas.DataFrame.pct_change().

    :param series: Input time series
    :param period: Number of periods to shift for calculating percentage change (default 1)
    :return: PctChange indicator
    """
    return PctChange.wrap(series, period)


cdef class Rsi(Indicator):
    """
    Relative Strength Index indicator

    RSI measures the magnitude of recent price changes to evaluate
    overbought or oversold conditions.

    Formula:
        U = max(0, price_change)
        D = max(0, -price_change)
        RS = smooth(U) / smooth(D)
        RSI = 100 - (100 / (1 + RS))

    Or equivalently:
        RSI = 100 * smooth(U) / (smooth(U) + smooth(D))
    """

    def __init__(self, str name, TimeSeries series, int period, str smoother="ema"):
        self.period = period
        self.prev_value = NAN
        self.last_value = NAN

        # - create internal series for up and down moves
        self.up_moves = TimeSeries("up_moves", series.timeframe, series.max_series_length)
        self.down_moves = TimeSeries("down_moves", series.timeframe, series.max_series_length)

        # - create smoothers for up and down moves
        self.smooth_up = smooth(self.up_moves, smoother, period)
        self.smooth_down = smooth(self.down_moves, smoother, period)

        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double diff, up_move, down_move, smooth_u, smooth_d

        # - very first tick ever: initialize working value, emit 0 up/down moves,
        # - keep prev_value = NaN so no diff is computed until the first bar finalizes
        if isnan(self.last_value):
            self.last_value = value
            (<TimeSeries?>self.up_moves)._update(time, 0.0)
            (<TimeSeries?>self.down_moves)._update(time, 0.0)
            return NAN

        # - on new bar: the previously tracked working value (last_value) has just
        # - been finalized as the previous bar's close — promote it to prev_value
        # - so diff is measured against the true previous-bar close, not against
        # - any intrabar tick we may have seen earlier.
        if new_item_started:
            self.prev_value = self.last_value

        # - track current working value for the bar (updates on every tick)
        self.last_value = value

        # - still in the first bar (no finalized prev close yet): emit 0 moves
        # - and NaN — matches the single-call init path from batch replay
        if isnan(self.prev_value):
            (<TimeSeries?>self.up_moves)._update(time, 0.0)
            (<TimeSeries?>self.down_moves)._update(time, 0.0)
            return NAN

        # - diff is always against the previous COMPLETED bar's close
        diff = value - self.prev_value

        # - calculate up and down moves
        if diff > 0:
            up_move = diff
            down_move = 0.0
        elif diff < 0:
            up_move = 0.0
            down_move = -diff  # - make it positive
        else:
            up_move = 0.0
            down_move = 0.0

        # - update internal series
        (<TimeSeries?>self.up_moves)._update(time, up_move)
        (<TimeSeries?>self.down_moves)._update(time, down_move)

        # - get smoothed values
        smooth_u = self.smooth_up[0]
        smooth_d = self.smooth_down[0]

        # - check if we have valid smoothed values
        if isnan(smooth_u) or isnan(smooth_d):
            return NAN

        # - avoid division by zero
        if smooth_u + smooth_d == 0:
            return 50.0  # - neutral value when there's no movement

        # - calculate RSI
        return 100.0 * smooth_u / (smooth_u + smooth_d)


def rsi(series: TimeSeries, period: int = 14, smoother: str = "ema"):
    """
    Relative Strength Index indicator

    The RSI is a momentum oscillator that measures the speed and magnitude
    of recent price changes to evaluate overbought or oversold conditions.

    :param series: Input time series
    :param period: Number of periods for smoothing (default 14)
    :param smoother: Smoothing method: 'sma', 'ema', 'tema', 'dema', 'kama' (default 'ema')
    :return: RSI indicator (values range from 0 to 100)
    """
    return Rsi.wrap(series, period, smoother) # type: ignore


cdef class StdEma(Indicator):
    """
    Standard deviation using exponential weighted moving average.

    Calculates the EWM standard deviation of input series values.
    Works on any TimeSeries (returns, price differences, etc.).
    Matches pandas.Series.ewm(span=period).std() behavior (default adjust=True).

    Uses incremental algorithm for O(1) updates instead of O(n).
    """

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.count = 0

        # - incremental EWM accumulators (for adjust=True mode)
        self.ewm_mean_numer = 0.0  # - sum(w_i * x_i)
        self.ewm_mean_denom = 0.0  # - sum(w_i)
        self.ewm_var_numer = 0.0   # - sum(w_i * (x_i - mean)^2)
        self.ewm_var_denom = 0.0   # - sum(w_i) for variance
        self.prev_mean = 0.0

        # - store/restore pattern for handling bar updates
        self.stored_count = 0
        self.stored_ewm_mean_numer = 0.0
        self.stored_ewm_mean_denom = 0.0
        self.stored_ewm_var_numer = 0.0
        self.stored_ewm_var_denom = 0.0
        self.stored_prev_mean = 0.0

        super().__init__(name, series)

    cdef void _store(self):
        """Store current state before bar update"""
        self.stored_count = self.count
        self.stored_ewm_mean_numer = self.ewm_mean_numer
        self.stored_ewm_mean_denom = self.ewm_mean_denom
        self.stored_ewm_var_numer = self.ewm_var_numer
        self.stored_ewm_var_denom = self.ewm_var_denom
        self.stored_prev_mean = self.prev_mean

    cdef void _restore(self):
        """Restore state for bar update (don't restore count)"""
        # - Note: We don't restore count because it should only increment on new bars
        self.ewm_mean_numer = self.stored_ewm_mean_numer
        self.ewm_mean_denom = self.stored_ewm_mean_denom
        self.ewm_var_numer = self.stored_ewm_var_numer
        self.ewm_var_denom = self.stored_ewm_var_denom
        self.prev_mean = self.stored_prev_mean

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double w_decay, new_weight, delta, delta_new
        cdef double current_mean, old_value_estimate, numer_without_last, var_without_last

        # - skip NaN values
        if isnan(value):
            return NAN

        # - If this is the very first value (indicator created on empty series),
        # - treat it as a new item regardless of new_item_started flag
        if self.count == 0:
            new_item_started = True

        # - store/restore pattern for bar updates
        if not new_item_started:
            self._restore()

        # - weight decay factor: all existing weights get multiplied by (1-alpha)
        w_decay = 1.0 - self.alpha

        # - new observation gets weight 1.0
        new_weight = 1.0

        if new_item_started:
            # Store state BEFORE adding new bar
            self._store()

            # - decay all previous weights
            self.ewm_mean_numer = w_decay * self.ewm_mean_numer + new_weight * value
            self.ewm_mean_denom = w_decay * self.ewm_mean_denom + new_weight

            # - calculate current mean
            current_mean = self.ewm_mean_numer / self.ewm_mean_denom if self.ewm_mean_denom > 0 else 0.0

            # - for variance, we need to update with the new delta
            # - when adding a new point, we update variance incrementally
            delta = value - self.prev_mean
            delta_new = value - current_mean

            self.ewm_var_numer = w_decay * self.ewm_var_numer + new_weight * delta * delta_new
            self.ewm_var_denom = w_decay * self.ewm_var_denom + new_weight

            self.prev_mean = current_mean
            self.count += 1
        else:
            # - bar update: after restore, we're back to state BEFORE current bar
            # - apply same logic as new item (decay and add), but don't increment count
            self.ewm_mean_numer = w_decay * self.ewm_mean_numer + new_weight * value
            self.ewm_mean_denom = w_decay * self.ewm_mean_denom + new_weight

            # - calculate current mean
            current_mean = self.ewm_mean_numer / self.ewm_mean_denom if self.ewm_mean_denom > 0 else 0.0

            # - update variance
            delta = value - self.prev_mean
            delta_new = value - current_mean

            self.ewm_var_numer = w_decay * self.ewm_var_numer + new_weight * delta * delta_new
            self.ewm_var_denom = w_decay * self.ewm_var_denom + new_weight

            self.prev_mean = current_mean

        # - need at least `period` values before we can calculate
        if self.count < self.period:
            return NAN

        # - calculate EWM variance with bias correction
        # - for adjust=True mode, we need sum(w_i^2) / sum(w_i)
        # - for weights w_i = (1-alpha)^(n-1-i), we can compute this incrementally
        cdef double sum_weights = self.ewm_var_denom
        cdef double r_sq = w_decay * w_decay
        cdef double sum_weights_sq
        cdef int n
        cdef double bias_correction
        cdef double ewm_var

        # - sum of squared weights: sum((1-alpha)^(2*(n-1-i)))
        # - this is a geometric series: 1 + r^2 + r^4 + ... where r = (1-alpha)
        # - for large n, this converges to 1 / (1 - r^2) = 1 / (1 - (1-alpha)^2) = 1 / (alpha * (2-alpha))
        # - but we need exact value for finite n

        # - use the asymptotic approximation (valid for n >> period)
        if self.count > self.period * 2:
            # - use asymptotic formula for efficiency
            sum_weights_sq = 1.0 / (1.0 - r_sq) if r_sq < 1.0 else sum_weights
        else:
            # - for early values, compute exactly
            # - sum_sq = sum((1-alpha)^(2i)) for i=0 to n-1 = (1 - r^(2n)) / (1 - r^2)
            n = self.count
            sum_weights_sq = (1.0 - r_sq ** n) / (1.0 - r_sq) if r_sq < 1.0 else <double>n

        # - bias correction factor
        bias_correction = sum_weights - sum_weights_sq / sum_weights if sum_weights > 0 else 1.0
        ewm_var = self.ewm_var_numer / bias_correction if bias_correction > 0 else 0.0

        # - handle numerical errors
        if ewm_var < 0:
            ewm_var = 0.0

        # - return standard deviation
        return np.sqrt(ewm_var)


def stdema(series: TimeSeries, period: int):
    """
    Calculate exponential weighted moving standard deviation. This is equivalent of 
    ```
    series.ewm(span=period, min_periods=period).std()
    ```

    Parameters
    ----------
    series : TimeSeries
        Input series (returns, price differences, etc.)
    period : int
        EWM span parameter

    Returns
    -------
    StdEma
        Standard deviation indicator
    """
    return StdEma.wrap(series, period) # type: ignore


cdef class CusumFilter(Indicator):
    """
    CUSUM filter on streaming data

    Detects significant changes in a time series by tracking cumulative deviations.
    Returns 1 when an event is detected (cumulative change exceeds threshold), 0 otherwise.

    The algorithm tracks both positive and negative cumulative sums and triggers events
    when either exceeds the threshold. The threshold is dynamically calculated from a
    target series (e.g., volatility) multiplied by the current value.
    """

    def __init__(self, str name, TimeSeries series, TimeSeries target):
        self.target_cache = SeriesCachedValue(target)
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.prev_value = NAN
        self.last_value = NAN  # - Track last processed value
        self.prev_bar_event = 0.0  # - Event from previous completed bar (what we return)
        self.current_bar_event = 0.0  # - Event for current bar
        super().__init__(name, series)

    cdef void _store(self):
        """
        Store state before processing update
        """
        self.saved_s_pos = self.s_pos
        self.saved_s_neg = self.s_neg
        self.saved_prev_value = self.prev_value

    cdef void _restore(self):
        """
        Restore state when bar is updated (not new)
        Restores cumulative sums but NOT prev_value
        prev_value must remain as previous bar's final value for correct diff calculation
        """
        self.s_pos = self.saved_s_pos
        self.s_neg = self.saved_s_neg
        # - DON'T restore prev_value - keep it as previous bar's final value

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double diff, threshold, target_value
        cdef int event = 0
        cdef double return_value

        # - first value - just store it
        if isnan(self.prev_value):
            self.prev_value = value
            self.last_value = value
            self._store()
            self.current_bar_event = 0.0
            return 0.0

        # - for new bar, update prev_value to last bar's final value
        if new_item_started:
            self.prev_value = self.last_value

        # - for intrabar updates, restore state
        if not new_item_started:
            self._restore()
        else:
            # - for new bar: check if this is OPEN tick (value ~ last_value) or direct CLOSE
            # - if OPEN tick, skip processing and just store state for intrabar updates
            # - if direct CLOSE (static OHLC), process normally
            # - use relative threshold (0.01% of price) to handle different price ranges
            threshold = abs(self.last_value * 0.0001) + 0.001  # 0.01% + small absolute
            if abs(value - self.last_value) < threshold:  # OPEN tick (value ~ previous CLOSE)
                # - store current state without processing
                self._store()
                self.last_value = value
                self.prev_bar_event = self.current_bar_event
                self.current_bar_event = 0.0
                return self.prev_bar_event

        # - calculate diff
        diff = value - self.prev_value

        # - update cumulative sums (do this regardless of threshold availability)
        self.s_pos = max(0.0, self.s_pos + diff)
        self.s_neg = min(0.0, self.s_neg + diff)

        # - get threshold from target series (it can be from higher timeframe)
        # - to get the FINAL value from previous period (not partial value from same time yesterday),
        # - we need to look up just before the start of current period
        # - this ensures we use yesterday's FINAL volatility for today's CUSUM calculations
        cdef long long current_period_start = floor_t64(time, self.target_cache.ser.timeframe)
        cdef long long lookup_time = current_period_start - 1  # - 1 nanosecond before current period
        target_value = self.target_cache.value(lookup_time)

        # - check for events if threshold is available
        if not isnan(target_value):
            threshold = abs(target_value * value)

            # - check for events (comparisons with valid threshold)
            if self.s_neg < -threshold:
                self.s_neg = 0.0
                event = 1
            elif self.s_pos > threshold:
                self.s_pos = 0.0
                event = 1

        # - Store state and return event
        # - Both static OHLC and tick-based CLOSE should return current event
        if new_item_started:
            # - new bar starting (static OHLC with CLOSE value, or tick-based OPEN - but OPEN was skipped above)
            self.last_value = value
            self._store()
            return float(event)
        else:
            # - intrabar update (tick-based: HIGH, LOW, or CLOSE ticks)
            self.last_value = value
            # - DO NOT store: all intrabar updates restore to bar start
            # - return current event (CLOSE tick event)
            return float(event)


def cusum_filter(series: TimeSeries, target: TimeSeries):
    """
    Cusum filter implementation for streaming data.

    Detects significant changes in a time series by tracking cumulative deviations.
    Returns a TimeSeries with 1 at event points (when cumulative change exceeds threshold)
    and 0 elsewhere.

    Parameters
    ----------
    series : TimeSeries
        Input series (price series, etc.)
    target : TimeSeries
        Target threshold series (typically volatility, can be from higher timeframe like daily)
        The threshold is calculated as target * current_price

    Returns
    -------
    CusumFilter
        CusumFilter indicator that returns 1 when event is detected, 0 otherwise

    Examples
    --------
    >>> # - daily volatility
    >>> vol = stdema(pct_change(daily_close), 30)
    >>> # - detect significant moves on hourly data using daily volatility
    >>> events = cusum_filter(hourly_close, vol * 2)
    """
    return CusumFilter.wrap(series, target) # type: ignore


cdef class Macd(Indicator):
    """
    Moving Average Convergence Divergence (MACD) indicator

    MACD is calculated as:
    1. MACD Line = fast_ma(price) - slow_ma(price)
    2. Signal Line = signal_ma(MACD Line)

    The returned value is the Signal Line (the smoothed MACD).
    """
    def __init__(self, str name, TimeSeries series, fast=12, slow=26, signal=9, method="ema", signal_method="ema"):
        self.fast_period = fast
        self.slow_period = slow
        self.signal_period = signal
        self.method = method
        self.signal_method = signal_method

        # - create internal copy of input series to track values
        self.input_series = TimeSeries("input", series.timeframe, series.max_series_length)

        # - create fast and slow moving averages on the internal series
        self.fast_ma = smooth(self.input_series, method, fast)
        self.slow_ma = smooth(self.input_series, method, slow)

        # - create internal series for MACD line (fast - slow)
        self.macd_line_series = TimeSeries("macd_line", series.timeframe, series.max_series_length)

        # - create signal line (smoothed MACD line)
        self.signal_line = smooth(self.macd_line_series, signal_method, signal)

        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double fast_value, slow_value, macd_value

        # - update internal input series first
        (<TimeSeries?>self.input_series)._update(time, value)

        # - get fast and slow MA values (they are automatically calculated)
        fast_value = self.fast_ma[0] if len(self.fast_ma) > 0 else NAN
        slow_value = self.slow_ma[0] if len(self.slow_ma) > 0 else NAN

        # - calculate MACD line (fast - slow)
        if isnan(fast_value) or isnan(slow_value):
            macd_value = NAN
        else:
            macd_value = fast_value - slow_value

        # - update MACD line series
        (<TimeSeries?>self.macd_line_series)._update(time, macd_value)

        # - return signal line value (smoothed MACD)
        return self.signal_line[0] if len(self.signal_line) > 0 else NAN


def macd(series: TimeSeries, fast=12, slow=26, signal=9, method="ema", signal_method="ema"):
    """
    Moving average convergence divergence (MACD) is a trend-following momentum indicator that shows the relationship
    between two moving averages of prices. The MACD is calculated by subtracting the 26-day slow moving average from the
    12-day fast MA. A nine-day MA of the MACD, called the "signal line", is then plotted on top of the MACD,
    functioning as a trigger for buy and sell signals.

    :param series: input data
    :param fast: fast MA period
    :param slow: slow MA period
    :param signal: signal MA period
    :param method: used moving averaging method (sma, ema, tema, dema, kama)
    :param signal_method: used method for averaging signal (sma, ema, tema, dema, kama)
    :return: macd indicator
    """
    return Macd.wrap(series, fast, slow, signal, method, signal_method) # type: ignore


cdef class SuperTrend(IndicatorOHLC):
    """
    SuperTrend indicator - a trend-following indicator based on ATR

    The SuperTrend indicator provides trend direction and support/resistance levels.
    It uses Average True Range (ATR) to calculate dynamic bands around price.

    Returns:
        trend: +1 for uptrend, -1 for downtrend
        utl (upper trend line): longstop values during uptrend
        dtl (down trend line): shortstop values during downtrend
    """

    def __init__(self, str name, OHLCV series, int length, double mult, str src, short wicks, str atr_smoother):
        self.length = length
        self.mult = mult
        self.src = src
        self.wicks = wicks
        self.atr_smoother = atr_smoother

        # - working state variables (updated during calculation)
        self._prev_longstop = NAN
        self._prev_shortstop = NAN
        self._prev_direction = NAN

        # - saved state variables (for handling partial bar updates)
        self.prev_longstop = NAN
        self.prev_shortstop = NAN
        self.prev_direction = NAN

        # - create internal TR series and smooth it for ATR calculation
        self.tr = TimeSeries("tr", series.timeframe, series.max_series_length)
        self.atr_ma = smooth(self.tr, atr_smoother, length)

        # - create output series for upper and down trend lines
        self.utl = TimeSeries("utl", series.timeframe, series.max_series_length)
        self.dtl = TimeSeries("dtl", series.timeframe, series.max_series_length)

        super().__init__(name, series)

    cdef _store(self):
        """Store current working state to saved state"""
        self.prev_longstop = self._prev_longstop
        self.prev_shortstop = self._prev_shortstop
        self.prev_direction = self._prev_direction

    cdef _restore(self):
        """Restore saved state to working state"""
        self._prev_longstop = self.prev_longstop
        self._prev_shortstop = self.prev_shortstop
        self._prev_direction = self.prev_direction

    cdef double calc_src(self, Bar bar):
        """Calculate source value based on src parameter"""
        if self.src == "close":
            return bar.close
        elif self.src == "hl2":
            return (bar.high + bar.low) / 2.0
        elif self.src == "hlc3":
            return (bar.high + bar.low + bar.close) / 3.0
        elif self.src == "ohlc4":
            return (bar.open + bar.high + bar.low + bar.close) / 4.0
        else:
            return (bar.high + bar.low) / 2.0  # - default to hl2

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        cdef double atr_value, src_value, longstop, shortstop
        cdef double high_price, low_price, p_high_price, p_low_price
        cdef short is_doji4price
        cdef double direction
        cdef double saved_prev_longstop, saved_prev_shortstop
        cdef double tr_value

        # - need at least 2 bars for prev calculations
        if len(self.series) < 2:
            # - initialize on first bar
            self._prev_longstop = NAN
            self._prev_shortstop = NAN
            self._prev_direction = NAN
            self._store()
            return NAN

        # - handle store/restore for partial bar updates
        if new_item_started:
            self._store()
        else:
            self._restore()

        # - calculate True Range
        cdef Bar prev_bar = self.series[1]
        cdef double c1 = prev_bar.close
        cdef double h_l = abs(bar.high - bar.low)
        cdef double h_pc = abs(bar.high - c1)
        cdef double l_pc = abs(bar.low - c1)
        tr_value = max(h_l, h_pc, l_pc)

        # - update TR series (this will automatically update ATR via smooth)
        (<TimeSeries?>self.tr)._update(time, tr_value)

        # - get ATR value
        atr_value = self.atr_ma[0]
        if isnan(atr_value):
            return NAN

        atr_value = abs(self.mult) * atr_value

        # - calculate source value
        src_value = self.calc_src(bar)

        # - determine which prices to use for wicks
        if self.wicks:
            high_price = bar.high
            low_price = bar.low
        else:
            high_price = bar.close
            low_price = bar.close

        # - get previous bar's prices (prev_bar already retrieved above for TR)
        if self.wicks:
            p_high_price = prev_bar.high
            p_low_price = prev_bar.low
        else:
            p_high_price = prev_bar.close
            p_low_price = prev_bar.close

        # - check for doji4price (all prices equal)
        is_doji4price = (bar.open == bar.close) and (bar.open == bar.low) and (bar.open == bar.high)

        # - calculate basic stops
        longstop = src_value - atr_value
        shortstop = src_value + atr_value

        # - save previous bar's stops for direction comparison
        saved_prev_longstop = self._prev_longstop
        saved_prev_shortstop = self._prev_shortstop

        # - adjust longstop based on previous value
        if isnan(self._prev_longstop):
            self._prev_longstop = longstop

        if longstop > 0:
            if is_doji4price:
                longstop = self._prev_longstop
            else:
                if p_low_price > self._prev_longstop:
                    longstop = max(longstop, self._prev_longstop)
                # - else: keep calculated longstop
        else:
            longstop = self._prev_longstop

        # - adjust shortstop based on previous value
        if isnan(self._prev_shortstop):
            self._prev_shortstop = shortstop

        if shortstop > 0:
            if is_doji4price:
                shortstop = self._prev_shortstop
            else:
                if p_high_price < self._prev_shortstop:
                    shortstop = min(shortstop, self._prev_shortstop)
                # - else: keep calculated shortstop
        else:
            shortstop = self._prev_shortstop

        # - determine direction based on price breaking PREVIOUS bar's stops
        # - only check for breaks if we have valid previous stops
        if isnan(saved_prev_longstop) or isnan(saved_prev_shortstop):
            # - not enough data yet, forward fill previous direction or return NaN
            direction = self._prev_direction if not isnan(self._prev_direction) else NAN
        elif low_price < saved_prev_longstop:
            direction = -1.0
        elif high_price > saved_prev_shortstop:
            direction = 1.0
        else:
            # - no break, keep previous direction (forward fill)
            direction = self._prev_direction if not isnan(self._prev_direction) else NAN

        # - update working state for next iteration
        self._prev_longstop = longstop
        self._prev_shortstop = shortstop
        self._prev_direction = direction

        # - update utl and dtl series based on direction
        # - only update when we have a valid direction
        if direction == 1.0:
            (<TimeSeries?>self.utl)._update(time, longstop)
        elif direction == -1.0:
            (<TimeSeries?>self.dtl)._update(time, shortstop)

        # - return trend direction
        return direction


def super_trend(series: OHLCV, length: int = 22, mult: float = 3.0, src: str = "hl2",
                wicks: bool = True, atr_smoother: str = "sma"):
    """
    SuperTrend indicator - a trend-following indicator based on ATR

    The SuperTrend indicator uses Average True Range (ATR) to calculate dynamic support
    and resistance levels. It provides clear trend direction and can be used for
    entry/exit signals.

    :param series: OHLCV input series
    :param length: ATR period (default 22)
    :param mult: ATR multiplier (default 3.0)
    :param src: source calculation - 'close', 'hl2', 'hlc3', 'ohlc4' (default 'hl2')
    :param wicks: whether to use high/low (True) or close (False) for calculations (default True)
    :param atr_smoother: smoothing method for ATR - 'sma', 'ema', etc (default 'sma')
    :return: SuperTrend indicator with trend, utl, and dtl series
    """
    if not isinstance(series, OHLCV):
        raise ValueError("Series must be OHLCV !")
    return SuperTrend.wrap(series, length, mult, src, wicks, atr_smoother) # type: ignore


cdef class Vwma(IndicatorOHLC):
    """
    Volume Weighted Moving Average

    Calculates weighted average where weights are trading volumes.
    Formula: VWMA = sum(price * volume) / sum(volume)

    Similar to SMA but gives more weight to periods with higher volume.

    Price sources:
    - 'close': close price (default)
    - 'hl2': (high + low) / 2
    - 'hlc3': (high + low + close) / 3
    - 'ohlc4': (open + high + low + close) / 4
    """

    def __init__(self, str name, OHLCV series, int period, str price_source='close'):
        self.period = period

        # - select price function from mapping (checked once)
        self.price_fn = _PRICE_SOURCES.get(price_source, _price_close)

        # - internal series for price * volume accumulation
        self.pv_series = TimeSeries("pv", series.timeframe, series.max_series_length)
        self.vol_series = TimeSeries("vol", series.timeframe, series.max_series_length)

        # - simple moving average of both series
        self.pv_ma = Sma("pv_ma", self.pv_series, period)
        self.vol_ma = Sma("vol_ma", self.vol_series, period)

        super().__init__(name, series)

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        # - use function pointer to get price (zero overhead)
        cdef double price = self.price_fn(bar)
        cdef double volume = bar.volume

        # - handle zero volume case
        if volume == 0.0:
            volume = 1.0  # - treat zero volume as minimal volume

        # - update internal series
        # - price * volume for numerator
        (<TimeSeries?>self.pv_series)._update(time, price * volume)

        # - volume for denominator
        (<TimeSeries?>self.vol_series)._update(time, volume)

        # - get moving averages
        cdef double pv_avg = self.pv_ma[0] if len(self.pv_ma) > 0 else NAN
        cdef double vol_avg = self.vol_ma[0] if len(self.vol_ma) > 0 else NAN

        # - calculate VWMA = sum(pv) / sum(vol)
        if isnan(pv_avg) or isnan(vol_avg) or vol_avg == 0.0:
            return NAN

        return pv_avg / vol_avg


def vwma(ohlc: OHLCV, period: int = 20, price_source: str = 'close') -> IndicatorOHLC:
    """
    Volume Weighted Moving Average

    :param ohlc: OHLCV series
    :param period: lookback period
    :param price_source: price calculation method ('close', 'hl2', 'hlc3', 'ohlc4')
    :return: VWMA indicator
    """
    return Vwma.wrap(ohlc, period, price_source)  # type: ignore


cdef class Stochastic(IndicatorOHLC):
    """
    Classical Stochastic Oscillator.

    Measures the position of the close relative to the high-low range
    over a rolling window:

        HH  = highest high over period
        LL  = lowest  low  over period
        %K  = 100 * (close - LL) / (HH - LL)
        %D  = smooth(%K, smooth_period)

    Returns %K as main value. Access %D via .d attribute.
    When HH == LL (zero range), %K is set to 50 (neutral).

    """

    def __init__(self, str name, OHLCV series, int period, int smooth_period, str smoother):
        self.period = period
        self.smooth_period = smooth_period
        self.smoother = smoother

        # - internal series for high and low to attach highest/lowest indicators
        self.high_series = TimeSeries("high", series.timeframe, series.max_series_length)
        self.low_series  = TimeSeries("low",  series.timeframe, series.max_series_length)

        # - reuse existing highest/lowest indicators (now double-precision)
        self.hh = highest(self.high_series, period)
        self.ll = lowest(self.low_series,  period)

        # - %K series and its smoother producing %D
        self.k_series = TimeSeries("k", series.timeframe, series.max_series_length)
        self.d = smooth(self.k_series, smoother, smooth_period)

        super().__init__(name, series)

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        cdef double hh_val, ll_val, k_val, denom

        # - feed high and low into their respective rolling indicators
        (<TimeSeries?>self.high_series)._update(time, bar.high)
        (<TimeSeries?>self.low_series)._update(time, bar.low)

        hh_val = self.hh[0]
        ll_val = self.ll[0]

        if isnan(hh_val) or isnan(ll_val):
            (<TimeSeries?>self.k_series)._update(time, NAN)
            return NAN

        # - compute %K; when range is flat, return neutral 50
        denom = hh_val - ll_val
        if denom == 0.0:
            k_val = 50.0
        else:
            k_val = 100.0 * (bar.close - ll_val) / denom

        # - push %K to k_series so %D smoother updates automatically
        (<TimeSeries?>self.k_series)._update(time, k_val)

        # - return %K; %D accessible via .d
        return k_val


def stochastic(series: OHLCV, period: int = 14, smooth_period: int = 3, smoother: str = "sma") -> IndicatorOHLC:
    """
    Classical Stochastic Oscillator.

    %K = 100 * (close - lowest_low) / (highest_high - lowest_low)
    %D = smooth(%K, smooth_period)

    :param series: OHLCV input series
    :param period: lookback window for highest high / lowest low (default 14)
    :param smooth_period: smoothing period for %D signal line (default 3)
    :param smoother: smoothing method: 'sma', 'ema', 'rma', 'kama' (default 'sma')
    :return: Stochastic indicator — %K as main value, .d (%D signal line) as sub-series
    """
    if not isinstance(series, OHLCV):
        raise ValueError("Series must be OHLCV !")
    return Stochastic.wrap(series, period, smooth_period, smoother)  # type: ignore


cdef class Adx(IndicatorOHLC):
    """
    Average Directional Index (ADX).

    Quantifies trend strength on a scale 0-100, regardless of direction.
    Typical interpretation: <20 weak/ranging, 20-40 developing trend, >40 strong trend.

    Formula:
        UPMOVE  = H_t - H_{t-1}
        DWNMOVE = L_{t-1} - L_t
        +DM = UPMOVE  if UPMOVE > DWNMOVE and UPMOVE > 0 else 0
        -DM = DWNMOVE if DWNMOVE > UPMOVE  and DWNMOVE > 0 else 0
        TR  = max(H-L, |H-PrevClose|, |L-PrevClose|)
        +DI = 100 * smooth(+DM, period) / smooth(TR, period)
        -DI = 100 * smooth(-DM, period) / smooth(TR, period)
        DX  = 100 * |+DI - -DI| / (+DI + -DI)
        ADX = smooth(DX, period)

    Returns ADX value. Access secondary outputs via .dip (+DI) and .dim (-DI).
    """

    def __init__(self, str name, OHLCV series, int period, str smoother):
        self.period = period
        self.smoother = smoother

        # - internal series for TR and directional movement components
        self.tr_series = TimeSeries("tr", series.timeframe, series.max_series_length)
        self.dm_plus_series = TimeSeries("dm_plus", series.timeframe, series.max_series_length)
        self.dm_minus_series = TimeSeries("dm_minus", series.timeframe, series.max_series_length)

        # - smoothers: TR → ATR, +DM → smoothed, -DM → smoothed
        self.atr_ma = smooth(self.tr_series, smoother, period)
        self.dm_plus_ma = smooth(self.dm_plus_series, smoother, period)
        self.dm_minus_ma = smooth(self.dm_minus_series, smoother, period)

        # - DX series and its smoother (produces final ADX)
        self.dx_series = TimeSeries("dx", series.timeframe, series.max_series_length)
        self.adx_ma = smooth(self.dx_series, smoother, period)

        # - secondary output series for DI+ and DI-
        self.dip = TimeSeries("dip", series.timeframe, series.max_series_length)
        self.dim = TimeSeries("dim", series.timeframe, series.max_series_length)

        super().__init__(name, series)

    cpdef double calculate(self, long long time, Bar bar, short new_item_started):
        cdef double upmove, dwnmove, dm_plus, dm_minus
        cdef double h_l, h_pc, l_pc, tr_val
        cdef double di_plus, di_minus, dx_val
        cdef double atr_val, dm_plus_smooth, dm_minus_smooth, di_sum

        # - need at least 2 bars to compute directional movement vs previous bar
        if len(self.series) < 2:
            return NAN

        cdef Bar prev_bar = self.series[1]
        cdef double prev_close = prev_bar.close

        # - True Range (same as Atr)
        h_l = abs(bar.high - bar.low)
        h_pc = abs(bar.high - prev_close)
        l_pc = abs(bar.low - prev_close)
        tr_val = max(h_l, h_pc, l_pc)

        # - Directional Movement
        upmove = bar.high - prev_bar.high
        dwnmove = prev_bar.low - bar.low

        if upmove > dwnmove and upmove > 0.0:
            dm_plus = upmove
        else:
            dm_plus = 0.0

        if dwnmove > upmove and dwnmove > 0.0:
            dm_minus = dwnmove
        else:
            dm_minus = 0.0

        # - update internal series (smoothers cascade automatically via TimeSeries.update)
        (<TimeSeries?>self.tr_series)._update(time, tr_val)
        (<TimeSeries?>self.dm_plus_series)._update(time, dm_plus)
        (<TimeSeries?>self.dm_minus_series)._update(time, dm_minus)

        # - get smoothed ATR value
        atr_val = self.atr_ma[0]
        if isnan(atr_val) or atr_val == 0.0:
            (<TimeSeries?>self.dip)._update(time, NAN)
            (<TimeSeries?>self.dim)._update(time, NAN)
            (<TimeSeries?>self.dx_series)._update(time, NAN)
            return NAN

        dm_plus_smooth = self.dm_plus_ma[0]
        dm_minus_smooth = self.dm_minus_ma[0]
        if isnan(dm_plus_smooth) or isnan(dm_minus_smooth):
            (<TimeSeries?>self.dip)._update(time, NAN)
            (<TimeSeries?>self.dim)._update(time, NAN)
            (<TimeSeries?>self.dx_series)._update(time, NAN)
            return NAN

        # - compute DI+ and DI-
        di_plus = 100.0 * dm_plus_smooth / atr_val
        di_minus = 100.0 * dm_minus_smooth / atr_val

        (<TimeSeries?>self.dip)._update(time, di_plus)
        (<TimeSeries?>self.dim)._update(time, di_minus)

        # - compute DX
        di_sum = di_plus + di_minus
        if di_sum == 0.0:
            dx_val = 0.0
        else:
            dx_val = 100.0 * abs(di_plus - di_minus) / di_sum

        (<TimeSeries?>self.dx_series)._update(time, dx_val)

        # - ADX is smooth(DX)
        return self.adx_ma[0]


def adx(series: OHLCV, period: int = 14, smoother: str = "sma") -> IndicatorOHLC:
    """
    Average Directional Index (ADX) indicator.

    Quantifies trend strength on a scale 0-100, regardless of direction.
    Typical interpretation: <20 weak/ranging, 20-40 developing trend, >40 strong trend.

    :param series: OHLCV input series
    :param period: smoothing period (default 14)
    :param smoother: smoothing method: 'sma', 'ema', 'rma', 'kama' (default 'sma')
    :return: Adx indicator — ADX as main value, .dip (+DI) and .dim (-DI) as sub-series
    """
    if not isinstance(series, OHLCV):
        raise ValueError("Series must be OHLCV !")
    return Adx.wrap(series, period, smoother)  # type: ignore


cdef class Fdi(Indicator):
    """
    Fractal Dimension Index (FDI) — measures market volatility / trendiness.

    Values < 1.5 indicate a trending market.
    Values > 1.5 indicate high volatility / random walk.
    1.5 is the theoretical random-walk level.

    Based on TASC March 2007 paper.
    """

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self._inv_period_sq = 1.0 / (<double>period * <double>period)
        # - the formula's constant logs, computed once with np.log
        self._log_2 = np.log(2.0)
        self._log_2period = np.log(2.0 * period)
        # - internal series fed with incoming values; highest/lowest track rolling max/min
        self._close_series = TimeSeries("fdi_close", series.timeframe, series.max_series_length)
        self._hh = highest(self._close_series, period)
        self._ll = lowest(self._close_series, period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef int i
        cdef double price_max, price_min, denom, arc_sum, dy, v_cur, v_prev, fdi_val
        cdef Indexed closes
        cdef list values

        if isnan(value):
            return NAN

        # - feed internal series (highest/lowest cascade automatically)
        (<TimeSeries?>self._close_series)._update(time, value)

        price_max = self._hh[0]
        price_min = self._ll[0]

        if isnan(price_max) or isnan(price_min):
            return NAN

        denom = price_max - price_min
        if denom == 0.0:
            return NAN

        # - sum arc-lengths over normalised consecutive pairs
        # - TimeSeries[0] = newest, TimeSeries[period-1] = oldest
        # - skip the pair (oldest, second-oldest) to match pandas length[1:] slice
        # - → iterate i in 0..period-3: pair (series[i+1], series[i])
        arc_sum = 0.0
        closes = self._close_series.values
        values = closes.values
        for i in range(self.period - 2):
            v_cur  = (<double>values[closes._get_index(i)]     - price_min) / denom
            v_prev = (<double>values[closes._get_index(i + 1)] - price_min) / denom
            dy = v_cur - v_prev
            arc_sum += (dy * dy + self._inv_period_sq) ** 0.5

        if arc_sum <= 0.0:
            return NAN

        fdi_val = 1.0 + (<double>np.log(arc_sum) + self._log_2) / self._log_2period
        return fdi_val


def fdi(series: TimeSeries, period: int = 30) -> Indicator:
    """
    Fractal Dimension Index (FDI).

    Measures market volatility and trendiness on a scale around 1.5.
    Values < 1.5 → trending; values > 1.5 → high volatility / random walk.

    Based on: TASC March 2007 — Fractal Dimension Index.

    :param series: input TimeSeries (typically close prices)
    :param period: lookback window (default 30)
    :return: Fdi indicator
    """
    return Fdi.wrap(series, period)  # type: ignore


cdef class Wma(Indicator):
    """
    Weighted Moving Average.

    Linear weights: oldest bar gets weight 1, newest gets weight `period`.
    WMA = (x[0]*1 + x[1]*2 + ... + x[n-1]*n) / (n*(n+1)/2)
    where x[0] is oldest, x[n-1] is newest.
    """

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self._denom = <double>(period * (period + 1)) / 2.0
        self._queue = deque([NAN] * period, maxlen=period)
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef int i
        cdef double wsum

        if new_item_started:
            self._queue.append(value)
        else:
            self._queue[-1] = value

        # - not yet warm
        if isnan(self._queue[0]):
            return NAN

        # - weighted sum: queue[i] * (i+1), oldest=weight 1, newest=weight period
        wsum = 0.0
        for i in range(self.period):
            wsum += (i + 1) * self._queue[i]

        return wsum / self._denom


def wma(series: TimeSeries, period: int) -> Indicator:
    """
    Weighted Moving Average (WMA).

    Linear weights give more importance to recent bars.
    Faster to respond than SMA, smoother than EMA for the same period.

    :param series: input TimeSeries
    :param period: lookback window
    :return: Wma indicator
    """
    return Wma.wrap(series, period)  # type: ignore


cdef class Hma(Indicator):
    """
    Hull Moving Average.

    HMA(n) = WMA(2*WMA(n/2) - WMA(n), sqrt(n))

    Nearly eliminates lag while retaining smoothness.
    """

    def __init__(self, str name, TimeSeries series, int period):
        cdef int half_period = period // 2
        cdef int sqrt_period = max(2, int(period ** 0.5))
        self.period = period

        # - internal series fed manually with raw values; both WMAs share it
        self._in_series = TimeSeries("hma_in", series.timeframe, series.max_series_length)
        self._wma_half  = Wma.wrap(self._in_series, half_period)
        self._wma_full  = Wma.wrap(self._in_series, period)

        # - intermediate difference series → final WMA
        self._diff_series = TimeSeries("hma_diff", series.timeframe, series.max_series_length)
        self._wma_sqrt = Wma.wrap(self._diff_series, sqrt_period)

        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double half_val, full_val, diff_val

        # - feed raw value into the shared internal series (cascades to both WMAs)
        (<TimeSeries?>self._in_series)._update(time, value)

        half_val = self._wma_half[0]
        full_val = self._wma_full[0]

        if isnan(half_val) or isnan(full_val):
            (<TimeSeries?>self._diff_series)._update(time, NAN)
            return NAN

        # - de-lagged signal: 2*wma(n/2) - wma(n)
        diff_val = 2.0 * half_val - full_val
        (<TimeSeries?>self._diff_series)._update(time, diff_val)

        return self._wma_sqrt[0]


def hma(series: TimeSeries, period: int) -> Indicator:
    """
    Hull Moving Average (HMA).

    HMA(n) = WMA(2*WMA(n/2) - WMA(n), sqrt(n))

    Minimises lag relative to WMA/EMA of the same period while staying smooth.

    :param series: input TimeSeries
    :param period: lookback window
    :return: Hma indicator
    """
    return Hma.wrap(series, period)  # type: ignore


cdef class Mcginley(Indicator):
    """
    McGinley Dynamic Moving Average.

    Self-adjusting: g = g + (x - g) / (period * (x/g)^4)

    Adapts its speed to market velocity, reducing whipsaws.
    Seeded using EMA(period, init_mean=False) for the first value.
    """

    def __init__(self, str name, TimeSeries series, int period):
        self.period = period
        self._g = 0.0
        self._g_prev = 0.0
        self._initialized = False
        super().__init__(name, series)

    cpdef double calculate(self, long long time, double value, short new_item_started):
        cdef double ratio

        if isnan(value):
            return NAN

        if not self._initialized:
            if self._is_initial_recalculate:
                # - BATCH mode: every bar comes in as new_item_started=True
                # - first True = bar 0 (seed bar); return value directly
                self._g = value
                self._g_prev = value
                self._initialized = True
                return self._g
            else:
                # - STREAMING mode: first bar's call(s) arrive as new_item_started=False
                # - (framework disables first notification); keep seeding until first True
                if new_item_started:
                    # - first True = bar 1 starting after seed bar 0
                    # - commit bar 0's final value as g[t-1] for bar 1 formula
                    self._g_prev = self._g
                    self._initialized = True
                    # - fall through to formula below
                else:
                    # - still on bar 0; update seed value (last write wins on intra-bar)
                    self._g = value
                    self._g_prev = value
                    return self._g

        if new_item_started:
            # - normal new bar: commit previous bar's final g as the base
            self._g_prev = self._g

        # - g[t] = g[t-1] + (x - g[t-1]) / (n * (x/g[t-1])^4)
        # - always computes from _g_prev → intra-bar updates recompute from same base
        ratio = value / self._g_prev
        self._g = self._g_prev + (value - self._g_prev) / (self.period * ratio * ratio * ratio * ratio)

        return self._g


def mcginley(series: TimeSeries, period: int) -> Indicator:
    """
    McGinley Dynamic Moving Average.

    Self-adjusting: g = g + (x - g) / (period * (x/g)^4)

    Adapts speed to market velocity; less prone to whipsaws than EMA.
    Seeded from EMA(period, init_mean=False) for stable initialisation.

    :param series: input TimeSeries
    :param period: lookback period
    :return: Mcginley indicator
    """
    return Mcginley.wrap(series, period)  # type: ignore


# register of smoothing functions
_smoothers = {f.__name__: f for f in [pewma, ema, rma, sma, kama, tema, dema, wma, hma, mcginley]}


def smooth(TimeSeries series, str smoother, *args, **kwargs) -> Indicator:
    """
    Handy utility function to smooth series
    """
    _sfn = _smoothers.get(smoother)
    if _sfn is None:
        raise ValueError(f"Smoother {smoother} not found!")
    return _sfn(series, *args, **kwargs)
