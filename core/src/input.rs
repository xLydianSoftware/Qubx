//! What Python hands over, as the engine reads it: numpy's own memory, without a copy.

use numpy::{Element, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::bars::{Bars, Candles};
use crate::delay::{Delays, Profile};
use crate::engine::Prices;
use crate::events::Events;
use crate::limits::{Bucket, Limit};
use crate::market::{Costs, Dated, Known, Signal, View};
use crate::queue::Queue;
use crate::rows::{Rows, Stream};
use crate::ticks::Ticks;

type Matrix<'py> = PyReadonlyArray2<'py, f64>;
type Column<'py, T> = PyReadonlyArray1<'py, T>;
pub type Times<'py> = Column<'py, i64>;

/// The cells of an array that `Kernel` keeps alive.
fn cells<T: Element>(array: &Column<'_, T>) -> PyResult<&'static [T]> {
    let cells = array.as_slice().map_err(|_| PyValueError::new_err("a column must be contiguous"))?;
    Ok(unsafe { std::slice::from_raw_parts(cells.as_ptr(), cells.len()) })
}

/// `(start, end, open, high, low, close)`.
type BarColumns<'py> = (Times<'py>, Times<'py>, Matrix<'py>, Matrix<'py>, Matrix<'py>, Matrix<'py>);
/// `(since, bps)` of the spread and of the impact.
type CostColumns<'py> = Option<((Times<'py>, Matrix<'py>), (Times<'py>, Matrix<'py>))>;

fn known((since, bps): (Times, Matrix), n: usize) -> PyResult<Known> {
    let since = cells(&since)?;
    if !since.is_sorted() {
        return Err(PyValueError::new_err("the times of spread or impact do not rise"));
    }
    Ok(Known { since, cells: View::new(&bps, since.len(), n)? })
}

pub fn bars(columns: BarColumns, costs: CostColumns, n: usize, instant: bool) -> PyResult<Prices> {
    let (start, end, open, high, low, close) = columns;
    let costs = match costs {
        Some((spread, impact)) => Some(Costs { spread: known(spread, n)?, impact: known(impact, n)? }),
        None => None,
    };
    let rows = end.len();
    if start.len() != rows {
        return Err(PyValueError::new_err("bars need as many starts as ends"));
    }
    let candles = Candles {
        start: cells(&start)?,
        end: cells(&end)?,
        open: View::new(&open, rows, n)?,
        high: View::new(&high, rows, n)?,
        low: View::new(&low, rows, n)?,
        close: View::new(&close, rows, n)?,
    };
    Ok(Prices::Bars(Bars::new(candles, costs, instant)))
}

/// `(time, seen, by_seen, instrument, kind, side, price, size)`.
pub type EventColumns<'py> = (
    Times<'py>,
    Times<'py>,
    Option<Times<'py>>,
    Column<'py, i32>,
    Column<'py, i8>,
    Column<'py, i8>,
    Column<'py, f64>,
    Column<'py, f64>,
);

pub fn events(columns: &EventColumns) -> PyResult<Events> {
    let (time, seen, by_seen, instrument, kind, side, price, size) = columns;
    Ok(Events {
        time: cells(time)?,
        seen: cells(seen)?,
        by_seen: by_seen.as_ref().map(cells).transpose()?,
        instrument: cells(instrument)?,
        kind: cells(kind)?,
        side: cells(side)?,
        price: cells(price)?,
        size: cells(size)?,
    })
}

pub fn ticks(chunks: Vec<EventColumns>, power: Option<f64>, wakes: Vec<u32>) -> PyResult<Prices> {
    let chunks = chunks.iter().map(events).collect::<PyResult<_>>()?;
    let queue = power.map_or(Queue::RiskAverse, Queue::Probable);
    let ticks = Ticks::new(chunks, queue, wakes).map_err(PyValueError::new_err)?;
    Ok(Prices::Ticks(Box::new(ticks)))
}

/// `(time, instrument, wakes)` of each stream.
type RowColumns<'py> = Vec<(Times<'py>, Times<'py>, Vec<bool>)>;

pub fn rows(streams: RowColumns) -> PyResult<Rows> {
    let read = |(time, instrument, wakes): &(Times, Times, Vec<bool>)| {
        Ok(Stream { time: cells(time)?, instrument: cells(instrument)?, wakes: wakes.clone() })
    };
    Rows::new(streams.iter().map(read).collect::<PyResult<_>>()?).map_err(PyValueError::new_err)
}

pub fn signals(columns: &Bound<PyAny>, decisions: usize) -> PyResult<Vec<Signal>> {
    let read = |(rows, mut now): (PyReadonlyArray2<u8>, PyReadwriteArray1<u8>)| {
        let now = now.as_slice_mut().map_err(|_| PyValueError::new_err("a column must be contiguous"))?;
        let rows = View::new(&rows, decisions, now.len())?;
        Ok(Signal { rows, now: unsafe { std::slice::from_raw_parts_mut(now.as_mut_ptr(), now.len()) } })
    };
    columns.extract::<Vec<_>>()?.into_iter().map(read).collect()
}

/// `(time, instrument, value)`.
pub type DatedColumns<'py> = (Times<'py>, Times<'py>, Column<'py, f64>);

pub fn dated((time, instrument, value): DatedColumns, n: usize) -> PyResult<Dated> {
    Dated::new(time.to_vec()?, instrument.to_vec()?, value.to_vec()?, n).map_err(PyValueError::new_err)
}

/// How many messages at once and the time until one more, of orders and of quotes, and how many quotes make a message.
pub type LimitColumns = ((i64, i64), Option<((i64, i64), usize)>);

pub fn limited((orders, quotes): LimitColumns) -> Limit {
    Limit { orders: Bucket::new(orders), quotes: quotes.map(|(rate, batch)| (Bucket::new(rate), batch)) }
}

/// Which profile each instrument has, and the profiles as `(since, delay)`.
pub type WayColumns<'py> = (Vec<usize>, Vec<(Times<'py>, Times<'py>)>);

pub fn way((profile, profiles): WayColumns) -> PyResult<Delays> {
    let read = |(since, delay): (Times, Times)| Ok(Profile { since: since.to_vec()?, delay: delay.to_vec()?, now: 0 });
    Ok(Delays::new(profile, profiles.into_iter().map(read).collect::<PyResult<_>>()?))
}

pub fn at_once(n: usize) -> Delays {
    Delays::new(vec![0; n], vec![Profile { since: vec![0], delay: vec![0], now: 0 }])
}
