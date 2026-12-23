//! The engine behind `qx`: numba calls `qx_advance`, Python builds a `Kernel` and reads its arrays.

mod bars;
mod bits;
mod book;
mod delay;
mod depth;
mod desk;
mod engine;
mod events;
mod input;
mod instrument;
mod limits;
mod margin;
mod market;
mod memory;
mod numpy_memory;
mod order;
mod protection;
mod queue;
mod quoted;
mod report;
mod rows;
mod tick;
mod ticks;
mod transit;
mod venue;

use std::panic::AssertUnwindSafe;

use numpy::{Element, PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyTuple};

use book::Book;
use engine::{Engine, Settings, Transfers};
use input::{at_once, dated, limited, ticks, way, DatedColumns, LimitColumns, Times, WayColumns};
use instrument::Instrument;
use limits::Limits;
use market::{Agenda, Dated};
use order::{code, made, news, Kind, Order, REFUSALS};
use protection::{Guard, Protection};
use venue::Venue;

#[global_allocator]
static MEMORY: memory::Memory = memory::Memory;

#[pyclass]
struct Kernel {
    engine: Box<Engine>,
    /// The numpy arrays the engine points into.
    _inputs: Py<PyTuple>,
    _fed: Option<Py<PyTuple>>,
}

/// A numpy array over engine memory; it keeps the kernel alive.
fn expose<'py, T: Element>(owner: &Bound<'py, Kernel>, cells: &[T]) -> Bound<'py, PyArray1<T>> {
    let view = unsafe { numpy::ndarray::ArrayView1::from_shape_ptr(cells.len(), cells.as_ptr()) };
    unsafe { PyArray1::borrow_from_array(&view, owner.clone().into_any()) }
}

macro_rules! arrays {
    ($owner:expr, $from:expr, $($field:ident),+) => {{
        let out = PyDict::new($owner.py());
        $(out.set_item(stringify!($field), expose($owner, &$from.$field))?;)+
        Ok(out)
    }};
}

/// One numpy column per field of a list of records.
macro_rules! columns {
    ($py:expr, $from:expr, $($field:ident),+) => {{
        let out = PyDict::new($py);
        $(out.set_item(stringify!($field), PyArray1::from_iter($py, $from.map(|r| r.$field)))?;)+
        Ok(out)
    }};
}

#[pymethods]
impl Kernel {
    /// On bars it takes `bars` and `costs`, on events `events`, `queue` and `wakes`. What is left out does not happen.
    #[new]
    #[pyo3(signature = (*, instruments, capital, start, stop, bars = None, costs = None, instant = false,
        events = None, queue = None, wakes = None, accounts = None, converter = None, rows = None, cashflows = None,
        settlements = None, decisions = None, signals = None, report_at = None, latency = None, leverage = None,
        limits = None, protection = None, transfers = (0, 0.0, 0.0), notify_fills = false, notify_orders = false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        instruments: Vec<Instrument>,
        capital: Vec<f64>,
        start: i64,
        stop: i64,
        bars: Option<Bound<'_, PyAny>>,
        costs: Option<Bound<'_, PyAny>>,
        instant: bool,
        events: Option<Bound<'_, PyAny>>,
        queue: Option<f64>,
        wakes: Option<Vec<u32>>,
        accounts: Option<Vec<usize>>,
        converter: Option<Vec<Option<usize>>>,
        rows: Option<Bound<'_, PyAny>>,
        cashflows: Option<DatedColumns>,
        settlements: Option<DatedColumns>,
        decisions: Option<Times>,
        signals: Option<Bound<'_, PyAny>>,
        report_at: Option<Times>,
        latency: Option<(WayColumns, WayColumns)>,
        leverage: Option<Vec<f64>>,
        limits: Option<Vec<Option<LimitColumns>>>,
        protection: Option<Vec<Option<(f64, i64, i64)>>>,
        transfers: (i64, f64, f64),
        notify_fills: bool,
        notify_orders: bool,
    ) -> PyResult<Self> {
        let (n, several) = (instruments.len(), capital.len());
        let source = match (&bars, &events) {
            (Some(bars), None) => {
                let costs = costs.as_ref().map(|costs| costs.extract()).transpose()?;
                input::bars(bars.extract()?, costs, n, instant)?
            }
            (None, Some(events)) => ticks(events.extract()?, queue, wakes.unwrap_or_else(|| vec![0; n]))?,
            _ => return Err(PyValueError::new_err("orders are matched on bars or on events")),
        };
        let accounts = accounts.unwrap_or_else(|| vec![0; n]);
        let times = |times: Option<Times>| times.map_or(Ok(Vec::new()), |times| times.to_vec());
        let decisions = times(decisions)?;
        let flows = |columns: Option<DatedColumns>| columns.map_or(Ok(Dated::default()), |columns| dated(columns, n));
        let (cashflows, settlements) = (flows(cashflows)?, flows(settlements)?);
        let (there, back) = match latency {
            Some((there, back)) => (way(there)?, way(back)?),
            None => (at_once(n), at_once(n)),
        };
        let (delay, rate, flat) = transfers;
        let limits =
            limits.map_or(vec![None; several], |all| all.into_iter().map(|limit| limit.map(limited)).collect());
        let rule = |(quantity, within, frozen)| Protection { quantity, within, frozen };
        let rules = protection.map_or(vec![None; several], |all| all.into_iter().map(|p| p.map(rule)).collect());
        let guard = Guard::new(accounts.clone(), rules);
        let read = signals.as_ref().map_or(Ok(Vec::new()), |signals| input::signals(signals, decisions.len()))?;
        let engine = Engine::new(
            Venue::new(instruments, guard, back),
            Book::new(accounts.clone(), &capital, converter.unwrap_or_else(|| vec![None; several])),
            source,
            input::rows(rows.as_ref().map_or(Ok(Vec::new()), |rows| rows.extract())?)?,
            Agenda { cashflows, settlements, decisions },
            read,
            times(report_at)?,
            there,
            Settings {
                leverage: leverage.unwrap_or_else(|| vec![f64::INFINITY; several]),
                limits: Limits::new(accounts, limits),
                notify_fills,
                notify_orders,
                start,
                stop,
                transfers: Transfers { delay, rate, flat },
            },
        );
        let inputs = PyTuple::new(py, [bars, costs, events, rows, signals])?;
        Ok(Kernel { engine: Box::new(engine), _inputs: inputs.unbind(), _fed: None })
    }

    fn next_bar(&mut self) {
        self.engine.next_bar();
    }

    fn feed(&mut self, columns: Bound<'_, PyTuple>) -> PyResult<()> {
        self.engine.feed(input::events(&columns.extract()?)?).map_err(PyValueError::new_err)?;
        self._fed = Some(columns.unbind());
        Ok(())
    }

    fn decide_at(&mut self, time: i64, late: Vec<bool>) -> PyResult<()> {
        if late.len() != self.engine.venue.specs.len() {
            return Err(PyValueError::new_err("`late` has a value for each instrument"));
        }
        self.engine.decide_at(time, late);
        Ok(())
    }

    fn pay(&mut self, cashflows: DatedColumns) -> PyResult<()> {
        let n = self.engine.venue.specs.len();
        self.engine.pay(dated(cashflows, n)?);
        Ok(())
    }

    fn settle(&mut self, settlements: DatedColumns) -> PyResult<()> {
        let n = self.engine.venue.specs.len();
        self.engine.settle(dated(settlements, n)?);
        Ok(())
    }

    fn run_until(&mut self, stop: i64) {
        self.engine.run_until(stop);
    }

    /// All that is held, for `resume` of a kernel that goes on later, perhaps in another process.
    fn kept<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut bytes = Vec::new();
        ciborium::into_writer(&self.engine.kept(), &mut bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn resume(&mut self, kept: &[u8]) -> PyResult<()> {
        let kept = ciborium::from_reader(kept).map_err(|e| PyValueError::new_err(format!("cannot read it: {e}")))?;
        self.engine.resume(kept).map_err(PyValueError::new_err)
    }

    /// Address for `qx_advance`.
    #[getter]
    fn address(&mut self) -> usize {
        &mut *self.engine as *mut Engine as usize
    }

    #[getter]
    fn book<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let kernel = slf.borrow();
        arrays!(
            slf,
            kernel.engine.book,
            qty,
            avg_price,
            mark,
            bid,
            ask,
            bid_size,
            ask_size,
            opened,
            resting,
            funding,
            fees,
            equity,
            deposits,
            arriving,
            worth,
            orders_left,
            quotes_left
        )
    }

    /// Per instrument, the cash that trading paid and received.
    #[getter]
    fn traded(&self) -> Vec<f64> {
        self.engine.book.traded.clone()
    }

    /// Orders that rest at the venue: (instrument, id, price, what is left of it, whether it is a stop).
    #[getter]
    fn resting(&self) -> Vec<(usize, i64, f64, f64, bool)> {
        let of = |i: usize, o: &Order| (i, o.id, o.price, o.qty, matches!(o.kind, Kind::Stop));
        let orders = self.engine.venue.orders.iter().enumerate();
        orders.flat_map(|(i, its)| its.iter().filter(|o| o.qty != 0.0).map(move |o| of(i, o))).collect()
    }

    #[getter]
    fn desk<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let kernel = slf.borrow();
        arrays!(
            slf,
            kernel.engine.desk,
            count,
            next_id,
            code,
            instrument,
            qty,
            price,
            tag,
            now,
            fill_ref,
            fill_num,
            order_ref,
            data_ref,
            data_num
        )
    }

    /// Flat by report time and instrument, or account.
    #[getter]
    fn report<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let kernel = slf.borrow();
        arrays!(
            slf,
            kernel.engine.report,
            at,
            qty,
            mark,
            notional,
            price,
            slippage,
            funding,
            fees,
            owned,
            rate,
            transfers
        )
    }

    /// But for the first `since`, as a run that goes on for months looks at the new ones only.
    #[pyo3(signature = (since = 0))]
    fn fills<'py>(&self, py: Python<'py>, since: usize) -> PyResult<Bound<'py, PyDict>> {
        columns!(
            py,
            self.engine.venue.fills.iter().skip(since),
            time,
            instrument,
            qty,
            price,
            notional,
            fee,
            slippage,
            tag,
            order,
            maker,
            row,
            held,
            made
        )
    }

    #[pyo3(signature = (since = 0))]
    fn refused<'py>(&self, py: Python<'py>, since: usize) -> PyResult<Bound<'py, PyDict>> {
        columns!(py, self.engine.venue.refused.iter().skip(since), time, instrument, qty, price, tag, why)
    }
}

/// Runs to the strategy's next event. Called from numba, so it takes the address and never touches Python.
///
/// # Safety
/// `engine` must be the address of a live `Kernel`'s engine, used by one thread.
#[no_mangle]
pub unsafe extern "C" fn qx_advance(engine: *mut Engine) -> i64 {
    let engine = &mut *engine;
    contained(|| engine.advance())
}

/// What the book shows on one side of an instrument down to a price. NaN without an engine, as live.
///
/// # Safety
/// `engine` must be null or as for `qx_advance`.
#[no_mangle]
pub unsafe extern "C" fn qx_depth(engine: *const Engine, instrument: i64, side: i64, price: f64) -> f64 {
    engine.as_ref().map_or(f64::NAN, |engine| engine.depth(instrument as usize, side as i8, price))
}

/// A panic must not cross into Python, where it would end the process.
fn contained(run: impl FnOnce() -> i64) -> i64 {
    std::panic::catch_unwind(AssertUnwindSafe(run)).unwrap_or(engine::FAILED)
}

/// Of `qx_advance` and `qx_depth`.
#[pyfunction]
fn addresses() -> (usize, usize) {
    (qx_advance as *const () as usize, qx_depth as *const () as usize)
}

/// Big arrays that take more than `limit` bytes together become files here; None: half of what there is.
#[pyfunction]
#[pyo3(signature = (folder, limit))]
fn files_in(folder: std::path::PathBuf, limit: Option<usize>) {
    memory::use_files(folder, limit);
}

/// Hands freed memory back to the kernel. Until then the process stays as large as its largest moment.
#[pyfunction]
fn give_back() {
    memory::give_back();
}

/// How many big arrays are files, and how many bytes all of them take.
#[pyfunction]
fn big_arrays() -> (usize, usize) {
    memory::state()
}

/// The most bytes that big arrays took since the last call.
#[pyfunction]
fn most_in_arrays() -> usize {
    memory::most()
}

/// Bytes that big arrays can still take before the next one is a file.
#[pyfunction]
fn room_for_arrays() -> usize {
    memory::room()
}

#[pymodule]
fn _kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Kernel>()?;
    for &(name, number) in [code::ALL, news::ALL, made::ALL].into_iter().flatten() {
        m.add(name, number)?;
    }
    m.add("REFUSALS", REFUSALS.iter().copied().into_py_dict(m.py())?)?;
    m.add_function(wrap_pyfunction!(give_back, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_memory::numpy_memory, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_memory::use_memory, m)?)?;
    m.add_function(wrap_pyfunction!(big_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(most_in_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(room_for_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(files_in, m)?)?;
    m.add_function(wrap_pyfunction!(addresses, m)?)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_panic_becomes_a_code() {
        assert_eq!(super::contained(|| 3), 3);
        assert_eq!(super::contained(|| panic!("on purpose")), super::engine::FAILED);
    }
}
