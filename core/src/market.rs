//! What the engine replays beside prices, and the matrices it reads.

use numpy::{Element, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, PyResult};

/// Rows are times, columns instruments. Points into a numpy array the Python `Kernel` keeps alive.
#[derive(Clone, Copy)]
pub struct View<T: 'static = f64> {
    cells: &'static [T],
    columns: usize,
}

impl<T: Element> View<T> {
    pub fn new(array: &PyReadonlyArray2<'_, T>, rows: usize, columns: usize) -> PyResult<Self> {
        if array.shape() != [rows, columns] {
            let shape = array.shape();
            return Err(PyValueError::new_err(format!(
                "a matrix is {shape:?}, not {rows} times x {columns} instruments"
            )));
        }
        let cells = array.as_slice().map_err(|_| PyValueError::new_err("matrix must be C-contiguous"))?;
        // the kernel holds the array for as long as it lives
        let cells = unsafe { std::slice::from_raw_parts(cells.as_ptr(), cells.len()) };
        Ok(View { cells, columns })
    }

    pub fn row(&self, k: usize) -> &[T] {
        &self.cells[k * self.columns..][..self.columns]
    }
}

/// What the strategy reads: a matrix with a row per decision, and the cells that show the row of the last one. In bytes,
/// as the engine only copies them.
pub struct Signal {
    pub rows: View<u8>,
    pub now: &'static mut [u8],
}

/// Cost of taking liquidity in bps: `spread + impact * sqrt(notional)`.
pub struct Costs {
    pub spread: Known,
    pub impact: Known,
}

impl Costs {
    pub fn of_taking(&self, now: i64, i: usize, notional: f64) -> f64 {
        self.spread.at(now, i) + self.impact.at(now, i) * notional.sqrt()
    }
}

/// A matrix whose rows hold from their time on.
pub struct Known {
    pub since: &'static [i64],
    pub cells: View,
}

impl Known {
    /// The last value known, NaN before the first.
    fn at(&self, now: i64, i: usize) -> f64 {
        match self.since.partition_point(|&since| since <= now) {
            0 => f64::NAN,
            rows => self.cells.row(rows - 1)[i],
        }
    }
}

/// Something that happens to one instrument at a time: a funding rate, a dividend, a settlement.
#[derive(Default)]
pub struct Dated {
    time: Vec<i64>,
    instrument: Vec<i64>,
    value: Vec<f64>,
    next: usize,
}

/// All that is known to happen from the start.
pub struct Agenda {
    pub cashflows: Dated,
    pub settlements: Dated,
    pub decisions: Vec<i64>,
}

impl Dated {
    /// `n`: how many instruments there are.
    pub fn new(time: Vec<i64>, instrument: Vec<i64>, value: Vec<f64>, n: usize) -> Result<Self, &'static str> {
        if time.len() != instrument.len() || time.len() != value.len() {
            return Err("the columns of the cash flows or settlements differ in length");
        }
        if !time.is_sorted() {
            return Err("the cash flows or settlements are not in order of time");
        }
        if instrument.iter().any(|&i| i < 0 || i as usize >= n) {
            return Err("a cash flow or settlement is of an instrument the market does not have");
        }
        Ok(Dated { time, instrument, value, next: 0 })
    }

    pub fn time(&self) -> Option<i64> {
        self.time.get(self.next).copied()
    }

    /// The next instrument and value.
    pub fn take(&mut self) -> (usize, f64) {
        let k = self.next;
        self.next += 1;
        (self.instrument[k] as usize, self.value[k])
    }
}
