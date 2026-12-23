//! The grid of prices.

use pyo3::prelude::*;

const TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
pub struct Tick {
    size: f64,
    /// Ticks in one unit of price, when that is a whole number.
    per_unit: Option<f64>,
}

impl Tick {
    pub fn new(size: f64) -> Self {
        let per_unit = (1.0 / size).round();
        Tick { size, per_unit: ((per_unit * size - 1.0).abs() < TOLERANCE).then_some(per_unit) }
    }

    pub fn half(self) -> f64 {
        0.5 * self.size
    }

    /// The nearest number of ticks.
    pub fn count(self, price: f64) -> i64 {
        let ticks = self.per_unit.map_or_else(|| price / self.size, |n| price * n);
        (ticks + 0.5f64.copysign(ticks)) as i64
    }

    /// The price of so many ticks, as the same float that parsing its decimals gives.
    pub fn price(self, ticks: f64) -> f64 {
        self.per_unit.map_or_else(|| ticks * self.size, |n| ticks / n)
    }

    /// Away from the market: a buy limit down, a sell limit up.
    pub fn round(self, price: f64, down: bool) -> f64 {
        let (ticks, near) = (price / self.size, self.count(price) as f64);
        let on_grid = (ticks - near).abs() <= TOLERANCE * ticks.abs().max(1.0);
        self.price(match (on_grid, down) {
            (true, _) => near,
            (false, true) => ticks.floor(),
            (false, false) => ticks.ceil(),
        })
    }
}

impl<'py> FromPyObject<'py> for Tick {
    fn extract_bound(size: &Bound<'py, PyAny>) -> PyResult<Self> {
        size.extract().map(Tick::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_are_the_floats_their_decimals_parse_to() {
        assert_eq!(Tick::new(0.0005).round(0.0345, true), 0.0345);
        assert_eq!(Tick::new(0.01).round(100.019, true), 100.01);
        assert_eq!(Tick::new(0.01).round(100.011, false), 100.02);
        assert_eq!(Tick::new(2.5).round(101.0, false), 102.5);
        assert_eq!(Tick::new(0.01).price(Tick::new(0.01).count(0.29) as f64), 0.29);
    }
}
