//! What the engine needs to know about an instrument, read from the fields of `qx.Instrument`.

use pyo3::FromPyObject;

use crate::tick::Tick;

#[derive(Clone, Debug, FromPyObject)]
pub struct Instrument {
    pub tick: Tick,
    /// A price, and the coarser tick that applies from it on.
    pub tick_from: Option<(f64, Tick)>,
    pub lot: f64,
    pub min_notional: f64,
    /// Value of one unit of quantity at price 1 (contract size).
    pub multiplier: f64,
    /// Coin-settled contracts quoted in dollars: worth `-multiplier / price` in the account's coin.
    pub inverse: bool,
    pub taker: f64,
    pub maker: f64,
    /// Fee for settling at expiry.
    pub delivery: f64,
    /// Fees are a share of the contract's size in coin, but at most this share of its price: coin-settled options.
    pub fee_cap: Option<f64>,
    /// Margin to keep: from each size of the position on, in the account's currency, this share of what is above it.
    pub tiers: Vec<(f64, f64)>,
    /// Fee for being liquidated.
    pub liquidation: f64,
    /// Trades in sessions, which open with an auction; otherwise a minute without trades is only quiet.
    pub auctions: bool,
}

const GRID_TOLERANCE: f64 = 1e-9;

impl Instrument {
    /// Toward zero, so an order never exceeds what was asked for.
    pub fn round_qty(&self, qty: f64) -> f64 {
        let lots = qty.abs() / self.lot;
        (lots + GRID_TOLERANCE * lots.max(1.0)).floor() * self.lot * qty.signum()
    }

    /// Away from the market: a buy limit down, a sell limit up.
    pub fn round_price(&self, price: f64, down: bool) -> f64 {
        match self.tick_from {
            Some((from, coarse)) if price >= from => coarse.round(price, down),
            _ => self.tick.round(price, down),
        }
    }

    pub fn fee(&self, qty: f64, price: f64, rate: f64) -> f64 {
        let notional = self.notional(qty, price);
        match self.fee_cap {
            Some(cap) => (rate * qty.abs() * self.multiplier).min(cap * notional),
            None => rate * notional,
        }
    }

    /// The margin a position must keep.
    pub fn maintenance(&self, qty: f64, price: f64) -> f64 {
        let size = self.notional(qty, price);
        let ends = self.tiers.iter().skip(1).map(|tier| tier.0).chain([f64::INFINITY]);
        self.tiers.iter().zip(ends).map(|(&(from, rate), end)| rate * (size.min(end) - from).max(0.0)).sum()
    }

    /// Less than half a lot is the rounding error of a position or order that is gone.
    pub fn settle_dust(&self, qty: f64) -> f64 {
        if qty.abs() < 0.5 * self.lot {
            0.0
        } else {
            qty
        }
    }

    /// Value of one unit in the account's currency. A trade's P&L is the change of `qty * worth(price)`.
    pub fn worth(&self, price: f64) -> f64 {
        if self.inverse {
            -self.multiplier / price
        } else {
            self.multiplier * price
        }
    }

    /// Size of a trade in the account's currency.
    pub fn notional(&self, qty: f64, price: f64) -> f64 {
        (qty * self.worth(price)).abs()
    }
}
