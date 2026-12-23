//! What each account is worth at the venue and what its positions and orders require. Kept up to date by the instrument
//! that moved, so a price or an order costs the same however many are held.

use crate::bits::Bits;
use crate::book::Book;
use crate::engine::Prices;
use crate::instrument::Instrument;
use crate::order::{Kind, Order, Refusal};
use crate::venue::Venue;

/// Lets an account use all of its leverage in spite of rounding.
const ROOM: f64 = 1.0 + 1e-9;

pub struct Margin {
    /// The account that holds each instrument.
    account: Vec<usize>,
    /// Per account, how many times its equity its positions and orders may be; infinite for no limit.
    leverage: Vec<f64>,
    /// Some instrument has margin tiers.
    pub tiered: bool,
    /// Instruments with a position or orders at the venue.
    active: Bits,
    /// Prices moved since the active instruments were valued.
    stale: bool,
    /// Per instrument: signed cash of trades, funding and fees, and the last price.
    cash: Vec<f64>,
    mark: Vec<f64>,
    values: Vec<Value>,
    /// Sums of the values per account.
    sums: Vec<Value>,
    /// Fills of the venue already counted.
    counted: usize,
}

#[derive(Clone, Copy, Default)]
struct Value {
    /// What was made or lost.
    gained: f64,
    /// Margin that must be kept.
    required: f64,
    /// Notional of the position once the worse side of the orders has traded. Only for accounts with a leverage.
    exposed: f64,
}

impl Margin {
    pub fn new(venue: &Venue, account: Vec<usize>, leverage: Vec<f64>) -> Self {
        let n = account.len();
        Margin {
            sums: vec![Value::default(); leverage.len()],
            tiered: venue.specs.iter().any(|spec| !spec.tiers.is_empty()),
            account,
            leverage,
            active: Bits::new(n),
            stale: false,
            cash: vec![0.0; n],
            mark: vec![f64::NAN; n],
            values: vec![Value::default(); n],
            counted: 0,
        }
    }

    /// `cash` is what the instruments made before, `marks` their last prices.
    pub fn resume(&mut self, venue: &Venue, cash: Vec<f64>, marks: &[f64]) {
        self.cash = cash;
        self.mark.copy_from_slice(marks);
        self.counted = venue.fills.len();
        (0..self.cash.len()).for_each(|i| self.refresh(venue, i));
    }

    pub fn cash(&self) -> &[f64] {
        &self.cash
    }

    /// Prices of bars moved. They are only looked at when someone asks.
    pub fn all_moved(&mut self) {
        self.stale = true;
    }

    pub fn moved(&mut self, venue: &Venue, prices: &mut Prices, shown: &[f64], i: usize) {
        self.count(venue, prices, shown);
        self.reprice(venue, prices, shown, i);
    }

    /// Whether the venue has fills that are not counted yet.
    pub fn is_behind(&self, venue: &Venue) -> bool {
        self.counted < venue.fills.len()
    }

    /// Everything as of now. `shown`: the marks to use where a bar has no price.
    pub fn update(&mut self, venue: &Venue, prices: &mut Prices, shown: &[f64]) {
        self.count(venue, prices, shown);
        if std::mem::take(&mut self.stale) {
            let mut from = 0;
            while let Some(i) = self.active.next(from) {
                self.reprice(venue, prices, shown, i);
                from = i + 1;
            }
        }
    }

    /// New fills. While prices are stale only the cash: everything active is valued again before anyone looks.
    fn count(&mut self, venue: &Venue, prices: &mut Prices, shown: &[f64]) {
        for fill in &venue.fills[self.counted..] {
            let i = fill.instrument;
            self.cash[i] += fill.fee - fill.qty * venue.specs[i].worth(fill.price);
            self.mark[i] = fill.price;
            if self.stale {
                self.active.set(i, true);
            } else {
                self.reprice(venue, prices, shown, i);
            }
        }
        self.counted = venue.fills.len();
    }

    /// After the orders of `i` changed.
    pub fn reordered(&mut self, venue: &Venue, prices: &mut Prices, shown: &[f64], i: usize) {
        self.count(venue, prices, shown);
        if self.leverage[self.account[i]].is_finite() {
            self.refresh(venue, i);
        } else {
            self.active.set(i, self.stale || venue.is_active(i));
        }
    }

    pub fn pay(&mut self, venue: &Venue, i: usize, amount: f64) {
        self.cash[i] += amount;
        self.refresh(venue, i);
    }

    /// Without a price the last one stays.
    fn reprice(&mut self, venue: &Venue, prices: &mut Prices, shown: &[f64], i: usize) {
        let price = prices.mark(i, &venue.specs[i], shown);
        self.mark[i] = if price.is_nan() { self.mark[i] } else { price };
        self.refresh(venue, i);
    }

    fn refresh(&mut self, venue: &Venue, i: usize) {
        let (spec, qty, account) = (&venue.specs[i], venue.position[i], self.account[i]);
        let mut value = Value { gained: self.cash[i], ..Value::default() };
        if qty != 0.0 {
            value.gained += qty * spec.worth(self.mark[i]);
            value.required = spec.maintenance(qty, self.mark[i]);
        }
        if self.leverage[account].is_finite() {
            value.exposed = self.exposed(venue, i, None);
        }
        self.active.set(i, venue.is_active(i));
        let (sum, old) = (&mut self.sums[account], std::mem::replace(&mut self.values[i], value));
        sum.gained += value.gained - old.gained;
        sum.required += value.required - old.required;
        sum.exposed += value.exposed - old.exposed;
    }

    fn exposed(&self, venue: &Venue, i: usize, more: Option<&Order>) -> f64 {
        let (mut most, mut least) = (venue.position[i], venue.position[i]);
        for order in venue.orders[i].iter().chain(more) {
            if order.kind == Kind::Market {
                (most, least) = (most + order.qty, least + order.qty);
            } else if !order.reduce_only {
                (most, least) = (most + order.qty.max(0.0), least + order.qty.min(0.0));
            }
        }
        match most.abs().max(least.abs()) {
            0.0 => 0.0,
            size => venue.specs[i].notional(size, self.mark[i]),
        }
    }

    /// What the positions we know of keep from being moved out, at the prices we see.
    pub fn used(&self, book: &Book, specs: &[Instrument], account: usize) -> f64 {
        let (mut required, mut size) = (0.0, 0.0);
        for (i, spec) in specs.iter().enumerate() {
            if self.account[i] == account && book.qty[i] != 0.0 {
                required += spec.maintenance(book.qty[i], book.mark[i]);
                size += spec.notional(book.qty[i], book.mark[i]);
            }
        }
        f64::max(required, size / self.leverage[account])
    }

    pub fn equity(&self, account: usize, deposits: &[f64]) -> f64 {
        deposits[account] + self.sums[account].gained
    }

    /// Why the account may not send this order that opens something, if it may not.
    pub fn objection(
        &mut self,
        venue: &Venue,
        prices: &mut Prices,
        shown: &[f64],
        deposits: &[f64],
        (i, order): (usize, &Order),
    ) -> Option<Refusal> {
        self.update(venue, prices, shown);
        let account = self.account[i];
        let (equity, leverage) = (self.equity(account, deposits), self.leverage[account]);
        if equity <= 0.0 {
            return Some(Refusal::NoEquity);
        }
        if leverage.is_infinite() {
            return None;
        }
        self.reprice(venue, prices, shown, i);
        if self.mark[i].is_nan() {
            self.mark[i] = order.price;
        }
        let others = self.sums[account].exposed - self.values[i].exposed;
        let beyond = others + self.exposed(venue, i, Some(order)) > leverage * equity * ROOM;
        beyond.then_some(Refusal::BeyondLeverage)
    }

    /// Whether the account's equity no longer covers what its positions require.
    pub fn is_short(&self, account: usize, deposits: &[f64]) -> bool {
        let required = self.sums[account].required;
        required > 0.0 && self.equity(account, deposits) < required
    }

    /// The first instrument from `from` on where the account has a position or orders, and its last price.
    pub fn next_active(&self, account: usize, mut from: usize) -> Option<(usize, f64)> {
        while let Some(i) = self.active.next(from) {
            if self.account[i] == account {
                return Some((i, self.mark[i]));
            }
            from = i + 1;
        }
        None
    }

    /// An account without positions and orders needs exactly nothing, which sums of floats may miss.
    pub fn release(&mut self, account: usize) {
        (self.sums[account].required, self.sums[account].exposed) = (0.0, 0.0);
    }
}
