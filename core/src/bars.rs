//! Matching on bars. A bar is walked open, low, high, close when it rose and open, high, low, close when it fell.
//! There is no quote: an order that takes fills at the next open, or at the last price when `instant`. The order of the
//! low and the high says how the bar ends. So whatever is decided inside a bar, a cancel too, reaches the venue at its
//! close, and the marks show neither before.

use crate::market::{Costs, View};
use crate::order::{Kind, Order, Refusal};
use crate::venue::Venue;

/// Bars `(start, end]` with the four prices; NaN where an instrument did not trade.
pub struct Candles {
    pub start: &'static [i64],
    pub end: &'static [i64],
    pub open: View,
    pub high: View,
    pub low: View,
    pub close: View,
}

pub struct Bars {
    candles: Candles,
    costs: Option<Costs>,
    /// Orders that take fill at the last price.
    instant: bool,
    /// The next price to walk to: its row and step.
    row: usize,
    step: usize,
    /// The next instrument of a step that a fill interrupted.
    from: usize,
    /// The marks do not show the last step yet.
    unseen: bool,
}

const OPEN: usize = 0;
const CLOSE: usize = 3;

impl Bars {
    pub fn new(candles: Candles, costs: Option<Costs>, instant: bool) -> Self {
        Bars { candles, costs, instant, row: 0, step: OPEN, from: 0, unseen: false }
    }

    /// Goes on with the last row, whatever was met before.
    pub fn meet_last(&mut self) {
        self.row = self.candles.end.len() - 1;
    }

    /// Time of the next price, and whether it opens a bar.
    pub fn next(&self) -> Option<(i64, bool)> {
        let end = *self.candles.end.get(self.row)?;
        let start = self.candles.start[self.row];
        let time = if self.step == CLOSE { end } else { start + (end - start) / 3 * self.step as i64 };
        Some((time, self.step == OPEN))
    }

    /// Whether the last bar ended and the next has not begun.
    pub fn is_closed(&self) -> bool {
        self.step == OPEN && self.from == 0
    }

    /// Whether a command that arrives now and was decided then would meet a part of the bar only: the path is made up, so
    /// a part of it says more than anybody knew.
    pub fn hides(&self, decided: i64) -> bool {
        self.step > OPEN + 1 || self.step != OPEN && decided > self.candles.start[self.row]
    }

    /// Whether a fill interrupted the step to the next price.
    pub fn interrupted(&self) -> bool {
        self.from > 0
    }

    /// Trades at the next price, instrument by instrument. Orders that act at once also act on the instruments still to
    /// come, so a fill interrupts the step.
    pub fn advance(&mut self, venue: &mut Venue, marks: &mut [f64]) {
        let (row, step) = (self.row, self.step);
        while let Some(i) = venue.busy.next(self.from) {
            let price = self.price(row, step, i);
            if !price.is_nan() {
                self.match_orders(venue, i, price, step);
            }
            self.from = i + 1;
            if self.instant && venue.answers.next().is_some() {
                return;
            }
        }
        self.from = 0;
        self.unseen = true;
        (self.row, self.step) = if step == CLOSE { (row + 1, OPEN) } else { (row, step + 1) };
        if step == CLOSE {
            self.show(marks);
        }
    }

    /// Brings the marks to the last step. Only the close always needs it, so quiet steps cost nothing.
    pub fn show(&mut self, marks: &mut [f64]) {
        if !std::mem::take(&mut self.unseen) {
            return;
        }
        for (i, mark) in marks.iter_mut().enumerate() {
            let price = if self.step == OPEN { self.last_price(i) } else { self.price(self.row, OPEN, i) };
            *mark = if price.is_nan() { *mark } else { price };
        }
    }

    pub fn arrive(&mut self, venue: &mut Venue, i: usize, mut order: Order, mark: f64, closed: bool) {
        let last = if self.last_price(i).is_nan() { mark } else { self.last_price(i) };
        match order.kind {
            Kind::Stop => order.taking = order.better_by(last) <= 0.0,
            Kind::Limit => order.taking = order.better_by(last) >= 0.0,
            _ => {}
        }
        venue.add(i, order);
        if order.taking && order.post_only {
            venue.refuse(i, venue.orders[i].len() - 1, Refusal::WouldTake);
            return venue.sweep(i);
        }
        let under_way = self.step != OPEN;
        let inside = under_way && order.sent > self.candles.start[self.row];
        let at = match order.kind {
            _ if !order.taking && order.kind != Kind::Market => f64::NAN,
            _ if closed => last,
            Kind::Stop if self.instant => last,
            _ if inside => f64::NAN,
            _ if self.instant => last,
            _ if under_way => self.price(self.row, OPEN, i),
            _ => f64::NAN,
        };
        if !at.is_nan() {
            self.trade(venue, i, venue.orders[i].len() - 1, at, false);
            venue.sweep(i);
        }
    }

    fn match_orders(&self, venue: &mut Venue, i: usize, price: f64, step: usize) {
        let (opens, extreme) = (step == OPEN, step != OPEN && step != CLOSE);
        for k in 0..venue.orders[i].len() {
            let order = venue.orders[i][k];
            if order.qty == 0.0 {
                continue;
            }
            match order.kind {
                _ if extreme && (order.taking || order.immediate || order.kind == Kind::Market) => {}
                Kind::Market => self.trade(venue, i, k, price, false),
                Kind::Stop if order.taking => self.trade(venue, i, k, price, false),
                Kind::Limit if order.taking || order.immediate => {
                    if order.better_by(price) >= 0.0 {
                        self.trade(venue, i, k, price, false);
                    } else if order.immediate {
                        venue.finish(i, k);
                    } else {
                        venue.orders[i][k].taking = false;
                    }
                }
                // resting: filled at its own price once traded through, except by an opening auction
                Kind::Limit if order.better_by(price) >= venue.specs[i].tick.half() => {
                    let at = if opens && venue.specs[i].auctions && self.reopens(i) { price } else { order.price };
                    self.trade(venue, i, k, at, true);
                }
                Kind::Stop if order.better_by(price) <= 0.0 => {
                    self.trade(venue, i, k, if opens { price } else { order.price }, false);
                }
                _ => {}
            }
        }
        venue.sweep(i);
    }

    fn trade(&self, venue: &mut Venue, i: usize, k: usize, price: f64, maker: bool) {
        let qty = venue.tradable(i, k);
        if qty == 0.0 {
            return venue.refuse(i, k, Refusal::NothingToReduce);
        }
        if maker {
            return venue.fill(i, k, qty, price, 0.0, true);
        }
        let notional = venue.specs[i].notional(qty, price);
        let bps = self.costs.as_ref().map_or(0.0, |costs| costs.of_taking(venue.now, i, notional));
        let mut worse = price * qty.signum() * bps * 1e-4;
        if worse.is_nan() {
            return venue.refuse(i, k, Refusal::NoCost);
        }
        let order = &venue.orders[i][k];
        if order.kind == Kind::Limit {
            worse = qty.signum() * worse.abs().min(order.better_by(price));
        }
        venue.fill(i, k, qty, price + worse, worse, false);
    }

    fn price(&self, row: usize, step: usize, i: usize) -> f64 {
        let (open, close) = (self.candles.open.row(row)[i], self.candles.close.row(row)[i]);
        match step {
            OPEN => open,
            CLOSE => close,
            _ if (close >= open) == (step == 1) => self.candles.low.row(row)[i],
            _ => self.candles.high.row(row)[i],
        }
    }

    pub fn last_price(&self, i: usize) -> f64 {
        match (self.row, self.step) {
            (row, step) if i < self.from => self.price(row, step, i),
            (0, OPEN) => f64::NAN,
            (row, OPEN) => self.price(row - 1, CLOSE, i),
            (row, step) => self.price(row, step - 1, i),
        }
    }

    /// Nothing traded right before the bar being opened.
    fn reopens(&self, i: usize) -> bool {
        let row = self.row;
        row == 0 || self.candles.end[row - 1] != self.candles.start[row] || self.candles.close.row(row - 1)[i].is_nan()
    }
}
