//! What the venue holds: resting orders and the true position. What it does reaches us as answers, `delays` later.

use crate::bits::Bits;
use crate::delay::Delays;
use crate::instrument::Instrument;
use crate::order::{news, Kind, Order, Refusal, Which};
use crate::protection::Guard;
use crate::report::{Fill, Refused, UNHEARD};
use crate::transit::Transit;

use serde::{Deserialize, Serialize};

/// Order ids of fills that no order of ours made.
pub const SETTLED: i64 = 0;
pub const LIQUIDATED: i64 = -1;

pub struct Venue {
    pub specs: Vec<Instrument>,
    pub orders: Vec<Vec<Order>>,
    /// Instruments with orders.
    pub busy: Bits,
    pub position: Vec<f64>,
    pub expired: Vec<bool>,
    pub answers: Transit<Answer>,
    pub fills: Vec<Fill>,
    pub refused: Vec<Refused>,
    pub now: i64,
    pub guard: Guard,
    /// From the venues back to us.
    delays: Delays,
}

/// News about one order.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub instrument: usize,
    pub order: i64,
    /// Index in `Venue::fills`.
    pub fill: Option<usize>,
    /// Quantity of a market order that is no longer on its way.
    pub came: f64,
    /// The order is finished.
    pub closed: bool,
    /// What became of it, when that is not a fill.
    pub news: Option<i64>,
    /// With the fill that caused it: until when the account may send no quotes.
    pub frozen_until: i64,
}

impl Answer {
    pub fn new(instrument: usize, order: i64) -> Self {
        Answer { instrument, order, fill: None, came: 0.0, closed: false, news: None, frozen_until: i64::MIN }
    }
}

impl Venue {
    pub fn new(specs: Vec<Instrument>, guard: Guard, delays: Delays) -> Self {
        let n = specs.len();
        Venue {
            specs,
            orders: vec![Vec::new(); n],
            busy: Bits::new(n),
            position: vec![0.0; n],
            expired: vec![false; n],
            answers: Transit::new(),
            fills: Vec::new(),
            refused: Vec::new(),
            now: 0,
            guard,
            delays,
        }
    }

    /// Takes over what another one held.
    pub fn resume(&mut self, position: Vec<f64>, orders: Vec<Vec<Order>>, answers: Transit<Answer>, fills: Vec<Fill>) {
        orders.iter().enumerate().for_each(|(i, orders)| self.busy.set(i, !orders.is_empty()));
        (self.position, self.orders, self.answers, self.fills) = (position, orders, answers, fills);
    }

    pub fn add(&mut self, i: usize, order: Order) {
        self.orders[i].push(order);
        self.busy.set(i, true);
    }

    /// Adds it before the orders with a worse price, and returns its index.
    pub fn add_by_rank(&mut self, i: usize, order: Order) -> usize {
        let k = self.orders[i].partition_point(|o| o.rank >= order.rank);
        self.orders[i].insert(k, order);
        self.busy.set(i, true);
        k
    }

    /// Withdraws our quote on one side and returns what is to be placed instead. At the same price and for no more
    /// than before, the standing quote is kept and keeps its place in the queue.
    pub fn requote(&mut self, i: usize, buy: bool, order: Order) -> Option<Order> {
        let Some(k) = self.orders[i].iter().position(|o| o.quote && o.is_buy() == buy) else {
            return (order.qty != 0.0).then_some(order);
        };
        let old = self.orders[i][k];
        if order.price == old.price && order.qty != 0.0 && order.qty.abs() <= old.qty.abs() {
            self.tell(Answer { closed: true, news: Some(news::ENDED), ..Answer::new(i, old.id) });
            let standing = &mut self.orders[i][k];
            (standing.id, standing.tag, standing.qty) = (order.id, order.tag, order.qty);
            return None;
        }
        self.finish(i, k);
        self.sweep(i);
        (order.qty != 0.0).then_some(order)
    }

    /// Takes an order out that goes to another price.
    pub fn take(&mut self, i: usize, id: i64) -> Option<Order> {
        let k = self.orders[i].iter().position(|o| o.id == id)?;
        let order = self.orders[i].remove(k);
        self.sweep(i);
        Some(order)
    }

    pub fn tell(&mut self, answer: Answer) {
        let arrives = self.delays.arrival(answer.instrument, self.now);
        self.answers.send(arrives, answer);
    }

    pub fn cancel(&mut self, i: usize, which: Which) {
        let before = self.orders[i].len();
        for k in 0..before {
            if which.includes(&self.orders[i][k]) {
                self.finish(i, k);
            }
        }
        self.sweep(i);
        if let (Which::Order(id), true) = (which, self.orders[i].len() == before) {
            self.miss(i, id, f64::NAN);
        }
    }

    /// A command named an order that is not there: it is over, or never was.
    pub fn miss(&mut self, i: usize, id: i64, price: f64) {
        let nothing = Order::new(id, Kind::Limit, 0.0, price, id);
        self.refused.push(Refused::new(self.now, i, &nothing, Refusal::NoSuchOrder));
    }

    /// The signed quantity order `k` may trade: a reduce-only order never more than the position.
    pub fn tradable(&self, i: usize, k: usize) -> f64 {
        let (order, held) = (&self.orders[i][k], self.position[i]);
        match order.reduce_only {
            true if held * order.qty >= 0.0 => 0.0,
            true => order.qty.signum() * order.qty.abs().min(held.abs()),
            false => order.qty,
        }
    }

    /// Order `k` trades `qty` at `price`, which is `worse` per unit than the price it saw.
    pub fn fill(&mut self, i: usize, k: usize, qty: f64, price: f64, worse: f64, maker: bool) {
        let spec = &self.specs[i];
        let order = &mut self.orders[i][k];
        let rate = if maker { spec.maker } else { spec.taker };
        let fill = Fill {
            time: self.now,
            instrument: i,
            qty,
            price,
            notional: spec.notional(qty, price),
            fee: 0.0 - spec.fee(qty, price, rate),
            slippage: (spec.worth(price) - spec.worth(price - worse)) * qty,
            tag: order.tag,
            order: order.id,
            maker,
            row: UNHEARD,
            held: 0.0,
            made: 0.0,
        };
        order.qty = spec.settle_dust(order.qty - qty);
        let before = self.position[i];
        self.position[i] = spec.settle_dust(before + qty);
        let came = if order.kind == Kind::Market { qty } else { 0.0 };
        let (id, closed) = (order.id, order.qty == 0.0);
        let frozen_until = if order.quote { self.guard.count(i, qty, self.now) } else { i64::MIN };
        self.fills.push(fill);
        self.tell(Answer { fill: Some(self.fills.len() - 1), came, closed, frozen_until, ..Answer::new(i, id) });
        // what reduced the position ends with it; what is there for the other side stays
        if before != 0.0 && before * self.position[i] <= 0.0 {
            for k in 0..self.orders[i].len() {
                if self.orders[i][k].reduce_only && before * self.orders[i][k].qty < 0.0 {
                    self.finish(i, k);
                }
            }
        }
    }

    /// The contract ends: its position is paid out at `price`.
    pub fn settle(&mut self, i: usize, price: f64) {
        self.expired[i] = true;
        self.close(i, price, self.specs[i].delivery, SETTLED);
    }

    /// The venue cancels our orders and ends the position itself.
    pub fn close(&mut self, i: usize, price: f64, rate: f64, order: i64) {
        self.cancel(i, Which::All);
        let qty = -std::mem::take(&mut self.position[i]);
        if qty != 0.0 {
            let fee = 0.0 - self.specs[i].fee(qty, price, rate);
            self.fills.push(Fill {
                time: self.now,
                instrument: i,
                qty,
                price,
                notional: self.specs[i].notional(qty, price),
                fee,
                slippage: 0.0,
                tag: 0,
                order,
                maker: false,
                row: UNHEARD,
                held: 0.0,
                made: 0.0,
            });
            self.tell(Answer { fill: Some(self.fills.len() - 1), ..Answer::new(i, order) });
        }
    }

    /// Withdraws our quotes of `i`, on both sides.
    pub fn withdraw_quotes(&mut self, i: usize) {
        for k in 0..self.orders[i].len() {
            if self.orders[i][k].quote {
                self.finish(i, k);
            }
        }
        self.sweep(i);
    }

    /// Whether we have a position or orders there.
    pub fn is_active(&self, i: usize) -> bool {
        self.position[i] != 0.0 || !self.orders[i].is_empty()
    }

    /// Whether the order can do more than reduce the position.
    pub fn opens(&self, i: usize, order: &Order) -> bool {
        let held = self.position[i];
        !order.reduce_only && (held * order.qty >= 0.0 || order.qty.abs() > held.abs())
    }

    pub fn refuse_opening(&mut self, i: usize, why: Refusal) {
        for k in 0..self.orders[i].len() {
            if self.opens(i, &self.orders[i][k]) {
                self.refuse(i, k, why);
            }
        }
        self.sweep(i);
    }

    /// Refuses an order that just arrived.
    pub fn turn_away(&mut self, i: usize, order: Order, why: Refusal) {
        self.add(i, order);
        self.refuse(i, self.orders[i].len() - 1, why);
        self.sweep(i);
    }

    /// Ends what is left of order `k`. It stays in the list, with no quantity, until `sweep`.
    pub fn finish(&mut self, i: usize, k: usize) {
        self.end(i, k, news::ENDED);
    }

    fn end(&mut self, i: usize, k: usize, why: i64) {
        let order = &mut self.orders[i][k];
        if order.qty != 0.0 {
            let left = std::mem::take(&mut order.qty);
            let came = if order.kind == Kind::Market { left } else { 0.0 };
            let order = order.id;
            self.tell(Answer { came, closed: true, news: Some(why), ..Answer::new(i, order) });
        }
    }

    pub fn refuse(&mut self, i: usize, k: usize, why: Refusal) {
        self.refused.push(Refused::new(self.now, i, &self.orders[i][k], why));
        self.end(i, k, why as i64);
    }

    pub fn sweep(&mut self, i: usize) {
        self.orders[i].retain(|o| o.qty != 0.0);
        self.busy.set(i, !self.orders[i].is_empty());
    }
}
