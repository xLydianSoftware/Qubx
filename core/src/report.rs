//! What a run leaves behind: fills, refused orders, and the book at each report time.

use serde::{Deserialize, Serialize};

use crate::book::Book;
use crate::instrument::Instrument;
use crate::order::{Order, Refusal};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fill {
    pub time: i64,
    pub instrument: usize,
    pub qty: f64,
    pub price: f64,
    pub notional: f64,
    /// Below zero when paid.
    pub fee: f64,
    /// Paid over the price seen, inside `price`.
    pub slippage: f64,
    pub tag: i64,
    pub order: i64,
    pub maker: bool,
    /// Of the report, whose amounts have it.
    pub row: i64,
    /// The position just after it.
    pub held: f64,
    /// What the instrument made since the row before, this fill included and its position valued at the fill's price.
    pub made: f64,
}

pub struct Refused {
    pub time: i64,
    /// Of a transfer, the sending account, counted after the instruments.
    pub instrument: usize,
    pub qty: f64,
    pub price: f64,
    /// Of a transfer the receiving account, and of a cancel or an amend that found nothing the order it named.
    pub tag: i64,
    pub why: i64,
}

impl Refused {
    pub fn new(time: i64, instrument: usize, order: &Order, why: Refusal) -> Self {
        Refused { time, instrument, qty: order.qty, price: order.price, tag: order.tag, why: why as i64 }
    }
}

/// Row of a fill the book has not heard of.
pub const UNHEARD: i64 = i64::MAX;

pub struct Report {
    pub at: Vec<i64>,
    /// Per report time and instrument.
    pub qty: Vec<f64>,
    pub mark: Vec<f64>,
    pub notional: Vec<f64>,
    /// Since the row before, signed as they change the equity: the first is without the slippage of the fills.
    pub price: Vec<f64>,
    pub slippage: Vec<f64>,
    pub funding: Vec<f64>,
    pub fees: Vec<f64>,
    /// Per report time and account, in its currency. What is on its way to an account is owned already.
    pub owned: Vec<f64>,
    pub rate: Vec<f64>,
    /// Since the row before.
    pub transfers: Vec<f64>,
    /// Running totals at the last row.
    last: Vec<[f64; 4]>,
    last_moved: Vec<f64>,
}

impl Report {
    pub fn new(at: Vec<i64>, n: usize, capital: &[f64]) -> Self {
        let cells = || Vec::with_capacity(at.len() * n);
        let by_account = || Vec::with_capacity(at.len() * capital.len());
        Report {
            qty: cells(),
            mark: cells(),
            notional: cells(),
            price: cells(),
            slippage: cells(),
            funding: cells(),
            fees: cells(),
            owned: by_account(),
            rate: by_account(),
            transfers: by_account(),
            last: vec![[0.0; 4]; n],
            last_moved: capital.to_vec(),
            at,
        }
    }

    /// The row that is written next.
    pub fn row(&self) -> i64 {
        (self.rate.len() / self.last_moved.len()) as i64
    }

    pub fn time(&self) -> Option<i64> {
        self.at.get(self.row() as usize).copied()
    }

    /// Of instrument `i` since the last row, if its price were `price`.
    pub fn made(&self, book: &Book, i: usize, spec: &Instrument, price: f64) -> f64 {
        book.traded[i] + book.qty[i] * spec.worth(price) + book.funding[i] + book.fees[i]
            - self.last[i].iter().sum::<f64>()
    }

    pub fn write(&mut self, book: &Book, specs: &[Instrument]) {
        self.qty.extend_from_slice(&book.qty);
        self.mark.extend_from_slice(&book.mark);
        for (i, (spec, last)) in specs.iter().zip(&mut self.last).enumerate() {
            let held = book.qty[i];
            self.notional.push(if held == 0.0 { 0.0 } else { spec.notional(held, book.mark[i]) * held.signum() });
            let slippage = book.slippage[i];
            let now = [book.price_pnl(i, spec) + slippage, -slippage, book.funding[i], book.fees[i]];
            self.price.push(now[0] - last[0]);
            self.slippage.push(now[1] - last[1]);
            self.funding.push(now[2] - last[2]);
            self.fees.push(now[3] - last[3]);
            *last = now;
        }
        self.rate.extend_from_slice(&book.rate);
        for (a, last) in self.last_moved.iter_mut().enumerate() {
            let moved = book.deposits[a] + book.arriving[a];
            self.owned.push(book.equity[a] + book.arriving[a]);
            self.transfers.push(moved - *last);
            *last = moved;
        }
    }
}
