//! What a run on paper needs to go on after a restart. Not kept: what the market showed, which comes anew, and what only
//! simulations have: limits on messages, protection, transfers.

use serde::{Deserialize, Serialize};

use super::Engine;
use crate::order::{Command, Order};
use crate::quoted::Quoted;
use crate::report::Fill;
use crate::transit::Transit;
use crate::venue::Answer;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kept {
    // the book as we know it
    qty: Vec<f64>,
    avg_price: Vec<f64>,
    mark: Vec<f64>,
    opened: Vec<i64>,
    resting: Vec<i64>,
    coming: Vec<f64>,
    traded: Vec<f64>,
    funding: Vec<f64>,
    fees: Vec<f64>,
    slippage: Vec<f64>,
    deposits: Vec<f64>,
    next_id: i64,
    /// From when the strategy hears of events.
    start: i64,
    quoted: Quoted,
    // the venue's side
    position: Vec<f64>,
    orders: Vec<Vec<Order>>,
    cash: Vec<f64>,
    // on the way
    sent: Transit<(usize, Command)>,
    answers: Transit<Answer>,
    /// Those that `answers` tells of.
    fills: Vec<Fill>,
}

impl Engine {
    /// Between two runs of it.
    pub fn kept(&self) -> Kept {
        let (book, venue) = (&self.book, &self.venue);
        let (mut answers, mut fills) = (venue.answers.clone(), Vec::new());
        for told in answers.iter_mut().filter_map(|answer| answer.fill.as_mut()) {
            fills.push(venue.fills[*told].clone());
            *told = fills.len() - 1;
        }
        Kept {
            qty: book.qty.clone(),
            avg_price: book.avg_price.clone(),
            mark: book.mark.clone(),
            opened: book.opened.clone(),
            resting: book.resting.clone(),
            coming: book.coming.clone(),
            traded: book.traded.clone(),
            funding: book.funding.clone(),
            fees: book.fees.clone(),
            slippage: book.slippage.clone(),
            deposits: book.deposits.clone(),
            next_id: self.desk.next_id[0],
            start: self.settings.start,
            quoted: self.quoted.clone(),
            position: venue.position.clone(),
            orders: venue.orders.clone(),
            cash: self.margin.cash().to_vec(),
            sent: self.sent.clone(),
            answers,
            fills,
        }
    }

    /// Before the first run of a new one. Python looks at the arrays of the book, so they are filled and not replaced.
    pub fn resume(&mut self, kept: Kept) -> Result<(), String> {
        let book = &mut self.book;
        if (kept.qty.len(), kept.deposits.len()) != (book.qty.len(), book.deposits.len()) {
            return Err(format!("{} instruments were held and there are {}", kept.qty.len(), book.qty.len()));
        }
        for (column, kept) in [
            (&mut book.qty, &kept.qty),
            (&mut book.avg_price, &kept.avg_price),
            (&mut book.mark, &kept.mark),
            (&mut book.coming, &kept.coming),
            (&mut book.traded, &kept.traded),
            (&mut book.funding, &kept.funding),
            (&mut book.fees, &kept.fees),
            (&mut book.slippage, &kept.slippage),
            (&mut book.deposits, &kept.deposits),
        ] {
            column.copy_from_slice(kept);
        }
        book.opened.copy_from_slice(&kept.opened);
        book.resting.copy_from_slice(&kept.resting);
        book.resume();
        book.revalue(&self.venue.specs);
        self.desk.next_id[0] = kept.next_id;
        self.settings.start = kept.start;
        self.venue.resume(kept.position, kept.orders, kept.answers, kept.fills);
        self.margin.resume(&self.venue, kept.cash, &self.book.mark);
        (self.quoted, self.sent) = (kept.quoted, kept.sent);
        Ok(())
    }
}
