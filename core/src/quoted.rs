//! What we know of our own quotes at the venues, so that one that would change nothing is not sent.

use crate::order::Order;

use serde::{Deserialize, Serialize};

/// The last quote sent on one side of an instrument.
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Last {
    id: i64,
    /// What is left of it as far as we have heard: 0 if nothing stands, NaN if we cannot know.
    qty: f64,
    price: f64,
    tag: i64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quoted {
    /// Per instrument, the ask and the bid.
    last: Vec<[Last; 2]>,
}

impl Quoted {
    pub fn new(n: usize) -> Self {
        Quoted { last: vec![[Last::default(); 2]; n] }
    }

    /// Whether this quote, withdrawn if it has no quantity, is the one that stands.
    pub fn stands(&self, i: usize, buy: bool, order: &Order) -> bool {
        let last = &self.last[i][buy as usize];
        order.qty == last.qty && (order.qty == 0.0 || order.price == last.price && order.tag == last.tag)
    }

    pub fn sent(&mut self, i: usize, buy: bool, order: &Order) {
        self.last[i][buy as usize] = Last { id: order.id, qty: order.qty, price: order.price, tag: order.tag };
    }

    /// A cancel is on its way that may take the quotes with it.
    pub fn doubt(&mut self, i: usize) {
        for last in &mut self.last[i] {
            last.qty = f64::NAN;
        }
    }

    /// The venue says that `traded` of an order was filled, and whether it is finished.
    pub fn heard(&mut self, i: usize, id: i64, traded: f64, closed: bool) {
        for last in &mut self.last[i] {
            if last.id == id {
                last.qty = if closed { 0.0 } else { last.qty - traded };
            }
        }
    }
}
