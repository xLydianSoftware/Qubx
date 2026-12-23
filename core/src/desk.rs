//! Buffers shared with the strategy: it writes its commands here and reads the current event.

use crate::report::Fill;

pub struct Desk {
    pub count: Vec<i64>,
    pub next_id: Vec<i64>,
    pub code: Vec<i64>,
    pub instrument: Vec<i64>,
    pub qty: Vec<f64>,
    pub price: Vec<f64>,
    pub tag: Vec<i64>,
    pub now: Vec<i64>,
    /// The fill being reported: instrument, tag, order id.
    pub fill_ref: Vec<i64>,
    /// Quantity and price.
    pub fill_num: Vec<f64>,
    /// The news being reported: instrument, order id, what.
    pub order_ref: Vec<i64>,
    /// The event being reported: instrument, kind, side, and its row in a stream or -1.
    pub data_ref: Vec<i64>,
    /// Price and size.
    pub data_num: Vec<f64>,
}

/// A command as the strategy wrote it.
pub struct Written {
    pub id: i64,
    pub code: i64,
    pub instrument: usize,
    pub qty: f64,
    pub price: f64,
    pub tag: i64,
}

impl Desk {
    pub fn new(capacity: usize) -> Self {
        Desk {
            count: vec![0],
            next_id: vec![1],
            code: vec![0; capacity],
            instrument: vec![0; capacity],
            qty: vec![0.0; capacity],
            price: vec![0.0; capacity],
            tag: vec![0; capacity],
            now: vec![0],
            fill_ref: vec![0; 3],
            fill_num: vec![0.0; 2],
            order_ref: vec![0; 3],
            data_ref: vec![0; 4],
            data_num: vec![0.0; 2],
        }
    }

    pub fn written(&self, c: usize) -> Written {
        Written {
            id: self.next_id[0] - self.count[0] + c as i64,
            code: self.code[c],
            instrument: self.instrument[c] as usize,
            qty: self.qty[c],
            price: self.price[c],
            tag: self.tag[c],
        }
    }

    pub fn show_fill(&mut self, fill: &Fill) {
        self.fill_ref.copy_from_slice(&[fill.instrument as i64, fill.tag, fill.order]);
        self.fill_num.copy_from_slice(&[fill.qty, fill.price]);
    }
}
