//! Orders, the commands a strategy writes, and why an order may be refused.

use crate::depth::Shown;
use crate::queue::Place;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Kind {
    Market,
    Limit,
    Stop,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Order {
    pub id: i64,
    pub kind: Kind,
    /// Signed: positive buys. What is left of it; zero once the order is finished.
    pub qty: f64,
    pub price: f64,
    pub tag: i64,
    /// When it was decided.
    pub sent: i64,
    pub reduce_only: bool,
    /// Refused if it would take.
    pub post_only: bool,
    /// What does not trade on arrival is cancelled.
    pub immediate: bool,
    /// Our quote on this side of the instrument: the next one replaces it.
    pub quote: bool,
    /// The market was at or beyond its price when the order arrived, so it takes.
    pub taking: bool,
    /// Where it stands among prices and at its price, when matched on events.
    pub rank: i64,
    pub place: Place,
    /// What stood against it when we last looked: only what comes on top of it meets a resting order.
    pub met: Shown,
}

impl Order {
    pub fn new(id: i64, kind: Kind, qty: f64, price: f64, tag: i64) -> Self {
        Order {
            id,
            kind,
            qty,
            price,
            tag,
            sent: 0,
            reduce_only: false,
            post_only: false,
            immediate: false,
            quote: false,
            taking: false,
            rank: 0,
            place: Place::last(None),
            met: Shown::NOTHING,
        }
    }

    pub fn is_buy(&self) -> bool {
        self.qty > 0.0
    }

    /// How far `price` is beyond the order's own, in the direction that fills a limit order.
    pub fn better_by(&self, price: f64) -> f64 {
        self.qty.signum() * (self.price - price)
    }
}

/// What travels to the venue.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Command {
    Place(Order),
    /// Replaces our quote on one side; without a quantity it only withdraws it.
    Quote {
        buy: bool,
        order: Order,
    },
    Cancel(Which),
    /// The order of this id goes to another price and to the end of the queue there.
    Amend(i64, f64),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Which {
    Order(i64),
    Tag(i64),
    All,
    /// What could open or enlarge a position; quotes are withdrawn by quotes.
    Opening,
}

impl Which {
    pub fn includes(self, order: &Order) -> bool {
        match self {
            Which::Order(id) => order.id == id,
            Which::Tag(tag) => order.tag == tag,
            Which::All => true,
            Which::Opening => !order.reduce_only && !order.quote,
        }
    }
}

/// Command codes, mirrored in `qx/orders.py`.
pub mod code {
    pub const MARKET: i64 = 0;
    pub const LIMIT: i64 = 1;
    pub const STOP: i64 = 2;
    pub const TARGET: i64 = 3;
    pub const CANCEL: i64 = 4;
    pub const CANCEL_ALL: i64 = 5;
    pub const CANCEL_TAG: i64 = 6;
    pub const TRANSFER: i64 = 7;
    pub const QUOTE_BID: i64 = 8;
    pub const QUOTE_ASK: i64 = 9;
    pub const AMEND: i64 = 10;
    /// Written over an order of an instrument that is no member: it is refused.
    pub const OUTSIDE: i64 = 11;
    pub const CANCEL_OPENING: i64 = 12;
    // added to the others
    pub const REDUCE_ONLY: i64 = 16;
    pub const POST_ONLY: i64 = 32;
    pub const IMMEDIATE: i64 = 64;
}

/// News of an order beside its fills, mirrored in `qx/orders.py`. A refusal is news too, by its number.
pub mod news {
    pub const RESTING: i64 = 0;
    pub const ENDED: i64 = -1;
}

/// Why an order did not trade; counted and logged, never silent.
#[derive(Clone, Copy, Debug)]
#[repr(i64)]
pub enum Refusal {
    BelowLot = 1,
    BelowMinNotional = 2,
    NoPrice = 3,
    NothingToReduce = 4,
    InvalidPrice = 5,
    InvalidQuantity = 6,
    WouldTake = 7,
    NoLiquidity = 8,
    Expired = 9,
    BelowFee = 10,
    NotEnoughMoney = 11,
    NoEquity = 12,
    BeyondLeverage = 13,
    NoCost = 14,
    TooManyMessages = 15,
    Frozen = 16,
    Outside = 17,
}
