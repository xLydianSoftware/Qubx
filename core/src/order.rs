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

/// Numbers that Python has under the same names, and the list of them.
macro_rules! numbers {
    ($($name:ident = $value:expr),+ $(,)?) => {
        $(pub const $name: i64 = $value;)+
        pub const ALL: &[(&str, i64)] = &[$((stringify!($name), $name)),+];
    };
}

/// What a command does, and from `REDUCE_ONLY` on what is added to it.
pub mod code {
    numbers! {
        MARKET = 0,
        LIMIT = 1,
        STOP = 2,
        TARGET = 3,
        CANCEL = 4,
        CANCEL_ALL = 5,
        CANCEL_TAG = 6,
        TRANSFER = 7,
        QUOTE_BID = 8,
        QUOTE_ASK = 9,
        AMEND = 10,
        // written over an order of an instrument that is no member: it is refused
        OUTSIDE = 11,
        CANCEL_OPENING = 12,
        REDUCE_ONLY = 16,
        POST_ONLY = 32,
        IMMEDIATE = 64,
    }
}

/// News of an order beside its fills. A refusal is news too, by its number, so these are far from those.
pub mod news {
    numbers! {
        RESTING = 101,
        ENDED = 102,
    }
}

/// Order ids of fills that no order of ours made: ours count from 1, and a trade of somebody else's order has 0.
pub mod made {
    numbers! {
        SETTLED = -1,
        LIQUIDATED = -2,
    }
}

macro_rules! refusals {
    ($($name:ident = $value:literal $text:literal),+ $(,)?) => {
        /// Why an order did not trade; counted and logged, never silent.
        #[derive(Clone, Copy, Debug)]
        #[repr(i64)]
        pub enum Refusal {
            $($name = $value),+
        }

        /// What Python says of each.
        pub const REFUSALS: &[(i64, &str)] = &[$(($value, $text)),+];
    };
}

refusals! {
    BelowLot = 1 "below lot",
    BelowMinNotional = 2 "below min notional",
    NoPrice = 3 "no price",
    NothingToReduce = 4 "nothing to reduce",
    InvalidPrice = 5 "invalid price",
    InvalidQuantity = 6 "invalid quantity",
    WouldTake = 7 "would take",
    NoLiquidity = 8 "no liquidity",
    Expired = 9 "expired",
    BelowFee = 10 "below the transfer fee",
    NotEnoughMoney = 11 "not enough money",
    NoEquity = 12 "no equity",
    BeyondLeverage = 13 "beyond the leverage",
    NoCost = 14 "no spread or impact",
    TooManyMessages = 15 "too many messages",
    Frozen = 16 "frozen by the protection",
    Outside = 17 "not in the universe",
    NoSuchOrder = 18 "no such order",
}
