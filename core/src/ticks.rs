//! Matching on events: trades, quotes, order book updates. Every row is used twice, when it happens at the venue and
//! when we see it, so there are two views of the market. Our own trades take liquidity until the data renews it.

use crate::book::Book;
use crate::depth::Side;
use crate::desk::Desk;
use crate::events::{kind, Events, Feed};
use crate::instrument::Instrument;
use crate::order::{Kind, Order, Refusal};
use crate::queue::{Place, Queue};
use crate::venue::Venue;

/// The market as one party knows it.
struct Known {
    /// Bids and asks per instrument.
    sides: Vec<[Side; 2]>,
    mark: Vec<f64>,
}

fn index(side: i8) -> usize {
    (side < 0) as usize
}

fn rank(spec: &Instrument, price: f64, side: i8) -> i64 {
    side as i64 * spec.tick.count(price)
}

impl Known {
    fn new(n: usize) -> Self {
        Known { sides: vec![Default::default(); n], mark: vec![f64::NAN; n] }
    }

    fn apply(&mut self, events: &Events, row: usize, spec: &Instrument) {
        let (i, side) = (events.instrument[row] as usize, events.side[row]);
        let (price, size) = (events.price[row], events.size[row]);
        let levels = &mut self.sides[i][index(side)];
        match events.kind[row] {
            kind::QUOTE => levels.quote(rank(spec, price, side), size),
            kind::LEVEL => levels.set(rank(spec, price, side), size),
            kind::CLEAR => levels.clear(),
            kind::MARK => self.mark[i] = price,
            _ => {}
        }
    }

    /// Between bid and ask, unless the venue publishes a mark.
    fn set_mid(&mut self, i: usize, spec: &Instrument) {
        if let [Some(bid), Some(ask)] = [self.sides[i][0].best(), self.sides[i][1].best()] {
            self.mark[i] = spec.tick.price(0.5 * (bid.rank - ask.rank) as f64);
        }
    }
}

pub struct Ticks {
    feed: Feed,
    queue: Queue,
    /// Per instrument, the kinds that call `on_data`, as bits.
    wakes: Vec<u32>,
    /// Instruments whose venue publishes a mark.
    marked: Vec<bool>,
    there: Known,
    here: Known,
}

impl Ticks {
    pub fn new(chunks: Vec<Events>, queue: Queue, wakes: Vec<u32>) -> Result<Self, String> {
        let n = wakes.len();
        let (feed, kinds) = Feed::new(chunks, n)?;
        let marked = kinds.iter().map(|kinds| kinds & 1 << kind::MARK != 0).collect();
        Ok(Ticks { feed, queue, wakes, marked, there: Known::new(n), here: Known::new(n) })
    }

    /// Live: the events that come next. All before must have been run through, and none may be from before `now`.
    pub fn feed(&mut self, chunk: Events, now: i64) -> Result<(), String> {
        if self.next().is_some() || self.next_seen().is_some() {
            return Err("run to the end of the last events first".into());
        }
        if chunk.time.first().is_some_and(|&time| time < now) {
            return Err("the events begin before the time the last ones were run to".into());
        }
        let (feed, kinds) = Feed::new(vec![chunk], self.wakes.len())?;
        for (marked, kinds) in self.marked.iter_mut().zip(kinds) {
            *marked |= kinds & 1 << kind::MARK != 0;
        }
        self.feed = feed;
        Ok(())
    }

    pub fn next(&self) -> Option<i64> {
        self.feed.next()
    }

    pub fn next_seen(&self) -> Option<i64> {
        self.feed.next_seen()
    }

    /// The next event happens at the venue. Returns its instrument.
    pub fn advance(&mut self, venue: &mut Venue) -> usize {
        let (events, first) = self.feed.happening();
        let i = events.instrument[first] as usize;
        if events.kind[first] == kind::TRADE {
            let (side, price, size) = (events.side[first], events.price[first], events.size[first]);
            self.feed.happened(1);
            self.match_trade(venue, i, side, price, size);
            return i;
        }
        let mut row = first;
        while row == first || row < events.time.len() && events.same_update(first, row) {
            self.there.apply(events, row, &venue.specs[i]);
            row += 1;
        }
        self.feed.happened(row - first);
        if !venue.orders[i].is_empty() {
            self.match_book(venue, i);
        }
        i
    }

    /// We see the next event. True when the strategy wants to hear of it.
    pub fn see(&mut self, specs: &[Instrument], book: &mut Book, desk: &mut Desk) -> bool {
        let (events, mut rows) = self.feed.seeing();
        let Some(first) = rows.next() else { return false };
        let i = events.instrument[first] as usize;
        let (mut last, mut count, mut kinds) = (first, 1, 1 << events.kind[first]);
        self.here.apply(events, first, &specs[i]);
        for row in rows.take_while(|&row| events.same_update(first, row)) {
            self.here.apply(events, row, &specs[i]);
            kinds |= 1 << events.kind[row];
            (last, count) = (row, count + 1);
        }
        let wakes = self.wakes[i] & kinds != 0;
        if wakes {
            desk.data_ref.copy_from_slice(&[i as i64, events.kind[last] as i64, events.side[last] as i64, -1]);
            desk.data_num.copy_from_slice(&[events.price[last], events.size[last]]);
        }
        let traded = events.kind[last] == kind::TRADE;
        self.feed.saw(count);
        if !traded {
            self.show(i, &specs[i], book);
        }
        wakes
    }

    /// What we see on one side down to a price; NaN when the data does not show it.
    pub fn depth(&self, i: usize, side: i8, price: f64, spec: &Instrument) -> f64 {
        self.here.sides[i][index(side)].down_to(rank(spec, price, side)).unwrap_or(f64::NAN)
    }

    fn show(&mut self, i: usize, spec: &Instrument, book: &mut Book) {
        let [bid, ask] = [0, 1].map(|s| self.here.sides[i][s].best());
        (book.bid[i], book.bid_size[i]) = bid.map_or((f64::NAN, 0.0), |l| (spec.tick.price(l.rank as f64), l.size));
        (book.ask[i], book.ask_size[i]) = ask.map_or((f64::NAN, 0.0), |l| (spec.tick.price(-l.rank as f64), l.size));
        if !self.marked[i] {
            self.here.set_mid(i, spec);
        }
        book.mark[i] = self.here.mark[i];
    }

    pub fn arrive(&mut self, venue: &mut Venue, i: usize, mut order: Order) {
        let side = if order.is_buy() { 1 } else { -1 };
        order.rank = rank(&venue.specs[i], order.price, side);
        order.taking = match order.kind {
            Kind::Market => true,
            Kind::Limit => self.crosses(i, &order),
            Kind::Stop => order.better_by(self.mark_there(i, &venue.specs[i])) <= 0.0,
        };
        if order.kind == Kind::Limit {
            order.place = Place::last(self.there.sides[i][index(side)].size_at(order.rank));
            order.met = self.there.sides[i][index(-side)].shown(-order.rank);
        }
        let k = venue.add_by_rank(i, order);
        if order.taking && order.post_only {
            venue.refuse(i, k, Refusal::WouldTake);
        } else if order.taking {
            self.take(venue, i, k);
        }
        if order.immediate {
            venue.finish(i, k);
        }
        venue.sweep(i);
    }

    /// The best level against the order is at its limit or better.
    fn crosses(&self, i: usize, order: &Order) -> bool {
        let against = &self.there.sides[i][order.is_buy() as usize];
        against.best().is_some_and(|l| -l.rank <= order.rank)
    }

    /// Order `k` walks the levels against it, up to its limit.
    fn take(&mut self, venue: &mut Venue, i: usize, k: usize) {
        let mark = self.mark_there(i, &venue.specs[i]);
        while venue.orders[i][k].qty != 0.0 {
            let (order, qty) = (venue.orders[i][k], venue.tradable(i, k));
            if qty == 0.0 {
                return venue.refuse(i, k, Refusal::NothingToReduce);
            }
            if order.kind == Kind::Limit && !self.crosses(i, &order) {
                return;
            }
            let against = &mut self.there.sides[i][order.is_buy() as usize];
            let Some(level) = against.best() else { return venue.refuse(i, k, Refusal::NoLiquidity) };
            let price = venue.specs[i].tick.price(level.rank.abs() as f64);
            let size = qty.signum() * qty.abs().min(level.size);
            against.take(size.abs());
            venue.fill(i, k, size, price, if mark.is_nan() { 0.0 } else { price - mark }, false);
        }
    }

    /// A trade reaches the resting orders it would have met: never for more than it traded.
    fn match_trade(&mut self, venue: &mut Venue, i: usize, side: i8, price: f64, size: f64) {
        if venue.orders[i].is_empty() {
            return;
        }
        let rests = -side;
        let at = rank(&venue.specs[i], price, rests);
        let mut left = size;
        for k in 0..venue.orders[i].len() {
            let order = &mut venue.orders[i][k];
            if order.kind != Kind::Limit || order.qty * rests as f64 <= 0.0 || order.rank < at {
                continue;
            }
            let ours = if order.rank == at { order.place.trade(left) } else { order.place.pass(left) };
            left -= self.fill_resting(venue, i, k, ours);
        }
        venue.sweep(i);
    }

    /// After an update of the book: places in the queue, resting orders that what came would have met, stops.
    fn match_book(&mut self, venue: &mut Venue, i: usize) {
        let mark = self.mark_there(i, &venue.specs[i]);
        // of what came, by the side it came to: it trades once, however many orders of ours it reaches
        let mut used = [0.0; 2];
        for k in 0..venue.orders[i].len() {
            let order = venue.orders[i][k];
            match order.kind {
                _ if order.qty == 0.0 => {}
                Kind::Limit => {
                    let (own, other) = (!order.is_buy() as usize, order.is_buy() as usize);
                    venue.orders[i][k].place.update(self.queue, self.there.sides[i][own].size_at(order.rank));
                    let now = self.there.sides[i][other].shown(-order.rank);
                    let came = self.there.sides[i][other].came(order.met, now) - used[other];
                    venue.orders[i][k].met = now;
                    if came > 0.0 {
                        let size = self.fill_resting(venue, i, k, came);
                        self.there.sides[i][other].take_down(size);
                        used[other] += size;
                    }
                }
                Kind::Stop if order.better_by(mark) <= 0.0 => self.take(venue, i, k),
                _ => {}
            }
        }
        venue.sweep(i);
    }

    /// Order `k` trades up to `size` at its own price. Returns how much it did.
    fn fill_resting(&self, venue: &mut Venue, i: usize, k: usize, size: f64) -> f64 {
        let whole = venue.tradable(i, k);
        if whole == 0.0 {
            venue.refuse(i, k, Refusal::NothingToReduce);
            return 0.0;
        }
        let qty = if size >= whole.abs() { whole } else { venue.specs[i].round_qty(whole.signum() * size) };
        if qty != 0.0 {
            venue.fill(i, k, qty, venue.orders[i][k].price, 0.0, true);
        }
        qty.abs()
    }

    pub fn mark_there(&mut self, i: usize, spec: &Instrument) -> f64 {
        if !self.marked[i] {
            self.there.set_mid(i, spec);
        }
        self.there.mark[i]
    }
}
