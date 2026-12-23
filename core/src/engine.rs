//! The loop: one clock over everything that can happen, and the strategy called back in between.
//!
//! A callback's commands leave when it returns and reach the venue one order delay later; what the venue does with them
//! reaches the book, and the strategy, one answer delay after that. Callbacks are never nested.

use serde::{Deserialize, Serialize};

use crate::bars::Bars;
use crate::book::Book;
use crate::delay::Delays;
use crate::desk::Desk;
use crate::events::Events;
use crate::instrument::Instrument;
use crate::limits::Limits;
use crate::margin::Margin;
use crate::market::{Agenda, Dated, Signal};
use crate::order::{made, news, Command, Kind, Order, Refusal};
use crate::quoted::Quoted;
use crate::report::Report;
use crate::rows::Rows;
use crate::ticks::Ticks;
use crate::transit::Transit;
use crate::venue::{Answer, Venue};

/// What `advance` returns to the caller.
pub const DONE: i64 = 0;
pub const DECIDE: i64 = 1;
pub const FILL: i64 = 2;
pub const DATA: i64 = 3;
pub const ORDER: i64 = 4;
/// A command named an instrument or account that does not exist.
pub const BAD_COMMAND: i64 = -1;
/// A bug in the engine: it panicked and must not be used again.
pub const FAILED: i64 = -2;

/// Everything that moves the clock. At equal times they happen in this order.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    Arrival,
    Price,
    Seen,
    Row,
    Answer,
    Landing,
    /// The rest of a price step that a fill interrupted.
    Rest,
    Cashflow,
    Settlement,
    Decision,
    Report,
    End,
    Open,
}

/// What orders are matched on.
#[allow(clippy::large_enum_variant)] // there is one in a run
pub enum Prices {
    Bars(Bars),
    Ticks(Box<Ticks>),
}

impl Prices {
    /// The last price at the venue; `shown` has those of bars that ended.
    pub fn mark(&mut self, i: usize, spec: &Instrument, shown: &[f64]) -> f64 {
        match self {
            Prices::Bars(bars) => match bars.last_price(i) {
                price if price.is_nan() => shown[i],
                price => price,
            },
            Prices::Ticks(ticks) => ticks.mark_there(i, spec),
        }
    }
}

mod commands;
mod kept;

pub struct Settings {
    /// Per account, how many times its equity it may hold.
    pub leverage: Vec<f64>,
    pub limits: Limits,
    pub notify_fills: bool,
    /// Whether the strategy wants to hear of orders that rest, end or are refused.
    pub notify_orders: bool,
    /// Before it the strategy hears of nothing: earlier events only build the books.
    pub start: i64,
    pub stop: i64,
    pub transfers: Transfers,
}

/// What moving money between accounts takes. The sender pays the fee out of the amount.
#[derive(Clone, Copy)]
pub struct Transfers {
    pub delay: i64,
    /// Of the amount.
    pub rate: f64,
    pub flat: f64,
}

/// A command on its way to the venue.
#[derive(Clone, Serialize, Deserialize)]
pub struct Sent {
    instrument: usize,
    command: Command,
    /// When, by a decision or on data. None: in answer to a fill or to news of an order.
    decided: Option<i64>,
}

pub struct Engine {
    pub book: Book,
    pub desk: Desk,
    pub report: Report,
    pub venue: Venue,
    margin: Margin,
    settings: Settings,
    prices: Prices,
    rows: Rows,
    agenda: Agenda,
    signals: Vec<Signal>,
    decision: usize,
    /// From us to the venues.
    delays: Delays,
    quoted: Quoted,
    /// Per account, until when we know that it may send no quotes.
    frozen_until: Vec<i64>,
    sent: Transit<Sent>,
    /// On bars: what reached the venue inside a bar and waits for its close.
    waiting: Vec<Sent>,
    /// The last callback was told of a fill or an order.
    reacting: bool,
    /// Money between accounts, with the one it goes to.
    in_transit: Transit<(usize, f64)>,
    /// Live: instruments whose data are late, and whether the last callback was a decision. It sends nothing for them.
    late: Vec<bool>,
    deciding: bool,
    /// We heard of a fill since the book was last valued.
    unvalued: bool,
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        venue: Venue,
        book: Book,
        prices: Prices,
        rows: Rows,
        agenda: Agenda,
        signals: Vec<Signal>,
        report_at: Vec<i64>,
        delays: Delays,
        mut settings: Settings,
    ) -> Self {
        let (n, accounts) = (venue.specs.len(), book.equity.len());
        let margin = Margin::new(&venue, book.accounts().to_vec(), std::mem::take(&mut settings.leverage));
        Engine {
            margin,
            desk: Desk::new(1024 + 32 * n),
            report: Report::new(report_at, n, &book.deposits),
            book,
            venue,
            settings,
            prices,
            rows,
            agenda,
            signals,
            decision: 0,
            delays,
            quoted: Quoted::new(n),
            frozen_until: vec![i64::MIN; accounts],
            sent: Transit::new(),
            waiting: Vec::new(),
            reacting: false,
            late: vec![false; n],
            deciding: false,
            in_transit: Transit::new(),
            // so that the first callback finds its money
            unvalued: true,
        }
    }

    /// Live: the last of the bars was replaced by the one that follows it.
    pub fn next_bar(&mut self) {
        if let Prices::Bars(bars) = &mut self.prices {
            bars.meet_last();
        }
    }

    /// Live: the events up to the next stop.
    pub fn feed(&mut self, events: Events) -> Result<(), String> {
        match &mut self.prices {
            Prices::Ticks(ticks) => ticks.feed(events, self.settings.stop),
            Prices::Bars(_) => Err("this kernel runs on bars".into()),
        }
    }

    /// Live: the next decision, on the first row of the signals. The strategy hears of what comes after its first one.
    pub fn decide_at(&mut self, time: i64, late: Vec<bool>) {
        self.late = late;
        (self.agenda.decisions, self.decision) = (vec![time], 0);
        self.settings.start = self.settings.start.min(time + 1);
    }

    /// Live: the next payments; those before were made.
    pub fn pay(&mut self, cashflows: Dated) {
        self.agenda.cashflows = cashflows;
    }

    /// Live: the next contracts to end; those before have.
    pub fn settle(&mut self, settlements: Dated) {
        self.agenda.settlements = settlements;
    }

    /// Live: goes on where it stopped, up to `stop`.
    pub fn run_until(&mut self, stop: i64) {
        self.settings.stop = stop;
    }

    /// Runs to the next event the strategy handles and returns its code.
    pub fn advance(&mut self) -> i64 {
        if !self.send() {
            return BAD_COMMAND;
        }
        let event = self.run();
        self.reacting = event == FILL || event == ORDER;
        self.deciding = event == DECIDE;
        if self.unvalued {
            self.look();
        }
        self.show_allowance();
        event
    }

    fn show_allowance(&mut self) {
        let now = self.desk.now[0];
        for (account, &frozen_until) in self.frozen_until.iter().enumerate() {
            let (orders, quotes) = self.settings.limits.left(account, now);
            self.book.orders_left[account] = orders;
            self.book.quotes_left[account] = if now < frozen_until { 0.0 } else { quotes };
        }
    }

    fn run(&mut self) -> i64 {
        loop {
            let (time, next) = self.next();
            self.desk.now[0] = time;
            self.venue.now = time;
            match next {
                Next::Arrival => self.on_arrival(),
                Next::Price | Next::Rest | Next::Open => self.on_price(),
                Next::Seen => {
                    if self.on_seen() {
                        return DATA;
                    }
                }
                Next::Row => {
                    if let Some((kind, instrument, row)) = self.rows.take().filter(|_| time >= self.settings.start) {
                        self.show_marks();
                        self.desk.data_ref.copy_from_slice(&[instrument, kind, 0, row]);
                        self.desk.data_num.copy_from_slice(&[f64::NAN; 2]);
                        return DATA;
                    }
                }
                Next::Answer => {
                    if let Some(event) = self.on_answer() {
                        return event;
                    }
                }
                Next::Landing => self.on_landing(),
                Next::Cashflow => self.on_cashflow(),
                Next::Settlement => {
                    let (i, price) = self.agenda.settlements.take();
                    self.venue.settle(i, price);
                    self.reordered(i);
                }
                Next::Decision => {
                    self.on_decision();
                    return DECIDE;
                }
                Next::Report => {
                    self.look();
                    self.report.write(&self.book, &self.venue.specs);
                }
                Next::End => return DONE,
            }
        }
    }

    fn next(&self) -> (i64, Next) {
        let (price, rest, open, seen) = match &self.prices {
            Prices::Bars(bars) => match bars.next() {
                Some((time, _)) if bars.interrupted() => (None, Some(time), None, None),
                Some((time, true)) => (None, None, Some(time), None),
                step => (step.map(|s| s.0), None, None, None),
            },
            Prices::Ticks(ticks) => (ticks.next(), None, None, ticks.next_seen()),
        };
        let sources = [
            (self.sent.next(), Next::Arrival),
            (price, Next::Price),
            (rest, Next::Rest),
            (seen, Next::Seen),
            (self.rows.next(), Next::Row),
            (self.venue.answers.next(), Next::Answer),
            (self.in_transit.next(), Next::Landing),
            (self.agenda.cashflows.time(), Next::Cashflow),
            (self.agenda.settlements.time(), Next::Settlement),
            (self.agenda.decisions.get(self.decision).copied(), Next::Decision),
            (self.report.time(), Next::Report),
            (open, Next::Open),
        ];
        let mut first = (self.settings.stop, Next::End);
        for (time, source) in sources {
            if let Some(time) = time {
                if (time, source as u8) < (first.0, first.1 as u8) {
                    first = (time, source);
                }
            }
        }
        first
    }

    /// Brings the marks up to date, before someone reads them.
    fn show_marks(&mut self) {
        if let Prices::Bars(bars) = &mut self.prices {
            bars.show(&mut self.book.mark);
        }
    }

    fn look(&mut self) {
        self.show_marks();
        self.book.revalue(&self.venue.specs);
        self.unvalued = false;
    }

    fn on_decision(&mut self) {
        self.look();
        for signal in &mut self.signals {
            signal.now.copy_from_slice(signal.rows.row(self.decision));
        }
        self.decision += 1;
    }

    fn on_seen(&mut self) -> bool {
        match &mut self.prices {
            Prices::Ticks(ticks) => {
                ticks.see(&self.venue.specs, &mut self.book, &mut self.desk) && self.desk.now[0] >= self.settings.start
            }
            Prices::Bars(_) => false,
        }
    }

    fn on_cashflow(&mut self) {
        self.show_marks();
        let (i, rate) = self.agenda.cashflows.take();
        let received = self.book.pay_funding(i, &self.venue.specs[i], self.venue.position[i], rate);
        self.margin.update(&self.venue, &mut self.prices, &self.book.mark);
        self.margin.pay(&self.venue, i, received);
        self.enforce();
    }

    fn on_price(&mut self) {
        let matters = match &mut self.prices {
            Prices::Bars(bars) => {
                bars.advance(&mut self.venue, &mut self.book.mark);
                self.margin.all_moved();
                self.margin.tiered || bars.is_closed() && self.venue.busy.next(0).is_some()
            }
            Prices::Ticks(ticks) => {
                let i = ticks.advance(&mut self.venue);
                let ours = self.venue.is_active(i);
                if ours {
                    self.margin.moved(&self.venue, &mut self.prices, &self.book.mark, i);
                }
                if let Some(account) = self.venue.guard.take_tripped() {
                    self.throughout(account, |venue, i, _| venue.withdraw_quotes(i));
                }
                ours
            }
        };
        if matters {
            self.enforce();
        }
        if matches!(&self.prices, Prices::Bars(bars) if bars.is_closed()) {
            for sent in std::mem::take(&mut self.waiting) {
                self.deliver(sent, true);
            }
        }
    }

    /// Closes accounts that no longer have the margin their positions need, and lets one without equity open nothing.
    /// On bars without margin tiers this happens when a bar ends.
    fn enforce(&mut self) {
        self.margin.update(&self.venue, &mut self.prices, &self.book.mark);
        for account in 0..self.book.deposits.len() {
            if self.margin.is_short(account, &self.book.deposits) {
                self.liquidate(account);
            } else if self.margin.equity(account, &self.book.deposits) <= 0.0 {
                self.throughout(account, |venue, i, _| venue.refuse_opening(i, Refusal::NoEquity));
            }
        }
    }

    /// At the last prices.
    fn liquidate(&mut self, account: usize) {
        self.throughout(account, |venue, i, price| venue.close(i, price, venue.specs[i].liquidation, made::LIQUIDATED));
        self.margin.release(account);
    }

    /// Changes what an account has at the venue, instrument by instrument, each with its last price.
    fn throughout(&mut self, account: usize, change: impl Fn(&mut Venue, usize, f64)) {
        let mut from = 0;
        while let Some((i, price)) = self.margin.next_active(account, from) {
            change(&mut self.venue, i, price);
            self.reordered(i);
            from = i + 1;
        }
    }

    fn reordered(&mut self, i: usize) {
        self.margin.reordered(&self.venue, &mut self.prices, &self.book.mark, i);
    }

    fn on_landing(&mut self) {
        let Some((account, amount)) = self.in_transit.take() else { return };
        // summed again, so that nothing on its way is exactly 0
        self.book.arriving[account] = self.in_transit.iter().filter(|t| t.0 == account).map(|t| t.1).sum();
        self.book.deposits[account] += amount;
    }

    fn on_arrival(&mut self) {
        let Some(sent) = self.sent.take() else { return };
        match (&self.prices, sent.decided) {
            (Prices::Bars(bars), Some(decided)) if bars.hides(decided) => self.waiting.push(sent),
            _ => self.deliver(sent, false),
        }
    }

    /// `closed`: on bars, right after the close it waited for, at whose price it takes.
    fn deliver(&mut self, sent: Sent, closed: bool) {
        let i = sent.instrument;
        match sent.command {
            Command::Place(order) => self.arrive(i, order, closed),
            Command::Quote { buy, order } => {
                if let Some(order) = self.venue.requote(i, buy, order) {
                    self.arrive(i, order, closed);
                }
            }
            Command::Cancel(which) => self.venue.cancel(i, which),
            Command::Amend(id, price) => match self.venue.take(i, id) {
                Some(order) => {
                    let price = self.venue.specs[i].round_price(price, order.is_buy() == (order.kind == Kind::Limit));
                    self.arrive(i, Order { price, taking: false, ..order }, closed);
                }
                None => self.venue.miss(i, id, price),
            },
        }
        let traded = self.margin.is_behind(&self.venue);
        self.reordered(i);
        if traded {
            self.enforce();
        }
    }

    /// Why the venue does not take this order, if it does not. What only reduces a position passes.
    fn objection(&mut self, i: usize, order: &Order) -> Option<Refusal> {
        if self.venue.expired[i] {
            return Some(Refusal::Expired);
        }
        if order.quote && self.venue.guard.is_frozen(i, self.venue.now) {
            return Some(Refusal::Frozen);
        }
        if !self.venue.opens(i, order) {
            return None;
        }
        self.margin.objection(&self.venue, &mut self.prices, &self.book.mark, &self.book.deposits, (i, order))
    }

    fn arrive(&mut self, i: usize, order: Order, closed: bool) {
        if let Some(why) = self.objection(i, &order) {
            return self.venue.turn_away(i, order, why);
        }
        match &mut self.prices {
            Prices::Bars(bars) => bars.arrive(&mut self.venue, i, order, self.book.mark[i], closed),
            Prices::Ticks(ticks) => ticks.arrive(&mut self.venue, i, order),
        }
        if self.settings.notify_orders && self.venue.orders[i].iter().any(|o| o.id == order.id) {
            self.venue.tell(Answer { news: Some(news::RESTING), ..Answer::new(i, order.id) });
        }
    }

    /// What the strategy hears of it, if it wants to.
    fn on_answer(&mut self) -> Option<i64> {
        let answer = self.venue.answers.take()?;
        let i = answer.instrument;
        self.book.coming[i] = self.venue.specs[i].settle_dust(self.book.coming[i] - answer.came);
        self.book.resting[i] -= answer.closed as i64;
        let frozen_until = &mut self.frozen_until[self.book.accounts()[i]];
        *frozen_until = answer.frozen_until.max(*frozen_until);
        if let Some(fill) = answer.fill {
            let (spec, fill) = (&self.venue.specs[i], &mut self.venue.fills[fill]);
            self.book.fill(spec, fill);
            fill.row = self.report.row();
            fill.held = self.book.qty[i];
            fill.made = self.report.made(&self.book, i, spec, fill.price);
            self.unvalued = true;
        }
        let fill = answer.fill.map(|fill| &self.venue.fills[fill]);
        self.quoted.heard(i, answer.order, fill.map_or(0.0, |fill| fill.qty), answer.closed);
        let event = match (fill, answer.news) {
            (Some(fill), _) => {
                self.desk.show_fill(fill);
                self.settings.notify_fills.then_some(FILL)
            }
            (None, Some(what)) => {
                self.desk.order_ref.copy_from_slice(&[i as i64, answer.order, what]);
                self.settings.notify_orders.then_some(ORDER)
            }
            _ => None,
        };
        if event.is_some() {
            self.show_marks();
        }
        event
    }

    /// What the book shows on one side down to a price. NaN when we do not know, as in runs on bars.
    pub fn depth(&self, i: usize, side: i8, price: f64) -> f64 {
        match (&self.prices, self.venue.specs.get(i)) {
            (Prices::Ticks(ticks), Some(spec)) => ticks.depth(i, side, price, spec),
            _ => f64::NAN,
        }
    }
}
