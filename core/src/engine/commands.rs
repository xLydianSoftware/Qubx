//! What becomes of the commands of a callback when it returns: checked, counted and sent, or refused.

use super::{Engine, Sent};
use crate::desk::Written;
use crate::order::{code, Command, Kind, Order, Refusal, Which};
use crate::report::Refused;
use crate::venue::Answer;

impl Engine {
    /// Sends the commands the last callback wrote. False when one of them makes no sense.
    pub(super) fn send(&mut self) -> bool {
        let known = (0..self.desk.count[0] as usize).all(|c| self.carry_out(self.desk.written(c)));
        self.desk.count[0] = 0;
        self.settings.limits.close_messages();
        known
    }

    fn carry_out(&mut self, written: Written) -> bool {
        let Written { id, code, instrument: i, qty, price, tag } = written;
        let places = if code == code::TRANSFER { self.book.deposits.len() } else { self.book.qty.len() };
        if i >= places {
            return false;
        }
        if self.deciding && code != code::TRANSFER && self.late[i] {
            return true;
        }
        let now = self.desk.now[0];
        let order = |kind| Order {
            sent: now,
            reduce_only: code & code::REDUCE_ONLY != 0,
            post_only: code & code::POST_ONLY != 0,
            immediate: code & code::IMMEDIATE != 0,
            ..Order::new(id, kind, qty, price, tag)
        };
        match code & (code::REDUCE_ONLY - 1) {
            code::MARKET => self.place(i, order(Kind::Market)),
            code::LIMIT => self.place(i, order(Kind::Limit)),
            code::STOP => self.place(i, order(Kind::Stop)),
            code::TARGET => {
                let held = self.book.qty[i] + self.book.coming[i];
                let reduce_only = held * qty >= 0.0 && qty.abs() < held.abs();
                self.place(i, Order { qty: qty - held, reduce_only, ..order(Kind::Market) });
            }
            code::QUOTE_BID => self.quote(i, true, order(Kind::Limit)),
            code::QUOTE_ASK => self.quote(i, false, order(Kind::Limit)),
            code::CANCEL => self.cancel(i, Which::Order(tag)),
            code::CANCEL_ALL => self.cancel(i, Which::All),
            code::CANCEL_TAG => self.cancel(i, Which::Tag(tag)),
            code::CANCEL_OPENING => self.cancel(i, Which::Opening),
            code::OUTSIDE => self.refuse(i, &order(Kind::Market), Refusal::Outside),
            code::AMEND => self.amend(i, tag, price),
            code::TRANSFER if self.book.same_currency(i, tag as usize) => {
                if let Err(why) = self.transfer(i, tag as usize, qty) {
                    let account = self.book.qty.len() + i;
                    self.venue.refused.push(Refused::new(now, account, &order(Kind::Market), why));
                }
            }
            _ => return false,
        }
        true
    }

    fn transfer(&mut self, source: usize, target: usize, amount: f64) -> Result<(), Refusal> {
        let terms = self.settings.transfers;
        let lands = amount - amount * terms.rate - terms.flat;
        self.look();
        if !(amount > 0.0 && amount.is_finite()) {
            return Err(Refusal::InvalidQuantity);
        }
        if lands <= 0.0 {
            return Err(Refusal::BelowFee);
        }
        if amount > self.book.equity[source] - self.margin.used(&self.book, &self.venue.specs, source) {
            return Err(Refusal::NotEnoughMoney);
        }
        self.book.deposits[source] -= amount;
        self.book.arriving[target] += lands;
        self.in_transit.send(self.desk.now[0] + terms.delay, (target, lands));
        Ok(())
    }

    fn dispatch(&mut self, i: usize, command: Command) {
        let arrives = self.delays.arrival(i, self.desk.now[0]);
        let decided = (!self.reacting).then_some(self.desk.now[0]);
        self.sent.send(arrives, Sent { instrument: i, command, decided });
    }

    fn cancel(&mut self, i: usize, which: Which) {
        self.quoted.doubt(i);
        self.settings.limits.order(i, self.desk.now[0]);
        self.dispatch(i, Command::Cancel(which));
    }

    fn amend(&mut self, i: usize, id: i64, price: f64) {
        self.quoted.doubt(i);
        let refused = match () {
            _ if !(price > 0.0 && price.is_finite()) => Refusal::InvalidPrice,
            _ if self.settings.limits.order(i, self.desk.now[0]) => return self.dispatch(i, Command::Amend(id, price)),
            _ => Refusal::TooManyMessages,
        };
        let nothing = Order::new(id, Kind::Limit, 0.0, price, 0);
        self.venue.refused.push(Refused::new(self.desk.now[0], i, &nothing, refused));
    }

    fn place(&mut self, i: usize, asked: Order) {
        match self.checked(i, asked) {
            Ok(order) if order.qty == 0.0 => {}
            Ok(order) if self.settings.limits.order(i, self.desk.now[0]) => {
                self.book.resting[i] += 1;
                self.book.coming[i] += if order.kind == Kind::Market { order.qty } else { 0.0 };
                self.dispatch(i, Command::Place(order));
            }
            Ok(order) => self.refuse(i, &order, Refusal::TooManyMessages),
            Err(why) => self.refuse(i, &asked, why),
        }
    }

    /// An order that is never sent.
    fn refuse(&mut self, i: usize, order: &Order, why: Refusal) {
        let now = self.desk.now[0];
        self.venue.refused.push(Refused::new(now, i, order, why));
        if self.settings.notify_orders {
            self.venue.answers.send(now, Answer { news: Some(why as i64), ..Answer::new(i, order.id) });
        }
    }

    /// `asked` has the size of the quote; without a size or a price the side is withdrawn. Not sent if nothing
    /// changes; refused for too many messages, the old quote stays.
    fn quote(&mut self, i: usize, buy: bool, asked: Order) {
        let qty = if asked.price.is_nan() { 0.0 } else { asked.qty.abs() * if buy { 1.0 } else { -1.0 } };
        let mut order = Order { qty, post_only: true, quote: true, ..asked };
        if qty != 0.0 {
            order = self.checked(i, order).unwrap_or_else(|why| {
                self.refuse(i, &order, why);
                Order { qty: 0.0, ..order }
            });
        }
        if self.quoted.stands(i, buy, &order) {
            return;
        }
        if !self.settings.limits.quote(i, self.desk.now[0]) && order.qty != 0.0 {
            return self.refuse(i, &order, Refusal::TooManyMessages);
        }
        self.quoted.sent(i, buy, &order);
        self.book.resting[i] += (order.qty != 0.0) as i64;
        self.dispatch(i, Command::Quote { buy, order });
    }

    /// The order rounded to the instrument's grid, if it is one the venue would take.
    fn checked(&self, i: usize, asked: Order) -> Result<Order, Refusal> {
        let (spec, mark) = (&self.venue.specs[i], self.book.mark[i]);
        let mut order = asked;
        if !asked.qty.is_finite() {
            return Err(Refusal::InvalidQuantity);
        }
        if asked.kind == Kind::Market {
            if mark.is_nan() && asked.qty != 0.0 {
                return Err(Refusal::NoPrice);
            }
        } else if !(asked.price > 0.0 && asked.price.is_finite()) {
            return Err(Refusal::InvalidPrice);
        } else {
            order.price = spec.round_price(asked.price, asked.is_buy() == (asked.kind == Kind::Limit));
        }
        order.qty = spec.round_qty(asked.qty);
        if order.qty == 0.0 && asked.qty != 0.0 {
            return Err(Refusal::BelowLot);
        }
        let at = if order.kind == Kind::Market { mark } else { order.price };
        if order.qty != 0.0 && !order.reduce_only && spec.notional(order.qty, at) < spec.min_notional {
            return Err(Refusal::BelowMinNotional);
        }
        Ok(order)
    }
}
