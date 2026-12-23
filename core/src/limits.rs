//! How many messages each account may send. What is beyond is refused; a cancel never is, but uses up the same allowance.

/// `most` messages at once, one more every `interval` ns.
#[derive(Clone, Copy)]
pub struct Bucket {
    pub most: i64,
    pub interval: i64,
    /// When all of `most` may be sent again.
    pub full_at: i64,
}

impl Bucket {
    pub fn new((most, interval): (i64, i64)) -> Self {
        Bucket { most, interval, full_at: i64::MIN }
    }

    fn left(&self, now: i64) -> i64 {
        self.most - (self.full_at.max(now) - now + self.interval - 1) / self.interval
    }

    fn take(&mut self, now: i64) -> bool {
        let free = self.left(now) > 0;
        if free {
            self.full_at = self.full_at.max(now) + self.interval;
        }
        free
    }
}

#[derive(Clone)]
pub struct Limit {
    pub orders: Bucket,
    /// Quotes of up to `batch` instruments travel as one message. Without it each side of a quote is an order.
    pub quotes: Option<(Bucket, usize)>,
}

pub struct Limits {
    /// The account that holds each instrument.
    account: Vec<usize>,
    /// Per account.
    limits: Vec<Option<Limit>>,
    /// Per account, how many instruments the message being filled has quotes of, and the last one.
    message: Vec<(usize, usize)>,
}

impl Limits {
    pub fn new(account: Vec<usize>, limits: Vec<Option<Limit>>) -> Self {
        Limits { account, message: vec![(0, 0); limits.len()], limits }
    }

    fn of(&mut self, i: usize) -> Option<(&mut Limit, &mut (usize, usize))> {
        let account = self.account[i];
        Some((self.limits[account].as_mut()?, &mut self.message[account]))
    }

    /// Whether an order or a cancel of instrument `i` may go now.
    pub fn order(&mut self, i: usize, now: i64) -> bool {
        self.of(i).is_none_or(|(limit, _)| limit.orders.take(now))
    }

    /// Whether one side of a quote may go now. Both sides of an instrument take one place in a message.
    pub fn quote(&mut self, i: usize, now: i64) -> bool {
        let Some((limit, message)) = self.of(i) else { return true };
        let Some((quotes, batch)) = &mut limit.quotes else { return limit.orders.take(now) };
        let (filled, last) = *message;
        if filled > 0 && last == i {
            return true;
        }
        let goes = filled % *batch != 0 || quotes.take(now);
        if goes {
            *message = (filled + 1, i);
        }
        goes
    }

    /// The commands of a callback are sent: the next quote starts a message.
    pub fn close_messages(&mut self) {
        self.message.fill((0, 0));
    }

    /// How many orders, and quotes of how many instruments, an account may send now.
    pub fn left(&self, account: usize, now: i64) -> (f64, f64) {
        let Some(limit) = &self.limits[account] else { return (f64::INFINITY, f64::INFINITY) };
        let orders = limit.orders.left(now);
        let quotes = match &limit.quotes {
            Some((bucket, batch)) => bucket.left(now) * *batch as i64,
            None => orders / 2,
        };
        (orders as f64, quotes as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bucket_fills_up_one_by_one() {
        let mut bucket = Bucket::new((2, 10));
        assert_eq!(
            [0, 0, 0, 9, 10, 10, 19, 20].map(|t| bucket.take(t)),
            [true, true, false, false, true, false, false, true]
        );
        assert_eq!([20, 30, 39, 40, 900].map(|t| bucket.left(t)), [0, 1, 1, 2, 2]);
    }

    #[test]
    fn quotes_share_messages_within_a_callback() {
        let limit = Limit { orders: Bucket::new((1, 10)), quotes: Some((Bucket::new((2, 10)), 2)) };
        let mut limits = Limits::new(vec![0; 9], vec![Some(limit)]);
        // two instruments a message, both sides count once
        assert_eq!([1, 1, 2, 3, 4, 4, 5].map(|i| limits.quote(i, 0)), [true, true, true, true, true, true, false]);
        limits.close_messages();
        assert_eq!([(1, 9), (1, 10), (2, 10), (3, 10)].map(|(i, t)| limits.quote(i, t)), [false, true, true, false]);
        assert!(limits.order(1, 10) && !limits.order(1, 10));
    }
}
