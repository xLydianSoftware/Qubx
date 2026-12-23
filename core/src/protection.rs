//! Market maker protection: once an account's quotes have traded too much in a short time, the venue withdraws them all
//! and takes no new ones for a while.

#[derive(Clone, Copy)]
pub struct Protection {
    /// Quantity traded, bought and sold added up, that sets it off.
    pub quantity: f64,
    /// How long trades count together from the first one on, and how long no quotes are taken, in ns.
    pub within: i64,
    pub frozen: i64,
}

pub struct Guard {
    /// The account that holds each instrument.
    account: Vec<usize>,
    /// Per account.
    rules: Vec<Option<Protection>>,
    /// Per account, when the first trade that counts was, and the sum since.
    traded: Vec<(i64, f64)>,
    frozen_until: Vec<i64>,
    /// The account of the last trade that set it off, until the quotes are withdrawn.
    tripped: Option<usize>,
}

impl Guard {
    pub fn new(account: Vec<usize>, rules: Vec<Option<Protection>>) -> Self {
        let n = rules.len();
        Guard { account, rules, traded: vec![(0, 0.0); n], frozen_until: vec![i64::MIN; n], tripped: None }
    }

    /// A quote of instrument `i` traded. Returns until when the account is frozen, if that set it off.
    pub fn count(&mut self, i: usize, qty: f64, now: i64) -> i64 {
        let account = self.account[i];
        let Some(rule) = self.rules[account] else { return i64::MIN };
        let (first, sum) = &mut self.traded[account];
        if *sum == 0.0 || now - *first > rule.within {
            (*first, *sum) = (now, 0.0);
        }
        *sum += qty.abs();
        if *sum < rule.quantity {
            return i64::MIN;
        }
        *sum = 0.0;
        self.frozen_until[account] = now + rule.frozen;
        self.tripped = Some(account);
        now + rule.frozen
    }

    pub fn is_frozen(&self, i: usize, now: i64) -> bool {
        now < self.frozen_until[self.account[i]]
    }

    /// The account whose quotes are to be withdrawn; once.
    pub fn take_tripped(&mut self) -> Option<usize> {
        self.tripped.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trades_count_together_from_the_first_one_on() {
        let rule = Protection { quantity: 3.0, within: 10, frozen: 5 };
        let mut guard = Guard::new(vec![0, 0], vec![Some(rule)]);
        // at 11 the first two no longer count
        let calls = [(0, 1.0, 0), (1, -1.0, 10), (0, 1.0, 11), (0, -1.0, 12)];
        assert!(calls.iter().all(|&(i, qty, now)| guard.count(i, qty, now) == i64::MIN));
        assert!(guard.take_tripped().is_none());
        assert_eq!(guard.count(1, 1.0, 21), 26);
        assert_eq!((guard.take_tripped(), guard.take_tripped()), (Some(0), None));
        assert!(guard.is_frozen(0, 25) && !guard.is_frozen(0, 26));
    }
}
