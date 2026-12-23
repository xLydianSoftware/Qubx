//! Things on their way, by time of arrival.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Transit<T>(VecDeque<(i64, T)>);

impl<T> Transit<T> {
    pub fn new() -> Self {
        Transit(VecDeque::new())
    }

    /// Behind everything that arrives by then. Ways differ little in length, so its place is near the end.
    pub fn send(&mut self, arrives: i64, item: T) {
        let mut place = self.0.len();
        while place > 0 && self.0[place - 1].0 > arrives {
            place -= 1;
        }
        self.0.insert(place, (arrives, item));
    }

    pub fn next(&self) -> Option<i64> {
        self.0.front().map(|item| item.0)
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter().map(|item| &item.1)
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.0.iter_mut().map(|item| &mut item.1)
    }

    pub fn take(&mut self) -> Option<T> {
        self.0.pop_front().map(|item| item.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_to_arrive_comes_first_and_equals_keep_their_order() {
        let mut transit = Transit::new();
        for (at, name) in [(5, "a"), (9, "b"), (5, "c"), (1, "d")] {
            transit.send(at, name);
        }
        assert_eq!(transit.next(), Some(1));
        let order: Vec<_> = std::iter::from_fn(|| transit.take()).collect();
        assert_eq!(order, ["d", "a", "c", "b"]);
    }
}
