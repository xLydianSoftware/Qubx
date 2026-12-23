//! Where a resting order stands in the queue at its price. The probabilistic model follows hftbacktest's
//! `ProbQueueModel` (MIT, https://github.com/nkaz001/hftbacktest).

use serde::{Deserialize, Serialize};

/// How a level that shrinks without trades moves us forward.
#[derive(Clone, Copy)]
pub enum Queue {
    /// Whoever cancels stood behind us: only trades, and a level smaller than our place, move us.
    RiskAverse,
    /// Cancels are spread by what stands before and behind us, each raised to this power.
    Probable(f64),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Place {
    /// Quantity before us; infinite while the level is deeper than the data shows.
    pub ahead: f64,
    /// Size of our level when we last saw it.
    level: Option<f64>,
    /// Traded there since: the level's next decrease that is no cancel.
    traded: f64,
}

impl Place {
    /// At the end of a level of this size; `None` when the data does not show it.
    pub fn last(level: Option<f64>) -> Self {
        Place { ahead: level.unwrap_or(f64::INFINITY), level, traded: 0.0 }
    }

    /// A trade at our price. Returns how much of it is left for us.
    pub fn trade(&mut self, size: f64) -> f64 {
        let ours = (size - self.ahead).max(0.0);
        self.ahead = (self.ahead - size).max(0.0);
        self.traded += size;
        ours
    }

    /// A trade beyond our price: all who stood before us have traded. Returns how much of it is for us.
    pub fn pass(&mut self, size: f64) -> f64 {
        self.ahead = 0.0;
        size
    }

    /// The level's size after an update of the book.
    pub fn update(&mut self, queue: Queue, level: Option<f64>) {
        let before = std::mem::replace(&mut self.level, level);
        let traded = std::mem::take(&mut self.traded);
        let Some(size) = level else { return };
        if let (Queue::Probable(power), Some(before)) = (queue, before) {
            let cancelled = before - size - traded;
            if cancelled > 0.0 {
                let behind = (before - self.ahead).max(0.0);
                let (front, back) = (self.ahead.powf(power), behind.powf(power));
                let from_behind = if front + back > 0.0 { back / (front + back) } else { 1.0 };
                // what cannot have come from behind came from the front
                let missing = (from_behind * cancelled - behind).max(0.0);
                self.ahead = (self.ahead - (1.0 - from_behind) * cancelled - missing).max(0.0);
            }
        }
        self.ahead = self.ahead.min(size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trades_move_us_forward_and_the_rest_is_ours() {
        let mut place = Place::last(Some(10.0));
        assert_eq!(place.trade(4.0), 0.0);
        assert_eq!(place.ahead, 6.0);
        assert_eq!(place.trade(7.0), 1.0);
    }

    #[test]
    fn a_cancel_moves_only_the_probable_place() {
        let shrink = |queue| {
            let mut place = Place::last(Some(6.0));
            place.update(queue, Some(10.0)); // 4 joined behind us
            place.update(queue, Some(8.0)); // 2 cancelled, 0.4 of them behind
            place.ahead
        };
        assert_eq!(shrink(Queue::RiskAverse), 6.0);
        assert!((shrink(Queue::Probable(1.0)) - 4.8).abs() < 1e-12);
    }

    #[test]
    fn a_decrease_by_trades_is_not_counted_twice() {
        let mut place = Place::last(Some(10.0));
        place.trade(4.0);
        place.update(Queue::Probable(1.0), Some(6.0));
        assert_eq!(place.ahead, 6.0);
    }

    #[test]
    fn an_unseen_level_is_joined_at_its_end_once_seen() {
        let mut place = Place::last(None);
        assert_eq!(place.trade(1e9), 0.0);
        place.update(Queue::RiskAverse, Some(5.0));
        assert_eq!(place.trade(6.0), 1.0);
    }
}
