//! One side of an order book. Prices are ranks: ticks for bids, minus ticks for asks, so more is always better.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub rank: i64,
    pub size: f64,
}

/// Levels from worst to best: updates are near the best, which is the cheap end of a vector. A level that empties stays,
/// with no size, since most come back; only the best is never empty.
#[derive(Clone, Default)]
pub struct Side {
    levels: Vec<Level>,
    /// What we took from levels that the data has not renewed: it still shows them whole.
    taken: Vec<Level>,
    /// The data shows only the best level.
    top_only: bool,
    /// The data has told of this side since the start, or since it was cleared.
    known: bool,
}

/// What the data shows at a price or better, whatever we took of it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shown {
    /// Of the best level; the lowest number when there is nothing.
    rank: i64,
    size: f64,
}

impl Shown {
    pub const NOTHING: Shown = Shown { rank: i64::MIN, size: 0.0 };
}

impl Side {
    pub fn best(&self) -> Option<Level> {
        self.levels.last().copied()
    }

    /// Nothing is known any more, which is not the same as nothing being there.
    pub fn clear(&mut self) {
        self.known = false;
        self.levels.clear();
        self.taken.clear();
    }

    /// The best level is now this one, and nothing is known of the others.
    pub fn quote(&mut self, rank: i64, size: f64) {
        self.top_only = true;
        self.clear();
        self.known = true;
        if size > 0.0 {
            self.levels.push(Level { rank, size });
        }
    }

    /// The level at `rank` now has this size; zero removes it.
    pub fn set(&mut self, rank: i64, size: f64) {
        self.known = true;
        self.taken.retain(|level| level.rank != rank);
        let k = self.place(rank);
        match self.levels.get_mut(k) {
            Some(level) if level.rank == rank => level.size = size,
            _ if size > 0.0 => self.levels.insert(k, Level { rank, size }),
            _ => {}
        }
        self.drop_empty();
    }

    fn drop_empty(&mut self) {
        while self.levels.last().is_some_and(|best| best.size <= 0.0) {
            self.levels.pop();
        }
    }

    /// Size at `rank`; `None` for a level the data does not show.
    pub fn size_at(&self, rank: i64) -> Option<f64> {
        match self.best() {
            _ if !self.known => None,
            Some(best) if best.rank == rank => Some(best.size),
            Some(best) if best.rank > rank && self.top_only => None,
            _ => Some(self.levels.get(self.place(rank)).filter(|l| l.rank == rank).map_or(0.0, |l| l.size)),
        }
    }

    /// All that stands at `rank` or better; `None` when the data does not show it.
    pub fn down_to(&self, rank: i64) -> Option<f64> {
        let seen = self.known && !self.top_only || self.best().is_some_and(|best| best.rank <= rank);
        seen.then(|| self.levels[self.place(rank)..].iter().map(|l| l.size).sum())
    }

    /// What the data shows at `rank` or better.
    pub fn shown(&self, rank: i64) -> Shown {
        if self.taken.is_empty() && self.best().is_none_or(|best| best.rank < rank) {
            return Shown::NOTHING;
        }
        let levels = self.levels[self.place(rank)..].iter().chain(self.taken.iter().filter(|l| l.rank >= rank));
        levels.fold(Shown::NOTHING, |all, l| Shown { rank: all.rank.max(l.rank), size: all.size + l.size })
    }

    /// How much of what is shown now came since `before`. Of a best level alone: all of it when it is better than the
    /// last one, and nothing when it is worse, since it may have stood there unseen.
    pub fn came(&self, before: Shown, now: Shown) -> f64 {
        match now.rank.cmp(&before.rank) {
            Ordering::Greater if self.top_only => now.size,
            Ordering::Less if self.top_only => 0.0,
            _ => (now.size - before.size).max(0.0),
        }
    }

    /// Removes `qty` from the best level, until the data says otherwise.
    pub fn take(&mut self, qty: f64) {
        if let Some(best) = self.levels.last_mut() {
            self.taken.push(Level { rank: best.rank, size: qty });
            best.size -= qty;
            if best.size <= 1e-9 * qty {
                best.size = 0.0;
            }
        }
        self.drop_empty();
    }

    /// Removes `qty` from the best levels down.
    pub fn take_down(&mut self, mut qty: f64) {
        while let Some(best) = self.best().filter(|_| qty > 0.0) {
            self.take(qty.min(best.size));
            qty -= best.size;
        }
    }

    /// Index of the first level at least as good as `rank`. Looks in steps that double, starting at the best level.
    fn place(&self, rank: i64) -> usize {
        let (mut end, mut step) = (self.levels.len(), 1);
        loop {
            let start = end.saturating_sub(step);
            if start == 0 || self.levels[start].rank < rank {
                return start + self.levels[start..end].partition_point(|l| l.rank < rank);
            }
            (end, step) = (start, 2 * step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_stay_sorted() {
        let mut side = Side::default();
        for (rank, size) in [(5, 1.0), (7, 2.0), (6, 3.0), (7, 0.0), (9, 0.0)] {
            side.set(rank, size);
        }
        assert_eq!(side.best(), Some(Level { rank: 6, size: 3.0 }));
        assert_eq!([5, 6, 7, 8].map(|r| side.size_at(r)), [1.0, 3.0, 0.0, 0.0].map(Some));
        assert_eq!([4, 5, 6, 7].map(|r| side.down_to(r)), [4.0, 4.0, 3.0, 0.0].map(Some));
    }

    #[test]
    fn an_empty_level_is_never_the_best() {
        let mut side = Side::default();
        for (rank, size) in [(5, 1.0), (6, 2.0), (7, 3.0), (6, 0.0), (5, 0.0), (4, 4.0)] {
            side.set(rank, size);
        }
        assert_eq!(side.size_at(6), Some(0.0));
        side.take(3.0);
        assert_eq!(side.best(), Some(Level { rank: 4, size: 4.0 }));
        side.set(4, 0.0);
        assert_eq!(side.best(), None);
    }

    #[test]
    fn a_level_is_found_however_deep() {
        let mut side = Side::default();
        for k in 0..100 {
            side.set((k * 37) % 100 * 2, k as f64 + 1.0);
        }
        for k in 0..100 {
            assert_eq!(side.size_at((k * 37) % 100 * 2), Some(k as f64 + 1.0));
            assert_eq!(side.size_at((k * 37) % 100 * 2 + 1), Some(0.0));
        }
    }

    #[test]
    fn a_cleared_side_is_unknown_and_not_empty() {
        let mut side = Side::default();
        assert_eq!((side.size_at(5), side.down_to(5)), (None, None));
        side.set(5, 4.0);
        side.set(5, 0.0);
        assert_eq!((side.size_at(5), side.down_to(5)), (Some(0.0), Some(0.0)));
        side.clear();
        assert_eq!((side.best(), side.size_at(5), side.down_to(5)), (None, None, None));
    }

    #[test]
    fn what_we_took_is_still_shown() {
        let mut side = Side::default();
        side.set(5, 4.0);
        side.set(6, 1.0);
        let before = side.shown(5);
        side.take(1.0);
        side.take(3.0);
        assert_eq!(side.best(), Some(Level { rank: 5, size: 1.0 }));
        assert_eq!(side.shown(5), before);
        side.set(6, 3.0); // the data renews one level: two more came
        assert_eq!(side.came(before, side.shown(5)), 2.0);
        assert_eq!(side.shown(7), Shown::NOTHING);
    }

    #[test]
    fn of_a_best_level_alone_only_a_better_one_is_all_new() {
        let mut side = Side::default();
        let mut quote = |rank, size| {
            let before = side.shown(5);
            side.quote(rank, size);
            side.came(before, side.shown(5))
        };
        let came = [(4, 9.0), (5, 3.0), (5, 5.0), (5, 2.0), (6, 2.0), (5, 8.0)].map(|(rank, size)| quote(rank, size));
        assert_eq!(came, [0.0, 3.0, 2.0, 0.0, 2.0, 0.0]);
    }

    #[test]
    fn a_quote_says_nothing_about_deeper_levels() {
        let mut side = Side::default();
        side.quote(5, 1.0);
        assert_eq!([4, 5, 6].map(|r| side.size_at(r)), [None, Some(1.0), Some(0.0)]);
        assert_eq!([4, 5, 6].map(|r| side.down_to(r)), [None, Some(1.0), Some(0.0)]);
    }
}
