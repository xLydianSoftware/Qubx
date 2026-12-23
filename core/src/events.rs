//! Trades, quotes and order book updates as rows, and the two orders in which a run goes through them.

/// Kinds of rows, mirrored in `qx/events.py`. Others are only passed on to the strategy.
pub mod kind {
    /// `side` took `size` at `price`.
    pub const TRADE: i8 = 0;
    /// The best level of `side`.
    pub const QUOTE: i8 = 1;
    /// The size of one level of `side`; zero removes it.
    pub const LEVEL: i8 = 2;
    /// Forget the levels of `side`: a snapshot follows.
    pub const CLEAR: i8 = 3;
    /// The venue's own mark price.
    pub const MARK: i8 = 4;
    pub const LAST: i8 = 31;
}

/// Columns, one row per event, by venue time. They point into numpy arrays the Python `Kernel` keeps alive.
pub struct Events {
    pub time: &'static [i64],
    /// When we see it.
    pub seen: &'static [i64],
    /// Rows by `seen`, when that is another order.
    pub by_seen: Option<&'static [i64]>,
    pub instrument: &'static [i32],
    pub kind: &'static [i8],
    /// +1 for bids and buyers, -1 for asks and sellers.
    pub side: &'static [i8],
    pub price: &'static [f64],
    pub size: &'static [f64],
}

impl Events {
    /// Everything the engine relies on is checked here, once. Adds to `kinds` what each instrument has.
    fn check(&self, kinds: &mut [u32]) -> Result<(), String> {
        let rows = self.time.len();
        let lengths = [self.seen, self.by_seen.unwrap_or(self.seen)].map(|c| c.len());
        let more = [self.instrument.len(), self.kind.len(), self.side.len(), self.price.len(), self.size.len()];
        if lengths.iter().chain(&more).any(|&length| length != rows) {
            return Err("the columns differ in length".into());
        }
        for k in 0..rows {
            let (i, kind, size) = (self.instrument[k], self.kind[k], self.size[k]);
            let wrong = if k > 0 && self.time[k] < self.time[k - 1] {
                "is earlier than the one before"
            } else if self.seen[k] < self.time[k] {
                "was seen before it happened"
            } else if self.by_seen.is_none() && k > 0 && self.seen[k] < self.seen[k - 1] {
                "was seen before the one before it: `by_seen` must give the order"
            } else if i < 0 || i as usize >= kinds.len() {
                "is of an instrument the market does not have"
            } else if !(0..=kind::LAST).contains(&kind) {
                "has a kind outside 0..31"
            } else if kind <= kind::CLEAR && self.side[k].abs() != 1 {
                "needs a side, 1 or -1"
            } else if kind <= kind::LEVEL && !(size >= 0.0 && (size == 0.0 || self.price[k].is_finite())) {
                "has no valid price and size"
            } else {
                kinds[i as usize] |= 1 << kind;
                continue;
            };
            return Err(format!("row {k} {wrong}"));
        }
        if let Some(order) = self.by_seen {
            let place = |k: i64| usize::try_from(k).ok().and_then(|k| Some((*self.seen.get(k)?, k)));
            let increases = |pair: &[i64]| place(pair[0]) < place(pair[1]) && place(pair[0]).is_some();
            if !order.windows(2).all(increases) || order.first().is_some_and(|&k| place(k).is_none()) {
                return Err("`by_seen` is not the order in which the events were seen".into());
            }
        }
        Ok(())
    }

    /// Two rows that are one update of a book.
    pub fn same_update(&self, a: usize, b: usize) -> bool {
        let book = |k: i8| (kind::QUOTE..=kind::CLEAR).contains(&k);
        self.instrument[a] == self.instrument[b]
            && self.time[a] == self.time[b]
            && self.seen[a] == self.seen[b]
            && book(self.kind[a])
            && book(self.kind[b])
    }

    fn row_seen(&self, k: usize) -> usize {
        self.by_seen.map_or(k, |rows| rows[k] as usize)
    }
}

/// Chunks of rows, one after the other in time, read in two orders: as things happen and as we see them. What happened
/// at the end of a chunk may be seen after the start of the next.
pub struct Feed {
    chunks: Vec<Events>,
    /// The chunk and row that happens next.
    happens: (usize, usize),
    /// How many rows of each chunk we have seen.
    seen: Vec<usize>,
    /// The chunk we see next, when, and the time from which another chunk may come first.
    seeing: usize,
    next_seen: Option<i64>,
    until: i64,
}

impl Feed {
    /// Also returns the kinds each of `n` instruments has, as bits.
    pub fn new(chunks: Vec<Events>, n: usize) -> Result<(Self, Vec<u32>), String> {
        let mut kinds = vec![0u32; n];
        for (c, chunk) in chunks.iter().enumerate() {
            chunk.check(&mut kinds).map_err(|why| format!("events, chunk {c}: {why}"))?;
        }
        let twice = 1 << kind::QUOTE | 1 << kind::LEVEL;
        if let Some(i) = kinds.iter().position(|k| k & twice == twice) {
            return Err(format!("instrument {i} has quotes and levels, which tell the same book twice"));
        }
        let chunks: Vec<_> = chunks.into_iter().filter(|chunk| !chunk.time.is_empty()).collect();
        if chunks.windows(2).any(|pair| pair[0].time.last() >= pair[1].time.first()) {
            return Err("every chunk of events must begin later than the one before it ends".into());
        }
        let seen = vec![0; chunks.len()];
        let mut feed = Feed { chunks, happens: (0, 0), seen, seeing: 0, next_seen: None, until: i64::MIN };
        feed.choose();
        Ok((feed, kinds))
    }

    pub fn next(&self) -> Option<i64> {
        let (chunk, row) = self.happens;
        self.chunks.get(chunk).map(|events| events.time[row])
    }

    pub fn next_seen(&self) -> Option<i64> {
        self.next_seen
    }

    /// The rows from the next one on, and the first of them. Only when there is a `next`.
    pub fn happening(&self) -> (&Events, usize) {
        (&self.chunks[self.happens.0], self.happens.1)
    }

    /// The rows we are reading, the next we see first. Only when there is a `next_seen`.
    pub fn seeing(&self) -> (&Events, impl Iterator<Item = usize> + '_) {
        let events = &self.chunks[self.seeing];
        (events, (self.seen[self.seeing]..events.time.len()).map(|k| events.row_seen(k)))
    }

    pub fn happened(&mut self, rows: usize) {
        self.happens.1 += rows;
        if self.happens.1 == self.chunks[self.happens.0].time.len() {
            self.happens = (self.happens.0 + 1, 0);
        }
    }

    pub fn saw(&mut self, rows: usize) {
        self.seen[self.seeing] += rows;
        self.next_seen = self.first_unseen(self.seeing);
        if self.next_seen.is_none_or(|time| time >= self.until) {
            self.choose();
        }
    }

    fn first_unseen(&self, chunk: usize) -> Option<i64> {
        let (events, k) = (&self.chunks[chunk], self.seen[chunk]);
        (k < events.time.len()).then(|| events.seen[events.row_seen(k)])
    }

    /// The chunk to read on from; the earlier one when two are seen at the same time.
    fn choose(&mut self) {
        (self.next_seen, self.until) = (None, i64::MAX);
        for chunk in 0..self.chunks.len() {
            let Some(time) = self.first_unseen(chunk) else { continue };
            match self.next_seen {
                Some(first) if first <= time => self.until = self.until.min(time),
                first => {
                    self.until = first.unwrap_or(i64::MAX);
                    (self.seeing, self.next_seen) = (chunk, Some(time));
                }
            }
        }
    }
}
