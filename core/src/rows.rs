//! Rows of the strategy's own streams. The engine only says when each is known; what is in them it never sees.

/// Kinds of events from here on are streams, mirrored in `qx/simulate.py`.
pub const STREAMS: i64 = 32;

pub struct Stream {
    /// When each row is known, in that order.
    pub time: &'static [i64],
    pub instrument: &'static [i64],
    /// Per instrument, whether the strategy listens.
    pub wakes: Vec<bool>,
}

pub struct Rows {
    streams: Vec<Stream>,
    /// The next row of each.
    at: Vec<usize>,
    /// The next time, and the stream that has it: the first of those with the same.
    next: Option<(i64, usize)>,
}

impl Rows {
    pub fn new(streams: Vec<Stream>) -> Result<Self, String> {
        for (s, stream) in streams.iter().enumerate() {
            let known = |&i: &i64| usize::try_from(i).is_ok_and(|i| i < stream.wakes.len());
            if stream.time.len() != stream.instrument.len() || !stream.instrument.iter().all(known) {
                return Err(format!("stream {s} has rows of instruments that do not exist"));
            }
            if stream.time.windows(2).any(|pair| pair[1] < pair[0]) {
                return Err(format!("the rows of stream {s} are not in the order they were known"));
            }
        }
        let mut rows = Rows { at: vec![0; streams.len()], streams, next: None };
        rows.choose();
        Ok(rows)
    }

    pub fn next(&self) -> Option<i64> {
        self.next.map(|(time, _)| time)
    }

    /// The kind, instrument and row that is known next, if the strategy listens to it.
    pub fn take(&mut self) -> Option<(i64, i64, i64)> {
        let (_, s) = self.next?;
        let (stream, row) = (&self.streams[s], self.at[s]);
        let instrument = stream.instrument[row];
        let wakes = stream.wakes[instrument as usize];
        self.at[s] += 1;
        self.choose();
        wakes.then_some((STREAMS + s as i64, instrument, row as i64))
    }

    fn choose(&mut self) {
        let heads = self.streams.iter().zip(&self.at).enumerate();
        self.next = heads.filter_map(|(s, (stream, &row))| Some((*stream.time.get(row)?, s))).min();
    }
}
