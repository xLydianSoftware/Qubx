//! How long messages take between us and the venues, one way.

pub struct Delays {
    /// Which profile holds for each instrument.
    profile: Vec<usize>,
    profiles: Vec<Profile>,
    /// Per instrument, when its last message arrives. Messages of an instrument never overtake each other.
    last: Vec<i64>,
}

/// From each time in `since` on, messages sent take the delay beside it. The first also holds before.
pub struct Profile {
    pub since: Vec<i64>,
    pub delay: Vec<i64>,
    pub now: usize,
}

impl Delays {
    pub fn new(profile: Vec<usize>, profiles: Vec<Profile>) -> Self {
        Delays { last: vec![i64::MIN; profile.len()], profile, profiles }
    }

    /// When a message of instrument `i` sent at `time` arrives. Times never go back.
    pub fn arrival(&mut self, i: usize, time: i64) -> i64 {
        let profile = &mut self.profiles[self.profile[i]];
        while profile.since.get(profile.now + 1).is_some_and(|&since| since <= time) {
            profile.now += 1;
        }
        self.last[i] = self.last[i].max(time + profile.delay[profile.now]);
        self.last[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shorter_delay_does_not_overtake_on_the_same_instrument() {
        let profile = Profile { since: vec![10, 20, 30], delay: vec![3, 9, 1], now: 0 };
        let mut delays = Delays::new(vec![0, 0], vec![profile]);
        assert_eq!(delays.arrival(0, 5), 8);
        assert_eq!(delays.arrival(0, 29), 38);
        assert_eq!(delays.arrival(0, 30), 38);
        assert_eq!(delays.arrival(1, 30), 31);
        assert_eq!(delays.arrival(0, 40), 41);
    }
}
