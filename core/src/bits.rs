//! A set of instruments, walked in ascending order without visiting the others.

pub struct Bits(Vec<u64>);

impl Bits {
    pub fn new(n: usize) -> Self {
        Bits(vec![0; n.div_ceil(64)])
    }

    pub fn set(&mut self, i: usize, on: bool) {
        let bit = 1 << (i % 64);
        if on {
            self.0[i / 64] |= bit;
        } else {
            self.0[i / 64] &= !bit;
        }
    }

    /// The first member at or after `i`. The set may change between calls.
    pub fn next(&self, i: usize) -> Option<usize> {
        let mut word = i / 64;
        let mut bits = self.0.get(word)? & (u64::MAX << (i % 64));
        while bits == 0 {
            word += 1;
            bits = *self.0.get(word)?;
        }
        Some(word * 64 + bits.trailing_zeros() as usize)
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.next(0), |&i| self.next(i + 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_members_in_order() {
        let mut set = Bits::new(130);
        for i in [129, 0, 64, 63] {
            set.set(i, true);
        }
        set.set(63, false);
        assert_eq!(set.iter().collect::<Vec<_>>(), [0, 64, 129]);
    }
}
