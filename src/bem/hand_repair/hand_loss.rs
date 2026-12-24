//! Exact nonnegative sum of finite f32 logit magnitudes in units of 2^-149.
//! Exact objective for bounded hand-repair candidates, not a physical cost model.
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Loss([u64; 5]);

impl Loss {
    pub(crate) const ZERO: Self = Self([0; 5]);

    /// Ignore sign; reject Inf/NaN. Subnormals, +/-0 and all finite values
    /// are represented exactly, without performing a floating operation.
    pub(crate) fn from_abs_bits(bits: u32) -> Option<Self> {
        let exp = ((bits >> 23) & 0xff) as usize;
        let fraction = u64::from(bits & 0x7fffff);
        let (sig, shift) = match exp {
            0 => (fraction, 0),
            255 => return None,
            _ => (fraction | (1 << 23), exp - 1),
        };
        let (word, offset) = (shift / 64, shift % 64);
        let mut limbs = [0u64; 5];
        limbs[word] = sig << offset;
        if offset != 0 {
            limbs[word + 1] = sig >> (64 - offset);
        }
        Some(Self(limbs))
    }

    pub(crate) fn from_f32(value: f32) -> Option<Self> {
        Self::from_abs_bits(value.to_bits())
    }

    pub(crate) fn checked_add(self, rhs: Self) -> Option<Self> {
        let mut limbs = [0; 5];
        let mut carry = false;
        for (i, out) in limbs.iter_mut().enumerate() {
            let (v, a) = self.0[i].overflowing_add(rhs.0[i]);
            let (v, b) = v.overflowing_add(carry as u64);
            *out = v;
            carry = a || b;
        }
        (!carry).then_some(Self(limbs))
    }

    pub(crate) fn checked_sub(self, rhs: Self) -> Option<Self> {
        let mut limbs = [0; 5];
        let mut borrow = false;
        for (i, out) in limbs.iter_mut().enumerate() {
            let (v, a) = self.0[i].overflowing_sub(rhs.0[i]);
            let (v, b) = v.overflowing_sub(borrow as u64);
            *out = v;
            borrow = a || b;
        }
        (!borrow).then_some(Self(limbs))
    }
}

impl Ord for Loss {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }
}

impl PartialOrd for Loss {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::Loss;

    #[test]
    fn exact_ieee754_boundaries() {
        assert_eq!(Loss::from_f32(-0.0), Some(Loss::ZERO));
        assert_eq!(Loss::from_abs_bits(1), Some(Loss([1, 0, 0, 0, 0])));
        assert_eq!(Loss::from_abs_bits(0x80000001), Loss::from_abs_bits(1));
        assert_eq!(Loss::from_f32(1.0), Some(Loss([0, 0, 1 << 21, 0, 0])));
        assert_eq!(Loss::from_f32(-2.0), Some(Loss([0, 0, 1 << 22, 0, 0])));
        let max = Loss::from_abs_bits(0x7f7fffff).unwrap();
        assert_eq!(max, Loss([0, 0, 0, 0xe000000000000000, 0x1fffff]));
        assert_eq!(Loss::from_abs_bits(0xff7fffff), Some(max));
        assert_eq!(Loss::from_f32(f32::INFINITY), None);
        assert_eq!(Loss::from_f32(f32::NEG_INFINITY), None);
        assert_eq!(Loss::from_f32(f32::NAN), None);
    }

    #[test]
    fn carry_borrow_order_and_capacity() {
        let low = Loss([u64::MAX, 0, 0, 0, 0]);
        let one = Loss([1, 0, 0, 0, 0]);
        let high = Loss([0, 1, 0, 0, 0]);
        assert!(low < high);
        assert_eq!(low.checked_add(one), Some(high));
        assert_eq!(high.checked_sub(one), Some(low));
        assert_eq!(Loss::ZERO.checked_sub(one), None);
        assert_eq!(Loss([u64::MAX; 5]).checked_add(one), None);

        // The existing recurrent-model MAX_NOTES is at most 100,000.
        let max = Loss::from_f32(f32::MAX).unwrap();
        let mut sum = Loss::ZERO;
        for _ in 0..100_000 {
            sum = sum.checked_add(max).unwrap();
        }
        assert!(sum.0[4] < (1u64 << 38));
        for _ in 0..100_000 {
            sum = sum.checked_sub(max).unwrap();
        }
        assert_eq!(sum, Loss::ZERO);
    }
}
