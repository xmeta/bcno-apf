//! Experimental transition-local motion proxy. Not a calibrated energy model.
//! No change to production features, weights or model format.

/// Distance in the existing wrist coordinate units; elapsed time in ms.
/// Scale 10 and offset 10 ms are illustrative, not fitted.
/// Round to nearest integer, with half ties upward.
fn motion_cost(distance: u32, ms: u32) -> Option<u64> {
    if ms == 0 || ms > 60_000 || distance > 128 {
        return None;
    }
    let d = u64::from(distance);
    let denominator = u64::from(ms) + 10;
    Some((10 * d * d + denominator / 2) / denominator)
}

#[test]
fn domain_and_monotonicity() {
    assert_eq!(motion_cost(0, 1), Some(0));
    assert_eq!(motion_cost(8, 20), Some(21));
    assert_eq!(motion_cost(8, 40), Some(13));
    assert_eq!(motion_cost(129, 1), None);
    assert_eq!(motion_cost(1, 0), None);
    assert_eq!(motion_cost(1, 60_001), None);
    for ms in 1..=60_000 {
        let mut previous = 0;
        for d in 0..=128 {
            let value = motion_cost(d, ms).unwrap();
            assert!(value >= previous);
            previous = value;
            if ms > 1 {
                assert!(value <= motion_cost(d, ms - 1).unwrap());
            }
            // Independent integer rounding characterization.
            let numerator = 10_i64 * i64::from(d).pow(2);
            let denominator = i64::from(ms) + 10;
            let residual = numerator - value as i64 * denominator;
            assert!(2 * residual >= -denominator);
            assert!(2 * residual < denominator);
        }
    }
}

#[test]
fn candidate_dependence() {
    // Same score and timing, different candidate wrist displacement.
    assert!(motion_cost(8, 40).unwrap() > motion_cost(4, 40).unwrap());
    // A fixed score-only penalty would cancel between these candidates.
    assert_eq!(motion_cost(4, 40), Some(3));
}
