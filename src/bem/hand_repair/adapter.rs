//! Canonical attack identity and constraints; no parser or score I/O.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Source {
    pub(crate) id: u64,
    pub(crate) on: i32,
    pub(crate) off: i32,
    pub(crate) p: i32,
    pub(crate) pin: Option<u8>,
    pub(crate) lock: Option<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Attack {
    pub(super) on: i32,
    pub(super) p: i32,
    pub(super) off: i32,
    pub(super) pin: Option<u8>,
    pub(super) lock: Option<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Err {
    Invalid,
    DuplicateId,
    PinConflict,
    LockConflict,
    UnsupportedOverlap,
    Binding,
    Allocation,
}
#[derive(Debug)]
pub(super) struct Canonical {
    attacks: Vec<Attack>,
    ids: Vec<u64>,
    mapping: Vec<usize>,
}
fn sized<T>(n: usize) -> Result<Vec<T>, Err> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Err::Allocation)?;
    Ok(v)
}
fn merge<T: Copy + Eq>(a: Option<T>, b: Option<T>, error: Err) -> Result<Option<T>, Err> {
    if a.is_some() && b.is_some() && a != b {
        return Err(error);
    }
    Ok(a.or(b))
}
pub(super) fn normalize(source: &[Source]) -> Result<Canonical, Err> {
    if source.len() > 100_000 {
        return Err(Err::Invalid);
    }
    let mut ids = sized(source.len())?;
    let mut sorted_ids = sized(source.len())?;
    let mut order = sized(source.len())?;
    let mut attacks: Vec<Attack> = sized(source.len())?;
    let mut mapping = sized(source.len())?;
    for (i, r) in source.iter().enumerate() {
        if r.on < 0 || r.off <= r.on || !(21..=108).contains(&r.p) || r.pin.is_some_and(|p| p >= 5)
        {
            return Err(Err::Invalid);
        }
        ids.push(r.id);
        sorted_ids.push(r.id);
        order.push(i);
        mapping.push(usize::MAX);
    }
    sorted_ids.sort_unstable();
    if sorted_ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(Err::DuplicateId);
    }
    order.sort_unstable_by_key(|&i| (source[i].on, source[i].p, source[i].id));
    for i in order {
        let r = source[i];
        if let Some(a) = attacks.last_mut().filter(|a| (a.on, a.p) == (r.on, r.p)) {
            a.off = a.off.max(r.off);
            a.pin = merge(a.pin, r.pin, Err::PinConflict)?;
            a.lock = merge(a.lock, r.lock, Err::LockConflict)?;
        } else {
            attacks.push(Attack {
                on: r.on,
                p: r.p,
                off: r.off,
                pin: r.pin,
                lock: r.lock,
            });
        }
        mapping[i] = attacks.len() - 1;
    }
    let mut ends = [-1; 88];
    for a in &attacks {
        let k = (a.p - 21) as usize;
        // Separate re-articulation policies may accept these; this research adapter
        // does not silently collapse different onsets or remove held intervals.
        if ends[k] > a.on {
            return Err(Err::UnsupportedOverlap);
        }
        ends[k] = a.off;
    }
    Ok(Canonical {
        attacks,
        ids,
        mapping,
    })
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Score {
    pub(super) attack: Attack,
    pub(super) logit: f32,
    pub(super) baseline: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Assignment {
    pub(super) attack: Attack,
    pub(super) hand: bool,
    pub(super) finger: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Output {
    pub(crate) id: u64,
    pub(crate) hand: bool,
    pub(crate) finger: u8,
}
impl Canonical {
    pub(super) fn attacks(&self) -> &[Attack] {
        &self.attacks
    }
    /// Input must come from the exact ordered canonical vector. No score or
    /// model inference is performed here. Locks are explicit, never from staff.
    pub(super) fn bind(&self, scores: &[Score]) -> Result<(), Err> {
        if self.attacks.len() != scores.len() {
            return Err(Err::Binding);
        }
        for (a, s) in self.attacks.iter().zip(scores) {
            if *a != s.attack || !s.logit.is_finite() || a.lock.is_some_and(|h| h != s.baseline) {
                return Err(Err::Binding);
            }
        }
        Ok(())
    }
    /// Structural check only: caller must establish native strict validity
    /// separately. Enforces attack key, intended repaired hand, pin and lock.
    pub(super) fn scatter(
        &self,
        hands: &[bool],
        assigned: &[Assignment],
    ) -> Result<Vec<Output>, Err> {
        if self.attacks.len() != hands.len() || self.attacks.len() != assigned.len() {
            return Err(Err::Binding);
        }
        for ((a, &hand), x) in self.attacks.iter().zip(hands).zip(assigned) {
            if *a != x.attack
                || hand != x.hand
                || x.finger >= 5
                || a.pin.is_some_and(|p| p != x.finger)
                || a.lock.is_some_and(|h| h != hand)
            {
                return Err(Err::Binding);
            }
        }
        let mut out = sized(self.ids.len())?;
        for (&id, &i) in self.ids.iter().zip(&self.mapping) {
            let a = assigned[i];
            out.push(Output {
                id,
                hand: a.hand,
                finger: a.finger,
            });
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    fn r(id: u64, on: i32, off: i32, p: i32, pin: Option<u8>, lock: Option<bool>) -> Source {
        Source {
            id,
            on,
            off,
            p,
            pin,
            lock,
        }
    }
    #[test]
    fn canonical_coalescence_and_scatter() {
        let source = [
            r(91, 2, 3, 64, None, None),
            r(8, 0, 2, 61, None, None),
            r(7, 0, 4, 61, Some(2), Some(true)),
            r(3, 4, 5, 61, Some(0), Some(false)),
        ];
        let c = normalize(&source).unwrap();
        assert_eq!(
            c.attacks(),
            vec![
                Attack {
                    on: 0,
                    p: 61,
                    off: 4,
                    pin: Some(2),
                    lock: Some(true)
                },
                Attack {
                    on: 2,
                    p: 64,
                    off: 3,
                    pin: None,
                    lock: None
                },
                Attack {
                    on: 4,
                    p: 61,
                    off: 5,
                    pin: Some(0),
                    lock: Some(false)
                }
            ]
        );
        assert_eq!(c.mapping, vec![1, 0, 0, 2]);
        let scores = c
            .attacks
            .iter()
            .map(|&attack| Score {
                attack,
                logit: 0.5,
                baseline: attack.lock.unwrap_or(false),
            })
            .collect::<Vec<_>>();
        assert_eq!(c.bind(&scores), Ok(()));
        let hands = [true, false, false];
        let a = c
            .attacks
            .iter()
            .zip(hands)
            .map(|(&attack, hand)| Assignment {
                attack,
                hand,
                finger: attack.pin.unwrap_or(4),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            c.scatter(&hands, &a).unwrap(),
            vec![
                Output {
                    id: 91,
                    hand: false,
                    finger: 4
                },
                Output {
                    id: 8,
                    hand: true,
                    finger: 2
                },
                Output {
                    id: 7,
                    hand: true,
                    finger: 2
                },
                Output {
                    id: 3,
                    hand: false,
                    finger: 0
                }
            ]
        );
        assert_eq!(c.bind(&scores[..2]), Err(Err::Binding));
        let mut v = scores.clone();
        v.swap(0, 1);
        assert_eq!(c.bind(&v), Err(Err::Binding));
        let mut v = scores.clone();
        v[0].attack.off -= 1;
        assert_eq!(c.bind(&v), Err(Err::Binding));
        let mut v = scores.clone();
        v[0].logit = f32::NAN;
        assert_eq!(c.bind(&v), Err(Err::Binding));
        let mut v = scores.clone();
        v[0].baseline = false;
        assert_eq!(c.bind(&v), Err(Err::Binding));
        let mut v = a.clone();
        v[0].finger = 3;
        assert_eq!(c.scatter(&hands, &v), Err(Err::Binding));
        let mut v = a.clone();
        v[0].hand = false;
        assert_eq!(c.scatter(&[false, false, false], &v), Err(Err::Binding));
        let mut v = a.clone();
        v.swap(0, 1);
        assert_eq!(c.scatter(&hands, &v), Err(Err::Binding));
        assert_eq!(c.scatter(&hands[..2], &a), Err(Err::Binding));
    }
    #[test]
    fn conflicts_invalid_overlap_and_empty() {
        let a = r(2, 0, 2, 60, Some(1), Some(true));
        for (b, want) in [
            (r(2, 2, 4, 61, None, None), Err::DuplicateId),
            (r(3, 0, 2, 60, Some(2), Some(true)), Err::PinConflict),
            (r(3, 0, 2, 60, Some(1), Some(false)), Err::LockConflict),
            (r(3, 1, 4, 60, None, None), Err::UnsupportedOverlap),
            (r(3, 1, 1, 61, None, None), Err::Invalid),
            (r(3, 1, 3, 61, Some(5), None), Err::Invalid),
            (r(3, 1, 3, 109, None, None), Err::Invalid),
        ] {
            assert_eq!(normalize(&[a, b]).unwrap_err(), want);
        }
        let c = normalize(&[]).unwrap();
        assert_eq!(c.bind(&[]), Ok(()));
        assert!(c.scatter(&[], &[]).unwrap().is_empty());
    }
    struct Rng(u32);
    impl Rng {
        fn n(&mut self, k: u32) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0 % k
        }
    }
    #[test]
    fn independent_group_oracle_and_permutation() {
        let mut rng = Rng(21725);
        let mut rows = 0;
        for case in 0..500u64 {
            let mut source = Vec::new();
            let mut oracle = BTreeMap::new();
            let count = 1 + rng.n(8);
            for i in 0..count {
                let on = 3 * i as i32;
                let p = 45 + rng.n(30) as i32;
                let pin = if rng.n(3) == 0 {
                    Some(rng.n(5) as u8)
                } else {
                    None
                };
                let lock = if rng.n(3) == 0 {
                    Some(rng.n(2) == 1)
                } else {
                    None
                };
                let duplicates = 1 + rng.n(4);
                let mut maxoff = 0;
                for j in 0..duplicates {
                    let off = on + 1 + rng.n(3) as i32;
                    maxoff = maxoff.max(off);
                    source.push(r(
                        case * 1000 + i as u64 * 10 + j as u64,
                        on,
                        off,
                        p,
                        if j == 0 { pin } else { None },
                        if j == 0 { lock } else { None },
                    ));
                }
                oracle.insert(
                    (on, p),
                    Attack {
                        on,
                        p,
                        off: maxoff,
                        pin,
                        lock,
                    },
                );
            }
            for i in (1..source.len()).rev() {
                let j = rng.n((i + 1) as u32) as usize;
                source.swap(i, j);
            }
            let c = normalize(&source).unwrap();
            assert_eq!(c.attacks, oracle.values().copied().collect::<Vec<_>>());
            let scores = c
                .attacks
                .iter()
                .map(|&attack| Score {
                    attack,
                    logit: -1.,
                    baseline: attack.lock.unwrap_or(true),
                })
                .collect::<Vec<_>>();
            assert_eq!(c.bind(&scores), Ok(()));
            let hands = c
                .attacks
                .iter()
                .map(|a| a.lock.unwrap_or(false))
                .collect::<Vec<_>>();
            let assignments = c
                .attacks
                .iter()
                .zip(&hands)
                .map(|(&attack, &hand)| Assignment {
                    attack,
                    hand,
                    finger: attack.pin.unwrap_or(3),
                })
                .collect::<Vec<_>>();
            let out = c.scatter(&hands, &assignments).unwrap();
            for (s, v) in source.iter().zip(out) {
                let a = oracle[&(s.on, s.p)];
                assert_eq!(v.id, s.id);
                assert_eq!(v.hand, a.lock.unwrap_or(false));
                assert_eq!(v.finger, a.pin.unwrap_or(3));
            }
            rows += source.len();
        }
        assert!(rows > 1000);
        println!("500 canonical panels; {rows} artificial ID rows");
    }
}
