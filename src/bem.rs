//! BEM-1: event-level dynamic programming. All finger indices are zero based.
use crate::{x, Note};
use std::collections::HashMap;

// Positive distances only, in half white-key widths. Rows in triangular order:
// 12 13 14 15 23 24 25 34 35 45. 25 and 35 are interpolated.
// practical min, comfortable min, relaxed min/max, comfortable max, practical max.
const SPANS: [[i32; 6]; 10] = [
    [1, 1, 1, 5, 8, 10],
    [1, 1, 3, 7, 10, 12],
    [1, 1, 5, 9, 12, 14],
    [1, 1, 7, 10, 13, 15],
    [1, 1, 1, 2, 3, 5],
    [1, 1, 3, 4, 5, 7],
    [1, 2, 5, 6, 7, 9],
    [1, 1, 1, 2, 2, 4],
    [1, 1, 3, 4, 5, 7],
    [1, 1, 1, 2, 3, 5],
];
fn span(i: usize, j: usize, d: i32) -> Option<i64> {
    let [min, cmin, lo, hi, cmax, max] = SPANS[[0, 4, 7, 9][i] + j - i - 1];
    if !(min..=max).contains(&d) {
        return None;
    }
    let strain = (d - d.clamp(lo, hi)).pow(2) + 3 * (d - d.clamp(cmin, cmax)).pow(2);
    Some(strain.into())
}

// span, displacement, non-thumb crossing, thumb pass, short finger on black,
// rapid repetition, three-note pattern, speed excess, changed pitch on same finger.
pub type Features = [i64; 9];
pub const DEFAULT: Features = [2, 2, 16, 3, 5, 12, 6, 2, 10];
fn cost(a: Features, b: Features) -> i64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Default)]
pub struct Clock {
    pub divisions: i32,
    pub changes: std::collections::BTreeMap<i32, f64>,
    pub override_bpm: Option<f64>,
}
impl Clock {
    fn ms(&self, start: i32, end: i32) -> i64 {
        let mut bpm = self
            .changes
            .range(..=start)
            .next_back()
            .map_or(120., |(_, v)| *v);
        let mut time = 0.;
        let mut pos = start;
        for (&tick, &next) in self.changes.range(start..end) {
            time += f64::from(tick - pos) / bpm;
            bpm = next;
            pos = tick;
        }
        time += f64::from(end - pos) / bpm;
        let beats = self
            .override_bpm
            .map_or(time, |v| f64::from(end - start) / v);
        (beats * 60000. / f64::from(self.divisions.max(1)))
            .round()
            .clamp(1., 60000.) as i64
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct State {
    held: [Option<Note>; 5],
    // Wrist estimate, last single attack and the preceding finger for three-note rules.
    wrist: Option<i32>,
    last: Option<(i32, usize)>,
    prior: Option<(i32, usize)>,
}

type Fingers = [usize; 5];
struct Attack<'a> {
    notes: &'a [Note],
    ms: i64,
    next: i32,
}
impl Attack<'_> {
    fn advance(&self, old: State, fs: Fingers) -> Option<(State, Features)> {
        let mut s = old;
        let mut a = [0; 9];
        for (&n, f) in self.notes.iter().zip(fs) {
            if s.held[f].is_some() {
                return None;
            }
            for (j, h) in s.held.iter().enumerate() {
                if let Some(v) = h {
                    let d = x(n.p) - x(v.p);
                    a[0] += if j < f {
                        span(j, f, d)?
                    } else {
                        span(f, j, -d)?
                    };
                }
            }
            if matches!(f, 0 | 4) && matches!(n.p % 12, 1 | 3 | 6 | 8 | 10) {
                a[4] += 1
            }
            s.held[f] = Some(n);
        }
        // Estimate hand location from the entire sounding chord, including sustained notes.
        let mut sum = 0;
        let mut count = 0;
        for (f, h) in s.held.iter().enumerate() {
            if let Some(n) = h {
                sum += x(n.p) - [0, 2, 4, 6, 8][f];
                count += 1
            }
        }
        let wrist = (sum + count / 2) / count;
        // Within the relaxed range prefer a balanced posture around the wrist.
        for (f, h) in s.held.iter().enumerate() {
            if let Some(n) = h {
                a[0] += i64::from((x(n.p) - [0, 2, 4, 6, 8][f] - wrist).abs());
            }
        }
        s.wrist = Some(wrist);
        if let Some(q) = old.wrist {
            let shift = i64::from((wrist - q).abs());
            a[1] = shift;
            a[7] = (shift * 20 - self.ms).max(0) / 20;
        }
        s.last = None;
        s.prior = None;
        if let [n] = self.notes {
            let f = fs[0];
            s.last = Some((n.p, f));
            if let Some((p, j)) = old.last {
                s.prior = old.last;
                if n.p == p {
                    if self.ms < 150 && j == f {
                        a[5] = 1
                    }
                } else if j == f {
                    a[8] = 1
                } else if (n.p > p) != (f > j) {
                    if f.min(j) == 0 {
                        a[3] = 1 + i64::from(f.max(j) == 4) * 3
                    } else {
                        a[2] = 1
                    }
                }
                if let Some((before, i)) = old.prior {
                    // Penalize an immediate reversal of thumb passage and an awkward 3-5-4 turn.
                    if (i == 0 && f == 0 && j != 0 && (p - before) * (n.p - p) > 0)
                        || matches!((i, j, f), (2, 4, 3) | (3, 4, 2))
                    {
                        a[6] = 1
                    }
                }
            }
        }
        for h in &mut s.held {
            if h.is_some_and(|v| v.off <= self.next) {
                *h = None
            }
        }
        Some((s, a))
    }
}

// Only strictly ordered assignments can satisfy simultaneous span constraints.
fn choices(pins: &[Option<usize>]) -> Vec<Fingers> {
    let mut result = vec![];
    for mask in 1u32..32 {
        if mask.count_ones() as usize != pins.len() {
            continue;
        }
        let mut fs = [0; 5];
        for (i, f) in (0..5).filter(|f| mask & (1 << f) != 0).enumerate() {
            fs[i] = f
        }
        if pins.iter().zip(fs).all(|(p, f)| p.is_none_or(|v| v == f)) {
            result.push(fs)
        }
    }
    result
}

// Recheck the recovered path by note intervals, independent of DP state expiration.
fn valid(notes: &[Note], pins: &[Option<usize>], path: &[usize]) -> bool {
    let mut active: Vec<(Note, usize)> = vec![];
    if notes.len() != path.len() || notes.len() != pins.len() {
        return false;
    }
    for ((&n, &f), pin) in notes.iter().zip(path).zip(pins) {
        if f >= 5 || pin.is_some_and(|v| v != f) {
            return false;
        }
        active.retain(|(v, _)| v.off > n.on);
        for &(v, j) in &active {
            let d = x(n.p) - x(v.p);
            if d * (f as i32 - j as i32) <= 0 || span(f.min(j), f.max(j), d.abs()).is_none() {
                return false;
            }
        }
        active.push((n, f));
    }
    true
}
pub struct Plan {
    pub path: Vec<usize>,
    pub features: Features,
}
pub fn solve(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
) -> Option<Plan> {
    let mut layer = vec![(State::default(), 0i64, usize::MAX)];
    let mut trace = Vec::new();
    let mut attacks = vec![];
    let mut start = 0;
    let mut prev = 0;
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|n| n.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |n| n.on),
        };
        let candidates = choices(&pins[start..end]);
        let mut best = HashMap::new();
        for (rank, &(old, total, parent)) in layer.iter().enumerate() {
            for &fs in &candidates {
                if let Some((s, a)) = attack.advance(old, fs) {
                    let item = (total + cost(a, weights), rank, fs, parent);
                    let entry = best.entry(s).or_insert(item);
                    *entry = (*entry).min(item);
                }
            }
        }
        if best.is_empty() {
            return None;
        }
        let mut rows: Vec<_> = best.into_iter().collect();
        if let Some(w) = width {
            rows.sort_unstable_by_key(|r| r.1);
            rows.truncate(w);
        }
        // Layer index is the lexicographic rank of the complete prefix.
        rows.sort_unstable_by_key(|(_, (_, rank, fs, _))| (*rank, *fs));
        layer.clear();
        for (s, (total, _, fs, parent)) in rows {
            layer.push((s, total, trace.len()));
            trace.push((parent, fs));
        }
        attacks.push(attack);
        prev = on;
        start = end;
    }
    let (_, total, mut id) = *layer.iter().min_by_key(|r| r.1)?;
    let mut seq = vec![];
    while id != usize::MAX {
        let (parent, fs) = trace[id];
        seq.push(fs);
        id = parent
    }
    let mut path = Vec::new();
    let mut features = [0; 9];
    let mut state = State::default();
    for (attack, fs) in attacks.iter().zip(seq.into_iter().rev()) {
        let (next, a) = attack.advance(state, fs)?;
        state = next;
        for (v, t) in features.iter_mut().zip(a) {
            *v += t
        }
        path.extend_from_slice(&fs[..attack.notes.len()]);
    }
    if cost(features, weights) != total || !valid(notes, pins, &path) {
        return None;
    }
    Some(Plan { path, features })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn n(p: i32, on: i32, off: i32) -> Note {
        Note { p, on, off }
    }
    #[test]
    fn span_bands_and_pair_limits() {
        assert_eq!(span(0, 1, 5), Some(0));
        assert_eq!(span(0, 1, 6), Some(1));
        assert_eq!(span(0, 1, 9), Some(19));
        assert_eq!(span(0, 1, 11), None);
        assert_eq!(span(2, 3, 5), None);
        assert!(span(1, 2, 5).is_some());
        assert_eq!(span(1, 4, 1), Some(19));
    }
    #[test]
    fn holds_and_leaps() {
        let pins = [Some(2), Some(3)];
        let run = |off| {
            solve(
                &[n(60, 0, off), n(72, 1, 2)],
                &pins,
                &Clock::default(),
                None,
                DEFAULT,
            )
        };
        assert!(run(2).is_none());
        assert!(run(1).is_some());
        let chord = [n(60, 0, 1), n(67, 0, 1)];
        let plan = solve(
            &chord,
            &[Some(0), Some(1)],
            &Clock::default(),
            Some(1),
            DEFAULT,
        )
        .unwrap();
        assert_eq!(plan.features[1], 0);
        assert_eq!(plan.features[7], 0);
    }
    #[test]
    fn integrated_tempo() {
        let mut c = Clock {
            divisions: 4,
            ..Default::default()
        };
        c.changes.insert(2, 60.);
        assert_eq!(c.ms(0, 4), 750);
        assert_eq!(c.ms(2, 4), 500);
        c.override_bpm = Some(120.);
        assert_eq!(c.ms(2, 4), 250);
    }
    #[test]
    fn exact_matches_all_finger_sequences() {
        for notes in [
            [n(60, 0, 1), n(64, 1, 2), n(62, 2, 3), n(66, 3, 4)],
            [n(60, 0, 3), n(64, 0, 1), n(67, 1, 2), n(69, 2, 3)],
        ] {
            let clock = Clock::default();
            let mut best = None;
            for mut k in 0..625 {
                let pins: [Option<usize>; 4] = std::array::from_fn(|_| {
                    let f = k % 5;
                    k /= 5;
                    Some(f)
                });
                if let Some(plan) = solve(&notes, &pins, &clock, None, DEFAULT) {
                    let row = (cost(plan.features, DEFAULT), plan.path);
                    if best.as_ref().is_none_or(|old| &row < old) {
                        best = Some(row)
                    }
                }
            }
            let actual = solve(&notes, &[None; 4], &clock, None, DEFAULT).unwrap();
            assert_eq!(Some((cost(actual.features, DEFAULT), actual.path)), best);
        }
    }
    #[test]
    fn three_note_rule_changes_cost() {
        let notes = [n(60, 0, 1), n(62, 1, 2), n(64, 2, 3)];
        let p = solve(
            &notes,
            &[Some(0), Some(2), Some(0)],
            &Clock::default(),
            None,
            DEFAULT,
        )
        .unwrap();
        assert_eq!(p.features[6], 1);
    }
}
