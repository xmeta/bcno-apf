//! BEM-1: event-level dynamic programming. All finger indices are zero based.
#[cfg(test)]
mod context;
pub mod crf;
#[allow(dead_code)]
pub(crate) mod joint;
use crate::{x, Note};
use std::collections::HashMap;

// Positive semitone distances for simultaneous/held-note finger spans.
// Wrist geometry remains in x(p)'s 14-key-per-octave coordinate system.
// Rows in triangular order:
// 12 13 14 15 23 24 25 34 35 45; positive grip distances only.
// practical min, comfortable min, relaxed min/max, comfortable max, practical max.
const SPANS: [[i32; 6]; 10] = [
    [1, 1, 1, 5, 8, 10],
    [1, 1, 3, 7, 10, 12],
    [1, 1, 5, 9, 12, 14],
    [1, 1, 7, 10, 13, 15],
    [1, 1, 1, 2, 3, 5],
    [1, 1, 3, 4, 5, 7],
    [2, 2, 5, 6, 8, 10],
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

#[derive(Default, PartialEq)]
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
                    let d = n.p - v.p;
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
                    a[6] = turn(before, p, n.p, i, j, f);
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
            let d = n.p - v.p;
            if d * (f as i32 - j as i32) <= 0 || span(f.min(j), f.max(j), d.abs()).is_none() {
                return false;
            }
        }
        active.push((n, f));
    }
    true
}
pub struct Plan {
    pub total_cost: i64,
    pub path: Vec<usize>,
    pub features: Features,
}
fn turn(before: i32, p: i32, pitch: i32, i: usize, j: usize, f: usize) -> i64 {
    i64::from(
        (i == 0 && f == 0 && j != 0 && (p - before) * (pitch - p) > 0)
            || matches!((i, j, f), (2, 4, 3) | (3, 4, 2)),
    )
}

// Single attacks with no overlapping holds. Wrist and last pitch are determined
// by the current note and finger. Only the turn feature reads one finger further back.
fn mono(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    model: impl Fn(&Attack, bool) -> Features,
) -> Option<Plan> {
    mono_limited(notes, pins, clock, model, None, &mut None)
}

fn mono_limited(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    model: impl Fn(&Attack, bool) -> Features,
    mut limits: Option<SearchLimits>,
    failure: &mut Option<String>,
) -> Option<Plan> {
    let capacity = limits.map_or(notes.len(), |l| notes.len().min(l.trace));
    let mut parents = Vec::with_capacity(capacity);
    let mut costs = [0i64; 25];
    let mut order = vec![0usize];
    let mut states = [State::default(); 5];
    for (t, n) in notes.iter().enumerate() {
        if limits.is_some_and(|l| parents.len() >= l.trace) {
            *failure = Some(format!("mono trace limit at tick={}", n.on));
            return None;
        }
        let prev = if t == 0 { 0 } else { notes[t - 1].on };
        let attack = Attack {
            notes: std::slice::from_ref(n),
            ms: clock.ms(prev, n.on),
            next: i32::MAX,
        };
        let weights = model(&attack, t == 0);
        let mut next = [State::default(); 5];
        let mut edges = [[None; 5]; 5];
        let mut back = [u8::MAX; 25];
        let mut best = [i64::MAX; 25];
        for &id in &order {
            let j = id % 5;
            for f in 0..5 {
                if pins[t].is_some_and(|pin| pin != f) {
                    continue;
                }
                if let Some(l) = &mut limits {
                    if l.transitions == 0 {
                        *failure = Some(format!("mono transition limit at tick={}", n.on));
                        return None;
                    }
                    l.transitions -= 1;
                }
                let edge = *edges[j][f].get_or_insert_with(|| {
                    let (mut state, a) = attack.advance(states[j], [f; 5]).unwrap();
                    state.prior = None;
                    next[f] = state;
                    cost(a, weights)
                });
                let extra = if t < 2 {
                    0
                } else {
                    turn(notes[t - 2].p, notes[t - 1].p, n.p, id / 5, j, f) * weights[6]
                };
                let v = costs[id] + edge + extra;
                let k = j * 5 + f;
                if v < best[k] || back[k] == u8::MAX {
                    best[k] = v;
                    back[k] = id as u8;
                }
            }
        }
        // Visit winning children in prefix order. Equal costs keep the first parent.
        let mut children = Vec::with_capacity(25);
        for &id in &order {
            for k in id % 5 * 5..id % 5 * 5 + 5 {
                if back[k] == id as u8 {
                    children.push(k)
                }
            }
        }
        if limits.is_some_and(|l| children.len() > l.states) {
            *failure = Some(format!("mono state limit at tick={}", n.on));
            return None;
        }
        order = children;
        costs = best;
        parents.push(back);
        states = next;
    }
    let mut id = *order.iter().min_by_key(|&&k| costs[k])?;
    let total = costs[id];
    let mut path = vec![0; notes.len()];
    for (f, row) in path.iter_mut().zip(parents).rev() {
        *f = id % 5;
        id = row[id] as usize;
    }
    let mut features = [0; 9];
    let mut state = State::default();
    let mut prev = 0;
    let mut replay = 0;
    for (t, (n, &f)) in notes.iter().zip(&path).enumerate() {
        let attack = Attack {
            notes: std::slice::from_ref(n),
            ms: clock.ms(prev, n.on),
            next: i32::MAX,
        };
        let (new, a) = attack.advance(state, [f; 5])?;
        replay += cost(a, model(&attack, t == 0));
        state = new;
        prev = n.on;
        for (x, y) in features.iter_mut().zip(a) {
            *x += y;
        }
    }
    (replay == total && valid(notes, pins, &path)).then_some(Plan {
        path,
        features,
        total_cost: total,
    })
}

pub fn solve(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
) -> Option<Plan> {
    solve_diagnostic(notes, pins, clock, width, weights).ok()
}

pub fn solve_diagnostic(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
) -> Result<Plan, String> {
    if notes.len() != pins.len() {
        return Err("note/pin length mismatch".into());
    }
    if width.is_none()
        && notes
            .windows(2)
            .all(|w| w[0].on < w[1].on && w[0].off <= w[1].on)
    {
        return mono(notes, pins, clock, |_, _| weights)
            .ok_or_else(|| "monophonic search or path validation failed".into());
    }
    let mut failure = None;
    sparse(notes, pins, clock, width, |_, _| weights, &mut failure)
        .ok_or_else(|| failure.unwrap_or_else(|| "search or path validation failed".into()))
}

// Limits count attempted transitions, unique states per layer and retained trace rows.
#[derive(Clone, Copy)]
struct SearchLimits {
    transitions: usize,
    states: usize,
    trace: usize,
}

fn sparse(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    failure: &mut Option<String>,
) -> Option<Plan> {
    sparse_limited(notes, pins, clock, width, model, failure, None)
}

fn sparse_limited(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    failure: &mut Option<String>,
    mut limits: Option<SearchLimits>,
) -> Option<Plan> {
    let mut layer = vec![(State::default(), 0i64, usize::MAX)];
    let mut trace = Vec::new();
    let mut attacks = vec![];
    let mut start = 0;
    let mut prev = 0;
    let mut best = HashMap::new();
    let mut rows = Vec::new();
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|n| n.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |n| n.on),
        };
        let weights = model(&attack, start == 0);
        let candidates = choices(&pins[start..end]);
        for (rank, &(old, total, parent)) in layer.iter().enumerate() {
            for &fs in &candidates {
                if let Some(l) = &mut limits {
                    if l.transitions == 0 {
                        *failure = Some(format!("transition limit at tick={on}"));
                        return None;
                    }
                    l.transitions -= 1;
                }
                if let Some((s, a)) = attack.advance(old, fs) {
                    let item = (total + cost(a, weights), rank, fs, parent);
                    if limits.is_some_and(|l| best.len() >= l.states) && !best.contains_key(&s) {
                        *failure = Some(format!("state limit at tick={on}"));
                        return None;
                    }
                    let entry = best.entry(s).or_insert(item);
                    *entry = (*entry).min(item);
                }
            }
        }
        if best.is_empty() {
            *failure = Some(format!("tick={on}, model pitches={:?}, pins={:?}, previous states={}, finger combinations={}, beam={width:?}", attack.notes.iter().map(|n| n.p).collect::<Vec<_>>(), &pins[start..end], layer.len(), candidates.len()));
            return None;
        }
        rows.extend(best.drain());
        if let Some(w) = width {
            rows.sort_unstable_by_key(|r| r.1);
            rows.truncate(w);
        }
        if limits.is_some_and(|l| rows.len() > l.trace.saturating_sub(trace.len())) {
            *failure = Some(format!("trace limit at tick={on}"));
            return None;
        }
        // Layer index is the lexicographic rank of the complete prefix.
        rows.sort_unstable_by_key(|(_, (_, rank, fs, _))| (*rank, *fs));
        layer.clear();
        for (s, (total, _, fs, parent)) in rows.drain(..) {
            layer.push((s, total, trace.len()));
            trace.push((parent, fs.map(|f| f as u8)));
        }
        attacks.push(attack);
        prev = on;
        start = end;
    }
    let (_, total, mut id) = *layer.iter().min_by_key(|r| r.1)?;
    let mut seq = vec![];
    while id != usize::MAX {
        let (parent, fs) = trace[id];
        seq.push(fs.map(usize::from));
        id = parent
    }
    let mut path = Vec::new();
    let mut features = [0; 9];
    let mut state = State::default();
    let mut replay = 0;
    for (t, (attack, fs)) in attacks.iter().zip(seq.into_iter().rev()).enumerate() {
        let (next, a) = attack.advance(state, fs)?;
        replay += cost(a, model(attack, t == 0));
        state = next;
        for (v, t) in features.iter_mut().zip(a) {
            *v += t
        }
        path.extend_from_slice(&fs[..attack.notes.len()]);
    }
    if replay != total || !valid(notes, pins, &path) {
        return None;
    }
    Some(Plan {
        path,
        features,
        total_cost: total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn n(p: i32, on: i32, off: i32) -> Note {
        Note { p, on, off }
    }
    #[test]
    fn diagnostic_first_failed_attack() {
        let notes = [n(60, 0, 2), n(60, 4, 8), n(76, 4, 8)];
        let err = solve_diagnostic(&notes, &[None; 3], &Clock::default(), None, DEFAULT)
            .err()
            .unwrap();
        assert!(err.contains("tick=4"));
        assert!(err.contains("[60, 76]"));
        assert!(err.contains("beam=None"));
    }

    #[test]
    fn parncutt_positive_grip_table_parity() {
        // Independent positive-grip reference from Parncutt 1997 Table 1;
        // negative minima are clipped to 1 because BEM chord fingers and
        // pitches must increase together (crossings are a different model).
        let table = [
            (0, 1, [1, 1, 1, 5, 8, 10]),
            (0, 2, [1, 1, 3, 7, 10, 12]),
            (0, 3, [1, 1, 5, 9, 12, 14]),
            (0, 4, [1, 1, 7, 10, 13, 15]),
            (1, 2, [1, 1, 1, 2, 3, 5]),
            (1, 3, [1, 1, 3, 4, 5, 7]),
            (1, 4, [2, 2, 5, 6, 8, 10]),
            (2, 3, [1, 1, 1, 2, 2, 4]),
            (2, 4, [1, 1, 3, 4, 5, 7]),
            (3, 4, [1, 1, 1, 2, 3, 5]),
        ];
        for (i, j, expected) in table {
            let idx = [0, 4, 7, 9][i] + j - i - 1;
            assert_eq!(SPANS[idx], expected);
            assert_eq!(span(i, j, expected[0] - 1), None);
            assert!(span(i, j, expected[0]).is_some());
            assert!(span(i, j, expected[5]).is_some());
            assert_eq!(span(i, j, expected[5] + 1), None);
        }
    }

    #[test]
    fn parncutt_semitone_unit_regression() {
        // These 1-5 chords differ by 13/15 semitones but 16/17 14-key units.
        // Parncutt's practical maximum is in semitones; x() is still used for
        // wrist geometry, never for Parncutt's span-gating comparisons.
        for (lo, hi) in [(59, 72), (61, 76)] {
            assert!(x(hi) - x(lo) > SPANS[3][5]);
            let notes = [n(lo, 0, 4), n(hi, 0, 4)];
            assert!(valid(&notes, &[None, None], &[0, 4]));
            let plan = solve(&notes, &[None, None], &Clock::default(), None, DEFAULT)
                .expect("13/15-semitone grip should have a feasible assignment");
            assert!(valid(&notes, &[None, None], &plan.path));
        }
        let impossible = [n(60, 0, 4), n(76, 0, 4)];
        assert!(!valid(&impossible, &[None, None], &[0, 4]));
        assert!(solve(&impossible, &[None, None], &Clock::default(), None, DEFAULT).is_none());

        // Original low-to-high left-hand chord [52,55,59,60,62],
        // mirrored and sorted in BEM coordinates.
        let pitches = [62, 64, 65, 69, 72];
        let notes = pitches.map(|p| n(p, 0, 8));
        assert_eq!(SPANS[6], [2, 2, 5, 6, 8, 10]); // Parncutt 2-5
        assert!(valid(&notes, &[None; 5], &[0, 1, 2, 3, 4]));
        let plan = solve(&notes, &[None; 5], &Clock::default(), None, DEFAULT)
            .expect("five-note chord is Parncutt-span feasible");
        assert!(valid(&notes, &[None; 5], &plan.path));
    }

    #[test]
    fn span_bands_and_pair_limits() {
        assert_eq!(span(0, 1, 5), Some(0));
        assert_eq!(span(0, 1, 6), Some(1));
        assert_eq!(span(0, 1, 9), Some(19));
        assert_eq!(span(0, 1, 11), None);
        assert_eq!(span(2, 3, 5), None);
        assert!(span(1, 2, 5).is_some());
        assert_eq!(span(1, 4, 1), None); // Parncutt 2-5 min practical = 2
        assert_eq!(span(1, 4, 2), Some(9));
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

#[cfg(test)]
mod differential {
    use super::*;
    #[test]
    fn seeded_exact_oracles() {
        let mut seed = 42u32;
        let mut draw = |n| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 12) % n
        };
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        for case in 0..160 {
            let mut notes: Vec<_> = (0..4)
                .map(|i| {
                    let on = if case % 3 == 0 { i / 2 } else { i };
                    Note {
                        p: 60 + draw(10) as i32,
                        on,
                        off: on + if case % 3 == 1 { 1 } else { 1 + draw(3) as i32 },
                    }
                })
                .collect();
            notes.sort_by_key(|n| (n.on, n.p));
            let pins: Vec<_> = (0..4)
                .map(|_| (draw(4) == 0).then(|| draw(5) as usize))
                .collect();
            let weights = match case % 4 {
                0 => [0; 9],
                1 => [1, 0, 2, 0, 0, 3, 13, 0, 1],
                _ => DEFAULT,
            };
            let mut classic = None;
            let mut best = None;
            for mut code in 0..625 {
                let path: Vec<usize> = (0..4)
                    .map(|_| {
                        let f = code % 5;
                        code /= 5;
                        f
                    })
                    .collect();
                if pins
                    .iter()
                    .zip(&path)
                    .any(|(p, &f)| p.is_some_and(|v| v != f))
                {
                    continue;
                }
                if let Some(v) = crate::check(&notes, &path, true) {
                    let row = (v, path.clone());
                    if classic.as_ref().is_none_or(|old| &row < old) {
                        classic = Some(row)
                    }
                }
                if !valid(&notes, &pins, &path) {
                    continue;
                }
                // Enumerate whole paths without state merging or pruning.
                let mut state = State::default();
                let mut total = 0;
                let mut start = 0;
                let mut prev = 0;
                while start < 4 {
                    let on = notes[start].on;
                    let end = notes.partition_point(|n| n.on <= on);
                    let attack = Attack {
                        notes: &notes[start..end],
                        ms: clock.ms(prev, on),
                        next: notes.get(end).map_or(i32::MAX, |n| n.on),
                    };
                    let mut fs = [0; 5];
                    fs[..end - start].copy_from_slice(&path[start..end]);
                    let (new, a) = attack.advance(state, fs).unwrap();
                    state = new;
                    total += cost(a, weights);
                    start = end;
                    prev = on;
                }
                let row = (total, path);
                if best.as_ref().is_none_or(|old| &row < old) {
                    best = Some(row)
                }
            }
            assert_eq!(
                classic,
                crate::search(&notes, None, Some(&pins)).map(|s| (s.cost, s.path))
            );
            for plan in [
                solve(&notes, &pins, &clock, None, weights),
                sparse(&notes, &pins, &clock, None, |_, _| weights, &mut None),
            ] {
                assert_eq!(
                    best,
                    plan.map(|p| (cost(p.features, weights), p.path)),
                    "case {case}"
                );
            }
        }
    }
}

#[test]
fn sparse_resource_boundaries() {
    let notes = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let mut failure = None;
    let exact = SearchLimits {
        transitions: 5,
        states: 5,
        trace: 5,
    };
    let plan = sparse_limited(
        &notes,
        &[None],
        &clock,
        None,
        |_, _| DEFAULT,
        &mut failure,
        Some(exact),
    )
    .unwrap();
    assert_eq!(plan.total_cost, cost(plan.features, DEFAULT));
    for (limits, kind) in [
        (
            SearchLimits {
                transitions: 4,
                ..exact
            },
            "transition",
        ),
        (SearchLimits { states: 4, ..exact }, "state"),
        (SearchLimits { trace: 4, ..exact }, "trace"),
    ] {
        failure = None;
        assert!(sparse_limited(
            &notes,
            &[None],
            &clock,
            None,
            |_, _| DEFAULT,
            &mut failure,
            Some(limits)
        )
        .is_none());
        assert!(failure.as_deref().unwrap().starts_with(kind));
    }
}

#[test]
fn mono_resource_boundaries() {
    let notes = [
        Note {
            p: 60,
            on: 0,
            off: 1,
        },
        Note {
            p: 62,
            on: 1,
            off: 2,
        },
    ];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let exact = SearchLimits {
        transitions: 30,
        states: 25,
        trace: 2,
    };
    let mut failure = None;
    let plan = mono_limited(
        &notes,
        &[None; 2],
        &clock,
        |_, _| DEFAULT,
        Some(exact),
        &mut failure,
    )
    .unwrap();
    let expected = mono(&notes, &[None; 2], &clock, |_, _| DEFAULT).unwrap();
    assert_eq!(
        (plan.total_cost, plan.path),
        (expected.total_cost, expected.path)
    );
    for (limits, kind) in [
        (
            SearchLimits {
                transitions: 29,
                ..exact
            },
            "mono transition",
        ),
        (
            SearchLimits {
                states: 24,
                ..exact
            },
            "mono state",
        ),
        (SearchLimits { trace: 1, ..exact }, "mono trace"),
    ] {
        failure = None;
        assert!(mono_limited(
            &notes,
            &[None; 2],
            &clock,
            |_, _| DEFAULT,
            Some(limits),
            &mut failure
        )
        .is_none());
        assert!(failure.as_deref().unwrap().starts_with(kind));
        assert!(failure.unwrap().ends_with("tick=1"));
    }
}
