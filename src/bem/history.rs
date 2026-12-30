//! Learned finger-history costs added to BEM-1.
//!
//! Notes of one hand are read in onset then pitch order. Each note is scored
//! from the fingers of the two notes before it, as in an order-2 fingering HMM:
//! the pair table holds `-ln P(f | g) P(step, key colours | g, f)`, the triple
//! table `-ln (P(f | e, g) / P(f | g)) P(two-note step | e, f)`.
use super::Clock;
use crate::Note;

const FORMAT: &str = "BEM-1-history-v1";
/// Large enough for sixteen recurrent networks of the usual size.
pub const MAX_BYTES: usize = 1 << 27;
/// Table units per nat. BEM weights are multiplied by `WEIGHT_FACTOR` to match.
pub(super) const UNITS: f64 = 100.;
pub const WEIGHT_FACTOR: i64 = 10;
// Table entries are bounded so that total costs cannot overflow.
pub(super) const MAX_COST: i64 = 5000;
// Steps are clamped to two octaves either way.
const REACH: i32 = 24;
pub(crate) const STEPS: usize = 2 * REACH as usize + 1;
const PAIR: usize = 5 * 5 * 4 * STEPS;
const TRIPLE: usize = 5 * 5 * 5 * STEPS;

/// Fingers of the two most recent notes, latest first; zero means no note.
/// Every search state carries it, also when no learned model is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Recent([u8; 2]);

impl Recent {
    pub(super) fn get(self, age: usize) -> Option<usize> {
        usize::from(self.0[age]).checked_sub(1)
    }
    pub(super) fn push(&mut self, f: usize) {
        self.0 = [f as u8 + 1, self.0[0]];
    }
}

/// Learned costs of one hand, looked up by note during the search.
pub(super) struct Potentials<'a> {
    pub(super) notes: &'a [Note],
    pub(super) source: Source<'a>,
}
pub(super) enum Source<'a> {
    /// Read from the tables directly; nothing is stored per note.
    Tables(&'a History),
    /// Costs of [last finger][finger] for each note, 50 bytes each. Entry 0
    /// repeats the costs of the first note, which has no last finger.
    /// `triple` is [step][finger before last][last finger][finger].
    Network {
        pair: Vec<[i16; 25]>,
        triple: &'a [i16],
    },
}
impl Potentials<'_> {
    /// Cost of finger `f` on note `t` right after finger `g`, which must be 0
    /// for the first note.
    pub(super) fn pair(&self, t: usize, g: usize, f: usize) -> i64 {
        match &self.source {
            Source::Tables(h) => {
                let Some(before) = t.checked_sub(1) else {
                    return 0;
                };
                let (from, to) = (self.notes[before].p, self.notes[t].p);
                h.pair[pair_index(g, f, colours(from, to), step(from, to))]
            }
            Source::Network { pair, .. } => pair[t][g * 5 + f].into(),
        }
    }

    /// Extra cost of finger `f` on note `t >= 2` after finger `e` and then `g`.
    pub(super) fn triple(&self, t: usize, e: usize, g: usize, f: usize) -> i64 {
        let step = step(self.notes[t - 2].p, self.notes[t].p);
        match &self.source {
            Source::Tables(h) => h.triple[triple_index(e, g, f, step)],
            Source::Network { triple, .. } => triple[((step * 5 + e) * 5 + g) * 5 + f].into(),
        }
    }

    /// Cost of an attack of notes starting at `start`; records its fingers.
    pub(super) fn advance(&self, recent: &mut Recent, start: usize, fingers: &[usize]) -> i64 {
        let mut total = 0;
        for (t, &f) in (start..).zip(fingers) {
            let last = recent.get(0);
            total += self.pair(t, last.unwrap_or(0), f);
            if let (Some(g), Some(e)) = (last, recent.get(1)) {
                total += self.triple(t, e, g, f);
            }
            recent.push(f);
        }
        total
    }
}

/// The packed form of a text file with networks, for the fingers or the hands.
/// None if it is no such file, or if the packed form would not give the same
/// networks.
pub fn pack_model(text: &str) -> Option<Vec<u8>> {
    use super::hands::Hands;
    use super::packed::{holds, pack};
    // The text is read first: only a model has a bounded number of lines.
    let (packed, same) = match Learned::decode(text.as_bytes()) {
        Some(Learned::History(_)) => return None,
        Some(model) => {
            let packed = pack(text)?;
            let same = Learned::decode(&packed)? == model;
            (packed, same)
        }
        None => {
            let model = Hands::decode(text.as_bytes())?;
            let packed = pack(text)?;
            let same = Hands::decode(&packed)? == model;
            (packed, same)
        }
    };
    (same && holds(&packed, text)).then_some(packed)
}

/// A model file for `--history-model`.
#[derive(Clone, Debug, PartialEq)]
pub enum Learned {
    History(History),
    Window(super::window::Window),
    Recurrent(super::recurrent::Recurrent),
    Networks(super::networks::Networks),
    Joint(Vec<Vec<f32>>),
}
impl Learned {
    /// A file of text or, for networks, packed by `pack_model`.
    pub fn decode(file: &[u8]) -> Option<Self> {
        if let Some(bytes) = file.strip_prefix(b"BCNO-JOINT-F32-V1\n") {
            return super::joint_weights::load(bytes).map(Self::Joint);
        }
        let mut lines = super::packed::Lines::new(file)?;
        match lines.next()?.text()? {
            super::window::FORMAT => super::window::Window::decode(lines).map(Self::Window),
            super::recurrent::FORMAT => {
                super::recurrent::Recurrent::decode(lines).map(Self::Recurrent)
            }
            super::networks::FORMAT => super::networks::Networks::decode(lines).map(Self::Networks),
            _ => History::decode(std::str::from_utf8(file).ok()?).map(Self::History),
        }
    }

    pub(super) fn potentials<'a>(
        &'a self,
        notes: &'a [Note],
        other: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Potentials<'a>, String> {
        let source = match self {
            Self::History(h) => Source::Tables(h),
            Self::Window(w) => w.source(notes, clock)?,
            Self::Recurrent(r) => r.source(notes, pins, clock)?,
            Self::Networks(n) => n.source(notes, other, pins, clock)?,
            Self::Joint(_) => return Err("Joint requires both hands in joint refingering".into()),
        };
        Ok(Potentials { notes, source })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct History {
    pair: Vec<i64>,
    triple: Vec<i64>,
}

pub(super) fn step(from: i32, to: i32) -> usize {
    ((to - from).clamp(-REACH, REACH) + REACH) as usize
}
pub(super) fn colours(from: i32, to: i32) -> usize {
    let black = |p: i32| usize::from(matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10));
    2 * black(from) + black(to)
}
fn pair_index(g: usize, f: usize, colours: usize, step: usize) -> usize {
    ((g * 5 + f) * 4 + colours) * STEPS + step
}
fn triple_index(e: usize, g: usize, f: usize, step: usize) -> usize {
    ((e * 5 + g) * 5 + f) * STEPS + step
}

/// Note-pair and note-triple counts; memory does not grow with the corpus.
pub struct Counts {
    pair: Vec<f64>,
    triple: Vec<f64>,
}
impl Default for Counts {
    fn default() -> Self {
        Self {
            pair: vec![0.; PAIR],
            triple: vec![0.; TRIPLE],
        }
    }
}
impl Counts {
    /// Add one hand's notes in solver order (left hand reflected). Unknown
    /// fingers break the chain. None if the arguments do not match.
    pub fn add(&mut self, notes: &[Note], fingers: &[Option<usize>]) -> Option<()> {
        if notes.len() != fingers.len() || fingers.iter().flatten().any(|&f| f >= 5) {
            return None;
        }
        let known: Vec<_> = notes.iter().zip(fingers).collect();
        for w in known.windows(2) {
            if let [(a, Some(g)), (b, Some(f))] = *w {
                self.pair[pair_index(*g, *f, colours(a.p, b.p), step(a.p, b.p))] += 1.;
            }
        }
        for w in known.windows(3) {
            if let [(a, Some(e)), (_, Some(g)), (c, Some(f))] = *w {
                self.triple[triple_index(*e, *g, *f, step(a.p, c.p))] += 1.;
            }
        }
        Some(())
    }

    /// Smoothed model; None without any pair of consecutive known fingers.
    pub fn fit(&self) -> Option<History> {
        let (pair, triple) = (&self.pair, &self.triple);
        if pair.iter().sum::<f64>() == 0. {
            return None;
        }
        let cost = |p: f64| ((-p.ln() * UNITS).round() as i64).clamp(-MAX_COST, MAX_COST);
        let sum = |table: &[f64], cells: &mut dyn Iterator<Item = usize>| -> f64 {
            cells.map(|i| table[i]).sum()
        };
        // Additive smoothing; colour cells back off to the colour-blind step.
        let mut pair_cost = vec![0; PAIR];
        for g in 0..5 {
            let ending: [f64; 5] = std::array::from_fn(|f| {
                sum(pair, &mut (0..4 * STEPS).map(|k| pair_index(g, f, 0, k)))
            });
            let from = ending.iter().sum::<f64>();
            for (f, &n) in ending.iter().enumerate() {
                for d in 0..STEPS {
                    let any = sum(pair, &mut (0..4).map(|c| pair_index(g, f, c, d)));
                    let base = (any + 0.5) / (n + 0.5 * STEPS as f64) / 4.;
                    for c in 0..4 {
                        let i = pair_index(g, f, c, d);
                        pair_cost[i] =
                            cost((n + 1.) / (from + 5.) * (pair[i] + 5. * base) / (n + 5.));
                    }
                }
            }
        }
        let count = |e: usize, g: usize, f: usize| -> f64 {
            sum(triple, &mut (0..STEPS).map(|d| triple_index(e, g, f, d)))
        };
        let mut triple_cost = vec![0; TRIPLE];
        for g in 0..5 {
            let last: [f64; 5] = std::array::from_fn(|f| (0..5).map(|e| count(e, g, f)).sum());
            let middle: f64 = last.iter().sum();
            for e in 0..5 {
                let both: f64 = (0..5).map(|f| count(e, g, f)).sum();
                for f in 0..5 {
                    let base = (last[f] + 1.) / (middle + 5.);
                    let ratio = (count(e, g, f) + 5. * base) / (both + 5.) / base;
                    let ends: f64 = (0..5).map(|m| count(e, m, f)).sum();
                    for d in 0..STEPS {
                        let any = sum(triple, &mut (0..5).map(|m| triple_index(e, m, f, d)));
                        triple_cost[triple_index(e, g, f, d)] =
                            cost(ratio * (any + 0.5) / (ends + 0.5 * STEPS as f64));
                    }
                }
            }
        }
        Some(History {
            pair: pair_cost,
            triple: triple_cost,
        })
    }
}

impl History {
    #[cfg(test)]
    fn fit<'a>(
        samples: impl IntoIterator<Item = (&'a [Note], &'a [Option<usize>])>,
    ) -> Option<Self> {
        let mut counts = Counts::default();
        for (notes, fingers) in samples {
            counts.add(notes, fingers)?;
        }
        counts.fit()
    }

    pub fn encode(&self) -> String {
        let row = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(" ");
        format!("{FORMAT}\n{}\n{}\n", row(&self.pair), row(&self.triple))
    }

    pub fn decode(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next() != Some(FORMAT) {
            return None;
        }
        let mut row = |len: usize| -> Option<Vec<i64>> {
            let values: Vec<i64> = lines
                .next()?
                .split(' ')
                .map(|v| v.parse().ok())
                .collect::<Option<_>>()?;
            let bounded = values.iter().all(|v| (-MAX_COST..=MAX_COST).contains(v));
            (values.len() == len && bounded).then_some(values)
        };
        let model = Self {
            pair: row(PAIR)?,
            triple: row(TRIPLE)?,
        };
        lines.next().is_none().then_some(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bem::{solve_history, DEFAULT};

    fn line(pitches: &[i32]) -> Vec<Note> {
        let note = |(i, &p)| Note {
            p,
            on: i as i32,
            off: i as i32 + 1,
        };
        pitches.iter().enumerate().map(note).collect()
    }

    fn model() -> History {
        let notes = line(&[60, 62, 64, 65, 67, 65, 64, 62, 60]);
        let fingers = [0, 1, 2, 3, 4, 3, 2, 1, 0].map(Some);
        History::fit([(&notes[..], &fingers[..])]).unwrap()
    }

    #[test]
    fn round_trip_and_rejection() {
        let text = model().encode();
        assert!(text.len() < MAX_BYTES);
        assert_eq!(History::decode(&text), Some(model()));
        for bad in [
            text.replace("history-v1", "history-v2"),
            text.replacen(' ', " 5001 ", 1),
            text.replacen('\n', "\n9999 ", 1),
            format!("{text}0\n"),
            text.lines().take(2).collect::<Vec<_>>().join("\n"),
        ] {
            assert_eq!(History::decode(&bad), None);
        }
    }

    #[test]
    fn pair_probabilities_sum_to_one() {
        let model = model();
        for g in 0..5 {
            let mass: f64 = (0..5 * 4 * STEPS)
                .map(|k| (-model.pair[pair_index(g, 0, 0, k)] as f64 / UNITS).exp())
                .sum();
            assert!((mass - 1.).abs() < 0.01, "{g} {mass}");
        }
    }

    #[test]
    fn unknown_fingers_break_the_chain() {
        let notes = line(&[60, 62, 64]);
        assert_eq!(
            History::fit([(&notes[..], &[Some(0), None, Some(2)][..])]),
            None
        );
        assert_eq!(History::fit([(&notes[..], &[Some(0)][..])]), None);
        assert_eq!(History::fit([]), None);
    }

    #[test]
    fn search_matches_enumeration() {
        let model = Learned::History(model());
        let mut seed = 5u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 12) % n) as i32
        };
        let clock = Clock::default();
        for case in 0..60 {
            // Melodies and pairs of two-note chords, without overlaps.
            let mut notes: Vec<_> = (0..4)
                .map(|i| {
                    let on = if case % 2 == 0 { i } else { i / 2 };
                    let p = 60 + draw(6) + if case % 2 == 1 { 6 * (i % 2) } else { 0 };
                    Note { p, on, off: on + 1 }
                })
                .collect();
            notes.sort_by_key(|n| (n.on, n.p));
            let solve = |pins: &[Option<usize>]| {
                solve_history(
                    &notes,
                    pins,
                    &clock,
                    None,
                    DEFAULT,
                    false,
                    Some((&model, &[])),
                )
                .ok()
            };
            // Pinning every finger scores that single path.
            let best = (0..625usize)
                .filter_map(|code| {
                    let pins = [code / 125, code / 25 % 5, code / 5 % 5, code % 5].map(Some);
                    solve(&pins).map(|p| (p.total_cost, p.path))
                })
                .min();
            let found = solve(&[None; 4]).map(|p| (p.total_cost, p.path));
            assert_eq!(found, best, "case {case}");
        }
    }

    #[test]
    fn monophonic_search_matches_general_search() {
        let model = Learned::History(model());
        let mut seed = 11u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 12) % n) as i32
        };
        for case in 0..100 {
            let notes = line(&[(); 12].map(|_| 48 + draw(30)));
            let pins: Vec<_> = (0..12)
                .map(|i| (case % 3 == 0 && i % 4 == 1).then(|| draw(5) as usize))
                .collect();
            // A beam wide enough to keep every state forces the general search.
            let solve = |width| {
                let clock = Clock::default();
                let found = solve_history(
                    &notes,
                    &pins,
                    &clock,
                    width,
                    DEFAULT,
                    false,
                    Some((&model, &[])),
                );
                found.map(|p| (p.total_cost, p.path)).unwrap()
            };
            assert_eq!(solve(None), solve(Some(1 << 20)), "case {case}");
        }
    }

    #[test]
    fn costs_come_from_the_last_two_notes() {
        let model = model();
        let notes = line(&[60, 62, 64]);
        let costs = Potentials {
            notes: &notes,
            source: Source::Tables(&model),
        };
        let mut recent = Recent::default();
        let found = [0, 1, 2].map(|i| costs.advance(&mut recent, i, &[i]));
        let second = model.pair[pair_index(0, 1, 0, step(60, 62))];
        let third = model.pair[pair_index(1, 2, 0, step(62, 64))]
            + model.triple[triple_index(0, 1, 2, step(60, 64))];
        assert_eq!(found, [0, second, third]);
        assert_eq!((recent.get(0), recent.get(1)), (Some(2), Some(1)));
    }
}
