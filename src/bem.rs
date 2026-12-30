//! BEM-1: event-level dynamic programming. All finger indices are zero based.
pub mod context;
pub mod crf;
#[allow(dead_code)]
pub(crate) mod hand_repair;
pub mod hands;
pub mod history;
#[allow(dead_code)]
pub(crate) mod joint;
mod joint_weights;
mod kernel;
#[cfg(test)]
mod motion_research;
mod networks;
mod packed;
#[cfg(test)]
mod recovery_tests;
mod recurrent;
mod window;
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
// Balliauw, Herremans, Palhazi Cuervo and Sörensen (2017), "A variable
// neighborhood search algorithm to generate piano fingerings for polyphonic
// sheet music", ITOR, doi:10.1111/itor.12211, tables 1, 9 and 10:
// the same rows and columns in 14-key units of x(p), for a large, medium and
// small right hand. As in SPANS, the negative minima of thumb pairs are raised
// to 1, because a grip never crosses fingers inside one attack.
const BALLIAUW_LARGE: [[i32; 6]; 10] = [
    [1, 1, 1, 6, 9, 11],
    [1, 1, 3, 9, 13, 15],
    [1, 1, 5, 11, 14, 16],
    [1, 1, 7, 12, 16, 18],
    [1, 1, 1, 2, 5, 7],
    [1, 1, 3, 4, 6, 8],
    [2, 2, 5, 6, 10, 12],
    [1, 1, 1, 2, 2, 4],
    [1, 1, 3, 4, 6, 8],
    [1, 1, 1, 2, 4, 6],
];
const BALLIAUW_MEDIUM: [[i32; 6]; 10] = [
    [1, 1, 1, 5, 8, 10],
    [1, 1, 3, 9, 12, 14],
    [1, 1, 5, 11, 13, 15],
    [1, 1, 7, 12, 14, 16],
    [1, 1, 1, 2, 5, 7],
    [1, 1, 3, 4, 6, 8],
    [2, 2, 5, 6, 10, 12],
    [1, 1, 1, 2, 2, 4],
    [1, 1, 3, 4, 6, 8],
    [1, 1, 1, 2, 4, 6],
];
const BALLIAUW_SMALL: [[i32; 6]; 10] = [
    [1, 1, 1, 3, 8, 10],
    [1, 1, 3, 6, 10, 12],
    [1, 1, 5, 8, 11, 13],
    [1, 1, 7, 10, 12, 14],
    [1, 1, 1, 2, 4, 6],
    [1, 1, 3, 4, 6, 8],
    [2, 2, 5, 6, 8, 10],
    [1, 1, 1, 2, 2, 4],
    [1, 1, 3, 4, 6, 8],
    [1, 1, 1, 2, 4, 6],
];

/// Which table limits the span between two fingers of one hand, and in which
/// unit distances are measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpanModel {
    /// Parncutt et al. (1997), in semitones. The default.
    #[default]
    Parncutt,
    /// Balliauw et al. (2017), in 14-key units, for a large right hand.
    BalliauwLarge,
    /// Balliauw et al. (2017), in 14-key units, for a medium right hand.
    BalliauwMedium,
    /// Balliauw et al. (2017), in 14-key units, for a small right hand.
    BalliauwSmall,
}

impl SpanModel {
    pub const NAMES: [(&'static str, SpanModel); 4] = [
        ("parncutt", SpanModel::Parncutt),
        ("balliauw-large", SpanModel::BalliauwLarge),
        ("balliauw-medium", SpanModel::BalliauwMedium),
        ("balliauw-small", SpanModel::BalliauwSmall),
    ];

    pub fn parse(name: &str) -> Option<SpanModel> {
        Self::NAMES
            .iter()
            .find_map(|&(n, m)| (n == name).then_some(m))
    }

    /// The unit of span distances and of their excess in relaxation reports.
    pub fn in_keys(self) -> bool {
        self != SpanModel::Parncutt
    }

    fn table(self) -> &'static [[i32; 6]; 10] {
        match self {
            SpanModel::Parncutt => &SPANS,
            SpanModel::BalliauwLarge => &BALLIAUW_LARGE,
            SpanModel::BalliauwMedium => &BALLIAUW_MEDIUM,
            SpanModel::BalliauwSmall => &BALLIAUW_SMALL,
        }
    }

    // Signed distance from one pitch to another in this model's unit.
    fn gap(self, from: i32, to: i32) -> i32 {
        if self.in_keys() {
            x(to) - x(from)
        } else {
            to - from
        }
    }

    /// The name `--span-model` takes for this table.
    pub fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find_map(|&(n, m)| (m == self).then_some(n))
            .expect("every model is named")
    }
}

// The table of the whole process. It is chosen at most once: the first read
// fixes the default, and a later choice of another table is refused, so every
// distance and limit of every solve in the process comes from one table.
static SPAN_MODEL: std::sync::OnceLock<SpanModel> = std::sync::OnceLock::new();

/// Choose the span table for the whole process, before any solve. Choosing the
/// table already in use is a no-op; choosing another one after the first
/// choice or the first solve is an error.
pub(crate) fn init_span_model(model: SpanModel) -> Result<(), String> {
    let chosen = *SPAN_MODEL.get_or_init(|| model);
    if chosen == model {
        Ok(())
    } else {
        Err(format!(
            "指の開きの表は {} に決まっているので、{} には変えられません",
            chosen.name(),
            model.name()
        ))
    }
}

/// The span table of this process; the default once anything has read it.
pub(crate) fn span_model() -> SpanModel {
    *SPAN_MODEL.get_or_init(SpanModel::default)
}

// Distance from one held pitch to another in the current model's unit.
fn gap(from: i32, to: i32) -> i32 {
    span_model().gap(from, to)
}

/// Practical minimum distance in semitones from the thumb up to finger `f`
/// (0 = thumb): how far below `f` the thumb is at least, with the hand at its
/// most compressed.
pub(crate) fn thumb_min_distance(f: usize) -> i32 {
    if f == 0 {
        0
    } else {
        SPANS[f - 1][0]
    }
}
fn span(i: usize, j: usize, d: i32) -> Option<i64> {
    span_in(span_model(), i, j, d)
}
fn span_in(model: SpanModel, i: usize, j: usize, d: i32) -> Option<i64> {
    let (strain, excess) = open_span_in(model, i, j, d);
    (excess == 0).then_some(strain)
}
// Strain extended past the practical limits, and units beyond them.
fn open_span(i: usize, j: usize, d: i32) -> (i64, i64) {
    open_span_in(span_model(), i, j, d)
}
fn open_span_in(model: SpanModel, i: usize, j: usize, d: i32) -> (i64, i64) {
    let [min, cmin, lo, hi, cmax, max] = model.table()[[0, 4, 7, 9][i] + j - i - 1];
    let strain = (d - d.clamp(lo, hi)).pow(2) + 3 * (d - d.clamp(cmin, cmax)).pow(2);
    (strain.into(), (d - d.clamp(min, max)).abs().into())
}

// Penalties used only when no path satisfies the hard limits, in multiples of
// the attack's weight sum so that every weight scale gets the same trade-off.
#[derive(Clone, Copy)]
struct Relaxation {
    // Each earlier note let go before its written end.
    release: i64,
    // Each semitone beyond a practical span inside one attack.
    stretch: i64,
}
// Chosen on PianoVAM training recordings only; agreement is flat from 2 to 16
// for release and from 1 to 4 for stretch.
const RELAXATION: Relaxation = Relaxation {
    release: 4,
    stretch: 1,
};

// span, displacement, non-thumb crossing, thumb pass, short finger on black,
// rapid repetition, three-note pattern, speed excess, changed pitch on same finger.
pub type Features = [i64; 9];

// Legacy BEM-1 wrist displacement excess; preserve integer truncation.
fn speed_excess(shift: i64, ms: i64) -> i64 {
    (shift * 20 - ms).max(0) / 20
}

#[cfg(test)]
#[test]
fn speed_excess_legacy_contract() {
    for shift in 0..=128 {
        for ms in 1..=3000 {
            let expected = (shift - (ms + 19) / 20).max(0);
            assert_eq!(speed_excess(shift, ms), expected);
        }
    }
    assert_eq!(speed_excess(2, 19), 1);
    assert_eq!(speed_excess(2, 20), 1);
    assert_eq!(speed_excess(2, 21), 0);
}
pub const DEFAULT: Features = [2, 2, 16, 3, 5, 12, 6, 2, 10];

/// Opt-in cost for using a finger again before it has recovered (#224, phase A).
/// An attack by finger f `delta` ms after that finger's previous attack costs
/// `floor(weight * (ms[f] - delta)^2 / delta^2)` while `delta < ms[f]`; the first
/// attack of a finger costs nothing. `delta` runs from onset to onset and is the
/// difference of the two absolute onset times from `Clock::seconds`, each rounded
/// to a microsecond, so it does not drift over many short gaps the way a sum of
/// the per-gap milliseconds of the other timing features would. A delta below
/// 1 ms counts as 1 ms. `ms` is a tunable hypothesis, not a measured
/// physiological constant. Weight 0 is the plain BEM-1 objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recovery {
    weight: i64,
    ms: [i64; 5],
}

/// Recovery time of every finger when none is given.
pub const RECOVERY_DEFAULT_MS: i64 = 200;

impl Recovery {
    /// `weight` 0..=1000 and every time 1..=2000 ms. With delta at least 1 ms
    /// these bounds keep each penalty below 1000 * 2000^2 = 4e9, and every
    /// product below 1000 * (2e6 us)^2 = 4e15.
    pub fn new(weight: i64, ms: [i64; 5]) -> Result<Self, String> {
        if !(0..=1000).contains(&weight) {
            return Err("--recovery-weight は 0〜1000 の整数です".into());
        }
        if ms.iter().any(|t| !(1..=2000).contains(t)) {
            return Err("--recovery-ms は 1〜2000 の整数です".into());
        }
        Ok(Self { weight, ms })
    }

    // `delta` in microseconds.
    fn penalty(&self, f: usize, delta: i64) -> i64 {
        let t = self.ms[f] * 1000;
        if delta >= t {
            return 0;
        }
        let d = delta.max(1000);
        self.weight * (t - d).pow(2) / d.pow(2)
    }

    // One attack `gap` microseconds after the previous one, played by `fingers`. Costs are
    // taken from the state before the attack and every finger of a chord is then
    // updated at once. A finger whose elapsed time reaches its recovery time is
    // `RESTED`: every later delta is larger, so every later penalty is 0 and
    // states that differ only there have the same future costs.
    fn step(&self, rest: Rest, gap: i64, fingers: &[usize]) -> (Rest, i64) {
        let mut next = [RESTED; 5];
        let mut total = 0;
        for (f, (&r, new)) in rest.iter().zip(&mut next).enumerate() {
            let elapsed = (r != RESTED).then(|| i64::from(r) + gap);
            if fingers.contains(&f) {
                total += elapsed.map_or(0, |d| self.penalty(f, d));
                *new = 0;
            } else if let Some(d) = elapsed.filter(|&d| d < self.ms[f] * 1000) {
                *new = u32::try_from(d).expect("elapsed below 2000 ms");
            }
        }
        (next, total)
    }
}

// Elapsed microseconds since each finger's last attack, as of the latest attack.
// Each is the difference of two rounded absolute times, so adding the gaps of
// the attacks between them telescopes to that difference exactly.
type Rest = [u32; 5];
const RESTED: u32 = u32::MAX;

fn cost(a: Features, b: Features) -> i64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Default, PartialEq)]
pub struct Clock {
    pub divisions: i32,
    pub changes: std::collections::BTreeMap<i32, f64>,
    pub override_bpm: Option<f64>,
}
impl Clock {
    // Continuous time in seconds from tick 0 to `end`. Unlike `ms`, no 60 s clamp.
    pub fn seconds(&self, end: i32) -> f64 {
        let mut bpm = self
            .changes
            .range(..=0)
            .next_back()
            .map_or(120., |(_, v)| *v);
        let mut beats = 0.;
        let mut pos = 0;
        for (&tick, &next) in self.changes.range(0..end) {
            if tick > pos {
                beats += f64::from(tick - pos) / bpm;
                pos = tick;
            }
            bpm = next;
        }
        if end > pos {
            beats += f64::from(end - pos) / bpm;
        }
        let beats = self.override_bpm.map_or(beats, |v| f64::from(end) / v);
        beats * 60. / f64::from(self.divisions.max(1))
    }
    // Absolute time of `tick` in whole microseconds, for the recovery cost.
    fn micros(&self, tick: i32) -> i64 {
        (self.seconds(tick) * 1e6).round() as i64
    }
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

// Multiply-rotate hashing for search states. The default hasher resists crafted
// collisions, which local scores do not need, at about a fifth of total CPU time.
#[derive(Default)]
struct StateHasher(u64);
impl std::hash::Hasher for StateHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b.into());
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v.into());
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u32(v as u32);
    }
    fn write_u16(&mut self, v: u16) {
        self.write_u64(v.into());
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn write_isize(&mut self, v: isize) {
        self.write_u64(v as u64);
    }
    fn finish(&self) -> u64 {
        // The table picks buckets from the low bits, which mix least.
        self.0.rotate_left(26)
    }
}
type StateMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<StateHasher>>;

type Held = [Option<Note>; 5];

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct State {
    held: Held,
    // Wrist estimate, last single attack and the preceding finger for three-note rules.
    wrist: Option<i32>,
    last: Option<(i32, usize)>,
    prior: Option<(i32, usize)>,
    // Used only with a history model; otherwise empty, so states do not split.
    recent: history::Recent,
}

type Fingers = [usize; 5];

// Hand position after an attack: notes held into the next one, and its costs.
#[derive(Clone, Copy)]
struct Grip {
    held: Held,
    wrist: i32,
    strain: i64,
    black: i64,
}

// `State` inside one search layer. The posture is an index into the layer's list, and
// only the finger is kept of the single note before last, because every state of a
// layer has the same pitches there.
#[derive(Clone, Copy)]
struct Node {
    posture: u32,
    prior: Option<u8>,
    recent: history::Recent,
    // Used only with a recovery cost; otherwise all `RESTED`, so states do not split.
    rest: Rest,
}
// What a hand position passes on: its notes still held, as an index into the layer's
// list, its wrist, and the finger if it was a single note. `recent` holds the attack's
// last fingers with a history model.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct Posture {
    held: u32,
    wrist: Option<i32>,
    last: Option<u8>,
    recent: history::Recent,
}
// Every index counts items that are held in memory, each larger than one byte.
fn index(i: usize) -> u32 {
    i.try_into().expect("more than 2^32 search states")
}

// Hand positions by held notes and candidate, worked out when first needed. Room is
// made only for held notes that a state of the layer reaches, so a narrow beam or a
// small transition budget also bounds this memory.
#[derive(Default)]
struct Grips {
    choices: usize,
    // Row of each entry of the layer's list of held notes.
    rows: Vec<Option<u32>>,
    slots: Vec<Option<Reached>>,
}
// Posture, its wrist, and the part of the cost that no earlier finger changes.
type Reached = Result<(u32, i32, i64), AttackRejection>;
impl Grips {
    fn reset(&mut self, held: usize, choices: usize) {
        self.choices = choices;
        self.slots.clear();
        self.rows.clear();
        self.rows.resize(held, None);
    }

    fn slot(&mut self, held: usize, choice: usize) -> &mut Option<Reached> {
        let row = *self.rows[held].get_or_insert_with(|| {
            let row = index(self.slots.len() / self.choices);
            self.slots.resize(self.slots.len() + self.choices, None);
            row
        });
        &mut self.slots[row as usize * self.choices + choice]
    }
}

// Best way found to reach a state. `rank` and `choice` index the previous layer and the
// attack's fingerings; visiting them in order makes ties go to the first.
#[derive(Clone, Copy)]
struct Arrival {
    total: i64,
    rank: u32,
    choice: u8,
    node: Node,
}

struct Attack<'a> {
    notes: &'a [Note],
    ms: i64,
    next: i32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttackRejection {
    OccupiedFinger,
    PairGeometry,
}

impl Attack<'_> {
    fn advance(&self, old: State, fs: Fingers) -> Option<(State, Features)> {
        self.advance_checked(old, fs).ok()
    }

    fn advance_checked(
        &self,
        old: State,
        fs: Fingers,
    ) -> Result<(State, Features), AttackRejection> {
        self.advance_with(old, fs, span)
    }

    // Lets go of earlier notes that block this fingering and permits wide spans
    // inside the attack. Returns released notes and semitones beyond the limits.
    fn advance_relaxed(&self, old: State, fs: Fingers) -> (State, Features, [i64; 2]) {
        let (grip, counts) = self.grip_relaxed(old.held, fs);
        let (state, features) = self.arrive(old, fs, grip);
        (state, features, counts)
    }

    fn grip_relaxed(&self, mut held: Held, fs: Fingers) -> (Grip, [i64; 2]) {
        let released = self.release_blocking(&mut held, fs).count_ones().into();
        let mut stretched = 0;
        let grip = self
            .grip(held, fs, |i, j, d| {
                let (strain, excess) = open_span(i, j, d);
                stretched += excess;
                Some(strain)
            })
            .expect("fingers in one attack are distinct");
        (grip, [released, stretched])
    }

    // Lets go of the earlier notes that block this fingering, keeping every other
    // limit. Returns which of the held fingers were let go, one bit each.
    fn advance_released(&self, old: State, fs: Fingers) -> Option<(State, Features, u8)> {
        let mut held = old.held;
        let released = self.release_blocking(&mut held, fs);
        let grip = self.grip(held, fs, span).ok()?;
        let (state, features) = self.arrive(old, fs, grip);
        Some((state, features, released))
    }

    // Empties each held finger that a note of this attack needs, or whose key no
    // finger of the attack can reach beside it. Returns those fingers, one bit each.
    fn release_blocking(&self, held: &mut Held, fs: Fingers) -> u8 {
        let mut released = 0u8;
        for (&n, f) in self.notes.iter().zip(fs) {
            for (j, h) in held.iter_mut().enumerate() {
                let blocked = h.is_some_and(|v| {
                    let d = gap(v.p, n.p);
                    j == f || if j < f { span(j, f, d) } else { span(f, j, -d) }.is_none()
                });
                if blocked {
                    *h = None;
                    released |= 1 << j;
                }
            }
        }
        released
    }

    fn advance_with(
        &self,
        old: State,
        fs: Fingers,
        span: impl FnMut(usize, usize, i32) -> Option<i64>,
    ) -> Result<(State, Features), AttackRejection> {
        Ok(self.arrive(old, fs, self.grip(old.held, fs, span)?))
    }

    fn arrive(&self, old: State, fs: Fingers, grip: Grip) -> (State, Features) {
        let mut a = self.movement(old.wrist, old.last, old.prior, fs, grip.wrist);
        a[0] = grip.strain;
        a[4] = grip.black;
        let single = self.notes.len() == 1;
        let state = State {
            held: grip.held,
            wrist: Some(grip.wrist),
            last: single.then_some((self.notes[0].p, fs[0])),
            prior: if single { old.last } else { None },
            recent: old.recent,
        };
        (state, a)
    }

    // The part of a transition that depends only on the notes still held.
    fn grip(
        &self,
        mut held: Held,
        fs: Fingers,
        mut span: impl FnMut(usize, usize, i32) -> Option<i64>,
    ) -> Result<Grip, AttackRejection> {
        let (mut strain, mut black) = (0, 0);
        for (&n, f) in self.notes.iter().zip(fs) {
            if held[f].is_some() {
                return Err(AttackRejection::OccupiedFinger);
            }
            for (j, h) in held.iter().enumerate() {
                if let Some(v) = h {
                    let d = gap(v.p, n.p);
                    strain += if j < f {
                        span(j, f, d).ok_or(AttackRejection::PairGeometry)?
                    } else {
                        span(f, j, -d).ok_or(AttackRejection::PairGeometry)?
                    };
                }
            }
            if matches!(f, 0 | 4) && matches!(n.p % 12, 1 | 3 | 6 | 8 | 10) {
                black += 1
            }
            held[f] = Some(n);
        }
        // Estimate hand location from the entire sounding chord, including sustained notes.
        let mut sum = 0;
        let mut count = 0;
        for (f, h) in held.iter().enumerate() {
            if let Some(n) = h {
                sum += x(n.p) - [0, 2, 4, 6, 8][f];
                count += 1
            }
        }
        let wrist = (sum + count / 2) / count;
        // Within the relaxed range prefer a balanced posture around the wrist.
        for (f, h) in held.iter().enumerate() {
            if let Some(n) = h {
                strain += i64::from((x(n.p) - [0, 2, 4, 6, 8][f] - wrist).abs());
            }
        }
        for h in &mut held {
            if h.is_some_and(|v| v.off <= self.next) {
                *h = None
            }
        }
        Ok(Grip {
            held,
            wrist,
            strain,
            black,
        })
    }

    // The other features, which depend on how the hand got here.
    fn movement(
        &self,
        before: Option<i32>,
        last: Option<(i32, usize)>,
        prior: Option<(i32, usize)>,
        fs: Fingers,
        wrist: i32,
    ) -> Features {
        let mut a = [0; 9];
        if let Some(q) = before {
            let shift = i64::from((wrist - q).abs());
            a[1] = shift;
            a[7] = speed_excess(shift, self.ms);
        }
        if let ([n], Some((p, j))) = (self.notes, last) {
            let f = fs[0];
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
            if let Some((before, i)) = prior {
                a[6] = turn(before, p, n.p, i, j, f);
            }
        }
        a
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
            let d = gap(v.p, n.p);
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
    // Where the path breaks the hard limits; empty when it satisfies them all.
    pub relaxed: Vec<Relaxed>,
}

/// One broken hard limit. Notes are indices into the solved slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Relaxed {
    /// The note must end at `tick`, before its written end.
    Released { note: usize, tick: i32 },
    /// Two notes of one attack are `excess` semitones outside the practical span.
    Stretched {
        low: usize,
        high: usize,
        excess: i64,
    },
}

// Find every broken limit from note intervals alone, independent of DP state.
// None means the path is not a legal relaxed fingering at all.
fn relaxations(notes: &[Note], pins: &[Option<usize>], path: &[usize]) -> Option<Vec<Relaxed>> {
    if notes.len() != path.len() || notes.len() != pins.len() {
        return None;
    }
    let mut found = vec![];
    // (note index, tick at which the finger lets go)
    let mut sounding: Vec<(usize, i32)> = vec![];
    for (i, (&n, &f)) in notes.iter().zip(path).enumerate() {
        if f >= 5 || pins[i].is_some_and(|pin| pin != f) {
            return None;
        }
        for (j, end) in &mut sounding {
            let (v, g) = (notes[*j], path[*j]);
            if *end <= n.on {
                continue;
            }
            let rise = gap(v.p, n.p) * (f as i32 - g as i32).signum();
            let excess = (f != g).then(|| open_span(f.min(g), f.max(g), rise).1);
            if v.on == n.on {
                // Notes of one attack are sorted by pitch and need rising fingers.
                match excess {
                    Some(excess) if n.p > v.p && f > g => {
                        if excess > 0 {
                            found.push(Relaxed::Stretched {
                                low: *j,
                                high: i,
                                excess,
                            });
                        }
                    }
                    _ => return None,
                }
            } else if excess != Some(0) {
                *end = n.on;
                found.push(Relaxed::Released {
                    note: *j,
                    tick: n.on,
                });
            }
        }
        sounding.retain(|&(_, end)| end > n.on);
        sounding.push((i, n.off));
    }
    Some(found)
}
fn turn(before: i32, p: i32, pitch: i32, i: usize, j: usize, f: usize) -> i64 {
    i64::from(
        (i == 0 && f == 0 && j != 0 && (p - before) * (pitch - p) > 0)
            || matches!((i, j, f), (2, 4, 3) | (3, 4, 2)),
    )
}

fn monophonic(notes: &[Note]) -> bool {
    notes
        .windows(2)
        .all(|w| w[0].on < w[1].on && w[0].off <= w[1].on)
}

// Single attacks with no overlapping holds. Wrist and last pitch are determined
// by the current note and finger. Only the turn feature reads one finger further back.
#[cfg(test)]
fn mono(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    model: impl Fn(&Attack, bool) -> Features,
) -> Option<Plan> {
    mono_limited(notes, pins, clock, model, None, None).ok()
}

fn mono_limited(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    model: impl Fn(&Attack, bool) -> Features,
    limits: Option<SearchLimits>,
    history: Option<&history::Potentials>,
) -> Result<Plan, SearchFailure> {
    mono_objective(notes, pins, clock, model, limits, history, |_, _| 0)
}

fn mono_objective(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    model: impl Fn(&Attack, bool) -> Features,
    mut limits: Option<SearchLimits>,
    history: Option<&history::Potentials>,
    extra_cost: impl Fn(i64, i64) -> i64,
) -> Result<Plan, SearchFailure> {
    mono_counted_objective(notes, pins, clock, model, &mut limits, history, extra_cost)
}

fn mono_counted_objective(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    model: impl Fn(&Attack, bool) -> Features,
    limits: &mut Option<SearchLimits>,
    history: Option<&history::Potentials>,
    extra_cost: impl Fn(i64, i64) -> i64,
) -> Result<Plan, SearchFailure> {
    let capacity = limits.map_or(notes.len(), |l| notes.len().min(l.trace));
    let mut parents = Vec::with_capacity(capacity);
    let mut costs = [0i64; 25];
    let mut order = vec![0usize];
    let mut states = [State::default(); 5];
    for (t, n) in notes.iter().enumerate() {
        if limits.is_some_and(|l| parents.len() >= l.trace) {
            return Err(SearchFailure::TraceLimit {
                tick: n.on,
                mono: true,
            });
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
                if let Some(l) = limits {
                    if l.transitions == 0 {
                        return Err(SearchFailure::TransitionLimit {
                            tick: n.on,
                            mono: true,
                        });
                    }
                    l.transitions -= 1;
                }
                let edge = *edges[j][f].get_or_insert_with(|| {
                    let (mut state, a) = attack.advance(states[j], [f; 5]).unwrap();
                    state.prior = None;
                    next[f] = state;
                    let learned = match history {
                        Some(h) => h.pair(t, j, f),
                        None => 0,
                    };
                    cost(a, weights) + learned + extra_cost(a[1], attack.ms)
                });
                let extra = if t < 2 {
                    0
                } else {
                    let e = id / 5;
                    turn(notes[t - 2].p, notes[t - 1].p, n.p, e, j, f) * weights[6]
                        + history.map_or(0, |h| h.triple(t, e, j, f))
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
            let first = id % 5 * 5;
            children.extend((first..first + 5).filter(|&k| back[k] == id as u8));
        }
        if limits.is_some_and(|l| children.len() > l.states) {
            return Err(SearchFailure::StateLimit {
                tick: n.on,
                mono: true,
            });
        }
        order = children;
        costs = best;
        parents.push(back);
        states = next;
    }
    let mut id = *order
        .iter()
        .min_by_key(|&&k| costs[k])
        .ok_or(SearchFailure::VerificationFailed)?;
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
        let (mut new, a) = attack
            .advance(state, [f; 5])
            .ok_or(SearchFailure::VerificationFailed)?;
        if let Some(history) = history {
            replay += history.advance(&mut new.recent, t, &[f]);
        }
        replay += cost(a, model(&attack, t == 0)) + extra_cost(a[1], attack.ms);
        state = new;
        prev = n.on;
        for (x, y) in features.iter_mut().zip(a) {
            *x += y;
        }
    }
    if replay != total || !valid(notes, pins, &path) {
        return Err(SearchFailure::VerificationFailed);
    }
    Ok(Plan {
        path,
        features,
        total_cost: total,
        relaxed: vec![],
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
    solve_with(notes, pins, clock, width, weights, false)
}

/// Like `solve_diagnostic`; `relaxed` allows a penalized path when the hard
/// limits have none.
pub fn solve_with(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    relaxed: bool,
) -> Result<Plan, String> {
    solve_history(notes, pins, clock, width, weights, relaxed, None)
}

fn solve_learned(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    relaxed: bool,
    costs: &history::Potentials,
) -> Result<Plan, SolveError> {
    let history = Some(costs);

    let model = |_: &Attack, _| weights;
    if width.is_none() && monophonic(notes) {
        return mono_limited(notes, pins, clock, model, None, history).map_err(SolveError::from);
    }
    sparse_or_relaxed(notes, pins, clock, width, model, None, relaxed, history)
        .map_err(SolveError::from)
}

/// Why a solve failed, and the onset tick of the attack where the search
/// stopped when it stopped at one. `message` is what `solve_history` returns.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SolveError {
    pub message: String,
    pub tick: Option<i32>,
    /// The attack at `tick` fails for every split between the hands
    /// (joint preflight), not because of earlier choices or a limit.
    pub unsplittable: bool,
    /// With `unsplittable`: only splits that keep the attack's hand pins
    /// were tried, so another split might still play it.
    pub pinned: bool,
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<SearchFailure> for SolveError {
    fn from(failure: SearchFailure) -> Self {
        Self {
            message: failure.to_string(),
            tick: failure.tick(),
            ..Self::default()
        }
    }
}

impl From<&str> for SolveError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl From<String> for SolveError {
    fn from(message: String) -> Self {
        Self {
            message,
            ..Self::default()
        }
    }
}

impl SearchFailure {
    /// Onset tick of the attack where the search stopped, if any.
    pub(crate) fn tick(&self) -> Option<i32> {
        match self {
            Self::TransitionLimit { tick, .. }
            | Self::StateLimit { tick, .. }
            | Self::TraceLimit { tick, .. }
            | Self::NoFeasibleState { tick, .. } => Some(*tick),
            Self::VerificationFailed => None,
        }
    }
}

/// `solve_with` plus learned costs from the fingers of the last two notes. With
/// the model come the notes of the other hand, in that hand's own frame.
/// `total_cost` is then in history units, with BEM weights scaled to match.
pub fn solve_history(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    relaxed: bool,
    history: Option<(&history::Learned, &[Note])>,
) -> Result<Plan, String> {
    solve_history_located(notes, pins, clock, width, weights, relaxed, history)
        .map_err(|e| e.message)
}

/// Joint probabilities for fixed staff hands in physical pitch.
pub(crate) fn joint_fixed_probabilities(
    model: &history::Learned,
    parts: [&[Note]; 2],
    clock: &Clock,
) -> Result<[Vec<[f64; 5]>; 2], String> {
    let history::Learned::Joint(w) = model else {
        return Err("expected Joint model".into());
    };
    let mut all: Vec<_> = parts
        .iter()
        .enumerate()
        .flat_map(|(h, ns)| {
            ns.iter().enumerate().map(move |(i, n)| {
                (
                    h,
                    i,
                    Note {
                        p: if h == 1 { 124 - n.p } else { n.p },
                        ..*n
                    },
                )
            })
        })
        .collect();
    all.sort_by_key(|(h, i, n)| (n.on, n.p, *h, *i));
    if all.is_empty() {
        return Ok([Vec::new(), Vec::new()]);
    }
    let ns: Vec<_> = all.iter().map(|v| v.2).collect();
    let times: Vec<_> = ns
        .iter()
        .map(|n| {
            let a = clock.micros(n.on);
            (a, clock.micros(n.off).max(a.saturating_add(1)))
        })
        .collect();
    let hands: Vec<_> = all.iter().map(|v| v.0 == 1).collect();
    let (_, p) = joint_weights::predict_timed(w, &ns, &times, Some(&hands))?;
    let mut out = [vec![[0.; 5]; parts[0].len()], vec![[0.; 5]; parts[1].len()]];
    for ((h, i, _), row) in all.into_iter().zip(p) {
        out[h][i] = row;
    }
    Ok(out)
}

pub(crate) fn solve_joint_fixed(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    relaxed: bool,
    p: &[[f64; 5]],
) -> Result<Plan, SolveError> {
    if notes.len() != pins.len() || notes.len() != p.len() {
        return Err(String::from("Joint length mismatch").into());
    }
    let potentials = history::Potentials {
        notes,
        source: recurrent::costs(p)?,
    };
    solve_learned(
        notes,
        pins,
        clock,
        width,
        weights.map(|w| w * history::WEIGHT_FACTOR),
        relaxed,
        &potentials,
    )
}

/// `solve_history`, keeping the tick of the attack where the search stopped.
pub fn solve_history_located(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    relaxed: bool,
    history: Option<(&history::Learned, &[Note])>,
) -> Result<Plan, SolveError> {
    if notes.len() != pins.len() {
        return Err(String::from("note/pin length mismatch").into());
    }
    if let Some((learned, other)) = history {
        return solve_learned(
            notes,
            pins,
            clock,
            width,
            weights.map(|w| w * history::WEIGHT_FACTOR),
            relaxed,
            &learned.potentials(notes, other, pins, clock)?,
        );
    }
    if width.is_none() && monophonic(notes) {
        return mono_limited(notes, pins, clock, |_, _| weights, None, None).map_err(|e| {
            SolveError {
                message: "monophonic search or path validation failed".to_string(),
                tick: e.tick(),
                ..SolveError::default()
            }
        });
    }
    sparse_or_relaxed(
        notes,
        pins,
        clock,
        width,
        |_, _| weights,
        None,
        relaxed,
        None,
    )
    .map_err(SolveError::from)
}

/// `solve_history_located` without a history model, plus an opt-in recovery
/// cost (#224). With weight 0 this is exactly `solve_history_located`. Otherwise
/// the general search runs for every input, also monophonic ones, because the
/// fast monophonic search keeps only the last two fingers. Without a beam the
/// search is exact for the combined objective; with one it is approximate.
pub fn solve_recovery_located(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    relaxed: bool,
    recovery: Recovery,
) -> Result<Plan, SolveError> {
    if recovery.weight == 0 {
        return solve_history_located(notes, pins, clock, width, weights, relaxed, None);
    }
    if notes.len() != pins.len() {
        return Err(String::from("note/pin length mismatch").into());
    }
    sparse_or_relaxed_core(
        notes,
        pins,
        clock,
        width,
        |_, _| weights,
        &mut None,
        relaxed,
        None,
        Some(&recovery),
    )
    .map_err(SolveError::from)
}

// Private hand-repair caller owns the shared transition remainder.
// Counts DP trials, not history-model inference, replay, memory or time.
#[allow(dead_code)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CountedStrictFailure {
    InvalidInput,
    History(String),
    Search(SearchFailure),
}

/// Caps on retained states and trace rows, beside a shared transition budget.
#[derive(Clone, Copy)]
pub(crate) struct StateCaps {
    pub(crate) states: usize,
    pub(crate) trace: usize,
}

#[allow(dead_code)]
pub(crate) fn solve_counted_history_strict(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    history: Option<(&history::Learned, &[Note])>,
    remaining: &mut usize,
    caps: StateCaps,
) -> Result<Plan, CountedStrictFailure> {
    let StateCaps { states, trace } = caps;
    let valid = |ns: &[Note]| {
        ns.len() <= 100_000
            && ns
                .iter()
                .all(|n| (16..=108).contains(&n.p) && n.on >= 0 && n.off > n.on)
            && ns.windows(2).all(|w| (w[0].on, w[0].p) < (w[1].on, w[1].p))
    };
    if !valid(notes)
        || notes.len() != pins.len()
        || pins.iter().flatten().any(|&f| f >= 5)
        || weights.iter().any(|w| !(0..=1000).contains(w))
        || clock.divisions <= 0
        || clock
            .changes
            .iter()
            .any(|(&t, &b)| t < 0 || !b.is_finite() || b <= 0.)
        || clock
            .override_bpm
            .is_some_and(|b| !b.is_finite() || b <= 0.)
        || history.is_some_and(|(_, other)| !valid(other))
    {
        return Err(CountedStrictFailure::InvalidInput);
    }
    // Setup errors are not infeasibility. Potentials bind to this exact hand and
    // its actual opposite-hand context, recomputed for every candidate.
    let potentials = history
        .map(|(learned, other)| learned.potentials(notes, other, pins, clock))
        .transpose()
        .map_err(CountedStrictFailure::History)?;
    let weights = if potentials.is_some() {
        weights.map(|w| w * history::WEIGHT_FACTOR)
    } else {
        weights
    };
    let mut limits = Some(SearchLimits {
        transitions: *remaining,
        states,
        trace,
    });
    let result = if monophonic(notes) {
        mono_counted_objective(
            notes,
            pins,
            clock,
            |_, _| weights,
            &mut limits,
            potentials.as_ref(),
            |_, _| 0,
        )
    } else {
        sparse_search(
            notes,
            pins,
            clock,
            None,
            |_, _| weights,
            &mut limits,
            None,
            potentials.as_ref(),
        )
    };
    *remaining = limits
        .expect("counted strict limits are retained")
        .transitions;
    result.map_err(CountedStrictFailure::Search)
}

// Used by bench/real_driver.rs, which is injected into temporary benchmark builds.
#[allow(dead_code)]
pub(crate) fn solve_detailed(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
) -> Result<Plan, SearchFailure> {
    if notes.len() != pins.len() {
        return Err(SearchFailure::VerificationFailed);
    }
    if width.is_none() && monophonic(notes) {
        mono_limited(notes, pins, clock, |_, _| weights, None, None)
    } else {
        sparse_limited(notes, pins, clock, width, |_, _| weights, None)
    }
}

// Limits count attempted transitions, unique states per layer and retained trace rows.
// Mono trace rows are one fixed-size parent row (25 bytes) per note.
// Sparse trace rows are one row per retained state per layer, so the same numeric
// trace cap does not bound memory equally in both modes.
#[derive(Clone, Copy)]
struct SearchLimits {
    transitions: usize,
    states: usize,
    trace: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SearchFailure {
    TransitionLimit {
        tick: i32,
        mono: bool,
    },
    StateLimit {
        tick: i32,
        mono: bool,
    },
    TraceLimit {
        tick: i32,
        mono: bool,
    },
    NoFeasibleState {
        tick: i32,
        pitches: Vec<i32>,
        pins: Vec<Option<usize>>,
        previous_states: usize,
        choices: usize,
        occupied: usize,
        geometry: usize,
        beam: Option<usize>,
        // The beam dropped states earlier, so a fingering may still exist.
        truncated: bool,
    },
    VerificationFailed,
}

impl std::fmt::Display for SearchFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TransitionLimit { tick, mono } => write!(
                f,
                "{}transition limit at tick={tick}",
                if *mono { "mono " } else { "" }
            ),
            Self::StateLimit { tick, mono } => write!(
                f,
                "{}state limit at tick={tick}",
                if *mono { "mono " } else { "" }
            ),
            Self::TraceLimit { tick, mono } => write!(
                f,
                "{}trace limit at tick={tick}",
                if *mono { "mono " } else { "" }
            ),
            Self::NoFeasibleState {
                tick,
                pitches,
                pins,
                previous_states,
                choices,
                occupied,
                geometry,
                beam,
                truncated,
            } => write!(
                f,
                "tick={tick}, model pitches={pitches:?}, pins={pins:?}, previous states={previous_states}, finger combinations={choices}, beam={beam:?}, occupied={occupied}, geometry={geometry}{}",
                if *truncated {
                    "; the beam dropped states earlier, so a fingering may exist: use a wider beam or none"
                } else {
                    ""
                }
            ),
            Self::VerificationFailed => f.write_str("search or path validation failed"),
        }
    }
}

#[cfg(test)]
fn sparse(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
) -> Option<Plan> {
    sparse_limited(notes, pins, clock, width, model, None).ok()
}

fn sparse_limited(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    mut limits: Option<SearchLimits>,
) -> Result<Plan, SearchFailure> {
    sparse_search(notes, pins, clock, width, model, &mut limits, None, None)
}

// Search under the hard limits first; only if they provably allow no path, the
// cheapest path with penalized relaxations. Feasible inputs therefore never
// change. Both searches draw on one transition budget.
#[allow(clippy::too_many_arguments)]
fn sparse_or_relaxed(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    mut limits: Option<SearchLimits>,
    relaxed: bool,
    history: Option<&history::Potentials>,
) -> Result<Plan, SearchFailure> {
    sparse_or_relaxed_core(
        notes,
        pins,
        clock,
        width,
        model,
        &mut limits,
        relaxed,
        history,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn sparse_or_relaxed_core(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    limits: &mut Option<SearchLimits>,
    relaxed: bool,
    history: Option<&history::Potentials>,
    recovery: Option<&Recovery>,
) -> Result<Plan, SearchFailure> {
    let search = |limits: &mut Option<SearchLimits>, relax| {
        sparse_core(
            notes,
            pins,
            clock,
            width,
            &model,
            limits,
            relax,
            history,
            |_, _| 0,
            recovery,
        )
    };
    match search(limits, None) {
        Err(SearchFailure::NoFeasibleState {
            truncated: false, ..
        }) if relaxed => search(limits, Some(RELAXATION)),
        result => result,
    }
}

fn relaxed_cost(relax: Relaxation, weights: Features, counts: [i64; 2]) -> i64 {
    weights.iter().sum::<i64>().max(1) * (relax.release * counts[0] + relax.stretch * counts[1])
}

#[allow(clippy::too_many_arguments)]
fn sparse_search(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    limits: &mut Option<SearchLimits>,
    relax: Option<Relaxation>,
    history: Option<&history::Potentials>,
) -> Result<Plan, SearchFailure> {
    sparse_objective(
        notes,
        pins,
        clock,
        width,
        model,
        limits,
        relax,
        history,
        |_, _| 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn sparse_objective(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    limits: &mut Option<SearchLimits>,
    relax: Option<Relaxation>,
    history: Option<&history::Potentials>,
    extra_cost: impl Fn(i64, i64) -> i64,
) -> Result<Plan, SearchFailure> {
    sparse_core(
        notes, pins, clock, width, model, limits, relax, history, extra_cost, None,
    )
}

// `sparse_objective` with an optional recovery cost. With it, a state is also told
// apart by the elapsed time of each finger, so the search stays exact without a beam.
#[allow(clippy::too_many_arguments)]
fn sparse_core(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    model: impl Fn(&Attack, bool) -> Features,
    limits: &mut Option<SearchLimits>,
    relax: Option<Relaxation>,
    history: Option<&history::Potentials>,
    extra_cost: impl Fn(i64, i64) -> i64,
    recovery: Option<&Recovery>,
) -> Result<Plan, SearchFailure> {
    // Previous fingers that can lead into one posture: none or one of five.
    const ORIGINS: usize = 6;
    let mut truncated = false;
    let start_node = Node {
        posture: 0,
        prior: None,
        recent: history::Recent::default(),
        rest: [RESTED; 5],
    };
    // With a recovery cost: the slot in `best` of each posture, origin and rest.
    let mut keyed: StateMap<(usize, Rest), usize> = StateMap::default();
    let mut layer = vec![(start_node, 0i64, usize::MAX)];
    let mut postures = vec![Posture::default()];
    let mut next_postures = Vec::new();
    let mut held = vec![Held::default()];
    let mut next_held = Vec::new();
    let mut held_ids: StateMap<Held, u32> = StateMap::default();
    let mut ids: StateMap<Posture, u32> = StateMap::default();
    // Pitches of the last two attacks, if they were single notes.
    let (mut last, mut prior) = (None, None);
    let mut trace = Vec::new();
    let mut attacks: Vec<Attack> = vec![];
    // With a recovery cost: microseconds from the previous attack to each attack.
    let mut gaps: Vec<i64> = vec![];
    let mut prev_us = 0;
    let mut start = 0;
    let mut prev = 0;
    let mut grips = Grips::default();
    let mut best: Vec<Option<Arrival>> = Vec::new();
    let mut rows: Vec<Arrival> = Vec::new();
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|n| n.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |n| n.on),
        };
        let single = attack.notes.len() == 1;
        let weights = model(&attack, start == 0);
        let gap = if recovery.is_some() {
            let now = clock.micros(on);
            let gap = now - prev_us;
            prev_us = now;
            gap
        } else {
            0
        };
        let mut candidates = choices(&pins[start..end]);
        candidates.sort_unstable();
        let mut occupied = 0;
        let mut geometry = 0;
        let mut found = 0;
        grips.reset(held.len(), candidates.len());
        next_postures.clear();
        next_held.clear();
        held_ids.clear();
        ids.clear();
        best.clear();
        keyed.clear();
        for (rank, &(old, total, _)) in layer.iter().enumerate() {
            let from = postures[old.posture as usize];
            let with = |pitch: Option<i32>, f: Option<u8>| pitch.zip(f.map(usize::from));
            let (old_last, old_prior) = (with(last, from.last), with(prior, old.prior));
            // Notes of an attack hide the finger before it, unless there is just one.
            let origin = if !single {
                0
            } else if history.is_some() {
                old.recent.get(0).map_or(0, |f| f + 1)
            } else {
                from.last.map_or(0, |f| usize::from(f) + 1)
            };
            for (c, &fs) in candidates.iter().enumerate() {
                if let Some(l) = limits {
                    if l.transitions == 0 {
                        return Err(SearchFailure::TransitionLimit {
                            tick: on,
                            mono: false,
                        });
                    }
                    l.transitions -= 1;
                }
                let slot = grips.slot(from.held as usize, c);
                let grip = *slot.get_or_insert_with(|| {
                    let before = held[from.held as usize];
                    let (grip, extra) = if let Some(relax) = relax {
                        let (grip, counts) = attack.grip_relaxed(before, fs);
                        (grip, relaxed_cost(relax, weights, counts))
                    } else {
                        (attack.grip(before, fs, span)?, 0)
                    };
                    let held = *held_ids.entry(grip.held).or_insert_with(|| {
                        next_held.push(grip.held);
                        index(next_held.len() - 1)
                    });
                    let mut posture = Posture {
                        held,
                        wrist: Some(grip.wrist),
                        last: single.then_some(fs[0] as u8),
                        recent: history::Recent::default(),
                    };
                    if history.is_some() {
                        fs[..end - start]
                            .iter()
                            .for_each(|&f| posture.recent.push(f));
                    }
                    let id = *ids.entry(posture).or_insert_with(|| {
                        next_postures.push(posture);
                        if recovery.is_none() {
                            best.resize(best.len() + ORIGINS, None);
                        }
                        index(next_postures.len() - 1)
                    });
                    let fixed = grip.strain * weights[0] + grip.black * weights[4] + extra;
                    Ok((id, grip.wrist, fixed))
                });
                let (posture, wrist, fixed) = match grip {
                    Ok(grip) => grip,
                    Err(AttackRejection::OccupiedFinger) => {
                        occupied += 1;
                        continue;
                    }
                    Err(AttackRejection::PairGeometry) => {
                        geometry += 1;
                        continue;
                    }
                };
                let a = attack.movement(from.wrist, old_last, old_prior, fs, wrist);
                let mut node = Node {
                    posture,
                    prior: if single { from.last } else { None },
                    recent: old.recent,
                    rest: old.rest,
                };
                let mut total = total + cost(a, weights) + fixed + extra_cost(a[1], attack.ms);
                if let Some(history) = history {
                    total += history.advance(&mut node.recent, start, &fs[..end - start]);
                }
                let mut slot = posture as usize * ORIGINS + origin;
                if let Some(recovery) = recovery {
                    let (rest, penalty) = recovery.step(old.rest, gap, &fs[..end - start]);
                    node.rest = rest;
                    total += penalty;
                    slot = *keyed.entry((slot, rest)).or_insert_with(|| {
                        best.push(None);
                        best.len() - 1
                    });
                }
                let entry = &mut best[slot];
                if entry.is_none() {
                    if limits.is_some_and(|l| found >= l.states) {
                        return Err(SearchFailure::StateLimit {
                            tick: on,
                            mono: false,
                        });
                    }
                    found += 1;
                }
                if entry.is_none_or(|e| total < e.total) {
                    *entry = Some(Arrival {
                        total,
                        rank: index(rank),
                        choice: c as u8,
                        node,
                    });
                }
            }
        }
        if found == 0 {
            return Err(SearchFailure::NoFeasibleState {
                tick: on,
                pitches: attack.notes.iter().map(|n| n.p).collect(),
                pins: pins[start..end].to_vec(),
                previous_states: layer.len(),
                choices: candidates.len(),
                occupied,
                geometry,
                beam: width,
                truncated,
            });
        }
        rows.clear();
        rows.extend(best.iter().flatten());
        if let Some(w) = width {
            truncated |= rows.len() > w;
            rows.sort_unstable_by_key(|r| (r.total, r.rank, r.choice));
            rows.truncate(w);
        }
        if limits.is_some_and(|l| rows.len() > l.trace.saturating_sub(trace.len())) {
            return Err(SearchFailure::TraceLimit {
                tick: on,
                mono: false,
            });
        }
        // Layer index is the lexicographic rank of the complete prefix.
        rows.sort_unstable_by_key(|r| (r.rank, r.choice));
        let parents = std::mem::take(&mut layer);
        for r in &rows {
            layer.push((r.node, r.total, trace.len()));
            let fs = candidates[usize::from(r.choice)];
            trace.push((parents[r.rank as usize].2, fs.map(|f| f as u8)));
        }
        std::mem::swap(&mut postures, &mut next_postures);
        std::mem::swap(&mut held, &mut next_held);
        (last, prior) = match attack.notes {
            [n] => (Some(n.p), last),
            _ => (None, None),
        };
        attacks.push(attack);
        gaps.push(gap);
        prev = on;
        start = end;
    }
    let (_, total, mut id) = *layer
        .iter()
        .min_by_key(|r| r.1)
        .ok_or(SearchFailure::VerificationFailed)?;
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
    let mut broken = [0; 2];
    let mut rest = [RESTED; 5];
    for (t, (attack, fs)) in attacks.iter().zip(seq.into_iter().rev()).enumerate() {
        if let Some(recovery) = recovery {
            let penalty;
            (rest, penalty) = recovery.step(rest, gaps[t], &fs[..attack.notes.len()]);
            replay += penalty;
        }
        let weights = model(attack, t == 0);
        let (mut next, a) = if let Some(relax) = relax {
            let (next, a, counts) = attack.advance_relaxed(state, fs);
            replay += relaxed_cost(relax, weights, counts);
            broken[0] += counts[0];
            broken[1] += counts[1];
            (next, a)
        } else {
            attack
                .advance(state, fs)
                .ok_or(SearchFailure::VerificationFailed)?
        };
        replay += cost(a, weights) + extra_cost(a[1], attack.ms);
        if let Some(history) = history {
            replay += history.advance(&mut next.recent, path.len(), &fs[..attack.notes.len()]);
        }
        state = next;
        for (v, t) in features.iter_mut().zip(a) {
            *v += t
        }
        path.extend_from_slice(&fs[..attack.notes.len()]);
    }
    let relaxed = relaxations(notes, pins, &path).ok_or(SearchFailure::VerificationFailed)?;
    let recount = relaxed.iter().fold([0; 2], |[r, s], v| match v {
        Relaxed::Released { .. } => [r + 1, s],
        Relaxed::Stretched { excess, .. } => [r, s + excess],
    });
    if replay != total || recount != broken || (relaxed.is_empty() != valid(notes, pins, &path)) {
        return Err(SearchFailure::VerificationFailed);
    }
    Ok(Plan {
        path,
        features,
        total_cost: total,
        relaxed,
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
        assert!(err.contains("occupied=0"));
        assert!(err.contains("geometry=50"));
    }

    #[test]
    fn diagnostic_occupied_finger() {
        let notes = [n(60, 0, 8), n(62, 4, 8)];
        let err = solve_diagnostic(
            &notes,
            &[Some(0), Some(0)],
            &Clock::default(),
            None,
            DEFAULT,
        )
        .err()
        .unwrap();
        assert!(err.contains("occupied=1"));
        assert!(err.contains("geometry=0"));
    }

    #[test]
    fn diagnostic_mixed_and_empty_candidates() {
        let notes = [n(60, 0, 8), n(84, 4, 8)];
        let err = sparse_limited(
            &notes,
            &[Some(0), None],
            &Clock::default(),
            None,
            |_, _| DEFAULT,
            None,
        )
        .err()
        .unwrap();
        match err {
            SearchFailure::NoFeasibleState {
                previous_states,
                choices,
                occupied,
                geometry,
                ..
            } => {
                assert_eq!((previous_states, choices, occupied, geometry), (1, 5, 1, 4));
                assert_eq!(occupied + geometry, previous_states * choices);
            }
            other => panic!("unexpected failure: {other:?}"),
        }
        let chord = [n(60, 0, 8), n(62, 0, 8)];
        let err = sparse_limited(
            &chord,
            &[Some(0), Some(0)],
            &Clock::default(),
            None,
            |_, _| DEFAULT,
            None,
        )
        .err()
        .unwrap();
        match err {
            SearchFailure::NoFeasibleState {
                previous_states,
                choices,
                occupied,
                geometry,
                ..
            } => {
                assert_eq!((previous_states, choices, occupied, geometry), (1, 0, 0, 0));
            }
            other => panic!("unexpected failure: {other:?}"),
        }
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
    fn balliauw_tables_match_the_paper() {
        // Balliauw et al. (2017) tables 1, 10 and 9 (large, medium and small
        // right hands) as printed, signed, in 14-key units: MinPrac, MinComf,
        // MinRel, MaxRel, MaxComf, MaxPrac for 1-2, 1-3, 1-4, 1-5, 2-3, 2-4,
        // 2-5, 3-4, 3-5 and 4-5.
        let common = [
            [1, 1, 1, 2, 5, 7],
            [1, 1, 3, 4, 6, 8],
            [2, 2, 5, 6, 10, 12],
            [1, 1, 1, 2, 2, 4],
            [1, 1, 3, 4, 6, 8],
            [1, 1, 1, 2, 4, 6],
        ];
        let thumb = |rows: [[i32; 6]; 4], rest: [[i32; 6]; 6]| {
            let mut all = rows.to_vec();
            all.extend(rest);
            all
        };
        let large = thumb(
            [
                [-10, -8, 1, 6, 9, 11],
                [-8, -6, 3, 9, 13, 15],
                [-6, -4, 5, 11, 14, 16],
                [-2, 0, 7, 12, 16, 18],
            ],
            common,
        );
        let medium = thumb(
            [
                [-8, -6, 1, 5, 8, 10],
                [-7, -5, 3, 9, 12, 14],
                [-5, -3, 5, 11, 13, 15],
                [-2, 0, 7, 12, 14, 16],
            ],
            common,
        );
        let mut small_rest = common;
        small_rest[0] = [1, 1, 1, 2, 4, 6];
        small_rest[2] = [2, 2, 5, 6, 8, 10];
        let small = thumb(
            [
                [-7, -5, 1, 3, 8, 10],
                [-6, -4, 3, 6, 10, 12],
                [-4, -2, 5, 8, 11, 13],
                [-2, 0, 7, 10, 12, 14],
            ],
            small_rest,
        );
        for (model, printed) in [
            (SpanModel::BalliauwLarge, large),
            (SpanModel::BalliauwMedium, medium),
            (SpanModel::BalliauwSmall, small),
        ] {
            for (row, printed) in model.table().iter().zip(&printed) {
                // As in SPANS, minima below 1 are raised to 1: one attack's
                // fingers and keys rise together.
                assert_eq!(*row, printed.map(|v| v.max(1)), "{model:?}");
            }
            let pairs = [
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
                (3, 4),
            ];
            for (&(i, j), row) in pairs.iter().zip(model.table()) {
                assert_eq!(span_in(model, i, j, row[0] - 1), None);
                assert!(span_in(model, i, j, row[0]).is_some());
                assert!(span_in(model, i, j, row[5]).is_some());
                assert_eq!(span_in(model, i, j, row[5] + 1), None);
                assert_eq!(open_span_in(model, i, j, row[5] + 3).1, 3);
            }
        }
    }

    #[test]
    fn the_span_table_is_chosen_once_per_process() {
        // Other tests read the table, which fixes the default; nothing in the
        // tests chooses another, so the default stays whatever runs first.
        assert_eq!(init_span_model(SpanModel::Parncutt), Ok(()));
        assert_eq!(span_model(), SpanModel::Parncutt);
        for (_, other) in &SpanModel::NAMES[1..] {
            assert!(init_span_model(*other).is_err());
        }
        assert_eq!(span_model(), SpanModel::Parncutt);
        // Threads all see the one table.
        let seen: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| s.spawn(|| (span_model(), init_span_model(SpanModel::BalliauwSmall))))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (model, refused) in seen {
            assert_eq!(model, SpanModel::Parncutt);
            assert!(refused.is_err());
        }
    }

    #[test]
    fn balliauw_spans_are_measured_in_keys() {
        // C4 to D#5 is 15 semitones (Parncutt's 1-5 maximum) and 17 keys.
        assert_eq!(SpanModel::Parncutt.gap(60, 75), 15);
        assert_eq!(SpanModel::BalliauwSmall.gap(60, 75), 17);
        assert!(span_in(SpanModel::Parncutt, 0, 4, 15).is_some());
        assert!(span_in(SpanModel::BalliauwLarge, 0, 4, 17).is_some());
        assert_eq!(open_span_in(SpanModel::BalliauwMedium, 0, 4, 17).1, 1);
        assert_eq!(open_span_in(SpanModel::BalliauwSmall, 0, 4, 17).1, 3);
        // The left hand is solved on pitches reflected around D; key distances
        // keep their size under that reflection.
        for a in 21..=108 {
            for b in a..=108 {
                assert_eq!(
                    SpanModel::BalliauwLarge.gap(a, b),
                    SpanModel::BalliauwLarge.gap(124 - b, 124 - a)
                );
            }
        }
        for (name, model) in SpanModel::NAMES {
            assert_eq!(SpanModel::parse(name), Some(model));
        }
        assert_eq!(SpanModel::parse("balliauw"), None);
        assert_eq!(SpanModel::default(), SpanModel::Parncutt);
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
                sparse(&notes, &pins, &clock, None, |_, _| weights),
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
    let exact = SearchLimits {
        transitions: 5,
        states: 5,
        trace: 5,
    };
    let plan = sparse_limited(&notes, &[None], &clock, None, |_, _| DEFAULT, Some(exact)).unwrap();
    assert_eq!(plan.total_cost, cost(plan.features, DEFAULT));
    for (limits, kind, expected) in [
        (
            SearchLimits {
                transitions: 4,
                ..exact
            },
            "transition",
            SearchFailure::TransitionLimit {
                tick: 0,
                mono: false,
            },
        ),
        (
            SearchLimits { states: 4, ..exact },
            "state",
            SearchFailure::StateLimit {
                tick: 0,
                mono: false,
            },
        ),
        (
            SearchLimits { trace: 4, ..exact },
            "trace",
            SearchFailure::TraceLimit {
                tick: 0,
                mono: false,
            },
        ),
    ] {
        let err = sparse_limited(&notes, &[None], &clock, None, |_, _| DEFAULT, Some(limits))
            .err()
            .unwrap();
        assert_eq!(err, expected);
        assert!(err.to_string().starts_with(kind));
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
    let plan = mono_limited(
        &notes,
        &[None; 2],
        &clock,
        |_, _| DEFAULT,
        Some(exact),
        None,
    )
    .unwrap();
    let expected = mono(&notes, &[None; 2], &clock, |_, _| DEFAULT).unwrap();
    assert_eq!(
        (plan.total_cost, plan.path),
        (expected.total_cost, expected.path)
    );
    for (limits, kind, expected) in [
        (
            SearchLimits {
                transitions: 29,
                ..exact
            },
            "mono transition",
            SearchFailure::TransitionLimit {
                tick: 1,
                mono: true,
            },
        ),
        (
            SearchLimits {
                states: 24,
                ..exact
            },
            "mono state",
            SearchFailure::StateLimit {
                tick: 1,
                mono: true,
            },
        ),
        (
            SearchLimits { trace: 1, ..exact },
            "mono trace",
            SearchFailure::TraceLimit {
                tick: 1,
                mono: true,
            },
        ),
    ] {
        let err = mono_limited(
            &notes,
            &[None; 2],
            &clock,
            |_, _| DEFAULT,
            Some(limits),
            None,
        )
        .err()
        .unwrap();
        assert_eq!(err, expected);
        let text = err.to_string();
        assert!(text.starts_with(kind));
        assert!(text.ends_with("tick=1"));
    }
}

#[cfg(test)]
mod relaxed {
    use super::*;
    fn run(notes: &[Note], pins: &[Option<usize>], relaxed: bool) -> Result<Plan, String> {
        solve_with(notes, pins, &Clock::default(), None, DEFAULT, relaxed)
    }
    fn n(p: i32, on: i32, off: i32) -> Note {
        Note { p, on, off }
    }

    #[test]
    fn wide_chord_is_stretched() {
        let notes = [n(60, 0, 4), n(77, 0, 4)];
        assert!(run(&notes, &[None; 2], false).is_err());
        let plan = run(&notes, &[None; 2], true).unwrap();
        // Practical 1-5 maximum is 15 semitones.
        let stretched = Relaxed::Stretched {
            low: 0,
            high: 1,
            excess: 2,
        };
        assert_eq!((plan.path, plan.relaxed), (vec![0, 4], vec![stretched]));
    }

    #[test]
    fn blocking_hold_is_released() {
        let notes = [n(60, 0, 8), n(84, 4, 8)];
        assert!(run(&notes, &[None; 2], false).is_err());
        let released = Relaxed::Released { note: 0, tick: 4 };
        assert_eq!(
            run(&notes, &[None; 2], true).unwrap().relaxed,
            vec![released]
        );
        let pinned = [Some(1), Some(1)];
        assert_eq!(run(&notes, &pinned, true).unwrap().path, [1, 1]);
    }

    #[test]
    fn exhausted_beam_is_not_treated_as_infeasible() {
        let mut seed = 1u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 12) % n) as i32
        };
        let (mut lost, mut proven) = (0, 0);
        for _ in 0..4000 {
            let mut on = 0;
            let notes = [(); 5].map(|_| {
                on += 1;
                n(55 + draw(20), on, on + 1 + draw(4))
            });
            let clock = Clock::default();
            let solve =
                |width, relaxed| solve_with(&notes, &[None; 5], &clock, width, DEFAULT, relaxed);
            if solve(Some(1), false).is_ok() {
                continue;
            }
            let beam = solve(Some(1), true);
            if solve(None, false).is_ok() {
                lost += 1;
                assert!(beam.err().unwrap().contains("a fingering may exist"));
            } else if beam.is_ok() {
                proven += 1;
            }
        }
        assert!(lost > 0, "{lost} {proven}");
        // Infeasible before the beam ever dropped a state: proof, so it relaxes.
        let notes = [n(60, 0, 4), n(77, 0, 4)];
        assert!(solve_with(
            &notes,
            &[None; 2],
            &Clock::default(),
            Some(1),
            DEFAULT,
            true
        )
        .is_ok());
    }

    #[test]
    fn both_searches_share_one_transition_budget() {
        // Hard search: 5 + 5 * 5 attempts. The relaxed search repeats them.
        let notes = [n(60, 0, 8), n(84, 4, 8)];
        let search = |transitions| {
            let limits = SearchLimits {
                transitions,
                states: 100,
                trace: 100,
            };
            let (pins, clock) = ([None; 2], Clock::default());
            sparse_or_relaxed(
                &notes,
                &pins,
                &clock,
                None,
                |_, _| DEFAULT,
                Some(limits),
                true,
                None,
            )
        };
        assert!(search(60).is_ok());
        assert!(matches!(
            search(59),
            Err(SearchFailure::TransitionLimit { .. })
        ));
    }

    #[test]
    fn interval_check_rejects_illegal_paths() {
        let chord = [n(60, 0, 4), n(64, 0, 4)];
        assert_eq!(relaxations(&chord, &[None; 2], &[2, 0]), None);
        assert_eq!(relaxations(&chord, &[None; 2], &[0, 0]), None);
        assert_eq!(relaxations(&chord, &[Some(1), None], &[0, 2]), None);
        assert_eq!(relaxations(&chord, &[None; 2], &[0, 2]), Some(vec![]));
        // A released note no longer blocks later attacks.
        let line = [n(60, 0, 9), n(84, 1, 2), n(86, 2, 3)];
        assert_eq!(
            relaxations(&line, &[None; 3], &[0, 1, 2]),
            Some(vec![Relaxed::Released { note: 0, tick: 1 }])
        );
    }

    #[test]
    fn grips_make_room_only_for_visited_notes() {
        let mut grips = Grips::default();
        grips.reset(1_000_000, 10);
        assert!(grips.slots.is_empty());
        *grips.slot(999_999, 9) = Some(Ok((7, 0, 0)));
        *grips.slot(5, 0) = Some(Err(AttackRejection::OccupiedFinger));
        assert_eq!(grips.slots.len(), 20);
        assert_eq!(*grips.slot(999_999, 9), Some(Ok((7, 0, 0))));
        assert_eq!(*grips.slot(999_999, 0), None);
        grips.reset(3, 5);
        assert_eq!((grips.slot(2, 4).take(), grips.slots.len()), (None, 5));
    }

    // The same search written plainly: whole states as keys, nothing shared or numbered.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        notes: &[Note],
        pins: &[Option<usize>],
        width: Option<usize>,
        mut limits: Option<SearchLimits>,
        relax: Option<Relaxation>,
        history: Option<&history::Potentials>,
    ) -> Result<(i64, Vec<usize>), SearchFailure> {
        let mono = false;
        let (mut truncated, mut kept) = (false, 0);
        let mut layer = vec![(State::default(), 0i64, vec![])];
        let (mut start, mut prev) = (0, 0);
        while start < notes.len() {
            let tick = notes[start].on;
            let end = notes.partition_point(|n| n.on <= tick);
            let attack = Attack {
                notes: &notes[start..end],
                ms: Clock::default().ms(prev, tick),
                next: notes.get(end).map_or(i32::MAX, |n| n.on),
            };
            let candidates = choices(&pins[start..end]);
            let (mut occupied, mut geometry) = (0, 0);
            let mut best: HashMap<State, (i64, usize, Fingers)> = HashMap::new();
            for (rank, (old, total, _)) in layer.iter().enumerate() {
                for &fs in &candidates {
                    if let Some(l) = &mut limits {
                        if l.transitions == 0 {
                            return Err(SearchFailure::TransitionLimit { tick, mono });
                        }
                        l.transitions -= 1;
                    }
                    let (mut state, a, mut extra) = if relax.is_some() {
                        let (state, a, counts) = attack.advance_relaxed(*old, fs);
                        (state, a, 58 * (4 * counts[0] + counts[1]))
                    } else {
                        match attack.advance_checked(*old, fs) {
                            Ok((state, a)) => (state, a, 0),
                            Err(AttackRejection::OccupiedFinger) => {
                                occupied += 1;
                                continue;
                            }
                            Err(AttackRejection::PairGeometry) => {
                                geometry += 1;
                                continue;
                            }
                        }
                    };
                    if let Some(h) = history {
                        extra += h.advance(&mut state.recent, start, &fs[..end - start]);
                    }
                    let item = (total + cost(a, DEFAULT) + extra, rank, fs);
                    if limits.is_some_and(|l| best.len() >= l.states) && !best.contains_key(&state)
                    {
                        return Err(SearchFailure::StateLimit { tick, mono });
                    }
                    let entry = best.entry(state).or_insert(item);
                    *entry = (*entry).min(item);
                }
            }
            if best.is_empty() {
                return Err(SearchFailure::NoFeasibleState {
                    tick,
                    pitches: attack.notes.iter().map(|n| n.p).collect(),
                    pins: pins[start..end].to_vec(),
                    previous_states: layer.len(),
                    choices: candidates.len(),
                    occupied,
                    geometry,
                    beam: width,
                    truncated,
                });
            }
            let mut rows: Vec<_> = best.into_iter().collect();
            rows.sort_by_key(|r| r.1);
            truncated |= width.is_some_and(|w| rows.len() > w);
            rows.truncate(width.unwrap_or(usize::MAX));
            if limits.is_some_and(|l| rows.len() > l.trace - kept) {
                return Err(SearchFailure::TraceLimit { tick, mono });
            }
            kept += rows.len();
            rows.sort_by_key(|&(_, (_, rank, fs))| (rank, fs));
            layer = rows
                .into_iter()
                .map(|(state, (total, rank, fs))| {
                    let path = [&layer[rank].2[..], &fs[..end - start]].concat();
                    (state, total, path)
                })
                .collect();
            (start, prev) = (end, tick);
        }
        let (_, total, path) = layer.into_iter().min_by_key(|r| r.1).unwrap();
        Ok((total, path))
    }

    #[test]
    fn matches_the_plain_search() {
        let mut seed = 23u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 12) % n) as i32
        };
        let mut seen = std::collections::BTreeMap::<String, usize>::new();
        for case in 0..1500 {
            // One to four notes at a time, some held over the next attacks.
            let mut notes = vec![];
            for i in 0..8 {
                let low = 50 + draw(20);
                for _ in 0..[1, 1, 1, 2, 3, 4][draw(6) as usize] {
                    notes.push(n(low + draw(14), i, i + 1 + draw(6) / 3));
                }
            }
            notes.sort_by_key(|n| (n.on, n.p));
            notes.dedup_by_key(|n| (n.on, n.p));
            let pins: Vec<_> = notes
                .iter()
                .map(|_| (draw(12) == 0).then(|| draw(5) as usize))
                .collect();
            // Small costs make ties common.
            let mut table = |len: usize| (0..len).map(|_| draw(4) as i16).collect::<Vec<_>>();
            let triple = table(history::STEPS * 125);
            let potentials = history::Potentials {
                notes: &notes,
                source: history::Source::Network {
                    pair: notes
                        .iter()
                        .map(|_| table(25).try_into().unwrap())
                        .collect(),
                    triple: &triple,
                },
            };
            let history = (case % 2 == 0).then_some(&potentials);
            let width = [None, Some(1), Some(2), Some(5), Some(20)][draw(5) as usize];
            let relax = (draw(3) > 0).then_some(RELAXATION);
            let limits = (draw(2) == 0).then(|| SearchLimits {
                transitions: 1 + draw(1500) as usize,
                states: 1 + draw(80) as usize,
                trace: 1 + draw(300) as usize,
            });
            let expected = reference(&notes, &pins, width, limits, relax, history);
            let found = sparse_search(
                &notes,
                &pins,
                &Clock::default(),
                width,
                |_, _| DEFAULT,
                &mut limits.clone(),
                relax,
                history,
            )
            .map(|p| (p.total_cost, p.path));
            let kind = match &expected {
                Ok(_) => format!("solved, history {}", history.is_some()),
                Err(e) => format!("{e:?}").split([' ', '{']).next().unwrap().into(),
            };
            *seen.entry(kind).or_default() += 1;
            assert_eq!(found, expected, "case {case}");
        }
        assert!(
            seen.len() == 6 && seen.values().all(|&v| v > 30),
            "{seen:?}"
        );
    }

    #[test]
    fn six_note_attack_still_fails() {
        let notes = [60, 62, 64, 65, 67, 69].map(|p| n(p, 0, 4));
        assert!(run(&notes, &[None; 6], true).is_err());
    }

    #[test]
    fn matches_enumeration_and_never_changes_feasible_results() {
        let mut seed = 7u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 12) % n) as i32
        };
        let (mut hard, mut soft) = (0, 0);
        for case in 0..200 {
            let mut notes: Vec<_> = (0..4)
                .map(|i| {
                    let on = if case % 2 == 0 { i / 2 } else { i };
                    n(50 + draw(30), on, on + 1 + draw(4))
                })
                .collect();
            notes.sort_by_key(|n| (n.on, n.p));
            if notes
                .windows(2)
                .any(|w| (w[0].on, w[0].p) == (w[1].on, w[1].p))
            {
                continue;
            }
            let plan = run(&notes, &[None; 4], true).unwrap();
            if let Ok(strict) = run(&notes, &[None; 4], false) {
                hard += 1;
                assert_eq!(
                    (plan.path, plan.total_cost, plan.relaxed),
                    (strict.path, strict.total_cost, vec![])
                );
                continue;
            }
            soft += 1;
            assert!(!plan.relaxed.is_empty());
            let mut best = None;
            for mut code in 0..625 {
                let path: [usize; 4] = std::array::from_fn(|_| {
                    let f = code % 5;
                    code /= 5;
                    f
                });
                let (mut state, mut total, mut start, mut prev) = (State::default(), 0, 0, 0);
                while start < 4 {
                    let on = notes[start].on;
                    let end = notes.partition_point(|n| n.on <= on);
                    if path[start..end].windows(2).any(|w| w[0] >= w[1]) {
                        break;
                    }
                    let attack = Attack {
                        notes: &notes[start..end],
                        ms: Clock::default().ms(prev, on),
                        next: notes.get(end).map_or(i32::MAX, |n| n.on),
                    };
                    let mut fs = [0; 5];
                    fs[..end - start].copy_from_slice(&path[start..end]);
                    let (next, a, counts) = attack.advance_relaxed(state, fs);
                    // Weight sum 58; release 4, stretch 1.
                    total += cost(a, DEFAULT) + 58 * (4 * counts[0] + counts[1]);
                    (state, start, prev) = (next, end, on);
                }
                if start == 4 && best.as_ref().is_none_or(|b| (total, path.to_vec()) < *b) {
                    best = Some((total, path.to_vec()));
                }
            }
            assert_eq!(best, Some((plan.total_cost, plan.path)), "case {case}");
        }
        assert!(hard > 20 && soft > 20, "{hard} {soft}");
    }
}

#[cfg(test)]
pub(crate) fn motion_evaluate(
    notes: &[Note],
    clock: &Clock,
    variant: usize,
    weight: i64,
) -> Result<Plan, SearchFailure> {
    assert!(variant < 4 && (0..=1000).contains(&weight));
    let pins = vec![None; notes.len()];
    let mut weights = DEFAULT;
    if variant >= 2 {
        weights[7] = 0;
    }
    if variant == 3 {
        weights[1] = 0;
    }
    let extra = |d: i64, ms: i64| {
        if variant == 0 {
            0
        } else {
            weight * motion_research::motion_cost(d as u32, ms as u32).unwrap() as i64
        }
    };
    let mut limits = Some(SearchLimits {
        transitions: 10_000_000,
        states: 10_000,
        trace: 1_000_000,
    });
    if monophonic(notes) {
        mono_objective(notes, &pins, clock, |_, _| weights, limits, None, extra)
    } else {
        sparse_objective(
            notes,
            &pins,
            clock,
            None,
            |_, _| weights,
            &mut limits,
            None,
            None,
            extra,
        )
    }
}

#[cfg(test)]
mod strict_counted_panel {
    use super::*;
    fn note(p: i32, on: i32, off: i32) -> Note {
        Note { p, on, off }
    }
    fn clock() -> Clock {
        let mut c = Clock {
            divisions: 480,
            ..Clock::default()
        };
        c.changes.insert(3, 97.);
        c
    }
    fn fingerprint(p: Plan) -> (Vec<usize>, Features, i64, Vec<Relaxed>) {
        (p.path, p.features, p.total_cost, p.relaxed)
    }
    fn row(values: &[f32]) -> String {
        values
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }
    fn zeros(n: usize) -> String {
        vec!["0"; n].join(" ")
    }
    fn cross_model() -> history::Learned {
        // Opaque coefficients in a minimal real decoded network. Only one
        // opposite-side presence feature can affect the first output.
        let mut rows = vec![
            "BEM-1-networks-v1".to_string(),
            "1".into(),
            "lstm 1 1 1".into(),
        ];
        let mut inner = vec![0.; (98 + 20) * 96];
        inner[(98 + 5) * 96] = 1.;
        rows.push(row(&inner));
        rows.push(zeros(96));
        let mut forward = vec![0.; 96 * 4];
        forward[2] = 8.;
        rows.extend([
            row(&forward),
            zeros(4),
            row(&[4., -4., 0., 4.]),
            zeros(96 * 4),
            zeros(4),
            zeros(4),
        ]);
        let mut out = vec![0.; 2 * 30];
        out[0] = 8.;
        rows.extend([
            row(&out),
            zeros(30),
            zeros(2 * 49 * 4 * 25),
            zeros(49 * 125),
        ]);
        history::Learned::decode(rows.join("\n").as_bytes()).unwrap()
    }

    #[test]
    fn counted_current_history_preserves_results_and_bounds() {
        let c = clock();
        let model = cross_model();
        let mut seed = 72u32;
        let mut rand = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 10) % n) as i32
        };
        let mut cases = [0usize; 3];
        for k in 0..200 {
            let n = 1 + rand(5);
            let mut entries = (0..n)
                .map(|i| {
                    let on = if k % 2 == 0 { i * 3 } else { i / 2 * 2 };
                    let len = if k % 2 == 0 { 2 } else { 1 + rand(4) };
                    note(45 + rand(40), on, on + len)
                })
                .collect::<Vec<_>>();
            entries.sort_by_key(|n| (n.on, n.p));
            entries.dedup_by_key(|n| (n.on, n.p));
            let pins = entries
                .iter()
                .map(|_| (rand(4) == 0).then(|| rand(5) as usize))
                .collect::<Vec<_>>();
            let other = [note(60, 0, 2), note(64, 2, 3)];
            for history in [None, Some((&model, &other[..]))] {
                let old = solve_history(&entries, &pins, &c, None, DEFAULT, false, history);
                let mut rem = 100_000;
                let next = solve_counted_history_strict(
                    &entries,
                    &pins,
                    &c,
                    DEFAULT,
                    history,
                    &mut rem,
                    StateCaps {
                        states: 10000,
                        trace: 100000,
                    },
                );
                let spent = 100_000 - rem;
                match (old, next) {
                    (Ok(a), Ok(b)) => {
                        let a = fingerprint(a);
                        assert_eq!(a, fingerprint(b));
                        let mut exact = spent;
                        assert_eq!(
                            a,
                            fingerprint(
                                solve_counted_history_strict(
                                    &entries,
                                    &pins,
                                    &c,
                                    DEFAULT,
                                    history,
                                    &mut exact,
                                    StateCaps {
                                        states: 10000,
                                        trace: 100000
                                    }
                                )
                                .unwrap()
                            )
                        );
                        assert_eq!(exact, 0);
                        if spent > 0 {
                            let mut low = spent - 1;
                            assert!(matches!(
                                solve_counted_history_strict(
                                    &entries,
                                    &pins,
                                    &c,
                                    DEFAULT,
                                    history,
                                    &mut low,
                                    StateCaps {
                                        states: 10000,
                                        trace: 100000
                                    }
                                ),
                                Err(CountedStrictFailure::Search(
                                    SearchFailure::TransitionLimit { .. }
                                ))
                            ));
                            assert_eq!(low, 0);
                            cases[2] += 1;
                        }
                        cases[0] += 1;
                    }
                    (
                        Err(_),
                        Err(CountedStrictFailure::Search(SearchFailure::NoFeasibleState {
                            truncated: false,
                            ..
                        })),
                    ) => {
                        cases[1] += 1;
                    }
                    (a, b) => panic!("unexpected old/new status {}/{}", a.is_ok(), b.is_ok()),
                }
            }
        }
        assert!(cases[0] > 0 && cases[1] > 0 && cases[2] > 0);
        println!("same full plans/infeasible/one-less: {cases:?}");
    }

    #[test]
    fn context_recomputed_with_common_remainder() {
        let c = clock();
        let model = cross_model();
        let a = [note(60, 1, 4)];
        let b = [note(64, 0, 4)];
        let weights = [0; 9];
        let mut rem = 10;
        let both_a = solve_counted_history_strict(
            &a,
            &[None],
            &c,
            weights,
            Some((&model, &b)),
            &mut rem,
            StateCaps {
                states: 25,
                trace: 2,
            },
        )
        .unwrap();
        let both_b = solve_counted_history_strict(
            &b,
            &[None],
            &c,
            weights,
            Some((&model, &a)),
            &mut rem,
            StateCaps {
                states: 25,
                trace: 2,
            },
        )
        .unwrap();
        assert_eq!(rem, 0);
        assert_eq!(
            fingerprint(both_a),
            fingerprint(
                solve_history(&a, &[None], &c, None, weights, false, Some((&model, &b))).unwrap()
            )
        );
        assert_eq!(
            fingerprint(both_b),
            fingerprint(
                solve_history(&b, &[None], &c, None, weights, false, Some((&model, &a))).unwrap()
            )
        );
        let mut rem = 9;
        let shared = solve_counted_history_strict(
            &a,
            &[None],
            &c,
            weights,
            Some((&model, &b)),
            &mut rem,
            StateCaps {
                states: 25,
                trace: 2,
            },
        );
        assert!(shared.is_ok());
        assert_eq!(rem, 4);
        assert!(matches!(
            solve_counted_history_strict(
                &b,
                &[None],
                &c,
                weights,
                Some((&model, &a)),
                &mut rem,
                StateCaps {
                    states: 25,
                    trace: 2
                }
            ),
            Err(CountedStrictFailure::Search(
                SearchFailure::TransitionLimit { .. }
            ))
        ));
        assert_eq!(rem, 0);
        let with = solve_history(&a, &[None], &c, None, weights, false, Some((&model, &b)))
            .unwrap()
            .total_cost;
        let mut rem = 5;
        let absent = solve_counted_history_strict(
            &a,
            &[None],
            &c,
            weights,
            Some((&model, &[])),
            &mut rem,
            StateCaps {
                states: 25,
                trace: 2,
            },
        )
        .unwrap()
        .total_cost;
        assert_ne!(with, absent);
        // State/trace limits are not physical impossibility.
        let mut rem = 10;
        assert!(matches!(
            solve_counted_history_strict(
                &a,
                &[None],
                &c,
                weights,
                None,
                &mut rem,
                StateCaps {
                    states: 1,
                    trace: 2
                }
            ),
            Err(CountedStrictFailure::Search(
                SearchFailure::StateLimit { .. }
            ))
        ));
        let mut rem = 10;
        assert!(matches!(
            solve_counted_history_strict(
                &a,
                &[None],
                &c,
                weights,
                None,
                &mut rem,
                StateCaps {
                    states: 25,
                    trace: 0
                }
            ),
            Err(CountedStrictFailure::Search(
                SearchFailure::TraceLimit { .. }
            ))
        ));
        let bad = [note(60, 4, 4)];
        let mut rem = 10;
        assert!(matches!(
            solve_counted_history_strict(
                &bad,
                &[None],
                &c,
                weights,
                None,
                &mut rem,
                StateCaps {
                    states: 25,
                    trace: 2
                }
            ),
            Err(CountedStrictFailure::InvalidInput)
        ));
        assert_eq!(rem, 10);
        println!("cross cost present {with}, absent {absent}; common budget 10 exact, 9 blocked");
    }
}
