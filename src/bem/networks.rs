//! Fingering networks of different kinds, averaged, that may see the other hand.
//!
//! Each network defines a chain over the fingers of one hand, as in `recurrent`.
//! The costs come from the mean over the networks of the probability of each
//! finger on each note.
use super::history::{Source, STEPS};
use super::recurrent::{allow, costs, filled, row, sigmoid, Chain, Dense, Member, Sizes};
use super::window::{inputs, times, INPUTS, OUTPUTS, PAIR, TRIPLE};
use super::Clock;
use crate::Note;

pub(super) const FORMAT: &str = "BEM-1-networks-v1";
const MAX_NETWORKS: usize = 8;
/// Inputs for each note of the other hand that is described, and how many are:
/// the last two attacked by the time of a note, and the next two.
const BESIDE: usize = 5;
const OTHERS: usize = 4 * BESIDE;
/// Notes a mixed network reads at once, and the context dropped on either side.
const WINDOW: usize = 256;
const MARGIN: usize = 64;
/// Notes that a convolution reaches to either side.
const REACH: usize = 4;
const KERNEL: usize = 2 * REACH + 1;
/// Relative positions, intervals and time gaps further apart share a row.
const NEAR: i64 = 32;
const WIDEST: i32 = 24;
const GAPS_MS: [i64; 10] = [1, 30, 80, 150, 250, 400, 700, 1200, 2000, 4000];

#[derive(Clone, Debug, PartialEq)]
pub struct Networks(Vec<Network>);

#[derive(Clone, Debug, PartialEq)]
struct Network {
    body: Body,
    /// Whether the inputs describe the other hand.
    beside: bool,
    // Laid out as in the window network.
    pair: Vec<f32>,
    triple: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
enum Body {
    Lstm(Sizes, Member),
    Mixed(Mixed),
}

/// Blocks of attention, convolution and two dense layers. Attention also sees
/// how two notes relate.
#[derive(Clone, Debug, PartialEq)]
struct Mixed {
    width: usize,
    heads: usize,
    inner: Dense,
    // A row of one number per head for each position, interval, gap and overlap.
    place: Vec<f32>,
    interval: Vec<f32>,
    gap: Vec<f32>,
    held: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    output: Dense,
}

#[derive(Clone, Debug, PartialEq)]
struct Block {
    attend_norm: Norm,
    ask: Dense,
    answer: Dense,
    along_norm: Norm,
    gate: Dense,
    // Row per place in the kernel.
    kernel: Vec<f32>,
    kernel_bias: Vec<f32>,
    kernel_norm: Norm,
    along: Dense,
    mix_norm: Norm,
    widen: Dense,
    narrow: Dense,
}

#[derive(Clone, Debug, PartialEq)]
struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Norm {
    fn decode<'a>(lines: &mut impl Iterator<Item = &'a str>, width: usize) -> Option<Self> {
        Some(Self {
            scale: row(lines, width)?,
            shift: row(lines, width)?,
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let size = x.len() as f32;
        let mean = x.iter().sum::<f32>() / size;
        let spread = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / size;
        let factor = 1. / (spread + 1e-5).sqrt();
        for (i, o) in out.iter_mut().enumerate() {
            *o = (x[i] - mean) * factor * self.scale[i] + self.shift[i];
        }
    }
}

/// Exact GELU. The error function is Abramowitz and Stegun 7.1.26, within 2e-7.
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.327_591_1 * z);
    let sum =
        0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4)));
    let erf = 1. - t * sum * (-z * z).exp();
    0.5 * x * (1. + erf.copysign(x))
}

/// What the other hand does around each note. `other` is in its own reflected
/// frame, so its pitches are turned to point to the same side as in `notes`.
fn beside(notes: &[Note], other: &[Note], clock: &Clock, t: usize) -> [f32; OTHERS] {
    let mut x = [0.; OTHERS];
    let n = notes[t];
    let next = other.partition_point(|v| v.on <= n.on);
    for (i, out) in x.chunks_exact_mut(BESIDE).enumerate() {
        let Some(v) = (next + i).checked_sub(2).and_then(|j| other.get(j)) else {
            continue;
        };
        let ms = apart(clock, v.on, n.on).abs();
        out.copy_from_slice(&[
            1.,
            (124 - v.p - n.p).clamp(-48, 48) as f32 / 24.,
            f32::from(u8::from(ms < 30)),
            f32::from(u8::from(v.on <= n.on && v.off > n.on)),
            (ms as f32 / 1000. + 0.03).ln() + 1.5,
        ]);
    }
    x
}

/// Milliseconds from one tick to another, at most a minute.
fn apart(clock: &Clock, from: i32, to: i32) -> i64 {
    match from.cmp(&to) {
        std::cmp::Ordering::Less => clock.ms(from, to),
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => -clock.ms(to, from),
    }
}

impl Block {
    fn decode<'a>(lines: &mut impl Iterator<Item = &'a str>, width: usize) -> Option<Self> {
        Some(Self {
            attend_norm: Norm::decode(lines, width)?,
            ask: Dense::decode(lines, width, 3 * width)?,
            answer: Dense::decode(lines, width, width)?,
            along_norm: Norm::decode(lines, width)?,
            gate: Dense::decode(lines, width, 2 * width)?,
            kernel: row(lines, KERNEL * width)?,
            kernel_bias: row(lines, width)?,
            kernel_norm: Norm::decode(lines, width)?,
            along: Dense::decode(lines, width, width)?,
            mix_norm: Norm::decode(lines, width)?,
            widen: Dense::decode(lines, width, 2 * width)?,
            narrow: Dense::decode(lines, 2 * width, width)?,
        })
    }

    /// Add attention over all notes of the window. `bias` holds, for each head
    /// and asking note, one number per note.
    fn attend(&self, x: &mut [f32], bias: &[f32], width: usize, heads: usize) {
        let (size, part) = (x.len() / width, width / heads);
        let mut plain = vec![0.; width];
        let mut asked = vec![0.; 3 * width];
        let mut queries = vec![0.; size * width];
        // Column per note, so that one query meets all keys at once.
        let mut keys = vec![0.; width * size];
        let mut values = vec![0.; size * width];
        for (t, row) in x.chunks_exact(width).enumerate() {
            self.attend_norm.apply(row, &mut plain);
            self.ask.apply(&plain, &mut asked);
            queries[t * width..][..width].copy_from_slice(&asked[..width]);
            values[t * width..][..width].copy_from_slice(&asked[2 * width..]);
            for d in 0..width {
                keys[d * size + t] = asked[width + d];
            }
        }
        let scale = 1. / (part as f32).sqrt();
        let mut weight = vec![0.; size];
        for (t, row) in x.chunks_exact_mut(width).enumerate() {
            plain.fill(0.);
            for h in 0..heads {
                weight.copy_from_slice(&bias[(h * size + t) * size..][..size]);
                for d in h * part..(h + 1) * part {
                    let q = queries[t * width + d] * scale;
                    for (w, k) in weight.iter_mut().zip(&keys[d * size..][..size]) {
                        *w += q * k;
                    }
                }
                let top = weight.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                weight.iter_mut().for_each(|w| *w = (*w - top).exp());
                let total: f32 = weight.iter().sum();
                let out = &mut plain[h * part..][..part];
                for (w, value) in weight.iter().zip(values.chunks_exact(width)) {
                    for (o, v) in out.iter_mut().zip(&value[h * part..][..part]) {
                        *o += w / total * v;
                    }
                }
            }
            self.answer.apply(&plain, &mut asked[..width]);
            row.iter_mut().zip(&asked).for_each(|(r, a)| *r += a);
        }
    }

    /// Add a gated convolution along the notes.
    fn convolve(&self, x: &mut [f32], width: usize) {
        let size = x.len() / width;
        let (mut plain, mut both) = (vec![0.; width], vec![0.; 2 * width]);
        let mut open = vec![0.; x.len()];
        for (row, out) in x.chunks_exact(width).zip(open.chunks_exact_mut(width)) {
            self.along_norm.apply(row, &mut plain);
            self.gate.apply(&plain, &mut both);
            for (i, o) in out.iter_mut().enumerate() {
                *o = both[i] * sigmoid(both[width + i]);
            }
        }
        let mut sum = vec![0.; width];
        for (t, row) in x.chunks_exact_mut(width).enumerate() {
            sum.copy_from_slice(&self.kernel_bias);
            for (k, kernel) in self.kernel.chunks_exact(width).enumerate() {
                if let Some(j) = (t + k).checked_sub(REACH).filter(|&j| j < size) {
                    for (i, s) in sum.iter_mut().enumerate() {
                        *s += kernel[i] * open[j * width + i];
                    }
                }
            }
            self.kernel_norm.apply(&sum, &mut plain);
            plain.iter_mut().for_each(|v| *v *= sigmoid(*v));
            self.along.apply(&plain, &mut sum);
            row.iter_mut().zip(&sum).for_each(|(r, s)| *r += s);
        }
    }

    /// Add the two dense layers.
    fn mix(&self, x: &mut [f32], width: usize) {
        let (mut plain, mut wide) = (vec![0.; width], vec![0.; 2 * width]);
        for row in x.chunks_exact_mut(width) {
            self.mix_norm.apply(row, &mut plain);
            self.widen.apply(&plain, &mut wide);
            wide.iter_mut().for_each(|v| *v = gelu(*v));
            self.narrow.apply(&wide, &mut plain);
            row.iter_mut().zip(&plain).for_each(|(r, p)| *r += p);
        }
    }
}

impl Mixed {
    fn decode<'a>(
        lines: &mut impl Iterator<Item = &'a str>,
        [width, layers, heads]: [usize; 3],
        inputs: usize,
    ) -> Option<Self> {
        let valid = (1..=512).contains(&width)
            && (1..=16).contains(&layers)
            && (1..=16).contains(&heads)
            && width % heads == 0;
        if !valid {
            return None;
        }
        Some(Self {
            width,
            heads,
            inner: Dense::decode(lines, inputs, width)?,
            place: row(lines, (2 * NEAR as usize + 1) * heads)?,
            interval: row(lines, (2 * WIDEST as usize + 1) * heads)?,
            gap: row(lines, (2 * GAPS_MS.len() + 1) * heads)?,
            held: row(lines, 4 * heads)?,
            blocks: (0..layers)
                .map(|_| Block::decode(lines, width))
                .collect::<Option<_>>()?,
            norm: Norm::decode(lines, width)?,
            output: Dense::decode(lines, width, OUTPUTS)?,
        })
    }

    /// Bytes and multiply-adds of `notes` notes, at most.
    fn needs(&self, inputs: usize, notes: usize) -> Option<(usize, u64)> {
        let width = self.width;
        // The window's rows and biases, and per note its inputs, scores, chain
        // and costs.
        let window = 4 * WINDOW * (8 * width + WINDOW * self.heads);
        let per_note = 4 * (inputs + OUTPUTS) + 8 + 2 * 25 * 8 + 5 * 8 + 25 * 2;
        let memory = per_note.checked_mul(notes)?.checked_add(window)?;
        let block = 11 * width * width + KERNEL * width + 2 * WINDOW * width;
        let each = inputs * width + width * OUTPUTS + self.blocks.len() * block;
        // Every note is read once and is context for at most another window.
        let read = WINDOW / (WINDOW - 2 * MARGIN) * notes + WINDOW;
        Some((memory, (each as u64).checked_mul(read as u64)?))
    }

    /// What attention adds for each head, asking note and other note.
    fn relations(&self, notes: &[Note], ms: &[i64]) -> Vec<f32> {
        let (size, heads) = (notes.len(), self.heads);
        let mut bias = vec![0.; heads * size * size];
        for (i, a) in notes.iter().enumerate() {
            for (j, b) in notes.iter().enumerate() {
                let place = (j as i64 - i as i64).clamp(-NEAR, NEAR) + NEAR;
                let interval = (b.p - a.p).clamp(-WIDEST, WIDEST) + WIDEST;
                let apart = ms[j] - ms[i];
                let count = GAPS_MS.partition_point(|&g| g < apart.abs()) as i64;
                let gap = count * apart.signum() + GAPS_MS.len() as i64;
                let held = 2 * usize::from(b.off > a.on) + usize::from(a.off > b.on);
                for h in 0..heads {
                    bias[(h * size + i) * size + j] = self.place[place as usize * heads + h]
                        + self.interval[interval as usize * heads + h]
                        + self.gap[gap as usize * heads + h]
                        + self.held[held * heads + h];
                }
            }
        }
        bias
    }

    fn score(&self, x: &[f32], notes: &[Note], ms: &[i64], scores: &mut [[f32; OUTPUTS]]) {
        let (width, inputs) = (self.width, x.len() / notes.len());
        let stride = WINDOW - 2 * MARGIN;
        let mut plain = vec![0.; width];
        for start in (0..notes.len()).step_by(stride) {
            let end = (start + stride).min(notes.len());
            let read = start.saturating_sub(MARGIN)..(end + MARGIN).min(notes.len());
            let mut rows = vec![0.; read.len() * width];
            for (t, row) in read.clone().zip(rows.chunks_exact_mut(width)) {
                self.inner.apply(&x[t * inputs..][..inputs], row);
                row.iter_mut().for_each(|v| *v = v.max(0.));
            }
            let bias = self.relations(&notes[read.clone()], &ms[read.clone()]);
            for block in &self.blocks {
                block.attend(&mut rows, &bias, width, self.heads);
                block.convolve(&mut rows, width);
                block.mix(&mut rows, width);
            }
            for t in start..end {
                self.norm
                    .apply(&rows[(t - read.start) * width..][..width], &mut plain);
                self.output.apply(&plain, &mut scores[t]);
            }
        }
    }
}

impl Network {
    fn inputs(beside: bool) -> usize {
        INPUTS + if beside { OTHERS } else { 0 }
    }

    /// A line with the kind, its sizes and whether it sees the other hand, then
    /// the weights and the two tables of the chain.
    fn decode<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Option<Self> {
        let (kind, sizes) = lines.next()?.split_once(' ')?;
        let sizes: Vec<usize> = sizes
            .split(' ')
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        let (&beside, sizes) = sizes.split_last()?;
        if beside > 1 {
            return None;
        }
        let beside = beside == 1;
        let inputs = Self::inputs(beside);
        let body = match (kind, sizes) {
            ("lstm", &[hidden, layers]) => {
                let sizes = Sizes::new(1, hidden, layers, inputs, OUTPUTS)?;
                Body::Lstm(sizes, Member::decode(lines, &sizes)?)
            }
            ("mixed", &[width, layers, heads]) => {
                Body::Mixed(Mixed::decode(lines, [width, layers, heads], inputs)?)
            }
            _ => return None,
        };
        Some(Self {
            body,
            beside,
            pair: row(lines, PAIR)?,
            triple: row(lines, TRIPLE)?,
        })
    }

    /// Bytes and multiply-adds of `notes` notes, at most.
    fn needs(&self, notes: usize) -> Option<(usize, u64)> {
        match &self.body {
            Body::Lstm(sizes, _) => sizes.needs(notes),
            Body::Mixed(m) => m.needs(Self::inputs(self.beside), notes),
        }
    }

    /// Probability of each finger on each note. The caller checks what it needs.
    fn marginals(
        &self,
        notes: &[Note],
        other: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Vec<[f64; 5]>, String> {
        let width = Self::inputs(self.beside);
        let ms = times(notes, clock)?;
        let mut x = filled(notes.len() * width, 0.)?;
        for (t, row) in x.chunks_exact_mut(width).enumerate() {
            row[..INPUTS].copy_from_slice(&inputs(notes, &ms, t));
            if self.beside {
                row[INPUTS..].copy_from_slice(&beside(notes, other, clock, t));
            }
        }
        let mut scores = filled(notes.len(), [0.; OUTPUTS])?;
        match &self.body {
            Body::Lstm(sizes, member) => member.score(&x, sizes, &mut scores)?,
            Body::Mixed(m) if !notes.is_empty() => m.score(&x, notes, &ms, &mut scores),
            Body::Mixed(_) => {}
        }
        Chain::new(&scores, 1, [&self.pair, &self.triple], notes, pins)?.marginals()
    }
}

impl Networks {
    /// Bytes and multiply-adds of `notes` notes, at most. The networks run one
    /// after another, so their work adds up, but only one is in memory at a
    /// time, beside the mean.
    fn needs(&self, notes: usize) -> Option<(usize, u64)> {
        let mut most = 0;
        let mut total = 0u64;
        for network in &self.0 {
            let (memory, work) = network.needs(notes)?;
            most = most.max(memory);
            total = total.checked_add(work)?;
        }
        let mean = notes.checked_mul(size_of::<[f64; 5]>())?;
        Some((most.checked_add(mean)?, total))
    }

    /// Costs of every note, given the fixed fingers and the notes that the
    /// other hand plays, in that hand's own frame.
    pub(super) fn source(
        &self,
        notes: &[Note],
        other: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Source<'static>, String> {
        allow(notes.len(), || self.needs(notes.len()))?;
        let mut mean = filled(notes.len(), [0.; 5])?;
        for network in &self.0 {
            for (total, row) in mean
                .iter_mut()
                .zip(network.marginals(notes, other, pins, clock)?)
            {
                for (t, p) in total.iter_mut().zip(row) {
                    *t += p / self.0.len() as f64;
                }
            }
        }
        costs(&mean)
    }

    /// Lines after the format name: the number of networks, then each of them.
    pub(super) fn decode<'a>(mut lines: impl Iterator<Item = &'a str>) -> Option<Self> {
        let count: usize = lines.next()?.parse().ok()?;
        if !(1..=MAX_NETWORKS).contains(&count) {
            return None;
        }
        let networks = (0..count)
            .map(|_| Network::decode(&mut lines))
            .collect::<Option<_>>()?;
        lines.next().is_none().then_some(Self(networks))
    }
}

// The tables hold one row for every step of the chain.
const _: () = assert!(PAIR == 2 * STEPS * 4 * 25 && TRIPLE == STEPS * 125);

#[cfg(test)]
mod tests {
    use super::*;

    /// A network with the weights of the smallest LSTM that is counted as one of
    /// `hidden` units and `layers` layers. It must be refused before it runs.
    fn counted_as(hidden: usize, layers: usize) -> Network {
        let small = Sizes::new(1, 1, 1, INPUTS, OUTPUTS).unwrap();
        let direction = [96 * 4, 4, 4];
        let lines: Vec<String> = [INPUTS * 96, 96]
            .into_iter()
            .chain(direction)
            .chain(direction)
            .chain([2 * OUTPUTS, OUTPUTS])
            .map(|len| vec!["0"; len].join(" "))
            .collect();
        let member = Member::decode(&mut lines.iter().map(String::as_str), &small).unwrap();
        Network {
            body: Body::Lstm(
                Sizes::new(1, hidden, layers, INPUTS, OUTPUTS).unwrap(),
                member,
            ),
            beside: false,
            pair: vec![0.; PAIR],
            triple: vec![0.; TRIPLE],
        }
    }

    #[test]
    fn work_of_all_networks_is_bounded_together() {
        let notes = 15_000;
        let one = Networks(vec![counted_as(512, 2)]);
        let two = Networks(vec![counted_as(512, 2), counted_as(512, 2)]);
        let (memory, work) = one.needs(notes).unwrap();
        assert_eq!(allow(notes, || one.needs(notes)), Ok(()));
        assert_eq!(two.needs(notes), Some((memory, 2 * work)));
        let hand: Vec<Note> = (0..notes as i32)
            .map(|t| Note {
                p: 60,
                on: t,
                off: t + 1,
            })
            .collect();
        let refused = two
            .source(&hand, &[], &vec![None; notes], &Clock::default())
            .err()
            .unwrap();
        assert!(refused.contains("multiply-adds"), "{refused}");
    }

    #[test]
    fn counted_history_setup_failure_does_not_enter_geometry() {
        use super::super::{solve_counted_history_strict, CountedStrictFailure, DEFAULT};
        use super::super::history::Learned;
        // The existing memory/work test intentionally supplies the smallest
        // decoded weights billed as two large networks: preflight must stop
        // before using those arrays. This is a setup failure, not no path.
        let model = Learned::Networks(Networks(vec![counted_as(512, 2), counted_as(512, 2)]));
        let notes = (0..15_000).map(|t| Note {p: 60, on: t, off: t+1}).collect::<Vec<_>>();
        let clock = Clock {divisions: 480, ..Clock::default()};
        let mut remaining = 19;
        let result = solve_counted_history_strict(&notes, &vec![None; notes.len()],
            &clock, DEFAULT, Some((&model, &[])), &mut remaining, 10000, 100000);
        assert!(matches!(result, Err(CountedStrictFailure::History(ref e)) if e.contains("multiply-adds")));
        assert_eq!(remaining, 19);
    }

    #[test]
    fn memory_is_that_of_the_largest_network_and_the_mean() {
        let (small, large) = (counted_as(8, 1), counted_as(64, 1));
        let largest = large.needs(1000).unwrap().0;
        let all = Networks(vec![small, large]);
        assert_eq!(all.needs(1000).unwrap().0, largest + 40 * 1000);
        assert_eq!(all.needs(usize::MAX), None);
    }

    #[test]
    fn gelu_matches_known_values() {
        for (x, y) in [
            (0., 0.),
            (1., 0.841_344_7),
            (-1., -0.158_655_3),
            (3., 2.995_950_3),
        ] {
            assert!((gelu(x) - y).abs() < 1e-6, "{x}: {}", gelu(x));
        }
    }

    #[test]
    fn other_hand_is_seen_from_both_sides() {
        let note = |p, on, off| Note { p, on, off };
        let clock = Clock {
            divisions: 500,
            ..Clock::default()
        };
        // The left hand strikes 40 (84 in its frame) and holds it, then 45.
        let other = [note(84, 0, 900), note(79, 1000, 1100)];
        let x = beside(&[note(64, 100, 200)], &other, &clock, 0);
        let (last, next) = (&x[BESIDE..2 * BESIDE], &x[2 * BESIDE..3 * BESIDE]);
        assert_eq!(&x[..BESIDE], &[0.; BESIDE]);
        assert_eq!(&last[..4], &[1., -1., 0., 1.]);
        assert_eq!(&next[..4], &[1., -19. / 24., 0., 0.]);
        assert!((last[4] - (0.13f32.ln() + 1.5)).abs() < 1e-6);
        assert!((next[4] - (0.93f32.ln() + 1.5)).abs() < 1e-6);
        assert_eq!(&x[3 * BESIDE..], &[0.; BESIDE]);
    }
}
