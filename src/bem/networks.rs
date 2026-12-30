//! Fingering networks of different kinds, averaged, that may see the other hand.
//!
//! Each network defines a chain over the fingers of one hand, as in `recurrent`.
//! The costs come from the mean over the networks of the probability of each
//! finger on each note.
use super::history::{Source, STEPS};
use super::kernel::{
    add_relations, add_weighted, gated, gelu_all, multiply, normalize, rows, swish_all, weigh,
    Blocks, LANES,
};
use super::packed::Line;
use super::recurrent::{
    allow, costs, filled, row, threads, Chain, Dense, Member, Sizes, CHAIN_FIXED, CHAIN_PER_NOTE,
    MAX_MEMORY, MAX_THREADS,
};
use super::window::{inputs, times, INPUTS, OUTPUTS, PAIR, TRIPLE};
use super::Clock;
use crate::Note;
use std::ops::Range;
use std::sync::Mutex;

pub(super) const FORMAT: &str = "BEM-1-networks-v1";
const MAX_NETWORKS: usize = 8;
const MAX_LAYERS: usize = 16;
/// Inputs for each note of the other hand that is described, and how many are:
/// the last two attacked by the time of a note, and the next two.
const BESIDE: usize = 5;
const OTHERS: usize = 4 * BESIDE;
/// Notes a mixed network reads at once, and the context dropped on either side.
const WINDOW: usize = 256;
const MARGIN: usize = 64;
/// Notes that each window scores.
const STRIDE: usize = WINDOW - 2 * MARGIN;
/// Notes that a convolution reaches to either side.
const REACH: usize = 4;
const KERNEL: usize = 2 * REACH + 1;
/// Relative positions, intervals and time gaps further apart share a row.
const NEAR: usize = 32;
const WIDEST: i32 = 24;
const GAPS_MS: [i64; 10] = [1, 30, 80, 150, 250, 400, 700, 1200, 2000, 4000];
const PLACES: usize = 2 * NEAR + 1;
const INTERVALS: usize = 2 * WIDEST as usize + 1;
const GAPS: usize = 2 * GAPS_MS.len() + 1;
const HELD: usize = 4;
/// Most different pitches: a hand's own frame may reflect the MIDI range.
const PITCHES: usize = 128;
/// Numbers of one head that attention sums together.
const PART: usize = 16;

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
    // Boxed: an event network is much larger than the other bodies.
    Event(Box<EventV1>),
}

/// Blocks of attention, convolution and two dense layers. Attention also sees
/// how two notes relate.
#[derive(Clone, Debug, PartialEq)]
struct Mixed {
    width: usize,
    heads: usize,
    inner: Dense,
    /// For each head, a number for each position; so for intervals, gaps and
    /// overlaps.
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
    fn decode<'a>(lines: &mut impl Iterator<Item = Line<'a>>, width: usize) -> Option<Self> {
        Some(Self {
            scale: row(lines, width)?,
            shift: row(lines, width)?,
        })
    }

    /// Every row of `x`, in `out`.
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        normalize(x, out, &self.scale, &self.shift);
    }
}

/// What the other hand does around each note. `other` is in its own reflected
/// frame, so its pitches are turned to point to the same side as in `notes`.
fn beside(notes: &[Note], other: &[Note], clock: &Clock, t: usize) -> [f32; OTHERS] {
    let mut x = [0.; OTHERS];
    let n = notes[t];
    let next = other.partition_point(|v| v.on <= n.on);
    for (i, out) in x.as_chunks_mut::<BESIDE>().0.iter_mut().enumerate() {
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

/// Adapt Joint PyTorch tensors to the existing optimized block decoder.
#[allow(dead_code)]
pub(super) fn joint_block(
    weights: &[Vec<f32>],
    layer: usize,
    x: &mut [f32],
    bias: &[f32],
) -> Option<()> {
    use super::joint_weights::tensor;
    const W: usize = 160;
    let n = x.len() / W;
    if layer >= 3 || n == 0 || n > 512 || x.len() != n * W || bias.len() != 8 * n * n {
        return None;
    }
    let get = |name: &str| tensor(weights, &format!("blocks.{layer}.{name}"));
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for (name, inputs, outputs) in [
        ("norms.0", 0, W),
        ("attend.enter", W, 3 * W),
        ("attend.leave", W, W),
        ("norms.1", 0, W),
        ("along.enter", W, 2 * W),
        ("along.along", 9, W),
        ("along.norm", 0, W),
        ("along.leave", W, W),
        ("norms.2", 0, W),
        ("mix.0", W, 2 * W),
        ("mix.3", 2 * W, W),
    ] {
        let w = get(&format!("{name}.weight"))?;
        let b = get(&format!("{name}.bias"))?;
        if b.len() != outputs {
            return None;
        }
        if inputs == 0 {
            if w.len() != outputs {
                return None;
            }
            rows.push(w.to_vec());
        } else {
            if w.len() != inputs * outputs {
                return None;
            }
            rows.push(
                (0..inputs)
                    .flat_map(|i| (0..outputs).map(move |j| w[j * inputs + i]))
                    .collect(),
            );
        }
        rows.push(b.to_vec());
    }
    let bytes: Vec<Vec<u8>> = rows
        .iter()
        .map(|r| r.iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect();
    let mut lines = bytes.iter().map(|b| super::packed::Line::Numbers(b));
    let block = Block::decode_radius(&mut lines, W, 4)?;
    block.run(
        x,
        bias,
        Shape {
            notes: n,
            width: W,
            heads: 8,
        },
        0..n,
        &mut Room::default(),
    );
    Some(())
}

impl Block {
    fn decode<'a>(lines: &mut impl Iterator<Item = Line<'a>>, width: usize) -> Option<Self> {
        Self::decode_radius(lines, width, REACH)
    }

    fn decode_radius<'a>(
        lines: &mut impl Iterator<Item = Line<'a>>,
        width: usize,
        radius: usize,
    ) -> Option<Self> {
        if !matches!(radius, 2 | 4) || !(1..=512).contains(&width) {
            return None;
        }
        Some(Self {
            attend_norm: Norm::decode(lines, width)?,
            ask: Dense::decode(lines, width, 3 * width)?,
            answer: Dense::decode(lines, width, width)?,
            along_norm: Norm::decode(lines, width)?,
            gate: Dense::decode(lines, width, 2 * width)?,
            kernel: row(lines, (2 * radius + 1) * width)?,
            kernel_bias: row(lines, width)?,
            kernel_norm: Norm::decode(lines, width)?,
            along: Dense::decode(lines, width, width)?,
            mix_norm: Norm::decode(lines, width)?,
            widen: Dense::decode(lines, width, 2 * width)?,
            narrow: Dense::decode(lines, 2 * width, width)?,
        })
    }

    /// Change the notes in `keep`; the others are only read, and hold no
    /// meaning afterwards.
    fn run(&self, x: &mut [f32], bias: &[f32], size: Shape, keep: Range<usize>, room: &mut Room) {
        let radius = (self.kernel.len() / size.width - 1) / 2;
        let reach = keep.start.saturating_sub(radius)..(keep.end + radius).min(size.notes);
        self.attend(x, bias, size, reach.clone(), room);
        self.convolve(x, size.width, reach, keep.clone(), room);
        self.mix(&mut x[keep.start * size.width..keep.end * size.width], room);
    }

    /// Add attention over all notes of the window to the notes in `asking`.
    /// `bias` holds, for each head and asking note, one number per note.
    fn attend(
        &self,
        x: &mut [f32],
        bias: &[f32],
        size: Shape,
        asking: Range<usize>,
        room: &mut Room,
    ) {
        let Shape {
            notes,
            width,
            heads,
        } = size;
        let part = width / heads;
        let plain = take(&mut room.plain, notes * width);
        self.attend_norm.apply(x, plain);
        let asked = take(&mut room.wide, 3 * notes * width);
        self.ask.apply(rows(plain, width), asked);
        let scale = 1. / (part as f32).sqrt();
        for row in asked.chunks_exact_mut(3 * width) {
            row[..width].iter_mut().for_each(|q| *q *= scale);
        }
        let count = asking.len();
        let found = take(&mut room.plain, count * width);
        found.fill(0.);
        let totals = take(&mut room.totals, count);
        // Column per note, so that one query meets several keys at once.
        let mut keys = Blocks::<LANES>::zero(part, notes);
        let mut values = Blocks::<PART>::zero(notes, part);
        for h in 0..heads {
            for (t, row) in asked.chunks_exact(3 * width).enumerate() {
                keys.set_column(t, &row[width + h * part..][..part]);
                values.set(t, &row[2 * width + h * part..][..part]);
            }
            let weight = take(&mut room.weight, count * notes);
            weight.copy_from_slice(&bias[(h * notes + asking.start) * notes..][..count * notes]);
            let queries = rows(&asked[asking.start * 3 * width + h * part..], 3 * width);
            multiply(&keys, queries, weight, notes, count);
            weigh(weight, totals);
            let found = &mut found[h * part..];
            multiply(&values, rows(weight, notes), found, width, count);
            for (row, total) in found.chunks_mut(width).zip(&*totals) {
                row[..part].iter_mut().for_each(|v| *v /= total);
            }
        }
        let answer = take(&mut room.wide, count * width);
        self.answer.apply(rows(found, width), answer);
        add(&mut x[asking.start * width..], answer);
    }

    /// Add a gated convolution along the notes to those in `keep`, from those in
    /// `reach`.
    fn convolve(
        &self,
        x: &mut [f32],
        width: usize,
        reach: Range<usize>,
        keep: Range<usize>,
        room: &mut Room,
    ) {
        let plain = take(&mut room.plain, reach.len() * width);
        self.along_norm
            .apply(&x[reach.start * width..reach.end * width], plain);
        let wide = take(&mut room.wide, 2 * plain.len());
        self.gate.apply(rows(plain, width), wide);
        let open = plain;
        gated(wide, open, width);
        let (sums, rest) = wide.split_at_mut(keep.len() * width);
        for (t, sum) in keep.clone().zip(sums.chunks_exact_mut(width)) {
            sum.copy_from_slice(&self.kernel_bias);
            // Places of the kernel before the first note are left out here, and
            // those after the last by `add_weighted`.
            depthwise_row(sum, &self.kernel, open, t - reach.start);
        }
        let normal = &mut rest[..keep.len() * width];
        self.kernel_norm.apply(sums, normal);
        swish_all(normal);
        self.along.apply(rows(normal, width), sums);
        add(&mut x[keep.start * width..], sums);
    }

    /// Add the two dense layers.
    fn mix(&self, x: &mut [f32], room: &mut Room) {
        let width = self.mix_norm.scale.len();
        let plain = take(&mut room.plain, x.len());
        let wide = take(&mut room.wide, 2 * x.len());
        self.mix_norm.apply(x, plain);
        self.widen.apply(rows(plain, width), wide);
        gelu_all(wide);
        self.narrow.apply(rows(wide, 2 * width), plain);
        add(x, plain);
    }
}

/// Sizes of a window.
#[derive(Clone, Copy)]
struct Shape {
    notes: usize,
    width: usize,
    heads: usize,
}

/// Memory that is used again by every block and window.
#[derive(Default)]
struct Room {
    plain: Vec<f32>,
    wide: Vec<f32>,
    weight: Vec<f32>,
    totals: Vec<f32>,
    bias: Vec<f32>,
}

/// The first `len` numbers of `v`, which hold anything. A longer `v` replaces
/// the old one, so that no more than `len` numbers are ever held.
fn take(v: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if v.len() < len {
        drop(std::mem::take(v));
        *v = vec![0.; len];
    }
    &mut v[..len]
}

fn add(x: &mut [f32], more: &[f32]) {
    x.iter_mut().zip(more).for_each(|(x, m)| *x += m);
}

/// Add a zero-padded depthwise cross-correlation at one row.
fn depthwise_row(sum: &mut [f32], kernel: &[f32], x: &[f32], t: usize) {
    let width = sum.len();
    let radius = (kernel.len() / width - 1) / 2;
    let skipped = radius.saturating_sub(t);
    let start = (t + skipped - radius) * width;
    add_weighted(sum, &kernel[skipped * width..], &x[start..]);
}

#[cfg(test)]
#[test]
fn variable_depthwise_matches_scalar() {
    for n in [1, 2, 7, 256] {
        for radius in [2, 4] {
            let width = 3;
            let x: Vec<f32> = (0..n * width).map(|i| (i % 17) as f32 - 8.).collect();
            let k: Vec<f32> = (0..(2 * radius + 1) * width)
                .map(|i| (i % 7) as f32 - 3.)
                .collect();
            for t in 0..n {
                let mut found = [1.; 3];
                depthwise_row(&mut found, &k, &x, t);
                let mut expected = [1.; 3];
                for j in 0..2 * radius + 1 {
                    if let Some(i) = (t + j).checked_sub(radius).filter(|i| *i < n) {
                        for c in 0..width {
                            expected[c] += k[j * width + c] * x[i * width + c];
                        }
                    }
                }
                assert_eq!(found, expected);
            }
        }
    }
}

impl Mixed {
    fn decode<'a>(
        lines: &mut impl Iterator<Item = Line<'a>>,
        [width, layers, heads]: [usize; 3],
        inputs: usize,
    ) -> Option<Self> {
        let valid = (1..=512).contains(&width)
            && (1..=MAX_LAYERS).contains(&layers)
            && (1..=16).contains(&heads)
            && width % heads == 0;
        if !valid {
            return None;
        }
        let inner = Dense::decode(lines, inputs, width)?;
        // The file has a row of one number per head for each case.
        let mut by_head = |cases: usize| -> Option<Vec<f32>> {
            let table = row(lines, cases * heads)?;
            let turned = (0..heads).flat_map(|h| table[h..].iter().step_by(heads));
            Some(turned.copied().collect())
        };
        Some(Self {
            width,
            heads,
            inner,
            place: by_head(PLACES)?,
            interval: by_head(INTERVALS)?,
            gap: by_head(GAPS)?,
            held: by_head(HELD)?,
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
        // The rows and biases of a window for each thread, and per note its
        // inputs, scores, chain and costs.
        let part = width / self.heads;
        // The rows, `Room`, and the blocks of keys and values.
        let rows = 5 * width + part + part.next_multiple_of(PART) + 1;
        // The biases and weights: a number for each other note.
        let pairs = (self.heads + 1) * WINDOW;
        // The intervals from every pitch, two places, the end, the pitch and the
        // spans of gaps.
        let small = 4 * (PITCHES + 2 + 1 + 1) + 8 * (GAPS + 1);
        let window = WINDOW * (4 * (rows + pairs) + small);
        let fixed = MAX_THREADS * window + CHAIN_FIXED;
        let per_note = 4 * (inputs + OUTPUTS) + CHAIN_PER_NOTE;
        let memory = per_note.checked_mul(notes)?.checked_add(fixed)?;
        let block = 11 * width * width + KERNEL * width + 2 * WINDOW * width;
        let each = inputs * width + width * OUTPUTS + self.blocks.len() * block;
        // Every note is read once and is context for at most another window.
        let read = WINDOW / STRIDE * notes + WINDOW;
        Some((memory, (each as u64).checked_mul(read as u64)?))
    }

    /// What attention adds for each head, asking note and other note: a number
    /// each for their distance, interval, time gap and overlap.
    fn relations(&self, notes: &[Note], ms: &[i64], bias: &mut [f32]) {
        let size = notes.len();
        let offs: Vec<i32> = notes.iter().map(|n| n.off).collect();
        // Notes of one pitch have the same intervals to all others.
        let mut pitches: Vec<i32> = notes.iter().map(|n| n.p).collect();
        pitches.sort_unstable();
        pitches.dedup();
        let mut intervals = vec![0.; pitches.len() * size];
        // Notes from `spans[i][g]` to the next lie the g-th gap after note i.
        // Onsets rise, so each span is one piece.
        let spans: Vec<[usize; GAPS + 1]> = ms
            .iter()
            .map(|now| {
                std::array::from_fn(|g| match g {
                    0 => 0,
                    GAPS => size,
                    _ if g <= GAPS_MS.len() => {
                        ms.partition_point(|v| v - now < -GAPS_MS[GAPS_MS.len() - g])
                    }
                    _ => ms.partition_point(|v| v - now <= GAPS_MS[g - GAPS_MS.len() - 1]),
                })
            })
            .collect();
        for (h, bias) in bias.chunks_exact_mut(size * size).enumerate() {
            let place = &self.place[h * PLACES..][..PLACES];
            // For the note asking at the middle, `places` holds the others.
            let places: Vec<f32> = (0..2 * size)
                .map(|j| place[(j + NEAR).saturating_sub(size).min(2 * NEAR)])
                .collect();
            let table = &self.interval[h * INTERVALS..][..INTERVALS];
            for (p, row) in pitches.iter().zip(intervals.chunks_exact_mut(size)) {
                for (v, n) in row.iter_mut().zip(notes) {
                    *v = table[((n.p - p).clamp(-WIDEST, WIDEST) + WIDEST) as usize];
                }
            }
            let gaps = &self.gap[h * GAPS..][..GAPS];
            let held = &self.held[h * HELD..][..HELD];
            for (i, (a, row)) in notes.iter().zip(bias.chunks_exact_mut(size)).enumerate() {
                for (span, gap) in spans[i].windows(2).zip(gaps) {
                    row[span[0]..span[1]].fill(*gap);
                }
                let known = pitches.partition_point(|&p| p < a.p) * size;
                let others = [&places[size - i..][..size], &intervals[known..][..size]];
                // The asking note lasts into the notes before this one.
                let reached = notes.partition_point(|b| b.on < a.off);
                let (before, after) = row.split_at_mut(reached);
                add_relations(before, others, &offs, a.on, [held[1], held[3]]);
                let others = others.map(|v| &v[reached..]);
                add_relations(after, others, &offs[reached..], a.on, [held[0], held[2]]);
            }
        }
    }

    /// Scores of every note, from windows that `threads` threads share out.
    fn score(
        &self,
        x: &[f32],
        notes: &[Note],
        ms: &[i64],
        scores: &mut [[f32; OUTPUTS]],
        threads: usize,
    ) {
        let threads = threads.min(notes.len().div_ceil(STRIDE)).max(1);
        let windows = Mutex::new(scores.chunks_mut(STRIDE).enumerate());
        let work = || {
            let mut room = Room::default();
            loop {
                // Locked only while the next window is taken.
                let next = windows.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((i, scores)) = next else { break };
                self.score_window(x, notes, ms, i * STRIDE, scores, &mut room);
            }
        };
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(work);
            }
            work();
        });
    }

    /// Scores of the notes from `start` on, which one window covers.
    fn score_window(
        &self,
        x: &[f32],
        notes: &[Note],
        ms: &[i64],
        start: usize,
        scores: &mut [[f32; OUTPUTS]],
        room: &mut Room,
    ) {
        let (width, inputs) = (self.width, x.len() / notes.len());
        let end = start + scores.len();
        let read = start.saturating_sub(MARGIN)..(end + MARGIN).min(notes.len());
        let size = Shape {
            notes: read.len(),
            width,
            heads: self.heads,
        };
        let mut all = vec![0.; read.len() * width];
        self.inner
            .apply(rows(&x[read.start * inputs..], inputs), &mut all);
        all.iter_mut().for_each(|v| *v = v.max(0.));
        let mut bias = std::mem::take(&mut room.bias);
        let related = take(&mut bias, self.heads * read.len() * read.len());
        self.relations(&notes[read.clone()], &ms[read.clone()], related);
        let scored = start - read.start..end - read.start;
        for (i, block) in self.blocks.iter().enumerate() {
            // Later blocks read the whole window, the output only its middle.
            let last = i + 1 == self.blocks.len();
            let keep = if last { scored.clone() } else { 0..read.len() };
            block.run(&mut all, related, size, keep, room);
        }
        room.bias = bias;
        let found = &all[scored.start * width..scored.end * width];
        let plain = take(&mut room.plain, found.len());
        self.norm.apply(found, plain);
        self.output
            .apply(rows(plain, width), scores.as_flattened_mut());
    }
}

impl Network {
    fn inputs(beside: bool) -> usize {
        INPUTS + if beside { OTHERS } else { 0 }
    }

    /// The kind on the first line, its sizes, and whether it sees the other hand.
    fn header(line: &str) -> Option<(&str, Vec<usize>, bool)> {
        let (kind, sizes) = line.split_once(' ')?;
        let mut sizes: Vec<usize> = sizes
            .split(' ')
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        match sizes.pop()? {
            beside @ 0..=1 => Some((kind, sizes, beside == 1)),
            _ => None,
        }
    }

    /// How many lines follow the first one.
    fn lines(first: &str) -> Option<usize> {
        let (kind, sizes, _) = Self::header(first)?;
        let (around, layers, each) = match (kind, &sizes[..]) {
            // Two dense layers; two directions of three lines.
            ("lstm", &[_, layers]) => (4, layers, 6),
            // A dense layer, four tables, a norm and a dense layer; four norms,
            // six dense layers and the kernel of a block.
            ("mixed", &[_, layers, _]) => (10, layers, 22),
            ("event-v1", &[_, _]) => (58, 0, 0),
            _ => return None,
        };
        if layers > MAX_LAYERS {
            return None;
        }
        // The two tables of the chain.
        layers.checked_mul(each)?.checked_add(around + 2)
    }

    /// The first line, then the weights and the two tables of the chain.
    fn decode<'a>(lines: &mut impl Iterator<Item = Line<'a>>) -> Option<Self> {
        let (kind, sizes, beside) = Self::header(lines.next()?.text()?)?;
        let inputs = Self::inputs(beside);
        let body = match (kind, &sizes[..]) {
            ("lstm", &[hidden, layers]) => {
                let sizes = Sizes::new(1, hidden, layers, inputs, OUTPUTS)?;
                Body::Lstm(sizes, Member::decode(lines, &sizes)?)
            }
            ("mixed", &[width, layers, heads]) => {
                Body::Mixed(Mixed::decode(lines, [width, layers, heads], inputs)?)
            }
            ("event-v1", &[width, heads]) => {
                Body::Event(Box::new(EventV1::decode(lines, width, heads, inputs)?))
            }
            _ => return None,
        };
        let network = Self {
            body,
            beside,
            pair: row(lines, PAIR)?,
            triple: row(lines, TRIPLE)?,
        };
        lines.next().is_none().then_some(network)
    }

    /// Bytes and multiply-adds of `notes` notes, at most.
    fn needs(&self, notes: usize) -> Option<(usize, u64)> {
        match &self.body {
            Body::Lstm(sizes, _) => sizes.needs(notes),
            Body::Mixed(m) => m.needs(Self::inputs(self.beside), notes),
            Body::Event(m) => m.needs(notes),
        }
    }

    /// Probability of each finger on each note. The caller checks what it needs.
    fn marginals(
        &self,
        notes: &[Note],
        other: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        threads: usize,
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
            Body::Lstm(sizes, member) => member.score(&x, sizes, &mut scores, threads > 1)?,
            Body::Mixed(m) if !notes.is_empty() => m.score(&x, notes, &ms, &mut scores, threads),
            Body::Mixed(_) => {}
            Body::Event(m) => {
                scores = m
                    .score_events(&x, notes, clock, threads)
                    .ok_or_else(|| String::from("invalid event encoder input or output"))?;
            }
        }
        Chain::new(&scores, 1, [&self.pair, &self.triple], notes, pins)?.marginals()
    }
}

impl Networks {
    /// Bytes and multiply-adds of `notes` notes, at most, if the networks run
    /// one after another: their work adds up, but only one is in memory at a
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

    /// Whether all networks may be in memory at the same time.
    fn fit_together(&self, notes: usize) -> bool {
        let mean = notes.checked_mul(size_of::<[f64; 5]>());
        self.0
            .iter()
            .try_fold(mean, |sum, n| Some(sum?.checked_add(n.needs(notes)?.0)))
            .flatten()
            .is_some_and(|sum| sum <= MAX_MEMORY)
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
        let threads = threads(notes.len());
        let run = |network: &Network| network.marginals(notes, other, pins, clock, threads);
        let mut mean = filled(notes.len(), [0.; 5])?;
        let mut add = |found: Vec<[f64; 5]>| {
            for (total, p) in mean.as_flattened_mut().iter_mut().zip(found.as_flattened()) {
                *total += p / self.0.len() as f64;
            }
        };
        if threads > 1 && self.fit_together(notes.len()) {
            std::thread::scope(|s| {
                let running: Vec<_> = self.0.iter().map(|n| s.spawn(move || run(n))).collect();
                for network in running {
                    add(network
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e))?);
                }
                Ok::<_, String>(())
            })?;
        } else {
            for network in &self.0 {
                add(run(network)?);
            }
        }
        costs(&mean)
    }

    /// Lines after the format name: the number of networks, then each of them.
    pub(super) fn decode<'a>(mut lines: impl Iterator<Item = Line<'a>>) -> Option<Self> {
        let count: usize = lines.next()?.text()?.parse().ok()?;
        if !(1..=MAX_NETWORKS).contains(&count) {
            return None;
        }
        // The networks are read at the same time, each from its own lines.
        let mut parts = Vec::with_capacity(count);
        for _ in 0..count {
            let first = lines.next()?;
            let mut part = vec![first];
            part.extend(lines.by_ref().take(Network::lines(first.text()?)?));
            parts.push(part);
        }
        if lines.next().is_some() {
            return None;
        }
        let read = |part: Vec<Line>| Network::decode(&mut part.into_iter());
        if count == 1 || std::thread::available_parallelism().map_or(1, |n| n.get()) == 1 {
            return parts.into_iter().map(read).collect::<Option<_>>().map(Self);
        }
        std::thread::scope(|s| {
            let reading: Vec<_> = parts
                .into_iter()
                .map(|p| s.spawn(move || read(p)))
                .collect();
            reading
                .into_iter()
                .map(|r| r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect::<Option<_>>()
                .map(Self)
        })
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
        let member = Member::decode(&mut lines.iter().map(|l| Line::Text(l)), &small).unwrap();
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

    /// The lines of a small network with drawn weights.
    fn lines(kind: &str) -> Vec<String> {
        sized_lines(kind, 12, 3)
    }

    /// As `lines`, of a given width and number of heads.
    fn sized_lines(kind: &str, width: usize, heads: usize) -> Vec<String> {
        let mut seed = 5u64;
        let mut line = |len: usize| {
            let number = |_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                format!("{:.5}", (seed % 2000) as f64 / 4000. - 0.25)
            };
            (0..len).map(number).collect::<Vec<_>>().join(" ")
        };
        let dense = |inputs: usize, outputs: usize| vec![inputs * outputs, outputs];
        let (first, mut lengths) = match kind {
            "lstm" => {
                let direction = |inputs: usize| [inputs * 4 * width, 4 * width * width, 4 * width];
                let mut all = dense(INPUTS, 96);
                all.extend([direction(96), direction(96)].concat());
                all.extend([direction(2 * width), direction(2 * width)].concat());
                all.extend(dense(2 * width, OUTPUTS));
                (format!("lstm {width} 2 0"), all)
            }
            "event-v1" => {
                let mut all = dense(INPUTS, width);
                all.extend([PLACES, INTERVALS, GAPS, HELD].map(|n| n * heads));
                for radius in [4, 2] {
                    all.extend([width; 2]);
                    all.extend([dense(width, 3 * width), dense(width, width)].concat());
                    all.extend([width; 2]);
                    all.extend(dense(width, 2 * width));
                    all.extend([(2 * radius + 1) * width, width, width, width]);
                    all.extend(dense(width, width));
                    all.extend([width; 2]);
                    all.extend([dense(width, 2 * width), dense(2 * width, width)].concat());
                }
                all.extend(dense(width, 1));
                all.extend(dense(2 * width, width));
                all.extend([width; 2]);
                all.extend(dense(width, OUTPUTS));
                (format!("event-v1 {width} {heads} 0"), all)
            }
            _ => {
                let mut all = dense(INPUTS + OTHERS, width);
                all.extend([PLACES, INTERVALS, GAPS, HELD].map(|n| n * heads));
                for _ in 0..2 {
                    all.extend([width; 2]);
                    all.extend([dense(width, 3 * width), dense(width, width)].concat());
                    all.extend([width; 2]);
                    all.extend(dense(width, 2 * width));
                    all.extend([KERNEL * width, width, width, width]);
                    all.extend(dense(width, width));
                    all.extend([width; 2]);
                    all.extend([dense(width, 2 * width), dense(2 * width, width)].concat());
                }
                all.extend([width; 2]);
                all.extend(dense(width, OUTPUTS));
                (format!("mixed {width} 2 {heads} 1"), all)
            }
        };
        lengths.extend([PAIR, TRIPLE]);
        assert_eq!(Network::lines(&first), Some(lengths.len()));
        let weights = lengths.into_iter().map(&mut line);
        std::iter::once(first).chain(weights).collect()
    }

    #[test]
    fn files_are_split_between_their_networks() {
        let all: Vec<String> = [vec!["2".into()], lines("lstm"), lines("mixed")].concat();
        let decode = |lines: &[String]| Networks::decode(lines.iter().map(|l| Line::Text(l)));
        let networks = decode(&all).unwrap();
        assert!(matches!(networks.0[0].body, Body::Lstm(..)));
        assert!(matches!(networks.0[1].body, Body::Mixed(..)));
        assert_eq!(decode(&all[..all.len() - 1]), None);
        assert_eq!(decode(&[all.clone(), vec!["0".into()]].concat()), None);
        for i in [0, 1, 2, lines("lstm").len() + 1] {
            let mut bad = all.clone();
            bad[i].push_str(" 1");
            assert_eq!(decode(&bad), None, "line {i}");
        }
    }

    /// Bytes held by one thread at most while `run` works, beyond those before.
    fn peak(run: impl FnOnce()) -> usize {
        crate::allocations::peak(run)
    }

    #[test]
    fn instructions_hardly_change_the_result() {
        let clock = Clock {
            divisions: 480,
            ..Clock::default()
        };
        let notes = spread(300);
        let pins = vec![None; notes.len()];
        for (kind, width, heads) in [("lstm", 128, 1), ("mixed", 128, 8), ("mixed", 12, 3)] {
            let lines = sized_lines(kind, width, heads);
            let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
            let (mut first, mut fusing) = (None, None);
            super::super::kernel::levels::each(|name, fused| {
                // One thread: others would not use the instructions under test.
                let found = network.marginals(&notes, &notes, &pins, &clock, 1).unwrap();
                let first = first.get_or_insert_with(|| found.clone());
                let pairs = found.as_flattened().iter().zip(first.as_flattened());
                let most = pairs.fold(0f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(most < 1e-4, "{kind} {width}, {name}: {most}");
                if fused {
                    let fusing = fusing.get_or_insert_with(|| found.clone());
                    assert_eq!(&found, fusing, "{kind} {width}, {name}");
                }
            });
        }
    }

    /// Notes that hold all pitches of the piano within one window.
    fn spread(size: i32) -> Vec<Note> {
        (0..size)
            .map(|t| Note {
                p: 16 + t * 37 % 93,
                on: t * 90,
                off: t * 90 + 400,
            })
            .collect()
    }

    #[test]
    fn memory_in_use_stays_within_the_count() {
        let clock = Clock {
            divisions: 480,
            ..Clock::default()
        };
        // Small networks, one with many heads, and the usual size.
        for (kind, width, heads) in [
            ("lstm", 12, 1),
            ("lstm", 128, 1),
            ("mixed", 12, 3),
            ("mixed", 16, 16),
            ("mixed", 128, 8),
        ] {
            let lines = sized_lines(kind, width, heads);
            let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
            // Around the sizes of a window, its stride and a block of gates.
            for size in [1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 3000] {
                let notes = spread(size);
                let pins = vec![None; notes.len()];
                let used = peak(|| {
                    // One thread, so that all is allocated on this one.
                    let found = network.marginals(&notes, &notes, &pins, &clock, 1).unwrap();
                    costs(&found).unwrap();
                });
                let (counted, _) = network.needs(notes.len()).unwrap();
                // Of the threads that are counted, only one ran.
                let (fixed, _) = network.needs(0).unwrap();
                let counted = match kind {
                    "mixed" => counted - fixed + (fixed - CHAIN_FIXED) / MAX_THREADS + CHAIN_FIXED,
                    _ => counted,
                };
                assert!(
                    used <= counted,
                    "{kind} {width}, {size}: {used} of {counted}"
                );
                // The count is not far above what is needed, either.
                assert!(
                    size < 3000 || counted < 3 * used,
                    "{kind}: {used} of {counted}"
                );
            }
        }
    }

    /// Runs the next test in a process of its own, so that the bytes of all
    /// threads can be added up without those of other tests.
    #[test]
    fn memory_of_all_threads_stays_within_the_count() {
        let name = "bem::networks::tests::memory_of_all_threads_alone";
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && text.contains("1 passed"),
            "{text}{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    #[ignore = "run by memory_of_all_threads_stays_within_the_count"]
    fn memory_of_all_threads_alone() {
        use crate::allocations::peak_of_all;
        let clock = Clock {
            divisions: 480,
            ..Clock::default()
        };
        let read = |kind: &str, width, heads| {
            let lines = sized_lines(kind, width, heads);
            Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap()
        };
        let pair = Networks(vec![read("lstm", 128, 1), read("mixed", 128, 8)]);
        // The last size keeps all threads that are counted busy.
        for size in [64, 129, 257, 1024, 5000] {
            let notes = spread(size);
            let pins = vec![None; notes.len()];
            for (i, network) in pair.0.iter().enumerate() {
                let (counted, _) = network.needs(notes.len()).unwrap();
                let run = || network.marginals(&notes, &notes, &pins, &clock, MAX_THREADS);
                let used = peak_of_all(|| {
                    costs(&run().unwrap()).unwrap();
                });
                println!("network {i}, {size} notes: {used} of {counted} bytes");
                assert!(used <= counted);
            }
            // As the program runs them: together, on the threads there are.
            assert!(pair.fit_together(notes.len()));
            let mean = notes.len() * size_of::<[f64; 5]>();
            let each = pair.0.iter().map(|n| n.needs(notes.len()).unwrap().0);
            let counted = mean + each.sum::<usize>();
            let used = peak_of_all(|| {
                pair.source(&notes, &notes, &pins, &clock).unwrap();
            });
            println!("both, {size} notes: {used} of {counted} bytes");
            assert!(used <= counted);
        }
    }

    #[test]
    fn event_memory_stays_within_count() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "bem::networks::tests::event_memory_alone",
                "--exact",
                "--ignored",
                "--nocapture",
            ])
            .output()
            .unwrap();
        println!("{}", String::from_utf8_lossy(&output.stdout));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    #[ignore = "isolated allocator measurement"]
    fn event_memory_alone() {
        use crate::allocations::peak_of_all;
        let fixture = include_str!("event_full_fixture.txt");
        let pair = vec!["0"; PAIR].join(" ");
        let triple = vec!["0"; TRIPLE].join(" ");
        let text = format!(
            "event-v1 12 3 0\n{}\n{pair}\n{triple}",
            fixture.lines().take(58).collect::<Vec<_>>().join("\n")
        );
        let network = Network::decode(&mut text.lines().map(Line::Text)).unwrap();
        let clock = Clock {
            divisions: 480,
            ..Clock::default()
        };
        for size in [1, 129, 257, 1024, 5000] {
            let notes = spread(size);
            let pins = vec![None; notes.len()];
            let counted = network.needs(notes.len()).unwrap().0;
            for workers in [1, MAX_THREADS] {
                let used = peak_of_all(|| {
                    costs(
                        &network
                            .marginals(&notes, &[], &pins, &clock, workers)
                            .unwrap(),
                    )
                    .unwrap();
                });
                println!("event {size} notes, {workers} workers: {used} of {counted} bytes");
                assert!(used <= counted);
            }
        }
        for (width, heads) in [(128, 8), (512, 16)] {
            let lines = sized_lines("event-v1", width, heads);
            let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
            for size in [129, 257, 1024] {
                let notes = spread(size);
                let pins = vec![None; notes.len()];
                let counted = network.needs(notes.len()).unwrap().0;
                let used = peak_of_all(|| {
                    costs(
                        &network
                            .marginals(&notes, &[], &pins, &clock, MAX_THREADS)
                            .unwrap(),
                    )
                    .unwrap();
                });
                println!(
                    "event width {width}, heads {heads}, {size} notes: {used} of {counted} bytes"
                );
                assert!(used <= counted);
            }
        }
    }

    #[test]
    fn packed_files_hold_the_same_networks() {
        use super::super::history::{pack_model, Learned};
        let first = [FORMAT.to_string(), "2".into()];
        let text = [first.to_vec(), lines("lstm"), lines("mixed")]
            .concat()
            .join("\n")
            // Some negative zeros, which a comparison takes for zeros.
            .replace(" 0.1", " -0.0000000");
        let packed = pack_model(&text).unwrap();
        let model = Learned::decode(text.as_bytes()).unwrap();
        let unpacked = Learned::decode(&packed).unwrap();
        // The text of a number tells all its bits, also the sign of zero.
        assert_eq!(format!("{unpacked:?}"), format!("{model:?}"));
        assert!(packed.len() < text.len());
        // Damage, numbers that are no model, and a file that is packed already.
        assert_eq!(Learned::decode(&packed[..packed.len() - 1]), None);
        let mut bad = packed.clone();
        let last = bad.len() - 4;
        bad[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(Learned::decode(&bad), None);
        assert_eq!(pack_model(&text[..text.len() / 2]), None);
        assert_eq!(pack_model("BEM-1-packed-v1\n"), None);
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let hand = |from: i32| -> Vec<Note> {
            (0..700)
                .map(|t| Note {
                    p: from + t * 7 % 23,
                    on: t / 2 * 90,
                    off: t / 2 * 90 + 40 + t % 5 * 60,
                })
                .collect()
        };
        let (notes, other) = (hand(50), hand(60));
        let clock = Clock {
            divisions: 480,
            ..Clock::default()
        };
        for kind in ["lstm", "mixed"] {
            let lines = lines(kind);
            let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
            let pins = vec![None; notes.len()];
            let run = |threads| network.marginals(&notes, &other, &pins, &clock, threads);
            let alone = run(1).unwrap();
            assert_eq!(alone, run(4).unwrap(), "{kind}");
            // The network does not say the same of every note.
            assert!(alone.iter().any(|p| (p[0] - alone[0][0]).abs() > 1e-3));
        }
    }

    #[test]
    #[ignore = "requires private checkpoint fixtures"]
    fn event_checkpoint_parity() {
        let root = std::env::var("BCNO_EVENT_PARITY_DIR").unwrap();
        for i in 0..4 {
            let payload =
                std::fs::read_to_string(format!("{root}/fastgraph.{i}.event-payload")).unwrap();
            let model =
                EventV1::decode(&mut payload.lines().map(Line::Text), 128, 8, INPUTS).unwrap();
            let fixture = std::fs::read_to_string(format!("{root}/parity.{i}.txt")).unwrap();
            let mut lines = fixture.lines().map(|s| {
                s.split_whitespace()
                    .map(|v| v.parse::<f32>().unwrap())
                    .collect::<Vec<_>>()
            });
            let x = lines.next().unwrap();
            let on = lines.next().unwrap();
            let off = lines.next().unwrap();
            let pitch = lines
                .next()
                .unwrap()
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>();
            let expected = lines.next().unwrap();
            let expected_logits = lines.next().unwrap();
            assert!(lines.next().is_none());
            let h = model.encode(&x, &on, &off, &pitch).unwrap();
            let mut logits = vec![0.; on.len() * OUTPUTS];
            model.model.output.apply(rows(&h, 128), &mut logits);
            for (name, actual, reference) in [
                ("encoder", h, expected),
                ("logits", logits, expected_logits),
            ] {
                assert_eq!(actual.len(), reference.len());
                assert!(actual.iter().chain(&reference).all(|v| v.is_finite()));
                let error = actual
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0_f32, f32::max);
                println!("checkpoint {i} {name}: {error:.9e}");
                assert!(error < 0.0002);
            }
        }
    }

    #[test]
    fn event_production_network_contract() {
        let fixture = include_str!("event_full_fixture.txt");
        let legacy = lines("mixed");
        let mut payload = vec!["event-v1 12 3 0"];
        payload.extend(fixture.lines().take(58));
        payload.extend(legacy[legacy.len() - 2..].iter().map(|s| s.as_str()));
        assert_eq!(Network::lines(payload[0]), Some(60));
        let network = Network::decode(&mut payload.iter().map(|s| Line::Text(s))).unwrap();
        assert!(matches!(&network.body, Body::Event(_)));
        let clock = Clock {
            divisions: 1000,
            changes: Default::default(),
            override_bpm: None,
        };
        let notes = (0..257)
            .map(|i| Note {
                p: 60 + (i % 5),
                on: i * 100,
                off: i * 100 + 80,
            })
            .collect::<Vec<_>>();
        let probabilities = network
            .marginals(&notes, &[], &vec![None; notes.len()], &clock, 1)
            .unwrap();
        assert_eq!(probabilities.len(), notes.len());
        for row in probabilities {
            assert!(row.iter().all(|p| p.is_finite() && *p >= 0.));
            assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-6);
        }
        assert!(network.needs(notes.len()).is_some());
        assert!(
            Network::decode(&mut payload[..payload.len() - 1].iter().map(|s| Line::Text(s)))
                .is_none()
        );
    }

    #[test]
    fn event_admission_rejects_excessive_work() {
        let fixture = include_str!("event_full_fixture.txt");
        let legacy = lines("mixed");
        let mut payload = vec!["event-v1 12 3 0"];
        payload.extend(fixture.lines().take(58));
        payload.extend(legacy[legacy.len() - 2..].iter().map(|s| s.as_str()));
        let mut network = Network::decode(&mut payload.iter().map(|s| Line::Text(s))).unwrap();
        // Bill a deliberately oversized model without allocating its weights.
        // Admission must reject before attempting inference.
        if let Body::Event(event) = &mut network.body {
            event.model.width = 512;
            event.model.heads = 16;
        } else {
            panic!("expected EventV1");
        }
        let all = Networks(vec![network.clone(), network]);
        let notes: Vec<_> = (0..15_000)
            .map(|t| Note {
                p: 60,
                on: t,
                off: t + 1,
            })
            .collect();
        let error = all
            .source(&notes, &[], &vec![None; notes.len()], &Clock::default())
            .err()
            .unwrap();
        assert!(
            error.contains("multiply-adds") || error.contains("MiB"),
            "{error}"
        );
    }

    #[test]
    fn event_full_torch_parity() {
        let mut lines = include_str!("event_full_fixture.txt").lines();
        let model =
            EventV1::decode(&mut lines.by_ref().take(58).map(Line::Text), 12, 3, INPUTS).unwrap();
        let parse = |s: &str| {
            s.split_whitespace()
                .map(|v| v.parse::<f32>().unwrap())
                .collect::<Vec<_>>()
        };
        let x = parse(lines.next().unwrap());
        let on = parse(lines.next().unwrap());
        let off = parse(lines.next().unwrap());
        let pitch = parse(lines.next().unwrap())
            .into_iter()
            .map(|v| v as i32)
            .collect::<Vec<_>>();
        let expected = parse(lines.next().unwrap());
        let expected_logits = parse(lines.next().unwrap());
        let expected_marginal = parse(lines.next().unwrap());
        assert!(lines.next().is_none());
        let actual = model.encode(&x, &on, &off, &pitch).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().chain(&expected).all(|v| v.is_finite()));
        let mut logits = vec![0.; on.len() * OUTPUTS];
        model.model.output.apply(rows(&actual, 12), &mut logits);
        assert_eq!(logits.len(), expected_logits.len());
        assert!(logits
            .iter()
            .zip(&expected_logits)
            .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() < 0.0002));
        let notes: Vec<_> = (0..on.len())
            .map(|i| Note {
                p: pitch[i],
                on: (on[i] * 1000.) as i32,
                off: (off[i] * 1000.) as i32,
            })
            .collect();
        let scores: Vec<[f32; OUTPUTS]> = logits.as_chunks::<OUTPUTS>().0.to_vec();
        let pair: Vec<_> = (0..PAIR).map(|i| (i % 25) as f32 / 100. - 0.12).collect();
        let triple: Vec<_> = (0..TRIPLE)
            .map(|i| (i % 125) as f32 / 500. - 0.124)
            .collect();
        let mut pins = vec![None; notes.len()];
        pins[3] = Some(2);
        let marginal = Chain::new(&scores, 1, [&pair, &triple], &notes, &pins)
            .unwrap()
            .marginals()
            .unwrap();
        assert_eq!(marginal.len() * 5, expected_marginal.len());
        for (a, b) in marginal.iter().flatten().zip(expected_marginal) {
            assert!(a.is_finite() && b.is_finite() && (*a - f64::from(b)).abs() < 0.0002);
        }
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0_f32, f32::max);
        println!("event encoder max absolute error: {error:.9e}");
        assert!(error < 0.0002, "max absolute error {error}");
    }

    #[test]
    fn event_v1_payload_contract() {
        let all = lines("mixed");
        let width = 12;
        let mut payload = all[1..51].to_vec();
        payload[38] = vec!["0"; 5 * width].join(" ");
        let zero = |n| vec!["0"; n].join(" ");
        payload.extend([zero(width), zero(1), zero(2 * width * width), zero(width)]);
        payload.extend_from_slice(&all[51..55]);
        let mut it = payload.iter().map(|l| Line::Text(l));
        let event = EventV1::decode(&mut it, width, 3, INPUTS + OTHERS).unwrap();
        assert!(it.next().is_none());
        assert!(event.encode(&[], &[], &[0.1], &[]).is_none());
        assert!(event
            .encode(&vec![f32::NAN; INPUTS + OTHERS], &[0.], &[0.1], &[60])
            .is_none());
        assert!(event.encode(&[], &[], &[], &[]).unwrap().is_empty());

        assert_eq!(
            event
                .encode(&vec![0.; INPUTS + OTHERS], &[0.], &[0.1], &[60])
                .unwrap()
                .len(),
            width
        );
        assert!(EventV1::decode(
            &mut payload.iter().map(|l| Line::Text(l)),
            width,
            5,
            INPUTS + OTHERS
        )
        .is_none());
        assert!(EventV1::decode(
            &mut payload[..payload.len() - 1].iter().map(|l| Line::Text(l)),
            width,
            3,
            INPUTS + OTHERS
        )
        .is_none());
    }

    #[test]
    fn event_block_decode_radius_contract() {
        let all = lines("mixed");
        let width = 12;
        // Header, projection (2), relation tables (4), then the block.
        let mut block = all[7..29].to_vec();
        assert!(Block::decode_radius(&mut block.iter().map(|l| Line::Text(l)), width, 4).is_some());
        assert!(Block::decode_radius(&mut block.iter().map(|l| Line::Text(l)), width, 2).is_none());
        block[10] = vec!["0"; 5 * width].join(" ");
        assert!(Block::decode_radius(&mut block.iter().map(|l| Line::Text(l)), width, 2).is_some());
        assert!(Block::decode_radius(&mut block.iter().map(|l| Line::Text(l)), width, 4).is_none());
        assert!(Block::decode_radius(&mut block.iter().map(|l| Line::Text(l)), width, 0).is_none());
    }

    #[test]
    fn event_encoder_composition_smoke() {
        let lines = lines("mixed");
        let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
        let Body::Mixed(mut model) = network.body else {
            unreachable!()
        };
        let width = model.width;
        let local = model.blocks[0].clone();
        model.blocks[0].kernel.truncate(5 * width);
        let zeros = |n: usize| vec!["0"; n].join(" ");
        let dense = |i, o| {
            let w = zeros(i * o);
            let b = zeros(o);
            let mut lines = [w.as_str(), b.as_str()].into_iter().map(Line::Text);
            Dense::decode(&mut lines, i, o).unwrap()
        };
        let pool = dense(width, 1);
        let fusion = dense(2 * width, width);
        let x = vec![0.1; 7 * (INPUTS + OTHERS)];
        let on = [0., 0., 0.1, 0.2, 0.2, 0.2, 0.3];
        let off = on.map(|v| v + 0.2);
        let pitch = [60, 64, 65, 60, 64, 67, 72];
        let found = event_encode(
            &model,
            &local,
            &pool,
            &fusion,
            &x,
            INPUTS + OTHERS,
            &on,
            &off,
            &pitch,
            &mut Room::default(),
        )
        .unwrap();
        assert_eq!(found.len(), 7 * width);
        assert!(found.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn event_relations_match_integer_reference() {
        let lines = lines("mixed");
        let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
        let Body::Mixed(model) = &network.body else {
            unreachable!()
        };
        let notes = vec![
            Note {
                p: 60,
                on: 0,
                off: 500,
            },
            Note {
                p: 65,
                on: 100,
                off: 300,
            },
            Note {
                p: 72,
                on: 900,
                off: 1000,
            },
        ];
        let ms = vec![0, 100, 900];
        let events: Vec<_> = notes
            .iter()
            .map(|n| (n.on as f32 / 1000., n.off as f32 / 1000., n.p))
            .collect();
        let mut expected = vec![0.; model.heads * 9];
        model.relations(&notes, &ms, &mut expected);
        let found = event_relations(model, &events);
        for (a, b) in found.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }

    #[test]
    fn relations_match_their_tables() {
        let lines = lines("mixed");
        let network = Network::decode(&mut lines.iter().map(|l| Line::Text(l))).unwrap();
        let Body::Mixed(mixed) = &network.body else {
            unreachable!()
        };
        let notes: Vec<Note> = (0..90)
            .map(|t| Note {
                p: 30 + t * 11 % 60,
                on: t / 3 * 100,
                off: t / 3 * 100 + 50 + t % 7 * 130,
            })
            .collect();
        let ms: Vec<i64> = notes.iter().map(|n| i64::from(n.on)).collect();
        let size = notes.len();
        let mut bias = vec![0.; 3 * size * size];
        mixed.relations(&notes, &ms, &mut bias);
        for (at, found) in bias.iter().enumerate() {
            let (h, i, j) = (at / size / size, at / size % size, at % size);
            let (a, b) = (notes[i], notes[j]);
            let place = (j as i64 - i as i64).clamp(-32, 32) + 32;
            let interval = (b.p - a.p).clamp(-WIDEST, WIDEST) + WIDEST;
            let apart = ms[j] - ms[i];
            let count = GAPS_MS.partition_point(|&g| g < apart.abs()) as i64;
            let gap = count * apart.signum() + GAPS_MS.len() as i64;
            let held = 2 * usize::from(b.off > a.on) + usize::from(a.off > b.on);
            let expected = mixed.place[h * PLACES + place as usize]
                + mixed.interval[h * INTERVALS + interval as usize]
                + mixed.gap[h * GAPS + gap as usize]
                + mixed.held[h * HELD + held];
            assert!((found - expected).abs() < 1e-6, "head {h}, {i} to {j}");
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
        use super::super::history::Learned;
        use super::super::{
            solve_counted_history_strict, CountedStrictFailure, StateCaps, DEFAULT,
        };
        // The existing memory/work test intentionally supplies the smallest
        // decoded weights billed as two large networks: preflight must stop
        // before using those arrays. This is a setup failure, not no path.
        let model = Learned::Networks(Networks(vec![counted_as(512, 2), counted_as(512, 2)]));
        let notes = (0..15_000)
            .map(|t| Note {
                p: 60,
                on: t,
                off: t + 1,
            })
            .collect::<Vec<_>>();
        let clock = Clock {
            divisions: 480,
            ..Clock::default()
        };
        let mut remaining = 19;
        let result = solve_counted_history_strict(
            &notes,
            &vec![None; notes.len()],
            &clock,
            DEFAULT,
            Some((&model, &[])),
            &mut remaining,
            StateCaps {
                states: 10000,
                trace: 100000,
            },
        );
        assert!(
            matches!(result, Err(CountedStrictFailure::History(ref e)) if e.contains("multiply-adds"))
        );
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
/// Convert score ticks to unclamped seconds relative to the first attack.
#[cfg(test)]
fn event_seconds(clock: &Clock, origin: i32, tick: i32) -> Option<f32> {
    if tick < origin || clock.divisions <= 0 {
        return None;
    }
    let mut bpm = clock.override_bpm.unwrap_or_else(|| {
        clock
            .changes
            .range(..=origin)
            .next_back()
            .map_or(120., |(_, v)| *v)
    });
    let mut pos = origin;
    let mut elapsed = 0.;
    for (&at, &next) in clock.changes.range(origin..tick) {
        if !bpm.is_finite() || bpm <= 0. {
            return None;
        }
        elapsed += (i64::from(at) - i64::from(pos)) as f64 / bpm;
        pos = at;
        bpm = clock.override_bpm.unwrap_or(next);
    }
    if !bpm.is_finite() || bpm <= 0. {
        return None;
    }
    elapsed += (i64::from(tick) - i64::from(pos)) as f64 / bpm;
    let seconds = (elapsed * 60. / f64::from(clock.divisions)) as f32;
    seconds.is_finite().then_some(seconds)
}

/// Integrate tempo once in sorted endpoint order, preserving the reference
/// summation order at tempo boundaries (not at note endpoints).
fn event_times(clock: &Clock, notes: &[Note]) -> Option<(Vec<f32>, Vec<f32>)> {
    if notes.is_empty() {
        return Some((Vec::new(), Vec::new()));
    }
    if clock.divisions <= 0 {
        return None;
    }
    let origin = notes[0].on;
    // A constant tempo needs neither endpoint sorting nor a tempo sweep.
    // Keep the same division and multiplication order as the reference.
    if clock.override_bpm.is_some() || clock.changes.range(origin..).next().is_none() {
        let bpm = clock.override_bpm.unwrap_or_else(|| {
            clock
                .changes
                .range(..=origin)
                .next_back()
                .map_or(120., |(_, v)| *v)
        });
        if !bpm.is_finite() || bpm <= 0. {
            return None;
        }
        let convert = |tick: i32| {
            if tick < origin {
                return None;
            }
            let seconds = ((i64::from(tick) - i64::from(origin)) as f64 / bpm * 60.
                / f64::from(clock.divisions)) as f32;
            seconds.is_finite().then_some(seconds)
        };
        let mut on = Vec::with_capacity(notes.len());
        let mut off = Vec::with_capacity(notes.len());
        for n in notes {
            on.push(convert(n.on)?);
            off.push(convert(n.off)?);
        }
        return Some((on, off));
    }

    // A small tempo table avoids sorting endpoints. Preserve the exact
    // reference accumulation order, including changes at the origin.
    let small: Vec<_> = clock.changes.range(origin..).take(9).collect();
    if small.len() <= 8 {
        let initial = clock
            .changes
            .range(..=origin)
            .next_back()
            .map_or(120., |(_, v)| *v);
        let convert = |tick: i32| {
            if tick < origin {
                return None;
            }
            let mut bpm = initial;
            let mut pos = origin;
            let mut elapsed = 0.;
            for &(&at, &next) in &small {
                if at >= tick {
                    break;
                }
                if !bpm.is_finite() || bpm <= 0. {
                    return None;
                }
                elapsed += (i64::from(at) - i64::from(pos)) as f64 / bpm;
                pos = at;
                bpm = next;
            }
            if !bpm.is_finite() || bpm <= 0. {
                return None;
            }
            elapsed += (i64::from(tick) - i64::from(pos)) as f64 / bpm;
            let seconds = (elapsed * 60. / f64::from(clock.divisions)) as f32;
            seconds.is_finite().then_some(seconds)
        };
        let mut on = Vec::with_capacity(notes.len());
        let mut off = Vec::with_capacity(notes.len());
        for n in notes {
            on.push(convert(n.on)?);
            off.push(convert(n.off)?);
        }
        return Some((on, off));
    }
    let mut endpoints: Vec<_> = notes
        .iter()
        .enumerate()
        .flat_map(|(i, n)| [(n.on, i, false), (n.off, i, true)])
        .collect();
    endpoints.sort_unstable();
    let mut on = vec![0.; notes.len()];
    let mut off = vec![0.; notes.len()];
    let mut bpm = clock.override_bpm.unwrap_or_else(|| {
        clock
            .changes
            .range(..=origin)
            .next_back()
            .map_or(120., |(_, v)| *v)
    });
    let mut changes = clock.changes.range(origin..).peekable();
    let mut pos = origin;
    let mut elapsed = 0.;
    for (tick, i, end) in endpoints {
        if tick < origin {
            return None;
        }
        while let Some(&(&at, &next)) = changes.peek() {
            if at >= tick {
                break;
            }
            if !bpm.is_finite() || bpm <= 0. {
                return None;
            }
            elapsed += (i64::from(at) - i64::from(pos)) as f64 / bpm;
            pos = at;
            bpm = clock.override_bpm.unwrap_or(next);
            changes.next();
        }
        if !bpm.is_finite() || bpm <= 0. {
            return None;
        }
        let seconds = ((elapsed + (i64::from(tick) - i64::from(pos)) as f64 / bpm) * 60.
            / f64::from(clock.divisions)) as f32;
        if !seconds.is_finite() {
            return None;
        }
        if end {
            off[i] = seconds;
        } else {
            on[i] = seconds;
        }
    }
    Some((on, off))
}

#[test]
fn event_times_match_reference() {
    let notes: Vec<_> = (0..513)
        .map(|i| Note {
            p: 60 + i % 12,
            on: 100 + i * 37,
            off: 101 + i * 37 + (i % 17) * 101,
        })
        .collect();
    for override_bpm in [None, Some(91.3), Some(f64::NAN)] {
        let clock = Clock {
            divisions: 960,
            changes: (0..200)
                .map(|i| (100 + i * 113, 43.7 + f64::from(i % 31)))
                .collect(),
            override_bpm,
        };
        let expected_on = notes
            .iter()
            .map(|n| event_seconds(&clock, notes[0].on, n.on))
            .collect::<Option<Vec<_>>>();
        let expected_off = notes
            .iter()
            .map(|n| event_seconds(&clock, notes[0].on, n.off))
            .collect::<Option<Vec<_>>>();
        assert_eq!(event_times(&clock, &notes), expected_on.zip(expected_off));
    }
}

#[test]
fn event_seconds_contract() {
    let mut clock = Clock {
        divisions: 1000,
        changes: [(1000, 60.)].into(),
        override_bpm: None,
    };
    assert_eq!(event_seconds(&clock, 0, 0), Some(0.));
    assert_eq!(event_seconds(&clock, 0, 1000), Some(0.5));
    assert_eq!(event_seconds(&clock, 0, 2000), Some(1.5));
    assert_eq!(event_seconds(&clock, 0, 101000), Some(100.5));
    assert_eq!(event_seconds(&clock, 1000, 1001), Some(0.001));
    assert_eq!(event_seconds(&clock, 1, 0), None);
    clock.override_bpm = Some(240.);
    assert_eq!(event_seconds(&clock, 0, 2000), Some(0.5));
    clock.override_bpm = Some(f64::NAN);
    assert_eq!(event_seconds(&clock, 0, 2000), None);
}

/// Score overlapping windows with the same central crop as the Python model.
impl EventV1 {
    // Conservative sequential workspace and work bounds, including both blocks.
    fn needs(&self, notes: usize) -> Option<(usize, u64)> {
        let w = self.model.width;
        let h = self.model.heads;
        let (base, work) = self.model.needs(self.inputs, notes)?;
        let extra = 4usize
            .checked_mul(WINDOW)?
            .checked_mul(32 * w + (h + 2) * WINDOW)?;
        let per_note = 12usize + 4 * OUTPUTS + 2 * std::mem::size_of::<(i32, usize, bool)>();
        let memory = base
            .checked_add(extra.checked_mul(MAX_THREADS)?)?
            .checked_add(notes.checked_mul(per_note)?)?;
        let read = notes.checked_mul(2)?.checked_add(WINDOW)? as u64;
        let extra_work = (32 * w * w + 8 * WINDOW * w + 16 * h * WINDOW) as u64;
        Some((memory, work.checked_add(read.checked_mul(extra_work)?)?))
    }
    fn score_events(
        &self,
        x: &[f32],
        notes: &[Note],
        clock: &Clock,
        threads: usize,
    ) -> Option<Vec<[f32; OUTPUTS]>> {
        let n = notes.len();
        if x.len() != n.checked_mul(self.inputs)? {
            return None;
        }
        if n == 0 {
            return Some(Vec::new());
        }
        let (on, off) = event_times(clock, notes)?;
        // EventV1 was trained with float32 onset equality. Reject ambiguous
        // conversions instead of silently merging distinct integer attacks.
        if notes
            .windows(2)
            .zip(on.windows(2))
            .any(|(n, t)| (n[0].on == n[1].on) != (t[0] == t[1]))
        {
            return None;
        }
        let pitch = notes.iter().map(|v| v.p).collect::<Vec<_>>();
        let mut scores = vec![[0.; OUTPUTS]; n];
        let threads = threads.min(MAX_THREADS).min(n.div_ceil(STRIDE)).max(1);
        let windows = Mutex::new(scores.chunks_mut(STRIDE).enumerate());
        let work = || -> Option<()> {
            let mut room = Room::default();
            loop {
                let next = windows.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((i, out)) = next else { break };
                let start = i * STRIDE;
                let end = start + out.len();
                let lo = start.saturating_sub(MARGIN);
                let hi = (end + MARGIN).min(n);
                let h = self.encode_with_room(
                    &x[lo * self.inputs..hi * self.inputs],
                    &on[lo..hi],
                    &off[lo..hi],
                    &pitch[lo..hi],
                    &mut room,
                )?;
                let w = self.model.width;
                self.model.output.apply(
                    rows(&h[(start - lo) * w..(end - lo) * w], w),
                    out.as_flattened_mut(),
                );
            }
            Some(())
        };
        if threads == 1 {
            work()?;
        } else {
            std::thread::scope(|scope| {
                let workers: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
                let mut ok = work().is_some();
                for worker in workers {
                    ok &= worker.join().ok().flatten().is_some();
                }
                ok.then_some(())
            })?;
        }
        scores
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(scores)
    }
}

#[test]
fn event_rejects_ambiguous_float_onsets() {
    let model = EventV1::decode(
        &mut include_str!("event_full_fixture.txt")
            .lines()
            .take(58)
            .map(Line::Text),
        12,
        3,
        INPUTS,
    )
    .unwrap();
    let clock = Clock {
        divisions: 480,
        changes: Default::default(),
        override_bpm: None,
    };
    let t = 32768 * 960;
    let mut notes = [
        Note {
            p: 60,
            on: 0,
            off: 480,
        },
        Note {
            p: 64,
            on: t,
            off: t + 480,
        },
        Note {
            p: 67,
            on: t + 1,
            off: t + 481,
        },
    ];
    let x = vec![0.; notes.len() * INPUTS];
    let (on, _) = event_times(&clock, &notes).unwrap();
    assert_eq!(on[1], on[2]);
    assert!(model.score_events(&x, &notes, &clock, 1).is_none());
    notes[2].on = t;
    assert!(model.score_events(&x, &notes, &clock, 1).is_some());
    notes[2].on = t + 8;
    assert!(model.score_events(&x, &notes, &clock, 1).is_some());
}

#[test]
fn event_window_score_contract() {
    let mut lines = include_str!("event_full_fixture.txt").lines();
    let model =
        EventV1::decode(&mut lines.by_ref().take(58).map(Line::Text), 12, 3, INPUTS).unwrap();
    let clock = Clock {
        divisions: 1000,
        changes: Default::default(),
        override_bpm: None,
    };
    for n in [0, 1, 127, 128, 129, 255, 256, 257, 513] {
        let notes = (0..n)
            .map(|i| Note {
                p: 60 + (i % 12) as i32,
                on: (i / 3 * 100) as i32,
                off: (i / 3 * 100 + 150) as i32,
            })
            .collect::<Vec<_>>();
        let x = vec![0.; n * INPUTS];
        let scores = model.score_events(&x, &notes, &clock, 1).unwrap();
        for workers in [2, 4, MAX_THREADS] {
            assert_eq!(
                scores,
                model.score_events(&x, &notes, &clock, workers).unwrap()
            );
        }
        assert_eq!(scores.len(), n);
        assert!(scores.iter().flatten().all(|v| v.is_finite()));
    }
}

/// Version-one event encoder payload, initially used by parity tests.
#[derive(Clone, Debug, PartialEq)]
struct EventV1 {
    model: Mixed,
    local: Block,
    pool: Dense,
    fusion: Dense,
    inputs: usize,
}

impl EventV1 {
    fn decode<'a>(
        lines: &mut impl Iterator<Item = Line<'a>>,
        width: usize,
        heads: usize,
        inputs: usize,
    ) -> Option<Self> {
        if !(1..=512).contains(&width)
            || !(1..=16).contains(&heads)
            || !width.is_multiple_of(heads)
            || !matches!(inputs, INPUTS) && inputs != INPUTS + OTHERS
        {
            return None;
        }
        let inner = Dense::decode(lines, inputs, width)?;
        let mut table = |cases| {
            let values = row(lines, cases * heads)?;
            Some(
                (0..heads)
                    .flat_map(|h| values[h..].iter().step_by(heads))
                    .copied()
                    .collect(),
            )
        };
        let place = table(PLACES)?;
        let interval = table(INTERVALS)?;
        let gap = table(GAPS)?;
        let held = table(HELD)?;
        let local = Block::decode_radius(lines, width, 4)?;
        let coarse = Block::decode_radius(lines, width, 2)?;
        let pool = Dense::decode(lines, width, 1)?;
        let fusion = Dense::decode(lines, 2 * width, width)?;
        let norm = Norm::decode(lines, width)?;
        let output = Dense::decode(lines, width, OUTPUTS)?;
        Some(Self {
            model: Mixed {
                width,
                heads,
                inner,
                place,
                interval,
                gap,
                held,
                blocks: vec![coarse],
                norm,
                output,
            },
            local,
            pool,
            fusion,
            inputs,
        })
    }

    #[cfg(test)]
    fn encode(&self, x: &[f32], on: &[f32], off: &[f32], pitch: &[i32]) -> Option<Vec<f32>> {
        self.encode_with_room(x, on, off, pitch, &mut Room::default())
    }

    fn encode_with_room(
        &self,
        x: &[f32],
        on: &[f32],
        off: &[f32],
        pitch: &[i32],
        room: &mut Room,
    ) -> Option<Vec<f32>> {
        event_encode(
            &self.model,
            &self.local,
            &self.pool,
            &self.fusion,
            x,
            self.inputs,
            on,
            off,
            pitch,
            room,
        )
    }
}

/// Compose the event encoder using existing block kernels, for parity testing.
// Each argument is one input of the encoder, as the parity tests pass them.
#[allow(clippy::too_many_arguments)]
fn event_encode(
    model: &Mixed,
    local: &Block,
    pool: &Dense,
    fusion: &Dense,
    x: &[f32],
    inputs: usize,
    on: &[f32],
    off: &[f32],
    pitch: &[i32],
    room: &mut Room,
) -> Option<Vec<f32>> {
    let n = on.len();
    let width = model.width;
    if n > WINDOW
        || inputs == 0
        || x.len() != n.checked_mul(inputs)?
        || off.len() != n
        || pitch.len() != n
        || x.iter().any(|v| !v.is_finite())
        || on.iter().chain(off).any(|v| !v.is_finite())
        || on.windows(2).any(|v| v[0] > v[1])
        || on.iter().zip(off).any(|(a, b)| a > b)
        || pitch.iter().any(|p| !(0..=127).contains(p))
    {
        return None;
    }
    if n == 0 {
        return Some(Vec::new());
    }
    let mut h = vec![0.; n * width];
    model.inner.apply(rows(x, inputs), &mut h);
    h.iter_mut().for_each(|v| *v = v.max(0.));
    local.convolve(&mut h, width, 0..n, 0..n, room);
    local.mix(&mut h, room);
    let mut weights = vec![0.; n];
    pool.apply(rows(&h, width), &mut weights);
    weights
        .iter_mut()
        .for_each(|v| *v = 1. / (1. + (-*v).exp()));
    let (mut z, ids, events) = event_pool(&h, width, on, off, pitch, &weights)?;
    let m = events.len();
    let bias = event_relations(model, &events);
    let block = model.blocks.first()?;
    let size = Shape {
        notes: m,
        width,
        heads: model.heads,
    };
    block.attend(&mut z, &bias, size, 0..m, room);
    block.convolve(&mut z, width, 0..m, 0..m, room);
    block.mix(&mut z, room);
    event_fuse(&h, &z, &ids, width, fusion, &model.norm)
}

/// Reference event relation biases, using the prototype's float32 time units.
fn event_relations(model: &Mixed, events: &[(f32, f32, i32)]) -> Vec<f32> {
    let n = events.len();
    let mut bias = vec![0.; model.heads * n * n];
    {
        for (i, &(on, off, pitch)) in events.iter().enumerate() {
            for (j, &(other_on, other_off, other_pitch)) in events.iter().enumerate() {
                let delta = other_on - on;
                let bucket = GAPS_MS.partition_point(|&edge| (edge as f32 / 1000.) < delta.abs());
                let gap = (GAPS_MS.len() as i32
                    + if delta < 0. {
                        -(bucket as i32)
                    } else {
                        bucket as i32
                    }) as usize;
                let place = ((j as i32 - i as i32).clamp(-(NEAR as i32), NEAR as i32) + NEAR as i32)
                    as usize;
                let interval = ((other_pitch - pitch).clamp(-WIDEST, WIDEST) + WIDEST) as usize;
                let held = 2 * usize::from(other_off > on) + usize::from(off > other_on);
                for h in 0..model.heads {
                    bias[(h * n + i) * n + j] = model.place[h * PLACES + place]
                        + model.interval[h * INTERVALS + interval]
                        + model.gap[h * GAPS + gap]
                        + model.held[h * HELD + held];
                }
            }
        }
    }
    bias
}

/// Reference gated fusion of local note and gathered event features.
fn event_fuse(
    local: &[f32],
    coarse: &[f32],
    ids: &[usize],
    width: usize,
    gate: &Dense,
    norm: &Norm,
) -> Option<Vec<f32>> {
    if width == 0
        || width > 512
        || ids.len() > WINDOW
        || local.len() != ids.len().checked_mul(width)?
        || !coarse.len().is_multiple_of(width)
        || coarse.len() / width > WINDOW
        || ids.iter().any(|&i| i >= coarse.len() / width)
    {
        return None;
    }
    let mut joined = Vec::with_capacity(2 * local.len());
    for (h, &i) in local.chunks_exact(width).zip(ids) {
        joined.extend_from_slice(h);
        joined.extend_from_slice(&coarse[i * width..(i + 1) * width]);
    }
    let mut gates = vec![0.; local.len()];
    gate.apply(rows(&joined, 2 * width), &mut gates);
    for (i, (g, h)) in gates.iter_mut().zip(local).enumerate() {
        *g = *h + coarse[ids[i / width] * width + i % width] / (1. + (-*g).exp());
    }
    let mut out = vec![0.; local.len()];
    norm.apply(&gates, &mut out);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Pooled event vectors, the event of each note, and each event's
/// (onset, offset, pitch).
type Pooled = (Vec<f32>, Vec<usize>, Vec<(f32, f32, i32)>);

/// Reference event pooling for the event encoder (issue #259).
/// Inputs are one unpadded window, in onset order.
fn event_pool(
    x: &[f32],
    width: usize,
    on: &[f32],
    off: &[f32],
    pitch: &[i32],
    weights: &[f32],
) -> Option<Pooled> {
    let n = on.len();
    if width == 0
        || width > 512
        || n > WINDOW
        || x.len() != n.checked_mul(width)?
        || off.len() != n
        || pitch.len() != n
        || weights.len() != n
        || x.iter().any(|v| !v.is_finite())
        || on
            .iter()
            .zip(off)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || b < a)
        || on.windows(2).any(|v| v[0] > v[1])
        || pitch.iter().any(|p| !(0..=127).contains(p))
        || weights.iter().any(|w| !w.is_finite() || *w < 0. || *w > 1.)
    {
        return None;
    }
    let mut pooled = Vec::new();
    let mut ids = Vec::with_capacity(n);
    let mut events = Vec::new();
    let mut i = 0;
    while i < n {
        let end = i + on[i..].partition_point(|v| *v == on[i]);
        let den: f32 = weights[i..end].iter().sum();
        if den <= 0. {
            return None;
        }
        let mut z = vec![0.; width];
        for t in i..end {
            for (a, b) in z.iter_mut().zip(&x[t * width..(t + 1) * width]) {
                *a += weights[t] * b;
            }
            ids.push(events.len());
        }
        z.iter_mut().for_each(|v| *v /= den.max(1e-8));
        if z.iter().any(|v| !v.is_finite()) {
            return None;
        }
        pooled.extend(z);
        events.push((
            on[i],
            off[i..end]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max),
            pitch[i..end].iter().sum::<i32>() / (end - i) as i32,
        ));
        i = end;
    }
    Some((pooled, ids, events))
}

#[cfg(test)]
mod event_pool_tests {
    use super::event_pool;
    include!("event_pool_fixture.rs");
    #[test]
    fn weighted_chords_and_singletons() {
        let (z, ids, events) = event_pool(
            &[2., 4., 6., 8., 10., 12.],
            2,
            &[0., 0., 1.],
            &[1., 2., 3.],
            &[60, 65, 72],
            &[0.25, 0.75, 0.5],
        )
        .unwrap();
        assert_eq!(z, vec![5., 7., 10., 12.]);
        assert_eq!(ids, vec![0, 0, 1]);
        assert_eq!(events, vec![(0., 2., 62), (1., 3., 72)]);
    }
    #[test]
    fn rejects_invalid_windows() {
        assert!(event_pool(&[1.], 1, &[0.], &[1.], &[60], &[0.]).is_none());
        assert!(event_pool(&[f32::NAN], 1, &[0.], &[1.], &[60], &[1.]).is_none());
        assert!(event_pool(&[1., 2.], 1, &[1., 0.], &[2., 1.], &[60, 61], &[1., 1.]).is_none());
        assert!(event_pool(&[], 1, &[], &[], &[], &[]).unwrap().0.is_empty());
    }
}

#[cfg(test)]
#[test]
fn event_fusion_matches_reference() {
    let gate = Dense::decode(
        &mut ["0 0 0 0 0 0 0 0", "0 0"].into_iter().map(Line::Text),
        4,
        2,
    )
    .unwrap();
    let norm = Norm {
        scale: vec![1., 1.],
        shift: vec![0., 0.],
    };
    let found = event_fuse(&[1., 3., 4., 2.], &[2., 4.], &[0, 0], 2, &gate, &norm).unwrap();
    for (a, b) in found.iter().zip([-0.9999978, 0.9999978, 0.99998, -0.99998]) {
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }
    assert!(event_fuse(&[1., 2.], &[2., 4.], &[1], 2, &gate, &norm).is_none());
}

#[test]
fn event_container_packed_contract() {
    use super::history::{pack_model, Learned};
    let fixture = include_str!("event_full_fixture.txt");
    let payload: Vec<_> = fixture.lines().take(58).collect();
    assert_eq!(payload.len(), 58);
    let pair = vec!["0"; PAIR].join(" ");
    let triple = vec!["0"; TRIPLE].join(" ");
    let section = format!("event-v1 12 3 0\n{}\n{pair}\n{triple}", payload.join("\n"));
    let text = format!("{FORMAT}\n1\n{section}");
    let original = Learned::decode(text.as_bytes()).unwrap();
    let packed = pack_model(&text).unwrap();
    let decoded = Learned::decode(&packed).unwrap();
    assert_eq!(format!("{original:?}"), format!("{decoded:?}"));
    assert!(packed.len() < text.len());
    assert!(Learned::decode(format!("{FORMAT}\n{section}").as_bytes()).is_none());
    assert!(Learned::decode(&packed[..packed.len() - 1]).is_none());
}

#[test]
#[ignore = "timing experiment"]
fn event_time_benchmark() {
    use std::hint::black_box;
    use std::time::Instant;
    for changes in [0, 1, 2, 4, 8, 100, 1000] {
        let notes: Vec<_> = (0..4096)
            .map(|i| Note {
                p: 60 + i % 12,
                on: i * 37,
                off: i * 37 + 100 + i % 17,
            })
            .collect();
        let clock = Clock {
            divisions: 960,
            changes: (0..changes)
                .map(|i| (i * 113, 43.7 + f64::from(i % 31)))
                .collect(),
            override_bpm: None,
        };
        let reference = || {
            notes
                .iter()
                .map(|n| {
                    (
                        event_seconds(&clock, 0, n.on).unwrap(),
                        event_seconds(&clock, 0, n.off).unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let expected = reference();
        let (on, off) = event_times(&clock, &notes).unwrap();
        assert!(expected.iter().copied().eq(on.into_iter().zip(off)));
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..11 {
            let t = Instant::now();
            black_box(reference());
            old.push(t.elapsed().as_secs_f64());
            let t = Instant::now();
            black_box(event_times(&clock, &notes).unwrap());
            new.push(t.elapsed().as_secs_f64());
        }
        old.sort_by(f64::total_cmp);
        new.sort_by(f64::total_cmp);
        println!(
            "changes={changes} old_us={:.3} new_us={:.3} speedup={:.3}",
            old[5] * 1e6,
            new[5] * 1e6,
            old[5] / new[5]
        );
    }
}

#[test]
fn event_reused_room_matches_fresh() {
    let mut lines = include_str!("event_full_fixture.txt").lines();
    let model =
        EventV1::decode(&mut lines.by_ref().take(58).map(Line::Text), 12, 3, INPUTS).unwrap();
    let mut room = Room::default();
    for (k, n) in [256, 1, 129, 7, 255, 0, 256, 64].into_iter().enumerate() {
        let x: Vec<_> = (0..n * INPUTS)
            .map(|i| ((i * 17 + k * 31) % 101) as f32 / 50. - 1.)
            .collect();
        let on: Vec<_> = (0..n).map(|i| (i / (k % 4 + 1)) as f32 * 0.125).collect();
        let off: Vec<_> = on.iter().map(|t| t + 0.25).collect();
        let pitch: Vec<_> = (0..n).map(|i| 48 + (i % 36) as i32).collect();
        let fresh = model.encode(&x, &on, &off, &pitch).unwrap();
        let reused = model
            .encode_with_room(&x, &on, &off, &pitch, &mut room)
            .unwrap();
        assert_eq!(fresh, reused, "window {k}, length {n}");
    }
}
