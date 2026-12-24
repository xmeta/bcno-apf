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

impl Block {
    fn decode<'a>(lines: &mut impl Iterator<Item = Line<'a>>, width: usize) -> Option<Self> {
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

    /// Change the notes in `keep`; the others are only read, and hold no
    /// meaning afterwards.
    fn run(&self, x: &mut [f32], bias: &[f32], size: Shape, keep: Range<usize>, room: &mut Room) {
        let reach = keep.start.saturating_sub(REACH)..(keep.end + REACH).min(size.notes);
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
            let skipped = (reach.start + REACH).saturating_sub(t);
            let notes = &open[(t + skipped - REACH - reach.start) * width..];
            add_weighted(sum, &self.kernel[skipped * width..], notes);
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
