//! Learned costs from recurrent networks that read a whole hand part.
//!
//! Several bidirectional LSTMs score every pair (previous finger, finger) of
//! each note; their mean defines a second-order chain over the fingers. The
//! search does not follow that chain's best path. It uses the probability of
//! each finger on each note, summed over all paths, so that minimizing the cost
//! maximizes the expected number of agreeing notes.
use super::history::{colours, step, Source, MAX_COST, STEPS};
use super::kernel::{multiply, recur, rows, Blocks, Rows, LANES, LONG};
use super::packed::Line;
use super::window::{inputs, times, INPUTS, OUTPUTS, PAIR, TRIPLE};
use super::Clock;
use crate::Note;

pub(super) const FORMAT: &str = "BEM-1-recurrent-v1";
/// Width of the layer between the inputs and the first LSTM.
const INNER: usize = 96;
/// Hidden states of a hand are kept in memory, so the limit is lower than
/// that of the window network.
const MAX_NOTES: usize = 100_000;
const MAX_MEMBERS: usize = 16;
const MAX_HIDDEN: usize = 512;
const MAX_LAYERS: usize = 4;
/// Largest memory one hand may take, in bytes, counted before anything is
/// computed. The usual model (two networks, 128 hidden units, two layers)
/// needs about 3 kB per note, so `MAX_NOTES` notes fit.
pub(super) const MAX_MEMORY: usize = 1 << 29;
/// Largest number of multiply-adds for one hand. The usual model needs about
/// 1.3 million per note, so `MAX_NOTES` notes fit, in about a minute.
const MAX_WORK: u64 = 2 * 10u64.pow(11);
/// Score of fingers that do not rise within one attack, as in training.
const CROSSED: f64 = 6.;
/// Cost of a finger whose probability is zero, in table units. BEM-1's terms
/// are added to it, so this sets how much they weigh against the network.
const DOUBT: f64 = 1000.;
/// Costs of the finger before last play no part: probabilities already hold them.
static NO_TRIPLE: [i16; TRIPLE] = [0; TRIPLE];

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Dense {
    // Row per input.
    weights: Blocks<LANES>,
    bias: Vec<f32>,
}

/// One direction of one LSTM layer. Gates are in the order input, forget,
/// cell, output, as in PyTorch.
#[derive(Clone, Debug, PartialEq)]
struct Lstm {
    from_input: Dense,
    from_state: Blocks<LONG>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Member {
    inner: Dense,
    // Forward and backward direction of each layer.
    layers: Vec<[Lstm; 2]>,
    output: Dense,
}

/// Dimensions of the networks in a model file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Sizes {
    pub(super) members: usize,
    pub(super) hidden: usize,
    layers: usize,
    /// Numbers that describe a note, and scores each network gives it.
    pub(super) inputs: usize,
    outputs: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recurrent {
    sizes: Sizes,
    members: Vec<Member>,
    // Means over the members, laid out as in the window network.
    pair: Vec<f32>,
    triple: Vec<f32>,
}

/// Networks run on several threads only from this many notes on.
#[cfg(not(target_arch = "wasm32"))]
const WORTH_THREADS: usize = 64;

/// Most windows of a network that are computed at the same time.
pub(super) const MAX_THREADS: usize = 8;

/// Processors that may work on `notes` notes at the same time.
#[cfg(target_arch = "wasm32")]
pub(super) fn threads(_notes: usize) -> usize {
    // Browser WASM does not provide native std::thread spawning.
    1
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn threads(notes: usize) -> usize {
    if notes < WORTH_THREADS {
        return 1;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS))
}

/// Do two things, at the same time if `parallel`.
pub(super) fn both(parallel: bool, one: impl FnOnce() + Send, other: impl FnOnce()) {
    if !parallel {
        one();
        return other();
    }
    std::thread::scope(|s| {
        s.spawn(one);
        other();
    });
}

/// `len` copies of `value`, or an error if the memory cannot be had.
pub(super) fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| format!("recurrent model: {e}"))?;
    v.resize(len, value);
    Ok(v)
}

impl Dense {
    pub(super) fn decode<'a>(
        lines: &mut impl Iterator<Item = Line<'a>>,
        inputs: usize,
        outputs: usize,
    ) -> Option<Self> {
        let weights = row(lines, inputs * outputs)?;
        Some(Self {
            weights: Blocks::new(&weights, outputs),
            bias: row(lines, outputs)?,
        })
    }

    /// Outputs for some rows of inputs, one after another in `out`.
    pub(super) fn apply(&self, input: Rows, out: &mut [f32]) {
        let width = self.bias.len();
        for row in out.chunks_exact_mut(width) {
            row.copy_from_slice(&self.bias);
        }
        let count = out.len() / width;
        multiply(&self.weights, input, out, width, count);
    }
}

/// Notes whose inputs an LSTM multiplies at once.
const TOGETHER: usize = 32;

impl Lstm {
    /// The state after each row of `input`, from the first row to the last or
    /// `backward`.
    fn run(&self, input: Rows, out: &mut [f32], backward: bool) {
        let hidden = self.from_input.bias.len() / 4;
        let (mut state, mut cell) = (vec![0.; hidden], vec![0.; hidden]);
        let mut gates = vec![0.; TOGETHER * 4 * hidden];
        let mut run = |(i, out): (usize, &mut [f32])| {
            let x = rows(&input.all[i * TOGETHER * input.stride..], input.stride);
            let gates = &mut gates[..4 * out.len()];
            self.from_input.apply(x, gates);
            recur(
                &self.from_state,
                gates,
                &mut state,
                &mut cell,
                out,
                backward,
            );
        };
        let parts = out.chunks_mut(TOGETHER * hidden).enumerate();
        if backward {
            parts.rev().for_each(&mut run);
        } else {
            parts.for_each(&mut run);
        }
    }
}

impl Member {
    /// Add this network's scores for each note to `scores`. `x` holds the inputs
    /// of one note after another. The two directions run at the same time if
    /// `parallel`.
    pub(super) fn score<const N: usize>(
        &self,
        x: &[f32],
        sizes: &Sizes,
        scores: &mut [[f32; N]],
        parallel: bool,
    ) -> Result<(), String> {
        let (notes, hidden) = (scores.len(), sizes.hidden);
        let mut width = INNER;
        let mut input = filled(notes * INNER, 0.)?;
        self.inner.apply(rows(x, sizes.inputs), &mut input);
        input.iter_mut().for_each(|v| *v = v.max(0.));
        for [forward, backward] in &self.layers {
            let mut ahead = filled(notes * hidden, 0.)?;
            let mut behind = filled(notes * hidden, 0.)?;
            let x = rows(&input, width);
            both(
                parallel,
                || forward.run(x, &mut ahead, false),
                || backward.run(x, &mut behind, true),
            );
            width = 2 * hidden;
            // Freed first, so that no more is held than `needs` counts.
            drop(std::mem::take(&mut input));
            input = filled(notes * width, 0.)?;
            for ((row, a), b) in input
                .chunks_exact_mut(width)
                .zip(ahead.chunks_exact(hidden))
                .zip(behind.chunks_exact(hidden))
            {
                row[..hidden].copy_from_slice(a);
                row[hidden..].copy_from_slice(b);
            }
        }
        let mut out = filled(notes * N, 0.)?;
        self.output.apply(rows(&input, width), &mut out);
        for (total, out) in scores.as_flattened_mut().iter_mut().zip(&out) {
            *total += out;
        }
        Ok(())
    }

    pub(super) fn decode<'a>(
        lines: &mut impl Iterator<Item = Line<'a>>,
        sizes: &Sizes,
    ) -> Option<Self> {
        let hidden = sizes.hidden;
        let inner = Dense::decode(lines, sizes.inputs, INNER)?;
        let mut layers = Vec::with_capacity(sizes.layers);
        for layer in 0..sizes.layers {
            let width = if layer == 0 { INNER } else { 2 * hidden };
            let mut lstm = || {
                let from_input = row(lines, width * 4 * hidden)?;
                let from_state = row(lines, hidden * 4 * hidden)?;
                Some(Lstm {
                    from_input: Dense {
                        weights: Blocks::new(&from_input, 4 * hidden),
                        bias: row(lines, 4 * hidden)?,
                    },
                    from_state: Blocks::new(&from_state, 4 * hidden),
                })
            };
            layers.push([lstm()?, lstm()?]);
        }
        let output = Dense::decode(lines, 2 * hidden, sizes.outputs)?;
        Some(Self {
            inner,
            layers,
            output,
        })
    }
}

/// The next line, as `len` numbers.
pub(super) fn row<'a>(lines: &mut impl Iterator<Item = Line<'a>>, len: usize) -> Option<Vec<f32>> {
    let values = lines.next()?.numbers(len)?;
    // The bound keeps every sum in the network finite.
    let bounded = values.iter().all(|v| v.abs() <= 1000.);
    bounded.then_some(values)
}

impl Sizes {
    /// The numbers of networks, hidden units and layers.
    pub(super) fn decode(line: &str, outputs: usize) -> Option<Self> {
        let sizes: Vec<usize> = line
            .split(' ')
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        let &[members, hidden, layers] = sizes.as_slice() else {
            return None;
        };
        Self::new(members, hidden, layers, INPUTS, outputs)
    }

    pub(super) fn new(
        members: usize,
        hidden: usize,
        layers: usize,
        inputs: usize,
        outputs: usize,
    ) -> Option<Self> {
        let valid = (1..=MAX_MEMBERS).contains(&members)
            && (1..=MAX_HIDDEN).contains(&hidden)
            && (1..=MAX_LAYERS).contains(&layers);
        valid.then_some(Self {
            members,
            hidden,
            layers,
            inputs,
            outputs,
        })
    }

    /// Bytes and multiply-adds one sequence of `notes` notes needs, at most.
    /// Every buffer is counted as if all were held at once, also those of a
    /// fixed size and those of the two directions that run at the same time.
    /// Stacks of threads are not counted.
    pub(super) fn needs(&self, notes: usize) -> Option<(usize, u64)> {
        let hidden = self.hidden;
        let widest = INNER.max(2 * hidden);
        // The scores of one network, and their sum.
        let floats = widest.checked_add(2 * hidden)? + self.inputs + 2 * self.outputs;
        let per_note = floats * 4 + CHAIN_PER_NOTE;
        // State, cell and gates of each direction.
        let directions = 2 * 4 * (2 * hidden + TOGETHER * 4 * hidden);
        let memory = per_note
            .checked_mul(notes)?
            .checked_add(directions + CHAIN_FIXED)?;
        let mut work = (self.inputs * INNER + 2 * hidden * self.outputs) as u64;
        for layer in 0..self.layers {
            let width = if layer == 0 { INNER } else { 2 * hidden };
            work += 2 * (4 * hidden * (width + hidden)) as u64;
        }
        let work = work
            .checked_mul(self.members as u64)?
            .checked_mul(notes as u64)?;
        Some((memory, work))
    }
}

/// Refuse a sequence that would take too much memory or time, before any of it
/// is allocated or computed.
pub(super) fn check(sizes: &Sizes, notes: usize) -> Result<(), String> {
    allow(notes, || sizes.needs(notes))
}

/// As `check`, for any model, given its bytes and multiply-adds.
pub(super) fn allow(
    notes: usize,
    needs: impl FnOnce() -> Option<(usize, u64)>,
) -> Result<(), String> {
    if notes > MAX_NOTES {
        return Err(format!(
            "recurrent model: more than {MAX_NOTES} notes in one hand"
        ));
    }
    match needs() {
        Some((memory, _)) if memory > MAX_MEMORY => Err(format!(
            "recurrent model: {notes} notes in one hand need {} MiB, more than {} MiB",
            memory >> 20,
            MAX_MEMORY >> 20
        )),
        Some((_, work)) if work > MAX_WORK => Err(format!(
            "recurrent model: {notes} notes in one hand need {work} multiply-adds, \
             more than {MAX_WORK}"
        )),
        Some(_) => Ok(()),
        None => Err("recurrent model: resource count overflows".into()),
    }
}

/// Bytes the chain takes for each note: the time; the pair scores, their
/// products and the paths before; the marginals; the costs handed on.
pub(super) const CHAIN_PER_NOTE: usize = 8 + 3 * 25 * 8 + 5 * 8 + 25 * 2;
/// Bytes of its table without logarithms.
pub(super) const CHAIN_FIXED: usize = TRIPLE * 8;

/// `ln(sum(exp(v)))`, or negative infinity when no path is open.
fn log_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return top;
    }
    top + values.map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// Scores of [previous finger, finger] for each note, and of the two notes
/// before it. Fixed fingers close every other path.
pub(super) struct Chain<'a> {
    pair: Vec<[f64; 25]>,
    notes: &'a [Note],
    triple: &'a [f32],
}

impl<'a> Chain<'a> {
    /// The chain of `scores`, which are sums over `members` networks, and of
    /// tables laid out as in the window network.
    pub(super) fn new(
        scores: &[[f32; OUTPUTS]],
        members: usize,
        tables: [&'a [f32]; 2],
        notes: &'a [Note],
        pins: &[Option<usize>],
    ) -> Result<Self, String> {
        let [pairs, triple] = tables;
        let members = members as f64;
        let mut pair = Vec::new();
        pair.try_reserve_exact(notes.len())
            .map_err(|e| format!("recurrent model: {e}"))?;
        pair.extend((0..notes.len()).map(|t| {
            let score = |i: usize| f64::from(scores[t][i]) / members;
            let link = t.checked_sub(1).map(|i| {
                let (v, n) = (notes[i], notes[t]);
                let row = usize::from(v.on == n.on) * STEPS + step(v.p, n.p);
                let table = &pairs[(row * 4 + colours(v.p, n.p)) * 25..][..25];
                (table, v.on == n.on)
            });
            std::array::from_fn(|k| {
                let (g, f) = (k / 5, k % 5);
                if pins[t].is_some_and(|pin| pin != f) {
                    return f64::NEG_INFINITY;
                }
                score(f)
                    + link.map_or(0., |(table, same)| {
                        let crossed = if same && f <= g { CROSSED } else { 0. };
                        score(5 + k) + f64::from(table[k]) - crossed
                    })
            })
        }));
        Ok(Self {
            pair,
            notes,
            triple,
        })
    }

    fn triple(&self, t: usize, e: usize, k: usize) -> f64 {
        let step = step(self.notes[t - 2].p, self.notes[t].p);
        self.triple[(step * 5 + e) * 25 + k].into()
    }

    /// Probability of each finger on each note.
    pub(super) fn marginals(&self) -> Result<Vec<[f64; 5]>, String> {
        match self.scaled_marginals()? {
            Some(result) => Ok(result),
            None => self.log_marginals(),
        }
    }

    /// Whether a fixed finger closes finger `f` of note `t`.
    fn closed(&self, t: usize, f: usize) -> bool {
        self.pair[t][f] == f64::NEG_INFINITY
    }

    /// `marginals`, from products of numbers that are scaled at every note
    /// instead of sums of logarithms. None if a path that is open becomes too
    /// unlikely for `f64`.
    fn scaled_marginals(&self) -> Result<Option<Vec<[f64; 5]>>, String> {
        /// Divide by the largest number. False if one of an open path is lost.
        fn scale(row: &mut [f64; 25], open: impl Fn(usize) -> bool) -> bool {
            let top = row.iter().copied().fold(0., f64::max);
            row.iter_mut().for_each(|v| *v /= top);
            top.is_normal() && (0..25).all(|k| row[k].is_normal() || !open(k))
        }
        let n = self.pair.len();
        let triple: Vec<f64> = self.triple.iter().map(|&v| f64::from(v).exp()).collect();
        // The numbers of note t: [finger before last][last finger][finger].
        let triple = |t: usize| {
            let step = step(self.notes[t - 2].p, self.notes[t].p);
            triple[step * 125..][..125].as_chunks::<25>().0.iter()
        };
        // As in `log_marginals`, and the pairs of each note.
        let mut before = filled(n, [0.; 25])?;
        let mut pair = filled(n, [0.; 25])?;
        for t in 0..n {
            let scores = &self.pair[t];
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            pair[t] = scores.map(|v| (v - top).exp());
            let mut row: [f64; 25] = match t {
                0 => std::array::from_fn(|k| f64::from(u8::from(k < 5))),
                1 => std::array::from_fn(|k| before[0][k / 5]),
                _ => [0.; 25],
            };
            if t > 1 {
                for (past, triple) in before[t - 1].as_chunks::<5>().0.iter().zip(triple(t)) {
                    for k in 0..25 {
                        row[k] += past[k / 5] * triple[k];
                    }
                }
            }
            row.iter_mut().zip(&pair[t]).for_each(|(v, p)| *v *= p);
            let open = |k: usize| {
                let from = match t {
                    0 => k < 5,
                    _ => !self.closed(t - 1, k / 5),
                };
                from && !self.closed(t, k % 5)
            };
            if !scale(&mut row, open) {
                return Ok(None);
            }
            before[t] = row;
        }
        let mut after = [1.; 25];
        let mut result = filled(n, [0.; 5])?;
        for t in (0..n).rev() {
            let total: [f64; 25] = std::array::from_fn(|k| before[t][k] * after[k]);
            let all: f64 = total.iter().sum();
            if !all.is_normal() {
                return Ok(None);
            }
            for (k, v) in total.iter().enumerate() {
                result[t][k % 5] += v / all;
            }
            let ahead: [f64; 25] = std::array::from_fn(|k| after[k] * pair[t][k]);
            after = [0.; 25];
            match t {
                0 => break,
                1 => (0..25).for_each(|k| after[k / 5] += ahead[k]),
                _ => {
                    for (after, triple) in after.as_chunks_mut::<5>().0.iter_mut().zip(triple(t)) {
                        for k in 0..25 {
                            after[k / 5] += ahead[k] * triple[k];
                        }
                    }
                }
            }
            if !scale(&mut after, |k| t > 1 || k < 5) {
                return Ok(None);
            }
        }
        Ok(Some(result))
    }

    /// `marginals` from sums of logarithms, for scores of any size.
    fn log_marginals(&self) -> Result<Vec<[f64; 5]>, String> {
        let n = self.pair.len();
        // before[t][5 g + f]: all paths up to note t that end in g, f.
        // The first note has no previous finger, so only g = 0 is open there.
        let mut before: Vec<[f64; 25]> = Vec::new();
        before
            .try_reserve_exact(n)
            .map_err(|e| format!("recurrent model: {e}"))?;
        for t in 0..n {
            let row = std::array::from_fn(|k| {
                let (g, f) = (k / 5, k % 5);
                let past = match t {
                    0 if g == 0 => 0.,
                    0 => f64::NEG_INFINITY,
                    1 => before[0][g],
                    _ => log_sum((0..5).map(|e| before[t - 1][e * 5 + g] + self.triple(t, e, k))),
                };
                past + self.pair[t][g * 5 + f]
            });
            before.push(row);
        }
        let mut after = [0.; 25];
        let mut result = filled(n, [0.; 5])?;
        for t in (0..n).rev() {
            let total: [f64; 25] = std::array::from_fn(|k| before[t][k] + after[k]);
            let all = log_sum(total.iter().copied());
            for (k, v) in total.iter().enumerate() {
                result[t][k % 5] += (v - all).exp();
            }
            if t > 0 {
                after = std::array::from_fn(|k| {
                    let (e, g) = (k / 5, k % 5);
                    if t == 1 && e != 0 {
                        return f64::NEG_INFINITY;
                    }
                    log_sum((0..5).map(|f| {
                        let extra = if t == 1 {
                            0.
                        } else {
                            self.triple(t, e, g * 5 + f)
                        };
                        after[g * 5 + f] + self.pair[t][g * 5 + f] + extra
                    }))
                });
            }
        }
        Ok(result)
    }
}

/// Costs of every note, given the probability of each finger.
pub(super) fn costs(marginals: &[[f64; 5]]) -> Result<Source<'static>, String> {
    let mut pair = Vec::new();
    pair.try_reserve_exact(marginals.len())
        .map_err(|e| format!("recurrent model: {e}"))?;
    pair.extend(marginals.iter().map(|row| {
        let units = row.map(|p| (DOUBT * (1. - p)).round() as i64);
        std::array::from_fn(|k| units[k % 5].clamp(0, MAX_COST) as i16)
    }));
    Ok(Source::Network {
        pair,
        triple: &NO_TRIPLE,
    })
}

impl Recurrent {
    fn chain<'a>(
        &'a self,
        notes: &'a [Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Chain<'a>, String> {
        check(&self.sizes, notes.len())?;
        let ms = times(notes, clock)?;
        let mut x = Vec::new();
        x.try_reserve_exact(notes.len())
            .map_err(|e| format!("recurrent model: {e}"))?;
        x.extend((0..notes.len()).map(|t| inputs(notes, &ms, t)));
        let mut scores = filled(notes.len(), [0.; OUTPUTS])?;
        for member in &self.members {
            member.score(
                x.as_flattened(),
                &self.sizes,
                &mut scores,
                threads(notes.len()) > 1,
            )?;
        }
        let tables = [&self.pair[..], &self.triple[..]];
        Chain::new(&scores, self.members.len(), tables, notes, pins)
    }

    /// Costs of every note, given the fixed fingers.
    pub(super) fn source(
        &self,
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Source<'static>, String> {
        costs(&self.chain(notes, pins, clock)?.marginals()?)
    }

    /// Lines after the format name: the numbers of networks, hidden units and
    /// layers, the weights of each network, then the tables.
    pub(super) fn decode<'a>(mut lines: impl Iterator<Item = Line<'a>>) -> Option<Self> {
        let sizes = Sizes::decode(lines.next()?.text()?, OUTPUTS)?;
        let members = (0..sizes.members)
            .map(|_| Member::decode(&mut lines, &sizes))
            .collect::<Option<_>>()?;
        let model = Self {
            sizes,
            members,
            pair: row(&mut lines, PAIR)?,
            triple: row(&mut lines, TRIPLE)?,
        };
        lines.next().is_none().then_some(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sized(members: usize, hidden: usize, layers: usize) -> Sizes {
        Sizes {
            members,
            hidden,
            layers,
            inputs: INPUTS,
            outputs: OUTPUTS,
        }
    }

    #[test]
    fn scaled_marginals_equal_those_of_logarithms() {
        let mut seed = 9u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % n
        };
        let mut far = 0;
        for case in 0..200 {
            // Scores up to 6, or so large that products leave the range.
            let size = if case % 4 == 3 { 900. } else { 6. };
            let mut table = |len: usize| -> Vec<f32> {
                (0..len)
                    .map(|_| (draw(2001) as f32 / 1000. - 1.) * size)
                    .collect()
            };
            let (pairs, triple) = (table(PAIR), table(TRIPLE));
            let scores = table(9 * OUTPUTS);
            let notes: Vec<Note> = (0..case % 10)
                .map(|t| Note {
                    p: 50 + draw(20) as i32,
                    on: t / 2,
                    off: t / 2 + 1,
                })
                .collect();
            let pins: Vec<_> = notes
                .iter()
                .map(|_| (draw(4) == 0).then(|| draw(5) as usize))
                .collect();
            let (scores, _) = scores.as_chunks();
            let tables = [&pairs[..], &triple[..]];
            let chain = Chain::new(&scores[..notes.len()], 1, tables, &notes, &pins).unwrap();
            let exact = chain.log_marginals().unwrap();
            match chain.scaled_marginals().unwrap() {
                Some(scaled) => {
                    for (a, b) in scaled.iter().flatten().zip(exact.iter().flatten()) {
                        assert!((a - b).abs() < 1e-9, "case {case}: {a} {b}");
                    }
                }
                None => {
                    assert_eq!(size, 900., "case {case}");
                    far += 1;
                }
            }
            assert_eq!(chain.marginals().unwrap().len(), notes.len());
        }
        assert!(far > 0);
    }

    /// Costs are whole numbers, so probabilities that differ in their last digits
    /// can lie on both sides of a boundary. That changes a cost by one unit, and
    /// which of two almost equal paths is found, but never by more than this.
    #[test]
    fn small_differences_cost_at_most_one_unit() {
        use super::super::{history::Potentials, solve_learned};
        let mut seed = 21u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % n
        };
        let (mut crossed, mut moved) = (0, 0);
        for case in 0..300 {
            let size = 12;
            let notes: Vec<Note> = (0..size)
                .map(|t| Note {
                    p: 60 + draw(9) as i32,
                    on: t * 400,
                    off: t * 400 + 300,
                })
                .collect();
            // Probabilities at the boundaries, a little below and a little above.
            // Few different ones, so that paths tie.
            let middle: Vec<[f64; 5]> = (0..size)
                .map(|_| std::array::from_fn(|_| (f64::from(200 + draw(3)) + 0.5) / DOUBT))
                .collect();
            let mut near = || -> Vec<[f64; 5]> {
                let mut sign = || if draw(2) == 0 { -1e-7 } else { 1e-7 };
                middle.iter().map(|row| row.map(|p| p + sign())).collect()
            };
            let both = [near(), near()].map(|p| Potentials {
                notes: &notes,
                source: costs(&p).unwrap(),
            });
            let clock = Clock::default();
            let solve = |pins: &[Option<usize>], costs| {
                solve_learned(&notes, pins, &clock, None, [0; 9], false, costs).unwrap()
            };
            for t in 0..size as usize {
                for f in 0..5 {
                    let apart = (both[0].pair(t, 0, f) - both[1].pair(t, 0, f)).abs();
                    assert!(apart <= 1, "case {case}, note {t}");
                    crossed += apart;
                }
            }
            let free = vec![None; notes.len()];
            let paths = [solve(&free, &both[0]), solve(&free, &both[1])];
            moved += usize::from(paths[0].path != paths[1].path);
            // The other path, at the costs of the first.
            let pins: Vec<_> = paths[1].path.iter().map(|&f| Some(f)).collect();
            let other = solve(&pins, &both[0]).total_cost;
            let best = paths[0].total_cost;
            assert!(
                (best..=best + 2 * i64::from(size)).contains(&other),
                "case {case}"
            );
        }
        // Both happen here, so the same fingers are not certain for every score.
        assert!(crossed > 0 && moved > 0);
    }

    #[test]
    fn usual_model_fits_the_longest_hand() {
        let model = sized(2, 128, 2);
        assert_eq!(check(&model, MAX_NOTES), Ok(()));
        let (fixed, _) = model.needs(0).unwrap();
        let (memory, work) = model.needs(1).unwrap();
        let memory = memory - fixed;
        assert!((2_500..3_600).contains(&memory), "{memory}");
        assert!((1_200_000..1_400_000).contains(&work), "{work}");
    }

    #[test]
    fn large_models_are_refused_before_allocation() {
        // About 820 MB of layers: refused by the count, not by an allocation.
        let model = sized(1, MAX_HIDDEN, 2);
        let refused = check(&model, MAX_NOTES).unwrap_err();
        assert!(refused.contains("MiB"), "{refused}");
        let model = sized(MAX_MEMBERS, MAX_HIDDEN, MAX_LAYERS);
        assert!(check(&model, 10_000).is_err());
        assert!(check(&model, MAX_NOTES + 1).is_err());
        assert_eq!(check(&model, 0), Ok(()));
    }

    #[test]
    fn work_is_bounded_by_model_dimensions() {
        // Small enough in memory, too slow in arithmetic.
        let model = sized(MAX_MEMBERS, 256, MAX_LAYERS);
        let (memory, _) = model.needs(20_000).unwrap();
        assert!(memory <= MAX_MEMORY);
        let refused = check(&model, 20_000).unwrap_err();
        assert!(refused.contains("multiply-adds"), "{refused}");
    }
}
