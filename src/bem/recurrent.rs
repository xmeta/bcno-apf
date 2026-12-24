//! Learned costs from recurrent networks that read a whole hand part.
//!
//! Several bidirectional LSTMs score every pair (previous finger, finger) of
//! each note; their mean defines a second-order chain over the fingers. The
//! search does not follow that chain's best path. It uses the probability of
//! each finger on each note, summed over all paths, so that minimizing the cost
//! maximizes the expected number of agreeing notes.
use super::history::{colours, step, Source, MAX_COST, STEPS};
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
const MAX_MEMORY: usize = 1 << 29;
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
struct Dense {
    // Row per input.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

/// One direction of one LSTM layer. Gates are in the order input, forget,
/// cell, output, as in PyTorch.
#[derive(Clone, Debug, PartialEq)]
struct Lstm {
    from_input: Vec<f32>,
    from_state: Vec<f32>,
    bias: Vec<f32>,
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
    /// Scores each network gives a note.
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

/// Outputs that [`accumulate`] sums together while it reads every input.
const LANES: usize = 32;

/// `out += rows' * input`, with one row of `rows` per input.
///
/// Each output adds the inputs in their order and skips the inputs that are
/// zero, so the sums equal those of one input at a time. Only the loops are
/// swapped: a block of outputs is held in a local array, which the compiler can
/// keep in registers, instead of being loaded and stored again for every input.
fn accumulate(rows: &[f32], input: &[f32], out: &mut [f32]) {
    let width = out.len();
    let mut blocks = out.chunks_exact_mut(LANES);
    for (b, block) in (&mut blocks).enumerate() {
        let mut sums = [0.; LANES];
        sums.copy_from_slice(block);
        for (&x, row) in input.iter().zip(rows.chunks_exact(width)) {
            if x != 0. {
                for (s, w) in sums.iter_mut().zip(&row[b * LANES..][..LANES]) {
                    *s += x * w;
                }
            }
        }
        block.copy_from_slice(&sums);
    }
    let rest = blocks.into_remainder();
    if rest.is_empty() {
        return;
    }
    let start = width - rest.len();
    for (&x, row) in input.iter().zip(rows.chunks_exact(width)) {
        if x != 0. {
            for (o, w) in rest.iter_mut().zip(&row[start..]) {
                *o += x * w;
            }
        }
    }
}

/// `len` copies of `value`, or an error if the memory cannot be had.
fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| format!("recurrent model: {e}"))?;
    v.resize(len, value);
    Ok(v)
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

impl Dense {
    fn apply(&self, input: &[f32], out: &mut [f32]) {
        out.copy_from_slice(&self.bias);
        accumulate(&self.weights, input, out);
    }
}

impl Lstm {
    /// Run over the rows of `input` in the given order, writing the state after
    /// each row at `offset` of the same row of `out`.
    fn run(
        &self,
        input: &[f32],
        width: usize,
        out: &mut [f32],
        offset: usize,
        order: impl Iterator<Item = usize>,
    ) {
        let hidden = self.bias.len() / 4;
        let (mut state, mut cell) = (vec![0.; hidden], vec![0.; hidden]);
        let mut gates = vec![0.; 4 * hidden];
        for t in order {
            gates.copy_from_slice(&self.bias);
            accumulate(&self.from_input, &input[t * width..][..width], &mut gates);
            accumulate(&self.from_state, &state, &mut gates);
            for h in 0..hidden {
                let [i, f, g, o] = [0, 1, 2, 3].map(|k| gates[k * hidden + h]);
                cell[h] = sigmoid(f) * cell[h] + sigmoid(i) * g.tanh();
                state[h] = sigmoid(o) * cell[h].tanh();
            }
            out[t * 2 * hidden + offset..][..hidden].copy_from_slice(&state);
        }
    }
}

impl Member {
    /// Add this network's scores for each note to `scores`.
    pub(super) fn score<const N: usize>(
        &self,
        x: &[[f32; INPUTS]],
        hidden: usize,
        scores: &mut [[f32; N]],
    ) -> Result<(), String> {
        let mut width = INNER;
        let mut rows = filled(x.len() * INNER, 0.)?;
        for (row, x) in rows.chunks_exact_mut(INNER).zip(x) {
            self.inner.apply(x, row);
            row.iter_mut().for_each(|v| *v = v.max(0.));
        }
        for [forward, backward] in &self.layers {
            let mut next = filled(x.len() * 2 * hidden, 0.)?;
            forward.run(&rows, width, &mut next, 0, 0..x.len());
            backward.run(&rows, width, &mut next, hidden, (0..x.len()).rev());
            (rows, width) = (next, 2 * hidden);
        }
        let mut out = [0.; N];
        for (total, row) in scores.iter_mut().zip(rows.chunks_exact(width)) {
            self.output.apply(row, &mut out);
            for (t, o) in total.iter_mut().zip(out) {
                *t += o;
            }
        }
        Ok(())
    }

    /// The weights of one network, from the lines that hold them.
    pub(super) fn decode<'a>(
        lines: &mut impl Iterator<Item = &'a str>,
        sizes: &Sizes,
    ) -> Option<Self> {
        let hidden = sizes.hidden;
        let inner = Dense {
            weights: row(lines, INPUTS * INNER)?,
            bias: row(lines, INNER)?,
        };
        let mut layers = Vec::with_capacity(sizes.layers);
        for layer in 0..sizes.layers {
            let width = if layer == 0 { INNER } else { 2 * hidden };
            let mut lstm = || {
                Some(Lstm {
                    from_input: row(lines, width * 4 * hidden)?,
                    from_state: row(lines, hidden * 4 * hidden)?,
                    bias: row(lines, 4 * hidden)?,
                })
            };
            layers.push([lstm()?, lstm()?]);
        }
        let output = Dense {
            weights: row(lines, 2 * hidden * sizes.outputs)?,
            bias: row(lines, sizes.outputs)?,
        };
        Some(Self {
            inner,
            layers,
            output,
        })
    }
}

/// The next line, as `len` numbers.
fn row<'a>(lines: &mut impl Iterator<Item = &'a str>, len: usize) -> Option<Vec<f32>> {
    let values: Vec<f32> = lines
        .next()?
        .split(' ')
        .map(|v| v.parse().ok())
        .collect::<Option<_>>()?;
    // The bound keeps every sum in the network finite.
    let bounded = values.iter().all(|v| v.abs() <= 1000.);
    (values.len() == len && bounded).then_some(values)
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
        let valid = (1..=MAX_MEMBERS).contains(&members)
            && (1..=MAX_HIDDEN).contains(&hidden)
            && (1..=MAX_LAYERS).contains(&layers);
        valid.then_some(Self {
            members,
            hidden,
            layers,
            outputs,
        })
    }

    /// Bytes and multiply-adds one sequence of `notes` notes needs, at most.
    /// Every buffer is counted as if all were held at once.
    fn needs(&self, notes: usize) -> Option<(usize, u64)> {
        let hidden = self.hidden;
        let widest = INNER.max(2 * hidden);
        let floats = widest.checked_add(2 * hidden)? + INPUTS + self.outputs;
        // ms; pair and before of the chain; marginals; the costs handed on.
        let other = 8 + 2 * 25 * 8 + 5 * 8 + 25 * 2;
        let per_note = floats * 4 + other;
        let memory = per_note.checked_mul(notes)?;
        let mut work = (INPUTS * INNER + 2 * hidden * self.outputs) as u64;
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
    if notes > MAX_NOTES {
        return Err(format!(
            "recurrent model: more than {MAX_NOTES} notes in one hand"
        ));
    }
    match sizes.needs(notes) {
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
struct Chain<'a> {
    pair: Vec<[f64; 25]>,
    notes: &'a [Note],
    triple: &'a [f32],
}

impl Chain<'_> {
    fn triple(&self, t: usize, e: usize, k: usize) -> f64 {
        let step = step(self.notes[t - 2].p, self.notes[t].p);
        self.triple[(step * 5 + e) * 25 + k].into()
    }

    /// Probability of each finger on each note.
    fn marginals(&self) -> Result<Vec<[f64; 5]>, String> {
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
            member.score(&x, self.sizes.hidden, &mut scores)?;
        }
        let members = self.members.len() as f64;
        let mut pair = Vec::new();
        pair.try_reserve_exact(notes.len())
            .map_err(|e| format!("recurrent model: {e}"))?;
        pair.extend((0..notes.len()).map(|t| {
            let score = |i: usize| f64::from(scores[t][i]) / members;
            let link = t.checked_sub(1).map(|i| {
                let (v, n) = (notes[i], notes[t]);
                let row = usize::from(v.on == n.on) * STEPS + step(v.p, n.p);
                let table = &self.pair[(row * 4 + colours(v.p, n.p)) * 25..][..25];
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
        Ok(Chain {
            pair,
            notes,
            triple: &self.triple,
        })
    }

    /// Costs of every note, given the fixed fingers.
    pub(super) fn source(
        &self,
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Source<'static>, String> {
        let marginals = self.chain(notes, pins, clock)?.marginals()?;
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

    /// Lines after the format name: the numbers of networks, hidden units and
    /// layers, the weights of each network, then the tables.
    pub(super) fn decode<'a>(mut lines: impl Iterator<Item = &'a str>) -> Option<Self> {
        let sizes = Sizes::decode(lines.next()?, OUTPUTS)?;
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
            outputs: OUTPUTS,
        }
    }

    /// The loops of `accumulate` before they were swapped.
    fn accumulate_by_input(rows: &[f32], input: &[f32], out: &mut [f32]) {
        for (&x, row) in input.iter().zip(rows.chunks_exact(out.len())) {
            if x != 0. {
                for (o, w) in out.iter_mut().zip(row) {
                    *o += x * w;
                }
            }
        }
    }

    #[test]
    fn accumulate_keeps_every_bit() {
        // A small generator, so that the test needs no crate.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match seed % 16 {
                0 => 0.,
                1 => -0.,
                // Weights may be as large as the model format allows.
                2 => 1000.,
                3 => -1000.,
                4 => f32::MIN_POSITIVE / 3.,
                5 => -f32::MIN_POSITIVE,
                _ => ((seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 7.,
            }
        };
        // 4 * MAX_HIDDEN is the widest product a model may need.
        for width in [
            1,
            5,
            OUTPUTS,
            LANES - 1,
            LANES,
            LANES + 3,
            INNER,
            120,
            512,
            4 * MAX_HIDDEN,
        ] {
            for inputs in [0, 1, 7, INPUTS, 256] {
                // One row more than there are inputs: both versions ignore it.
                let rows: Vec<f32> = (0..(inputs + 1) * width).map(|_| draw()).collect();
                let input: Vec<f32> = (0..inputs).map(|_| draw()).collect();
                let start: Vec<f32> = (0..width).map(|_| draw()).collect();
                let (mut fast, mut slow) = (start.clone(), start);
                accumulate(&rows, &input, &mut fast);
                accumulate_by_input(&rows, &input, &mut slow);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&fast), bits(&slow), "{width} outputs, {inputs} inputs");
            }
        }
    }

    #[test]
    fn usual_model_fits_the_longest_hand() {
        let model = sized(2, 128, 2);
        assert_eq!(check(&model, MAX_NOTES), Ok(()));
        let (memory, work) = model.needs(1).unwrap();
        assert!((2_500..3_500).contains(&memory), "{memory}");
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
