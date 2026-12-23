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
struct Member {
    inner: Dense,
    // Forward and backward direction of each layer.
    layers: Vec<[Lstm; 2]>,
    output: Dense,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recurrent {
    hidden: usize,
    members: Vec<Member>,
    // Means over the members, laid out as in the window network.
    pair: Vec<f32>,
    triple: Vec<f32>,
}

/// `out += rows' * input`, with one row of `rows` per input.
fn accumulate(rows: &[f32], input: &[f32], out: &mut [f32]) {
    for (&x, row) in input.iter().zip(rows.chunks_exact(out.len())) {
        if x != 0. {
            for (o, w) in out.iter_mut().zip(row) {
                *o += x * w;
            }
        }
    }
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
    fn score(&self, x: &[[f32; INPUTS]], hidden: usize, scores: &mut [[f32; OUTPUTS]]) {
        let mut width = INNER;
        let mut rows = vec![0.; x.len() * INNER];
        for (row, x) in rows.chunks_exact_mut(INNER).zip(x) {
            self.inner.apply(x, row);
            row.iter_mut().for_each(|v| *v = v.max(0.));
        }
        for [forward, backward] in &self.layers {
            let mut next = vec![0.; x.len() * 2 * hidden];
            forward.run(&rows, width, &mut next, 0, 0..x.len());
            backward.run(&rows, width, &mut next, hidden, (0..x.len()).rev());
            (rows, width) = (next, 2 * hidden);
        }
        let mut out = [0.; OUTPUTS];
        for (total, row) in scores.iter_mut().zip(rows.chunks_exact(width)) {
            self.output.apply(row, &mut out);
            for (t, o) in total.iter_mut().zip(out) {
                *t += o;
            }
        }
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
    fn marginals(&self) -> Vec<[f64; 5]> {
        let n = self.pair.len();
        // before[t][5 g + f]: all paths up to note t that end in g, f.
        // The first note has no previous finger, so only g = 0 is open there.
        let mut before: Vec<[f64; 25]> = Vec::with_capacity(n);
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
        let mut result = vec![[0.; 5]; n];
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
        result
    }
}

impl Recurrent {
    fn chain<'a>(
        &'a self,
        notes: &'a [Note],
        pins: &[Option<usize>],
        clock: &Clock,
    ) -> Result<Chain<'a>, String> {
        if notes.len() > MAX_NOTES {
            return Err(format!(
                "recurrent model: more than {MAX_NOTES} notes in one hand"
            ));
        }
        let ms = times(notes, clock);
        let x: Vec<_> = (0..notes.len()).map(|t| inputs(notes, &ms, t)).collect();
        let mut scores = vec![[0.; OUTPUTS]; notes.len()];
        for member in &self.members {
            member.score(&x, self.hidden, &mut scores);
        }
        let members = self.members.len() as f64;
        let pair = (0..notes.len())
            .map(|t| {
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
            })
            .collect();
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
        let pair = self
            .chain(notes, pins, clock)?
            .marginals()
            .iter()
            .map(|row| {
                let units = row.map(|p| (DOUBT * (1. - p)).round() as i64);
                std::array::from_fn(|k| units[k % 5].clamp(0, MAX_COST) as i16)
            })
            .collect();
        Ok(Source::Network {
            pair,
            triple: &NO_TRIPLE,
        })
    }

    /// Lines after the format name: the numbers of networks, hidden units and
    /// layers, the weights of each network, then the tables.
    pub(super) fn decode<'a>(mut lines: impl Iterator<Item = &'a str>) -> Option<Self> {
        let sizes: Vec<usize> = lines
            .next()?
            .split(' ')
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        let &[count, hidden, depth] = sizes.as_slice() else {
            return None;
        };
        if !(1..=MAX_MEMBERS).contains(&count)
            || !(1..=MAX_HIDDEN).contains(&hidden)
            || !(1..=MAX_LAYERS).contains(&depth)
        {
            return None;
        }
        let mut row = |len: usize| -> Option<Vec<f32>> {
            let values: Vec<f32> = lines
                .next()?
                .split(' ')
                .map(|v| v.parse().ok())
                .collect::<Option<_>>()?;
            // The bound keeps every sum in the network finite.
            let bounded = values.iter().all(|v| v.abs() <= 1000.);
            (values.len() == len && bounded).then_some(values)
        };
        let mut members = Vec::with_capacity(count);
        for _ in 0..count {
            let inner = Dense {
                weights: row(INPUTS * INNER)?,
                bias: row(INNER)?,
            };
            let mut layers = Vec::with_capacity(depth);
            for layer in 0..depth {
                let width = if layer == 0 { INNER } else { 2 * hidden };
                let mut lstm = || {
                    Some(Lstm {
                        from_input: row(width * 4 * hidden)?,
                        from_state: row(hidden * 4 * hidden)?,
                        bias: row(4 * hidden)?,
                    })
                };
                layers.push([lstm()?, lstm()?]);
            }
            let output = Dense {
                weights: row(2 * hidden * OUTPUTS)?,
                bias: row(OUTPUTS)?,
            };
            members.push(Member {
                inner,
                layers,
                output,
            });
        }
        let model = Self {
            hidden,
            members,
            pair: row(PAIR)?,
            triple: row(TRIPLE)?,
        };
        lines.next().is_none().then_some(model)
    }
}
