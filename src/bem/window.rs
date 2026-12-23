//! Learned costs from a small network that reads the notes around each note.
//!
//! For every note the network sees its `REACH` neighbours on each side and
//! gives a cost to each pair (previous finger, finger). Two tables add costs
//! that depend only on the interval to the last note and to the one before it.
//! The network is evaluated once per note, before the search.
use super::history::{colours, step, Potentials, MAX_COST, STEPS, UNITS};
use super::Clock;
use crate::Note;

pub(super) const FORMAT: &str = "BEM-1-window-v1";
const REACH: isize = 4;
// One hot distances for the two nearest notes on each side.
const EXACT: [i32; 8] = [0, 1, 2, 3, 4, 5, 7, 12];
const INPUTS: usize = 2 + 8 * 2 * REACH as usize + 4 * EXACT.len();
const WIDE: usize = 96;
const NARROW: usize = 48;
// Five finger scores, then 25 scores for (previous finger, finger).
const OUTPUTS: usize = 30;
/// Notes closer than this count as one chord when the network looks at them.
const NEAR_MS: i64 = 30;

#[derive(Clone, Debug, PartialEq)]
struct Layer {
    // Row per input, so that zero inputs can be skipped.
    weights: Vec<f32>,
    bias: Vec<f32>,
}
impl Layer {
    fn apply(&self, input: &[f32], out: &mut [f32]) {
        out.copy_from_slice(&self.bias);
        for (&x, row) in input.iter().zip(self.weights.chunks_exact(out.len())) {
            if x != 0. {
                for (o, w) in out.iter_mut().zip(row) {
                    *o += x * w;
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    layers: [Layer; 3],
    // [same attack][step][key colours][previous finger, finger]
    pair: Vec<f32>,
    // [step from the note before last][three fingers]
    triple: Vec<f32>,
}

const SHAPES: [(usize, usize); 3] = [(INPUTS, WIDE), (WIDE, NARROW), (NARROW, OUTPUTS)];
const PAIR: usize = 2 * STEPS * 4 * 25;
const TRIPLE: usize = STEPS * 125;

fn black(p: i32) -> bool {
    matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10)
}

fn inputs(notes: &[Note], ms: &[i64], t: usize) -> [f32; INPUTS] {
    let mut x = [0.; INPUTS];
    let n = notes[t];
    x[0] = f32::from(u8::from(black(n.p)));
    x[1] = (n.p - 62) as f32 / 24.;
    let mut at = 2;
    for k in (-REACH..=REACH).filter(|&k| k != 0) {
        let exact = if k.abs() <= 2 { EXACT.len() } else { 0 };
        if let Some(j) = t.checked_add_signed(k).filter(|&j| j < notes.len()) {
            let v = notes[j];
            let d = v.p - n.p;
            let apart = (ms[j] - ms[t]).abs();
            let overlap = if k < 0 { v.off > n.on } else { n.off > v.on };
            x[at..at + 8].copy_from_slice(&[
                1.,
                d.clamp(-24, 24) as f32 / 12.,
                d.signum() as f32,
                d.abs().min(4) as f32 / 4.,
                f32::from(u8::from(apart < NEAR_MS)),
                f32::from(u8::from(overlap)),
                (apart as f32 / 1000. + 0.03).ln() + 1.5,
                f32::from(u8::from(black(v.p))),
            ]);
            if let Some(i) = EXACT[..exact].iter().position(|&e| e == d.abs()) {
                x[at + 8 + i] = 1.;
            }
        }
        at += 8 + exact;
    }
    x
}

impl Window {
    pub(super) fn potentials(&self, notes: &[Note], clock: &Clock) -> Potentials {
        let mut ms = vec![0; notes.len()];
        for t in 1..notes.len() {
            let (a, b) = (notes[t - 1].on, notes[t].on);
            ms[t] = ms[t - 1] + if a == b { 0 } else { clock.ms(a, b) };
        }
        let cost = |score: f32| (-f64::from(score) * UNITS).round() as i64;
        let bound = |c: i64| c.clamp(-MAX_COST, MAX_COST) as i32;
        let mut result = Potentials::default();
        let (mut wide, mut narrow, mut out) = ([0.; WIDE], [0.; NARROW], [0.; OUTPUTS]);
        for (t, n) in notes.iter().enumerate() {
            self.layers[0].apply(&inputs(notes, &ms, t), &mut wide);
            wide.iter_mut().for_each(|v| *v = v.max(0.));
            self.layers[1].apply(&wide, &mut narrow);
            narrow.iter_mut().for_each(|v| *v = v.max(0.));
            self.layers[2].apply(&narrow, &mut out);
            if t == 0 {
                result.first = std::array::from_fn(|f| bound(cost(out[f])));
            }
            result.pair.push(match t.checked_sub(1).map(|i| notes[i]) {
                None => [0; 25],
                Some(v) => {
                    let row = usize::from(v.on == n.on) * STEPS + step(v.p, n.p);
                    let table = &self.pair[(row * 4 + colours(v.p, n.p)) * 25..][..25];
                    std::array::from_fn(|k| bound(cost(out[k % 5] + out[5 + k] + table[k])))
                }
            });
            result
                .triple
                .push(match t.checked_sub(2).map(|i| notes[i]) {
                    None => [0; 125],
                    Some(v) => {
                        let table = &self.triple[step(v.p, n.p) * 125..][..125];
                        std::array::from_fn(|k| bound(cost(table[k])))
                    }
                });
        }
        result
    }

    /// Lines after the format name: weights and bias of each layer, then the tables.
    pub(super) fn decode<'a>(mut lines: impl Iterator<Item = &'a str>) -> Option<Self> {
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
        let mut layer = |(from, to): (usize, usize)| {
            Some(Layer {
                weights: row(from * to)?,
                bias: row(to)?,
            })
        };
        let model = Self {
            layers: [layer(SHAPES[0])?, layer(SHAPES[1])?, layer(SHAPES[2])?],
            pair: row(PAIR)?,
            triple: row(TRIPLE)?,
        };
        lines.next().is_none().then_some(model)
    }
}
