//! Learned costs from a small network that reads the notes around each note.
//!
//! For every note the network sees its `REACH` neighbours on each side and
//! gives a cost to each pair (previous finger, finger). Two tables add costs
//! that depend only on the interval to the last note and to the one before it.
//! The network is evaluated once per note, before the search.
use super::history::{colours, step, Source, MAX_COST, STEPS, UNITS};
use super::Clock;
use crate::Note;

pub(super) const FORMAT: &str = "BEM-1-window-v1";
const REACH: isize = 4;
// One hot distances for the two nearest notes on each side.
const EXACT: [i32; 8] = [0, 1, 2, 3, 4, 5, 7, 12];
pub(super) const INPUTS: usize = 2 + 8 * 2 * REACH as usize + 4 * EXACT.len();
const WIDE: usize = 96;
const NARROW: usize = 48;
// Five finger scores, then 25 scores for (previous finger, finger).
pub(super) const OUTPUTS: usize = 30;
/// Far above real scores; bounds the memory used per hand.
const MAX_NOTES: usize = 1_000_000;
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
    // [step from the note before last][three fingers], already in cost units.
    triple: Vec<i16>,
}

const SHAPES: [(usize, usize); 3] = [(INPUTS, WIDE), (WIDE, NARROW), (NARROW, OUTPUTS)];
pub(super) const PAIR: usize = 2 * STEPS * 4 * 25;
pub(super) const TRIPLE: usize = STEPS * 125;

fn black(p: i32) -> bool {
    matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10)
}

pub(super) fn inputs(notes: &[Note], ms: &[i64], t: usize) -> [f32; INPUTS] {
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

/// Onset of each note in ms. Separate attacks are at least 1 ms apart.
/// A failed allocation is reported as an error.
pub(super) fn times(notes: &[Note], clock: &Clock) -> Result<Vec<i64>, String> {
    let mut ms = Vec::new();
    ms.try_reserve_exact(notes.len())
        .map_err(|e| format!("network model: {e}"))?;
    let mut now = 0;
    let mut last = notes.first().map_or(0, |n| n.on);
    for n in notes {
        if n.on != last {
            now += clock.ms(last, n.on);
            last = n.on;
        }
        ms.push(now);
    }
    Ok(ms)
}

/// Table units, rounded and bounded like the statistics' costs.
fn cost(score: f32) -> i16 {
    let units = (-f64::from(score) * UNITS).round() as i64;
    units.clamp(-MAX_COST, MAX_COST) as i16
}

impl Window {
    /// Costs of every note. Uses 58 bytes per note, for at most `MAX_NOTES`
    /// notes, and reports a failed allocation as an error.
    pub(super) fn source(&self, notes: &[Note], clock: &Clock) -> Result<Source<'_>, String> {
        if notes.len() > MAX_NOTES {
            return Err(format!(
                "network model: more than {MAX_NOTES} notes in one hand"
            ));
        }
        let ms = times(notes, clock)?;
        let mut pair = Vec::new();
        pair.try_reserve_exact(notes.len())
            .map_err(|e| format!("network model: {e}"))?;
        let (mut wide, mut narrow, mut out) = ([0.; WIDE], [0.; NARROW], [0.; OUTPUTS]);
        for (t, n) in notes.iter().enumerate() {
            self.layers[0].apply(&inputs(notes, &ms, t), &mut wide);
            wide.iter_mut().for_each(|v| *v = v.max(0.));
            self.layers[1].apply(&wide, &mut narrow);
            narrow.iter_mut().for_each(|v| *v = v.max(0.));
            self.layers[2].apply(&narrow, &mut out);
            pair.push(match t.checked_sub(1).map(|i| notes[i]) {
                None => std::array::from_fn(|k| cost(out[k % 5])),
                Some(v) => {
                    let row = usize::from(v.on == n.on) * STEPS + step(v.p, n.p);
                    let table = &self.pair[(row * 4 + colours(v.p, n.p)) * 25..][..25];
                    std::array::from_fn(|k| cost(out[k % 5] + out[5 + k] + table[k]))
                }
            });
        }
        Ok(Source::Network {
            pair,
            triple: &self.triple,
        })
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
            triple: row(TRIPLE)?.into_iter().map(cost).collect(),
        };
        lines.next().is_none().then_some(model)
    }
}

#[cfg(test)]
mod tests {
    use super::super::history::{Learned, Potentials};
    use super::super::{solve_history, DEFAULT};
    use super::*;

    fn draws(mut seed: u32) -> impl FnMut(u32) -> i32 {
        move |n| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 12) % n) as i32
        }
    }

    // Every parameter is a multiple of `unit` up to 8 units either way.
    fn model(seed: u32, unit: f64) -> Learned {
        let mut draw = draws(seed);
        let sizes = SHAPES.iter().flat_map(|&(a, b)| [a * b, b]);
        let rows = sizes.chain([PAIR, TRIPLE]).map(|n| {
            let row: Vec<_> = (0..n)
                .map(|_| (f64::from(draw(17) - 8) * unit).to_string())
                .collect();
            row.join(" ")
        });
        let text: Vec<_> = std::iter::once(FORMAT.to_string()).chain(rows).collect();
        Learned::decode(&text.join("\n")).unwrap()
    }

    // The quantized objective is minimized exactly, whatever the pins, tempo
    // changes and model scale. 125 accepts parameters up to the limit of 1000.
    #[test]
    fn search_matches_enumeration_of_quantized_costs() {
        let mut clock = Clock::default();
        clock.changes.insert(1, 400.);
        clock.changes.insert(3, 30.);
        let mut draw = draws(3);
        let mut solved = 0;
        for case in 0..120 {
            let model = model(case, [0.02, 0.1, 125.][case as usize % 3]);
            let line = case % 2 == 0;
            let mut notes: Vec<_> = (0..4)
                .map(|i| {
                    let on = if line { i } else { i / 2 };
                    let p = 60 + draw(6) + if line { 0 } else { 6 * (i % 2) };
                    let held = i32::from(!line && draw(3) == 0);
                    Note {
                        p,
                        on,
                        off: on + 1 + held,
                    }
                })
                .collect();
            notes.sort_by_key(|n| (n.on, n.p));
            let pins: Vec<_> = (0..4)
                .map(|_| (draw(4) == 0).then(|| draw(5) as usize))
                .collect();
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
                .map(|p| (p.total_cost, p.path))
                .ok()
            };
            let best = (0..625usize)
                .map(|c| [c / 125, c / 25 % 5, c / 5 % 5, c % 5])
                .filter(|path| {
                    pins.iter()
                        .zip(path)
                        .all(|(p, f)| p.is_none_or(|p| p == *f))
                })
                .filter_map(|path| solve(&path.map(Some)))
                .min();
            assert_eq!(solve(&pins), best, "case {case}");
            solved += usize::from(best.is_some());
        }
        assert!(solved > 60, "{solved}");
    }

    #[test]
    fn too_many_notes_are_refused() {
        let model = model(1, 0.1);
        let note = Note {
            p: 60,
            on: 0,
            off: 1,
        };
        let error = solve_history(
            &vec![note; MAX_NOTES + 1],
            &vec![None; MAX_NOTES + 1],
            &Clock::default(),
            None,
            DEFAULT,
            false,
            Some((&model, &[])),
        );
        assert!(error.err().unwrap().contains("more than"));
    }

    #[test]
    fn extreme_parameters_give_bounded_costs() {
        let model = model(2, 125.);
        let notes: Vec<_> = (0..40)
            .map(|i| Note {
                p: 21 + 87 * (i % 2),
                on: i,
                off: i + 3,
            })
            .collect();
        let clock = Clock::default();
        let costs: Potentials = model.potentials(&notes, &[], &[None; 40], &clock).unwrap();
        for t in 2..notes.len() {
            for k in 0..125 {
                assert!(costs.pair(t, k / 5 % 5, k % 5).abs() <= MAX_COST);
                assert!(costs.triple(t, k / 25, k / 5 % 5, k % 5).abs() <= MAX_COST);
            }
        }
    }
}
