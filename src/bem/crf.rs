//! Exact conditional likelihood over the BEM-1 event lattice.
use super::{choices, Attack, Clock, Features, Note, State, DEFAULT};
use std::collections::{BTreeSet, HashMap};

type Vector = [f64; 9];
pub type Pins = [Vec<Option<usize>>; 2];
pub const MAX_NODES: usize = 1_000_000;
pub const MAX_EDGES: usize = 5_000_000;
const ZERO: f64 = f64::NEG_INFINITY;

fn add(a: f64, b: f64) -> f64 {
    if a == ZERO {
        return b;
    }
    if b == ZERO {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

struct Edge {
    from: usize,
    to: usize,
    phi: Features,
}

struct Graph {
    nodes: usize,
    edges: Vec<Edge>,
}

impl Graph {
    #[cfg(test)]
    fn build(hands: &[Vec<Note>; 2], clock: &Clock, pins: &Pins) -> Result<Self, String> {
        Self::build_limited(hands, clock, pins, MAX_NODES, MAX_EDGES)
    }

    fn build_limited(
        hands: &[Vec<Note>; 2],
        clock: &Clock,
        pins: &Pins,
        max_nodes: usize,
        max_edges: usize,
    ) -> Result<Self, String> {
        if max_nodes == 0 {
            return Err("CRF node resource limit".into());
        }
        let mut g = Graph {
            nodes: 1,
            edges: vec![],
        };
        for (hand, (notes, fixed)) in hands.iter().zip(pins).enumerate() {
            if notes.len() != fixed.len() {
                return Err(format!("annotation length mismatch (hand {})", hand + 1));
            }
            // Both hands are independent. The preceding hand ends at one sink.
            let mut layer = vec![(State::default(), g.nodes - 1)];
            let mut start = 0;
            let mut prev = 0;
            while start < notes.len() {
                let on = notes[start].on;
                let end = start + notes[start..].partition_point(|n| n.on == on);
                let attack = Attack {
                    notes: &notes[start..end],
                    ms: clock.ms(prev, on),
                    next: notes.get(end).map_or(i32::MAX, |n| n.on),
                };
                let candidates = choices(&fixed[start..end]);
                let mut index = HashMap::new();
                let mut next = Vec::new();
                for (state, from) in layer {
                    for &fs in &candidates {
                        if let Some((mut s, phi)) = attack.advance(state, fs) {
                            if end == notes.len() {
                                s = State::default();
                            }
                            if !index.contains_key(&s) && g.nodes >= max_nodes {
                                return Err(format!("CRF node resource limit at tick {on}"));
                            }
                            if g.edges.len() >= max_edges {
                                return Err(format!("CRF edge resource limit at tick {on}"));
                            }
                            let to = *index.entry(s).or_insert_with(|| {
                                let id = g.nodes;
                                g.nodes += 1;
                                next.push((s, id));
                                id
                            });
                            // Parallel edges represent distinct paths, even for equal features.
                            g.edges.push(Edge { from, to, phi });
                        }
                    }
                }
                if next.is_empty() {
                    return Err(format!("no feasible path at tick {on} (hand {})", hand + 1));
                }
                layer = next;
                prev = on;
                start = end;
            }
        }
        Ok(g)
    }

    fn partition(&self, w: Vector) -> (f64, Vector) {
        self.marginals(w, |_, _| {})
    }

    fn marginals(&self, w: Vector, mut visit: impl FnMut(&Edge, f64)) -> (f64, Vector) {
        let mut alpha = vec![ZERO; self.nodes];
        alpha[0] = 0.;
        let mut scores = Vec::with_capacity(self.edges.len());
        for e in &self.edges {
            let score = -e.phi.iter().zip(w).map(|(&x, y)| x as f64 * y).sum::<f64>();
            alpha[e.to] = add(alpha[e.to], alpha[e.from] + score);
            scores.push(score);
        }
        let z = alpha[self.nodes - 1];
        let mut beta = vec![ZERO; self.nodes];
        beta[self.nodes - 1] = 0.;
        let mut mean = [0.; 9];
        for (e, score) in self.edges.iter().zip(scores).rev() {
            let tail = score + beta[e.to];
            beta[e.from] = add(beta[e.from], tail);
            let prob = (alpha[e.from] + tail - z).exp();
            visit(e, prob);
            for (m, x) in mean.iter_mut().zip(e.phi) {
                *m += prob * x as f64;
            }
        }
        (z, mean)
    }
}

pub struct Example {
    all: Graph,
    observed: Graph,
}

impl Example {
    #[cfg(test)]
    pub fn new(
        hands: &[Vec<Note>; 2],
        clock: &Clock,
        refs: BTreeSet<Pins>,
    ) -> Result<Self, String> {
        Self::new_limited(hands, clock, refs, MAX_NODES, MAX_EDGES)
    }

    pub fn size(&self) -> (usize, usize) {
        (
            self.all.nodes + self.observed.nodes,
            self.all.edges.len() + self.observed.edges.len(),
        )
    }

    pub fn new_limited(
        hands: &[Vec<Note>; 2],
        clock: &Clock,
        refs: BTreeSet<Pins>,
        max_nodes: usize,
        max_edges: usize,
    ) -> Result<Self, String> {
        let free = hands.each_ref().map(|ns| vec![None; ns.len()]);
        if refs.is_empty() || refs.contains(&free) {
            return Err("missing annotations".into());
        }
        let all = Graph::build_limited(hands, clock, &free, max_nodes, max_edges)?;
        let nodes = max_nodes - all.nodes;
        let edges_left = max_edges - all.edges.len();
        let observed = if refs.len() == 1 {
            Graph::build_limited(hands, clock, refs.first().unwrap(), nodes, edges_left)?
        } else {
            // Whole-piece alternatives, never a Cartesian product of hand labels.
            if nodes < 2 || refs.len() > edges_left {
                return Err("CRF observed graph resource limit".into());
            }
            let mut edges = vec![];
            for (i, pins) in refs.iter().enumerate() {
                if pins.iter().flatten().any(Option::is_none) {
                    return Err("multiple references must all be complete".into());
                }
                let mut phi = [0; 9];
                for (hand_idx, (notes, fixed)) in hands.iter().zip(pins).enumerate() {
                    let plan = super::solve_diagnostic(notes, fixed, clock, None, DEFAULT)
                        .map_err(|e| {
                            format!(
                                "infeasible full reference {} (hand {}): {}",
                                i + 1,
                                hand_idx + 1,
                                e
                            )
                        })?;
                    for (v, x) in phi.iter_mut().zip(plan.features) {
                        *v += x;
                    }
                }
                edges.push(Edge {
                    from: 0,
                    to: 1,
                    phi,
                });
            }
            Graph { nodes: 2, edges }
        };
        Ok(Self { all, observed })
    }
}

// Mean negative log likelihood plus lambda/2 times squared norm.
fn objective(data: &[Example], w: Vector) -> (f64, Vector) {
    let lambda = 0.01;
    let mut loss = lambda * 0.5 * w.iter().map(|x| x * x).sum::<f64>();
    let mut grad = w.map(|v| lambda * v);
    for example in data {
        let (z, a) = example.all.partition(w);
        let (numerator, b) = example.observed.partition(w);
        loss += (z - numerator) / data.len() as f64;
        for i in 0..9 {
            grad[i] += (b[i] - a[i]) / data.len() as f64;
        }
    }
    (loss, grad)
}

pub fn train(data: &[Example]) -> Result<Features, String> {
    if data.is_empty() {
        return Err("no training pieces".into());
    }
    let mut w = DEFAULT.map(|v| v as f64 / 10.);
    let mut current = objective(data, w);
    let initial = current.0;
    let mut iterations = 0;
    let mut reason = "iteration_limit";
    for _ in 0..30 {
        let mut step = 1.;
        let mut improved = false;
        for _ in 0..24 {
            let candidate = std::array::from_fn(|i| (w[i] - step * current.1[i]).clamp(0., 10.));
            let next = objective(data, candidate);
            if next.0 < current.0 {
                w = candidate;
                current = next;
                iterations += 1;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            reason = "no_improving_step";
            break;
        }
    }
    let export = w.map(|v| (100. * v).round() as i64);
    if !current.0.is_finite() || export == [0; 9] {
        return Err("invalid or zero CRF export".into());
    }
    let quantized = objective(data, export.map(|v| v as f64 / 100.)).0;
    let (nodes, edges) = data
        .iter()
        .map(Example::size)
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    eprintln!("CRF {{\"iterations\":{iterations},\"stop\":\"{reason}\",\"initial_objective\":{initial},\"objective\":{},\"quantized_objective\":{quantized},\"nodes\":{nodes},\"edges\":{edges}}}", current.0);
    Ok(export)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    }

    #[test]
    fn exhaustive_paths_and_expected_features() {
        // Enumerate raw assignments without merging or using the graph builder.
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        for tuples in [
            [(60, 0, 1), (61, 1, 2), (63, 2, 3), (65, 3, 4)],
            [(60, 0, 3), (64, 0, 1), (67, 1, 2), (69, 3, 4)],
        ] {
            let notes = tuples.map(|(p, on, off)| Note { p, on, off }).to_vec();
            for pin in [None, Some(0)] {
                let fixed = [vec![pin, None, None, None], vec![]];
                let graph = Graph::build(&[notes.clone(), vec![]], &clock, &fixed).unwrap();
                let mut paths = vec![];
                for mut code in 0..625 {
                    let path: [usize; 4] = std::array::from_fn(|_| {
                        let f = code % 5;
                        code /= 5;
                        f
                    });
                    if !super::super::valid(&notes, &fixed[0], &path) {
                        continue;
                    }
                    let mut state = State::default();
                    let mut features = [0; 9];
                    let (mut start, mut prev) = (0, 0);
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
                        let (s, a) = attack.advance(state, fs).unwrap();
                        for (v, x) in features.iter_mut().zip(a) {
                            *v += x;
                        }
                        state = s;
                        start = end;
                        prev = on;
                    }
                    paths.push(features);
                }
                for w in [[0.; 9], [0.02; 9], [1000.; 9], [-1000.; 9]] {
                    let values: Vec<_> = paths
                        .iter()
                        .map(|a| -a.iter().zip(w).map(|(&v, x)| v as f64 * x).sum::<f64>())
                        .collect();
                    let peak = values.iter().copied().fold(ZERO, f64::max);
                    let masses: Vec<_> = values.iter().map(|v| (v - peak).exp()).collect();
                    let sum = masses.iter().sum::<f64>();
                    let (z, mean) = graph.partition(w);
                    close(z, peak + sum.ln());
                    for (i, m) in mean.into_iter().enumerate() {
                        close(
                            m,
                            paths
                                .iter()
                                .zip(&masses)
                                .map(|(a, p)| a[i] as f64 * p)
                                .sum::<f64>()
                                / sum,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn first_attack_marginals_on_black_key() {
        let notes = [
            vec![
                Note {
                    p: 61,
                    on: 0,
                    off: 1,
                },
                Note {
                    p: 62,
                    on: 1,
                    off: 2,
                },
            ],
            vec![],
        ];
        let graph = Graph::build(&notes, &Clock::default(), &[vec![None; 2], vec![]]).unwrap();
        let mut w = [0.; 9];
        w[4] = 2.;
        let mut first = vec![];
        graph.marginals(w, |edge, p| {
            if edge.from == 0 {
                first.push(p)
            }
        });
        first.reverse();
        let mut mass = [0.; 5];
        for (a, value) in mass.iter_mut().enumerate() {
            for _ in 0..5 {
                *value += if a == 0 || a == 4 {
                    (-2.0f64).exp()
                } else {
                    1.
                };
            }
        }
        assert_eq!(first.len(), 5);
        for (actual, expected) in first.iter().zip(mass) {
            close(*actual, expected / mass.iter().sum::<f64>());
        }
    }

    #[test]
    fn whole_piece_references_and_gradient() {
        let hands = [
            vec![Note {
                p: 61,
                on: 0,
                off: 1,
            }],
            vec![Note {
                p: 63,
                on: 0,
                off: 1,
            }],
        ];
        let make = |refs| Example::new(&hands, &Clock::default(), refs);
        let a = [vec![Some(0)], vec![Some(0)]];
        let b = [vec![Some(1)], vec![Some(1)]];
        let partial = [vec![Some(1)], vec![None]];
        let full = make(BTreeSet::from([a.clone(), a.clone(), b])).unwrap();
        close(full.all.partition([0.; 9]).0, 25f64.ln());
        close(full.observed.partition([0.; 9]).0, 2f64.ln());
        let part = make(BTreeSet::from([partial.clone()])).unwrap();
        close(part.observed.partition([0.; 9]).0, 5f64.ln());
        assert!(make(BTreeSet::from([partial, a])).is_err());
        assert!(make(BTreeSet::new()).is_err());
        let data = [full, part];
        let w = [0.3; 9];
        let (_, grad) = objective(&data, w);
        for i in 0..9 {
            let mut x = w;
            x[i] += 1e-5;
            let plus = objective(&data, x).0;
            x[i] -= 2e-5;
            close(grad[i], (plus - objective(&data, x).0) / 2e-5);
        }
        let fitted = train(&data).unwrap();
        assert_eq!(fitted, train(&data).unwrap());
        assert!(
            objective(&data, fitted.map(|x| x as f64 / 100.)).0
                < objective(&data, DEFAULT.map(|x| x as f64 / 10.)).0
        );
    }

    #[test]
    fn combined_graph_budget() {
        let hands = [
            vec![Note {
                p: 60,
                on: 0,
                off: 1,
            }],
            vec![Note {
                p: 64,
                on: 0,
                off: 1,
            }],
        ];
        let refs = BTreeSet::from([
            [vec![Some(0)], vec![Some(0)]],
            [vec![Some(1)], vec![Some(1)]],
        ]);
        let clock = Clock::default();
        assert!(Example::new_limited(&hands, &clock, refs.clone(), 4, 12).is_err());
        assert!(Example::new_limited(&hands, &clock, refs.clone(), 5, 11).is_err());
        assert_eq!(
            Example::new_limited(&hands, &clock, refs, 5, 12)
                .unwrap()
                .size(),
            (5, 12)
        );
    }

    #[test]
    fn graph_resource_limits() {
        let hands = [
            vec![Note {
                p: 60,
                on: 0,
                off: 1,
            }],
            vec![],
        ];
        let pins = [vec![None], vec![]];
        let clock = Clock::default();
        assert!(Graph::build_limited(&hands, &clock, &pins, 1, 5)
            .err()
            .unwrap()
            .contains("node resource limit"));
        assert!(Graph::build_limited(&hands, &clock, &pins, 2, 4)
            .err()
            .unwrap()
            .contains("edge resource limit"));
        let g = Graph::build_limited(&hands, &clock, &pins, 2, 5).unwrap();
        close(g.partition([0.; 9]).0, 5f64.ln());
    }

    #[test]
    fn impossible_or_unlabelled_is_an_error() {
        let hands = [
            vec![
                Note {
                    p: 60,
                    on: 0,
                    off: 2,
                },
                Note {
                    p: 64,
                    on: 1,
                    off: 2,
                },
            ],
            vec![],
        ];
        for pins in [vec![None, None], vec![Some(0), Some(0)]] {
            assert!(
                Example::new(&hands, &Clock::default(), BTreeSet::from([[pins, vec![]]])).is_err()
            );
        }
    }
}
