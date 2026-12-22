use super::{search, Note};
use std::{collections::HashMap, time::Instant};
#[derive(Clone, Copy, Hash, Eq, PartialEq, Debug)]
struct State {
    held: [Option<Note>; 5],
    pose: Option<i32>,
    older: Option<i32>,
    last: Option<(Note, usize)>,
}
#[derive(Clone)]
struct Node {
    s: State,
    cost: i64,
    trace: usize,
}
const REST: [i32; 5] = [0, 2, 4, 6, 8];
// Experimental half-white-key units; not calibrated anatomical limits.
const MAX: [[i32; 5]; 5] = [
    [0, 10, 12, 14, 16],
    [10, 0, 5, 8, 11],
    [12, 5, 0, 4, 8],
    [14, 8, 4, 0, 5],
    [16, 11, 8, 5, 0],
];
fn black(p: i32) -> bool {
    matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10)
}
fn x(p: i32) -> i32 {
    super::x(p)
}
fn span(a: Note, f: usize, b: Note, g: usize) -> Option<i64> {
    let d = x(b.p) - x(a.p);
    let df = g as i32 - f as i32;
    if df == 0 || d * df <= 0 || d.abs() > MAX[f][g] {
        return None;
    }
    let dev = (d - (REST[g] - REST[f])).abs();
    Some(i64::from(
        (dev - 1).max(0).pow(2) + 2 * (dev - 3).max(0).pow(2),
    ))
}
fn candidates(k: usize) -> Vec<Vec<usize>> {
    fn rec(k: usize, v: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if v.len() == k {
            out.push(v.clone());
            return;
        }
        for f in 0..5 {
            if !v.contains(&f) {
                v.push(f);
                rec(k, v, out);
                v.pop();
            }
        }
    }
    let mut out = vec![];
    rec(k, &mut vec![], &mut out);
    out
}
fn advance(mut s: State, notes: &[Note], fs: &[usize]) -> Option<(State, i64)> {
    let on = notes[0].on;
    for h in &mut s.held {
        if h.is_some_and(|n| n.off <= on) {
            *h = None
        }
    }
    let mut c = 0i64;
    if notes.len() == 1 {
        if let Some((prev, g)) = s.last {
            let d = x(notes[0].p) - x(prev.p);
            let f = fs[0];
            if d != 0 && f == g {
                c += 30;
            }
            if d * (f as i32 - g as i32) < 0 {
                c += if f == 0 || g == 0 { 4 } else { 35 };
            }
        }
    }
    s.last = if notes.len() == 1 {
        Some((notes[0], fs[0]))
    } else {
        None
    };
    for (&n, &f) in notes.iter().zip(fs) {
        if s.held[f].is_some() {
            return None;
        }
        for (g, h) in s.held.iter().enumerate() {
            if let Some(b) = h {
                c += span(*b, g, n, f)?
            }
        }
        if black(n.p) && matches!(f, 0 | 4) {
            c += 3
        }
        s.held[f] = Some(n);
    }
    let mut sum = 0;
    let mut count = 0;
    for (f, h) in s.held.iter().enumerate() {
        if let Some(n) = h {
            sum += x(n.p) - REST[f];
            count += 1
        }
    }
    let pose = sum * 6 / count;
    if let Some(p) = s.pose {
        c += i64::from((pose - p).abs() / 3);
        if let Some(o) = s.older {
            c += i64::from((pose - 2 * p + o).abs() / 12);
        }
    }
    s.older = s.pose;
    s.pose = Some(pose);
    Some((s, c))
}
fn solve(ns: &[Note], fixed: &[Option<usize>], width: Option<usize>) -> Option<(i64, Vec<usize>)> {
    if ns.len() != fixed.len()
        || width == Some(0)
        || ns.iter().any(|n| n.off <= n.on)
        || ns.windows(2).any(|w| w[0].on > w[1].on)
    {
        return None;
    }
    let mut layer = vec![Node {
        s: State {
            held: [None; 5],
            pose: None,
            older: None,
            last: None,
        },
        cost: 0,
        trace: usize::MAX,
    }];
    let mut arena: Vec<(usize, Vec<usize>)> = vec![];
    let mut i = 0;
    while i < ns.len() {
        let mut j = i + 1;
        while j < ns.len() && ns[j].on == ns[i].on {
            j += 1
        }
        if j - i > 5 {
            return None;
        }
        let choices = candidates(j - i);
        let mut map: HashMap<State, (i64, usize, usize)> = HashMap::new();
        for (a, node) in layer.iter().enumerate() {
            for (b, fs) in choices.iter().enumerate() {
                if fixed[i..j]
                    .iter()
                    .zip(fs)
                    .any(|(p, f)| p.is_some_and(|v| v != *f))
                {
                    continue;
                }
                if let Some((mut s, c)) = advance(node.s, &ns[i..j], fs) {
                    if j < ns.len() {
                        for h in &mut s.held {
                            if h.is_some_and(|n| n.off <= ns[j].on) {
                                *h = None
                            }
                        }
                    }
                    let v = (node.cost + c, a, b);
                    map.entry(s)
                        .and_modify(|old| {
                            if v < *old {
                                *old = v
                            }
                        })
                        .or_insert(v);
                }
            }
        }
        let mut next: Vec<_> = map.into_iter().collect();
        next.sort_unstable_by_key(|(_, v)| *v);
        if let Some(w) = width {
            next.truncate(w)
        }
        if next.is_empty() {
            return None;
        }
        layer = next
            .into_iter()
            .map(|(s, (cost, a, b))| {
                let trace = arena.len();
                arena.push((layer[a].trace, choices[b].clone()));
                Node { s, cost, trace }
            })
            .collect();
        i = j;
    }
    let best = layer.first()?;
    let mut path = vec![];
    let mut t = best.trace;
    while t != usize::MAX {
        let (parent, fs) = &arena[t];
        path.extend(fs.iter().rev().copied());
        t = *parent
    }
    path.reverse();
    Some((best.cost, path))
}
fn feasible(ns: &[Note], fs: &[usize]) -> bool {
    if ns.len() != fs.len() || fs.iter().any(|&f| f >= 5) {
        return false;
    }
    for i in 0..ns.len() {
        for j in (0..i).rev() {
            if ns[j].off > ns[i].on {
                let d = x(ns[i].p) - x(ns[j].p);
                let a = fs[i];
                let b = fs[j];
                if a == b || d * (a as i32 - b as i32) <= 0 || d.abs() > MAX[a][b] {
                    return false;
                }
            }
        }
    }
    true
}
fn fixture(p: &[i32], n: usize) -> Vec<Note> {
    (0..n)
        .map(|i| Note {
            p: p[i % p.len()],
            on: i as i32 * 120,
            off: i as i32 * 120 + 100,
        })
        .collect()
}
pub(super) fn benchmark() {
    println!("case,n,model,median_us,match_pct,feasible");
    let cases: [(&str, &[i32], &[usize]); 3] = [
        (
            "C_scale",
            &[60, 62, 64, 65, 67, 69, 71, 72],
            &[0, 1, 2, 0, 1, 2, 3, 4],
        ),
        ("C_arpeggio", &[60, 64, 67, 72], &[0, 1, 2, 4]),
        (
            "five_finger",
            &[60, 62, 64, 65, 67, 65, 64, 62],
            &[0, 1, 2, 3, 4, 3, 2, 1],
        ),
    ];
    for (name, p, reference) in cases {
        for n in [p.len(), 100, 1000, 10000] {
            let ns = fixture(p, n);
            let pins = vec![None; n];
            for model in ["legacy", "bem1"] {
                let mut times = vec![];
                let mut path = None;
                for _ in 0..5 {
                    let t = Instant::now();
                    path = if model == "legacy" {
                        search(&ns, None, Some(&pins)).map(|s| s.path)
                    } else {
                        solve(&ns, &pins, None).map(|s| s.1)
                    };
                    times.push(t.elapsed().as_micros());
                }
                times.sort();
                let rate = path.as_ref().map_or(0., |fs| {
                    100. * fs
                        .iter()
                        .enumerate()
                        .filter(|(i, f)| **f == reference[*i % reference.len()])
                        .count() as f64
                        / n as f64
                });
                println!(
                    "{name},{n},{model},{},{rate:.2},{}",
                    times[2],
                    path.as_ref().is_some_and(|fs| feasible(&ns, fs))
                );
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chord_order() {
        let ns = [
            Note {
                p: 60,
                on: 0,
                off: 100,
            },
            Note {
                p: 64,
                on: 0,
                off: 100,
            },
            Note {
                p: 67,
                on: 0,
                off: 100,
            },
        ];
        let a = solve(&ns, &[None; 3], None).unwrap();
        let b = solve(&[ns[2], ns[0], ns[1]], &[None; 3], None).unwrap();
        assert_eq!(a.0, b.0);
        assert!(feasible(&ns, &a.1));
    }
    #[test]
    fn fixed_and_impossible() {
        let ns = fixture(&[60, 62, 64], 3);
        assert_eq!(solve(&ns, &[Some(2), None, None], None).unwrap().1[0], 2);
        let chord: Vec<_> = (0..6)
            .map(|i| Note {
                p: 60 + i,
                on: 0,
                off: 100,
            })
            .collect();
        assert!(solve(&chord, &[None; 6], None).is_none());
    }
    #[test]
    fn exhaustive() {
        fn oracle(ns: &[Note], s: State) -> Option<i64> {
            if ns.is_empty() {
                return Some(0);
            }
            (0..5)
                .filter_map(|f| advance(s, &ns[..1], &[f]))
                .filter_map(|(s, c)| oracle(&ns[1..], s).map(|v| v + c))
                .min()
        }
        for p in [&[60, 62, 64, 65, 67][..], &[60, 64, 61, 65, 60][..]] {
            let ns = fixture(p, p.len());
            let a = solve(&ns, &vec![None; ns.len()], None).unwrap();
            assert_eq!(
                Some(a.0),
                oracle(
                    &ns,
                    State {
                        held: [None; 5],
                        pose: None,
                        older: None,
                        last: None
                    }
                )
            );
            assert!(feasible(&ns, &a.1));
        }
    }
}
