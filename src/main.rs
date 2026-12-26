#[cfg(test)]
mod allocations;
mod bem;
#[cfg(test)]
mod legacy;
mod score;
use std::{collections::HashMap, time::Instant};
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Note {
    p: i32,
    on: i32,
    off: i32,
}
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Key {
    held: [Option<(i32, i32)>; 5],
    last: Option<(i32, i32, usize)>,
}
#[derive(Clone, Copy)]
struct Node {
    key: Key,
    cost: i64,
    parent: usize,
    rank: usize,
}
#[derive(Debug)]
struct Solution {
    cost: i64,
    path: Vec<usize>,
    peak: usize,
    merged: usize,
}
fn initial() -> Key {
    Key {
        held: [None; 5],
        last: None,
    }
}
fn x(p: i32) -> i32 {
    let offsets = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12];
    14 * p.div_euclid(12) + offsets[p.rem_euclid(12) as usize]
}
fn step(mut k: Key, n: Note, f: usize, music: bool) -> Option<(Key, i64)> {
    for h in &mut k.held {
        if h.is_some_and(|v| v.1 <= n.on) {
            *h = None;
        }
    }
    if k.held[f].is_some() {
        return None;
    }
    for (j, h) in k.held.iter().enumerate() {
        if let Some(v) = h {
            let d = x(n.p) - x(v.0);
            let df = f as i32 - j as i32;
            if d == 0 || d.signum() != df.signum() || d.abs() > 4 + 3 * df.abs() {
                return None;
            }
        }
    }
    let mut c = 0;
    if let Some((pitch, on, j)) = k.last {
        let d = x(n.p) - x(pitch);
        let df = f as i32 - j as i32;
        let dt = n.on - on;
        if !music && dt > 0 && d.abs() > 4 + dt / 8 {
            return None;
        }
        c = i64::from(
            (d - 2 * df).abs()
                + if d != 0 && df == 0 { 5 } else { 0 }
                + if d * df < 0 {
                    if f == 0 || j == 0 {
                        2
                    } else {
                        9
                    }
                } else {
                    0
                },
        );
    }
    // Discourage thumb and little finger on black keys.
    if music && matches!(f, 0 | 4) && matches!(n.p % 12, 1 | 3 | 6 | 8 | 10) {
        c += 2;
    }
    k.held[f] = Some((n.p, n.off));
    k.last = Some((n.p, n.on, f));
    Some((k, c))
}
// Canonicalize against the NEXT onset, so expired holds cannot distinguish states.
fn solve(ns: &[Note], width: Option<usize>) -> Option<Solution> {
    search(ns, width, None)
}
fn search(ns: &[Note], width: Option<usize>, fixed: Option<&[Option<usize>]>) -> Option<Solution> {
    assert!(width != Some(0));
    let mut parents = Vec::new();
    let mut fingers = Vec::new();
    let mut layer = vec![Node {
        key: initial(),
        cost: 0,
        parent: usize::MAX,
        rank: 0,
    }];
    let (mut peak, mut merged) = (1, 0);
    let mut map: HashMap<Key, (i64, usize, usize, usize)> = HashMap::new();
    let mut next = Vec::new();
    for (i, &n) in ns.iter().enumerate() {
        for s in &layer {
            for f in 0..5 {
                if fixed.and_then(|pins| pins[i]).is_some_and(|pin| pin != f) {
                    continue;
                }
                if let Some((mut k, c)) = step(s.key, n, f, fixed.is_some()) {
                    if let Some(next) = ns.get(i + 1) {
                        for h in &mut k.held {
                            if h.is_some_and(|v| v.1 <= next.on) {
                                *h = None;
                            }
                        }
                    } else {
                        k = initial();
                    }
                    let v = (s.cost + c, s.rank, f, s.parent);
                    match map.entry(k) {
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(v);
                        }
                        std::collections::hash_map::Entry::Occupied(mut e) => {
                            merged += 1;
                            if v < *e.get() {
                                e.insert(v);
                            }
                        }
                    }
                }
            }
        }
        next.extend(map.drain());
        if next.is_empty() {
            return None;
        }
        // Rank represents lexicographic order of the complete prefix without copying it.
        if let Some(b) = width {
            if next.len() > b {
                next.select_nth_unstable_by_key(b, |(_, v)| *v);
                next.truncate(b);
            }
        }
        next.sort_unstable_by_key(|(_, v)| (v.1, v.2));
        layer.clear();
        layer.extend(
            next.drain(..)
                .enumerate()
                .map(|(rank, (key, (cost, _, f, parent)))| {
                    let id = parents.len();
                    parents.push(parent);
                    fingers.push(f as u8);
                    Node {
                        key,
                        cost,
                        parent: id,
                        rank,
                    }
                }),
        );
        peak = peak.max(layer.len());
    }
    let best = layer.iter().min_by_key(|s| (s.cost, s.rank))?;
    let mut path = Vec::with_capacity(ns.len());
    let mut id = best.parent;
    while id != usize::MAX {
        path.push(usize::from(fingers[id]));
        id = parents[id];
    }
    path.reverse();
    Some(Solution {
        cost: best.cost,
        path,
        peak,
        merged,
    })
}
// Independent pairwise checks over active intervals; also recompute the objective.
fn verify_cost(ns: &[Note], p: &[usize]) -> Option<i64> {
    check(ns, p, false)
}
fn check(ns: &[Note], p: &[usize], music: bool) -> Option<i64> {
    if ns.len() != p.len() || p.iter().any(|&f| f >= 5) {
        return None;
    }
    let mut active: Vec<usize> = Vec::new();
    let mut cost = 0i64;
    for i in 0..ns.len() {
        active.retain(|&j| ns[j].off > ns[i].on);
        for &j in &active {
            let d = x(ns[i].p) - x(ns[j].p);
            let df = p[i] as i32 - p[j] as i32;
            if df == 0 || d == 0 || d * df <= 0 || d.abs() > 4 + 3 * df.abs() {
                return None;
            }
        }
        if i > 0 {
            let dt = ns[i].on - ns[i - 1].on;
            let d = x(ns[i].p) - x(ns[i - 1].p);
            let df = p[i] as i32 - p[i - 1] as i32;
            if !music && dt > 0 && d.abs() > 4 + dt / 8 {
                return None;
            }
            cost += i64::from((d - 2 * df).abs());
            if d != 0 && df == 0 {
                cost += 5;
            }
            if d * df < 0 {
                cost += if p[i] == 0 || p[i - 1] == 0 { 2 } else { 9 };
            }
        }
        if music && (p[i] == 0 || p[i] == 4) && [1, 3, 6, 8, 10].contains(&(ns[i].p % 12)) {
            cost += 2;
        }
        active.push(i);
    }
    Some(cost)
}
fn synth(kind: usize, n: usize) -> Vec<Note> {
    let patterns: [&[i32]; 6] = [
        &[60, 62, 64, 65, 67, 69, 71, 72],
        &[60, 64, 67, 72, 67, 64],
        &[60, 61, 62, 63, 64, 65],
        &[60, 60, 62, 62],
        &[60, 64, 67],
        &[60, 72, 60, 67],
    ];
    (0..n)
        .map(|i| {
            let p = patterns[kind];
            let on = if kind == 4 { (i / 3) * 240 } else { i * 120 };
            Note {
                p: p[i % p.len()],
                on: on as i32,
                off: on as i32
                    + if kind == 4 {
                        200
                    } else if kind == 1 {
                        180
                    } else {
                        100
                    },
            }
        })
        .collect()
}
fn main() {
    if let Err(e) = score::run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}
fn benchmark() {
    println!("kind,n,width,cost,oracle_cost,valid,median_us,peak_states,merged");
    for kind in 0..6 {
        for n in [7, 100, 1000, 10000] {
            let ns = synth(kind, n);
            let exact = solve(&ns, None).map(|s| s.cost);
            for w in [Some(1), Some(8), Some(32), Some(64), None] {
                let mut times = vec![];
                let mut result = None;
                for _ in 0..5 {
                    let start = Instant::now();
                    result = solve(&ns, w);
                    times.push(start.elapsed().as_micros());
                }
                times.sort();
                println!(
                    "{kind},{n},{},{},{},{},{},{},{}",
                    w.map_or("exact".to_string(), |v| v.to_string()),
                    result.as_ref().map_or(-1, |s| s.cost),
                    exact.unwrap_or(-1),
                    result
                        .as_ref()
                        .is_some_and(|s| verify_cost(&ns, &s.path) == Some(s.cost)),
                    times[2],
                    result.as_ref().map_or(0, |s| s.peak),
                    result.as_ref().map_or(0, |s| s.merged)
                );
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    // Frozen v0.1 reference; independent of new state representation.
    #[test]
    fn exact_small() {
        for k in 0..6 {
            for n in 0..=7 {
                let ns = synth(k, n);
                let a = solve(&ns, None).unwrap();
                assert!(verify_cost(&ns, &a.path) == Some(a.cost));
                assert_eq!(Some(a.cost), crate::legacy::reference(k, n));
            }
        }
    }
    #[test]
    fn impossible() {
        let ns: Vec<_> = (0..6)
            .map(|i| Note {
                p: 60 + i,
                on: 0,
                off: 100,
            })
            .collect();
        assert!(solve(&ns, None).is_none());
    }
    #[test]
    fn long() {
        for k in 0..6 {
            let ns = synth(k, 1000);
            let a = solve(&ns, None).unwrap();
            assert!(verify_cost(&ns, &a.path) == Some(a.cost));
        }
    }
    #[test]
    fn beam_bound() {
        for k in 0..6 {
            let ns = synth(k, 100);
            let a = solve(&ns, None).unwrap();
            for w in [1, 8, 32, 64] {
                if let Some(b) = solve(&ns, Some(w)) {
                    assert!(verify_cost(&ns, &b.path) == Some(b.cost));
                    assert!(b.cost >= a.cost);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod browser;
