#[derive(Clone, Copy, Debug)]
struct Note {
    p: i32,
    on: i32,
    off: i32,
}
#[derive(Clone, Debug)]
struct State {
    held: [Option<Note>; 5],
    last: Option<(Note, usize)>,
    cost: i64,
    path: Vec<usize>,
}
fn x(p: i32) -> i32 {
    let offsets = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12];
    14 * (p.div_euclid(12)) + offsets[p.rem_euclid(12) as usize]
}
fn step(s: &State, n: Note, f: usize) -> Option<State> {
    let mut t = s.clone();
    for h in &mut t.held {
        if h.map_or(false, |v| v.off <= n.on) {
            *h = None;
        }
    }
    if t.held[f].is_some() {
        return None;
    }
    for (j, h) in t.held.iter().enumerate() {
        if let Some(v) = h {
            let d = x(n.p) - x(v.p);
            if d == 0
                || d.signum() != (f as i32 - j as i32).signum()
                || d.abs() > 4 + 3 * (f as i32 - j as i32).abs()
            {
                return None;
            }
        }
    }
    if let Some((v, j)) = s.last {
        let d = x(n.p) - x(v.p);
        let df = f as i32 - j as i32;
        let dt = n.on - v.on;
        if dt > 0 && d.abs() > 4 + dt / 8 {
            return None;
        }
        t.cost += i64::from(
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
    t.held[f] = Some(n);
    t.last = Some((n, f));
    t.path.push(f);
    Some(t)
}
fn initial() -> State {
    State {
        held: [None; 5],
        last: None,
        cost: 0,
        path: vec![],
    }
}
fn solve(ns: &[Note], width: usize) -> Option<State> {
    let mut beam = vec![initial()];
    for &n in ns {
        let mut next = Vec::new();
        for s in &beam {
            for f in 0..5 {
                if let Some(t) = step(s, n, f) {
                    next.push(t);
                }
            }
        }
        next.sort_unstable_by(|a, b| a.cost.cmp(&b.cost).then(a.path.cmp(&b.path)));
        next.truncate(width);
        if next.is_empty() {
            return None;
        }
        beam = next;
    }
    beam.into_iter().next()
}
fn oracle(ns: &[Note], s: State) -> Option<State> {
    if ns.is_empty() {
        return Some(s);
    }
    (0..5)
        .filter_map(|f| step(&s, ns[0], f))
        .filter_map(|t| oracle(&ns[1..], t))
        .min_by_key(|t| t.cost)
}
// Independent checks for the simplified hard constraints, not anatomical validation.
fn verify(ns: &[Note], p: &[usize]) -> bool {
    if ns.len() != p.len() || p.iter().any(|&f| f >= 5) {
        return false;
    }
    for i in 0..ns.len() {
        for j in 0..i {
            if ns[j].off > ns[i].on {
                let d = x(ns[i].p) - x(ns[j].p);
                let df = p[i] as i32 - p[j] as i32;
                if df == 0 || d == 0 || d * df <= 0 || d.abs() > 4 + 3 * df.abs() {
                    return false;
                }
            }
        }
        if i > 0 {
            let dt = ns[i].on - ns[i - 1].on;
            if dt > 0 && (x(ns[i].p) - x(ns[i - 1].p)).abs() > 4 + dt / 8 {
                return false;
            }
        }
    }
    true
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
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_small() {
        for k in 0..6 {
            let ns = synth(k, 7);
            let a = oracle(&ns, initial());
            let b = solve(&ns, usize::MAX);
            assert_eq!(a.as_ref().map(|s| s.cost), b.as_ref().map(|s| s.cost));
            if let Some(s) = b {
                assert!(verify(&ns, &s.path));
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
        assert!(solve(&ns, 1000).is_none());
    }
    #[test]
    fn duplicate_finger() {
        let ns = synth(4, 3);
        assert!(!verify(&ns, &[0, 0, 0]));
    }
}
pub(super) fn reference(k: usize, n: usize) -> Option<i64> {
    oracle(&synth(k, n), initial()).map(|s| s.cost)
}
