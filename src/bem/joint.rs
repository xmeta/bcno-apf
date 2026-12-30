//! Small-instance reference oracle for joint hand assignment.
//! Independent hand costs only; no inter-hand collision model.
use super::*;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    Budget,
    IntrinsicAttack { tick: i32, pitches: Vec<i32> },
    BeamExhausted { tick: i32, pitches: Vec<i32> },
    TransitionLimit { tick: i32 },
    StateLimit { tick: i32 },
    TraceLimit { tick: i32 },
    Infeasible,
    Invalid,
}

impl Failure {
    /// Onset tick of the physical attack where the search stopped, if any.
    pub(crate) fn tick(&self) -> Option<i32> {
        match self {
            Self::IntrinsicAttack { tick, .. }
            | Self::BeamExhausted { tick, .. }
            | Self::TransitionLimit { tick }
            | Self::StateLimit { tick }
            | Self::TraceLimit { tick } => Some(*tick),
            Self::Budget | Self::Infeasible | Self::Invalid => None,
        }
    }
}

/// Whether the hand split `mask` of the notes `ids` (bit j set: left hand)
/// respects the notes' hand pins. Empty `hands` pins nothing.
fn split_allowed(mask: usize, ids: &[usize], hands: &[Option<usize>]) -> bool {
    ids.iter().enumerate().all(|(j, &i)| {
        hands
            .get(i)
            .copied()
            .flatten()
            .is_none_or(|h| h == (mask >> j) & 1)
    })
}

fn oracle(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    if notes.len() != pins.len()
        || notes
            .iter()
            .any(|n| n.on < 0 || n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
        || weights.iter().any(|w| !(0..=1000).contains(w))
        || clock.divisions < 0
        || clock
            .changes
            .iter()
            .any(|(&t, &b)| t < 0 || !b.is_finite() || b <= 0.)
        || clock
            .override_bpm
            .is_some_and(|b| !b.is_finite() || b <= 0.)
    {
        return Err(Failure::Invalid);
    }
    let count = 1usize
        .checked_shl(u32::try_from(notes.len()).map_err(|_| Failure::Budget)?)
        .ok_or(Failure::Budget)?;
    if count > budget || count > 4096 {
        return Err(Failure::Budget);
    }
    let mut best = None;
    for mask in 0..count {
        let mut path = vec![(0, 0); notes.len()];
        let mut total = 0;
        let mut feasible = true;
        for hand in 0..2 {
            let mut group: Vec<_> = notes
                .iter()
                .copied()
                .enumerate()
                .filter(|(i, _)| (mask >> i) & 1 == hand)
                .map(|(i, mut n)| {
                    if hand == 1 {
                        n.p = 124 - n.p;
                    }
                    (i, n)
                })
                .collect();
            group.sort_by_key(|(i, n)| (n.on, n.p, *i));
            if group.is_empty() {
                continue;
            }
            let ns: Vec<_> = group.iter().map(|(_, n)| *n).collect();
            let ps: Vec<_> = group.iter().map(|(i, _)| pins[*i]).collect();
            let Some(plan) = solve(&ns, &ps, clock, None, weights) else {
                feasible = false;
                break;
            };
            total += cost(plan.features, weights);
            for ((i, _), f) in group.into_iter().zip(plan.path) {
                path[i] = (hand, f);
            }
        }
        if feasible && best.as_ref().is_none_or(|b| &(total, path.clone()) < b) {
            best = Some((total, path));
        }
    }
    best.ok_or(Failure::Infeasible)
}

#[test]
fn wide_chord_and_budget() {
    let notes = [
        Note {
            p: 25,
            on: 0,
            off: 2,
        },
        Note {
            p: 74,
            on: 0,
            off: 2,
        },
    ];
    let clock = Clock::default();
    assert_eq!(
        oracle(&notes, &[None; 2], &clock, DEFAULT, 3),
        Err(Failure::Budget)
    );
    let (_, path) = oracle(&notes, &[None; 2], &clock, DEFAULT, 4).unwrap();
    assert_ne!(path[0].0, path[1].0);
    assert_eq!(
        oracle(&notes, &[Some(5), None], &clock, DEFAULT, 4),
        Err(Failure::Invalid)
    );
}

#[test]
fn infeasible_three_wide_notes() {
    let notes = [21, 60, 108].map(|p| Note { p, on: 0, off: 2 });
    assert_eq!(
        oracle(&notes, &[None; 3], &Clock::default(), DEFAULT, 8),
        Err(Failure::Infeasible)
    );
}

#[test]
fn independent_hand_model_does_not_enforce_shared_key_collision() {
    // Two overlapping pitches with the same key require separate hands in
    // this independent-hand model. A fixed pitch split cannot separate them.
    let notes = [
        Note {
            p: 60,
            on: 0,
            off: 2,
        },
        Note {
            p: 60,
            on: 1,
            off: 3,
        },
    ];
    let (_, path) = oracle(&notes, &[None; 2], &Clock::default(), DEFAULT, 4).unwrap();
    assert_ne!(path[0].0, path[1].0);
}

#[test]
fn invalid_time_and_parameters() {
    let clock = Clock::default();
    let bad = [Note {
        p: 60,
        on: -1,
        off: 1,
    }];
    assert_eq!(
        oracle(&bad, &[None], &clock, DEFAULT, 2),
        Err(Failure::Invalid)
    );
    let good = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    assert_eq!(
        oracle(&good, &[None], &clock, [i64::MAX; 9], 2),
        Err(Failure::Invalid)
    );
    let clock = Clock {
        override_bpm: Some(f64::NAN),
        ..Default::default()
    };
    assert_eq!(
        oracle(&good, &[None], &clock, DEFAULT, 2),
        Err(Failure::Invalid)
    );
}

#[test]
fn exhaustive_hand_and_finger_cost() {
    let clock = Clock::default();
    for notes in [
        [
            Note {
                p: 60,
                on: 0,
                off: 2,
            },
            Note {
                p: 64,
                on: 0,
                off: 2,
            },
            Note {
                p: 67,
                on: 2,
                off: 3,
            },
        ],
        [
            Note {
                p: 67,
                on: 2,
                off: 3,
            },
            Note {
                p: 64,
                on: 1,
                off: 3,
            },
            Note {
                p: 60,
                on: 0,
                off: 2,
            },
        ],
    ] {
        let pins = [None, Some(2), None];
        let mut best = None;
        for mut code in 0..1000 {
            let mut groups = [vec![], vec![]];
            for (i, mut n) in notes.iter().copied().enumerate() {
                let digit = code % 10;
                code /= 10;
                let hand = digit / 5;
                if hand == 1 {
                    n.p = 124 - n.p;
                }
                groups[hand].push((n, digit % 5, pins[i]));
            }
            let mut total = 0;
            let mut feasible = true;
            for group in &mut groups {
                group.sort_by_key(|(n, _, _)| (n.on, n.p));
                let ns: Vec<_> = group.iter().map(|x| x.0).collect();
                let fs: Vec<_> = group.iter().map(|x| x.1).collect();
                let ps: Vec<_> = group.iter().map(|x| x.2).collect();
                if !valid(&ns, &ps, &fs) {
                    feasible = false;
                    break;
                }
                let mut state = State::default();
                let mut start = 0;
                let mut prev = 0;
                while start < ns.len() {
                    let on = ns[start].on;
                    let end = ns.partition_point(|n| n.on <= on);
                    let attack = Attack {
                        notes: &ns[start..end],
                        ms: clock.ms(prev, on),
                        next: ns.get(end).map_or(i32::MAX, |n| n.on),
                    };
                    let mut fingers = [0; 5];
                    fingers[..end - start].copy_from_slice(&fs[start..end]);
                    let (new, phi) = attack.advance(state, fingers).unwrap();
                    state = new;
                    total += cost(phi, DEFAULT);
                    start = end;
                    prev = on;
                }
            }
            if feasible {
                best = Some(best.map_or(total, |b: i64| b.min(total)));
            }
        }
        assert_eq!(
            oracle(&notes, &pins, &clock, DEFAULT, 8).unwrap().0,
            best.unwrap()
        );
    }
    assert_eq!(oracle(&[], &[], &clock, DEFAULT, 1), Ok((0, vec![])));
    let notes = [Note {
        p: 60,
        on: 0,
        off: 1,
    }; 13];
    assert_eq!(
        oracle(&notes, &[None; 13], &clock, DEFAULT, 8192),
        Err(Failure::Budget)
    );
}

// Which keys each hand holds, without fingers or timing.
fn held_keys(state: &JointState) -> [[Option<i32>; 5]; 2] {
    state.hands.map(|h| {
        let mut keys = h.held.map(|n| n.map(|n| n.p));
        keys.sort_unstable();
        keys
    })
}

#[cfg(test)]
#[test]
fn held_keys_ignore_fingers() {
    let note = |p| Some(Note { p, on: 0, off: 4 });
    let mut a = JointState::default();
    let mut b = JointState::default();
    a.hands[0].held[0] = note(60);
    a.hands[0].held[2] = note(64);
    b.hands[0].held[1] = note(64);
    b.hands[0].held[4] = note(60);
    assert_eq!(held_keys(&a), held_keys(&b));
    b.hands[1].held[0] = note(60);
    assert_ne!(held_keys(&a), held_keys(&b));
}

#[cfg(test)]
#[test]
fn diverse_beam_keeps_each_holding_before_cheaper_variants() {
    let note = |p| Some(Note { p, on: 0, off: 4 });
    let hold = |hand: usize, finger: usize, p| {
        let mut s = JointState::default();
        s.hands[hand].held[finger] = note(p);
        s
    };
    // In cost order: E4 by the right fifth, fourth and third finger, C4 by the
    // right fifth, then E4 by the left thumb.
    let states = [
        hold(0, 4, 64),
        hold(0, 3, 64),
        hold(0, 2, 64),
        hold(0, 4, 60),
        hold(1, 0, 64),
    ];
    let ranked: Vec<_> = (0..states.len()).collect();
    let kept = |width| keep_holdings(&ranked, |i| &states[i], width);
    // One state per set of held keys comes first, whatever its cost.
    assert_eq!(kept(3), [0, 3, 4]);
    // Then one per way of holding the keys with fingers.
    assert_eq!(kept(4), [0, 3, 4, 1]);
    assert_eq!(kept(10), [0, 3, 4, 1, 2]);
}

#[cfg(test)]
#[test]
fn diverse_beam_does_not_count_a_repeated_holding_as_new() {
    let note = |p| Some(Note { p, on: 0, off: 4 });
    let hold = |finger: usize, last: i32| {
        let mut s = JointState::default();
        s.hands[0].held[finger] = note(64);
        s.last = [last, 0];
        s
    };
    // In cost order: E4 by the right fifth, the same holding with another
    // history, then E4 by the right thumb.
    let states = [hold(4, 1), hold(4, 2), hold(0, 1)];
    let ranked: Vec<_> = (0..states.len()).collect();
    let kept = |width| keep_holdings(&ranked, |i| &states[i], width);
    // The thumb is a new way to hold E4, so it comes before the repeat.
    assert_eq!(kept(2), [0, 2]);
    assert_eq!(kept(3), [0, 2, 1]);
}

#[cfg(test)]
#[test]
fn diverse_beam_stops_once_each_set_of_keys_fills_it() {
    let note = |p| Some(Note { p, on: 0, off: 4 });
    let states: Vec<_> = (60..70)
        .map(|p| {
            let mut s = JointState::default();
            s.hands[0].held[0] = note(p);
            s
        })
        .collect();
    let ranked: Vec<_> = (0..states.len()).collect();
    let looked = std::cell::Cell::new(0);
    let state = |i: usize| {
        looked.set(looked.get().max(i + 1));
        &states[i]
    };
    assert_eq!(keep_holdings(&ranked, state, 3), [0, 1, 2]);
    // The rest of the layer is never read.
    assert_eq!(looked.get(), 3);
}

// The beam in a diverse retry: from states in cost order, first the cheapest
// state of each set of held keys, then of each way of holding them with fingers,
// then the rest in cost order. Every state's two signatures are recorded before
// it is placed, so a state that repeats an earlier one's fingers (differing only
// in history) never counts as a new way of holding the keys.
//
// Work and memory stay within the layer: one pass over `ranked`, which stops
// once the first tier alone fills the beam, and two sets of at most
// `ranked.len()` signatures beside it.
fn keep_holdings<'a>(
    ranked: &[usize],
    state: impl Fn(usize) -> &'a JointState,
    width: usize,
) -> Vec<usize> {
    let mut keys = std::collections::HashSet::new();
    let mut fingers = std::collections::HashSet::new();
    let mut tiers: [Vec<usize>; 3] = Default::default();
    for &i in ranked {
        let new_keys = keys.insert(held_keys(state(i)));
        let new_fingers = fingers.insert(held_fingers(state(i)));
        let tier = if new_keys {
            0
        } else if new_fingers {
            1
        } else {
            2
        };
        tiers[tier].push(i);
        if tiers[0].len() == width {
            break;
        }
    }
    let mut kept = tiers.concat();
    kept.truncate(width);
    kept
}

// Which finger of each hand holds which key.
fn held_fingers(state: &JointState) -> [[Option<i32>; 5]; 2] {
    state.hands.map(|h| h.held.map(|n| n.map(|n| n.p)))
}

// Bounded exact event DP, independent hand costs, same semantics as oracle.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct JointState {
    hands: [State; 2],
    last: [i32; 2],
}

fn event_dp(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    event_dp_impl(notes, pins, clock, weights, budget, false)
}

fn event_dp_impl(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
    prune: bool,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    event_dp_bounds(notes, pins, clock, weights, budget, prune, false)
}

fn event_dp_bounds(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
    prune: bool,
    lower: bool,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    if notes.len() != pins.len()
        || notes
            .iter()
            .any(|n| n.on < 0 || n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
        || weights.iter().any(|w| !(0..=1000).contains(w))
        || clock.divisions < 0
        || clock
            .changes
            .iter()
            .any(|(&t, &b)| t < 0 || !b.is_finite() || b <= 0.)
        || clock
            .override_bpm
            .is_some_and(|b| !b.is_finite() || b <= 0.)
    {
        return Err(Failure::Invalid);
    }

    if notes.len() > 128 || budget > 1_000_000 || budget == 0 {
        return Err(Failure::Budget);
    }
    let upper = if prune {
        incumbent(notes, pins, clock, weights)
    } else {
        None
    };
    search_with_incumbent(
        notes,
        pins,
        clock,
        weights,
        SearchOptions {
            hand_costs: &[],
            hands: &[],
            budget,
            upper: upper.as_ref(),
            lower,
            beam: None,
            cross_weight: 0,
            limit: 1,
            diverse: false,
            release: false,
        },
    )
    .map(|mut paths| paths.remove(0))
}

// Internal bounded DP map; equality still compares the complete state.
#[derive(Clone)]
struct StateHasher(u64);
impl Default for StateHasher {
    fn default() -> Self {
        Self(0x517cc1b727220a95)
    }
}
impl std::hash::Hasher for StateHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u32 as u64);
    }
    fn write_isize(&mut self, v: isize) {
        self.write_u64(v as u64);
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }
}
pub(crate) type Candidate = (i64, Vec<(usize, usize)>);

// A state determines the cost of the next BEM transition, but not the
// hand-conditioned model score. Keep the cheapest witness for each distinct
// hand history, without spending beam slots on identical physical states.
#[derive(Clone, Copy)]
struct Prefix {
    cost: i64,
    trace: usize,
    history: usize,
}

struct Extension {
    cost: i64,
    parent: usize,
    key: (usize, usize),
    assignment: [u8; 10],
}

fn extend_prefixes(
    dest: &mut Vec<Extension>,
    prior: &[Prefix],
    delta: i64,
    mask: usize,
    assignment: [u8; 10],
    limit: usize,
) {
    for prefix in prior {
        let cost = prefix.cost + delta;
        // Both lists are ordered. Earlier witnesses win equal-cost ties.
        if dest.len() == limit && cost >= dest[limit - 1].cost {
            break;
        }
        let key = (prefix.history, mask);
        if let Some(i) = dest.iter().position(|e| e.key == key) {
            if dest[i].cost <= cost {
                continue;
            }
            dest.remove(i);
        }
        if dest.len() == limit {
            dest.pop();
        }
        let at = dest.partition_point(|e| e.cost <= cost);
        dest.insert(
            at,
            Extension {
                cost,
                parent: prefix.trace,
                key,
                assignment,
            },
        );
    }
}

const TRACE_LIMIT: usize = 1_000_000;

// Budget for the worst case where every onset fills the entire physical
// beam. Even 4096 separate onsets at width 128 fit with one prefix per state.
fn prefix_capacity(limit: usize, width: usize, onsets: usize) -> usize {
    limit.min(TRACE_LIMIT / (width * onsets).max(1)).max(1)
}

/// How one exact or beam search runs: its budget, bounds, beam and kept candidates.
struct SearchOptions<'a> {
    hand_costs: &'a [[i64; 2]],
    // Hand pin per note (0 right, 1 left); empty pins nothing.
    hands: &'a [Option<usize>],
    budget: usize,
    upper: Option<&'a (i64, Vec<(usize, usize)>)>,
    lower: bool,
    beam: Option<usize>,
    cross_weight: i64,
    limit: usize,
    // Keep the cheapest state of each set of held keys before filling the beam
    // by cost, so that finger variants of one way to hold the keys cannot crowd
    // out every other way.
    diverse: bool,
    // Let go of held notes that block an attack, at a penalty for each, instead of
    // dropping the fingering.
    release: bool,
}

fn search_with_incumbent(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    options: SearchOptions<'_>,
) -> Result<Vec<Candidate>, Failure> {
    // Separate code for releases keeps the usual search as fast as before.
    if options.release {
        search_impl::<true>(notes, pins, clock, weights, options)
    } else {
        search_impl::<false>(notes, pins, clock, weights, options)
    }
}

fn search_impl<const RELEASE: bool>(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    options: SearchOptions<'_>,
) -> Result<Vec<Candidate>, Failure> {
    let SearchOptions {
        hand_costs,
        hands,
        budget,
        upper,
        lower,
        beam,
        cross_weight,
        limit,
        diverse,
        ..
    } = options;
    if cross_weight != 0 && upper.is_some() {
        return Err(Failure::Invalid);
    }
    if let Some((0, path)) = upper {
        return Ok(vec![(0, path.clone())]);
    }
    let mut order: Vec<_> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, notes[i].p, i));
    let capacity = if limit > 1 {
        let onsets = order.chunk_by(|&i, &j| notes[i].on == notes[j].on).count();
        prefix_capacity(limit, beam.ok_or(Failure::Invalid)?, onsets)
    } else {
        1
    };
    let mut suffix = vec![0i64; order.len() + 1];
    if lower {
        let mut end = order.len();
        while end > 0 {
            let on = notes[order[end - 1]].on;
            let start = order[..end].partition_point(|&i| notes[i].on < on);
            let bound = attack_lower_bound(notes, pins, hands, &order[start..end], weights)
                .ok_or(Failure::Infeasible)?;
            suffix[start] = suffix[end] + bound;
            end = start;
        }
    }
    // Stable traversal retains the first equal-cost predecessor.
    // Tie order is deterministic, not the old global lexicographic path order.
    let mut layer = vec![(JointState::default(), 0i64, usize::MAX)];
    let mut histories = vec![vec![Prefix {
        cost: 0,
        trace: usize::MAX,
        history: 0,
    }]];
    let mut trace: Vec<(usize, usize, [u8; 10])> = Vec::new();
    let mut remaining = budget;
    let mut start = 0;
    while start < order.len() {
        let on = notes[order[start]].on;
        let end = start + order[start..].partition_point(|&i| notes[i].on == on);
        let ids = &order[start..end];
        if ids.len() > 10 {
            return Err(Failure::Infeasible);
        }
        let next = order.get(end).map_or(i32::MAX, |&i| notes[i].on);
        let mut dest = Vec::<(JointState, i64, usize, [u8; 10])>::new();
        let mut extensions: Vec<Vec<Extension>> = Vec::new();
        let mut index =
            HashMap::<JointState, usize, std::hash::BuildHasherDefault<StateHasher>>::default();
        for mask in 0..(1usize << ids.len()) {
            if !hands.is_empty() && !split_allowed(mask, ids, hands) {
                continue;
            }
            let learned_cost: i64 = ids
                .iter()
                .enumerate()
                .map(|(j, &i)| hand_costs.get(i).map_or(0, |c| c[(mask >> j) & 1]))
                .sum();
            let mut groups = [Vec::new(), Vec::new()];
            for (j, &i) in ids.iter().enumerate() {
                let h = (mask >> j) & 1;
                let mut n = notes[i];
                if h == 1 {
                    n.p = 124 - n.p;
                }
                groups[h].push((i, n));
            }
            if groups.iter().any(|g| g.len() > 5) {
                continue;
            }
            for g in &mut groups {
                g.sort_by_key(|(i, n)| (n.p, *i));
            }
            let ns = groups
                .each_ref()
                .map(|g| g.iter().map(|(_, n)| *n).collect::<Vec<_>>());
            let cs = groups.each_ref().map(|g| {
                if g.is_empty() {
                    vec![[0; 5]]
                } else {
                    choices(&g.iter().map(|(i, _)| pins[*i]).collect::<Vec<_>>())
                }
            });
            for (source, (old, score, parent)) in layer.iter().enumerate() {
                let mut cached = [vec![None; cs[0].len()], vec![None; cs[1].len()]];
                let cross = if cross_weight != 0 {
                    cross_weight * new_inversions(old, &ns)
                } else {
                    0
                };
                let ms = [clock.ms(old.last[0], on), clock.ms(old.last[1], on)];
                for (ri, &r) in cs[0].iter().enumerate() {
                    for (li, &l) in cs[1].iter().enumerate() {
                        remaining = remaining.checked_sub(1).ok_or(if beam.is_some() {
                            Failure::TransitionLimit { tick: on }
                        } else {
                            Failure::Budget
                        })?;
                        let mut state = *old;
                        let mut value = *score + learned_cost;
                        let mut feasible = true;
                        let mut released = [0u8; 2];
                        for (h, (idx, fs)) in [(ri, r), (li, l)].into_iter().enumerate() {
                            let result = *cached[h][idx].get_or_insert_with(|| {
                                if ns[h].is_empty() {
                                    let mut hand = old.hands[h];
                                    for held in &mut hand.held {
                                        if held.is_some_and(|n| n.off <= next) {
                                            *held = None;
                                        }
                                    }
                                    Some((hand, 0, 0))
                                } else {
                                    let attack = Attack {
                                        notes: &ns[h],
                                        ms: ms[h],
                                        next,
                                    };
                                    if RELEASE {
                                        attack.advance_released(old.hands[h], fs).map(
                                            |(hand, phi, released)| {
                                                let counts = [released.count_ones().into(), 0];
                                                (
                                                    hand,
                                                    cost(phi, weights)
                                                        + relaxed_cost(RELAXATION, weights, counts),
                                                    released,
                                                )
                                            },
                                        )
                                    } else {
                                        attack
                                            .advance(old.hands[h], fs)
                                            .map(|(hand, phi)| (hand, cost(phi, weights), 0))
                                    }
                                }
                            });
                            let Some((hand, c, bits)) = result else {
                                feasible = false;
                                break;
                            };
                            released[h] = bits;
                            state.hands[h] = hand;
                            if !ns[h].is_empty() {
                                state.last[h] = on;
                            }
                            value += c;
                        }
                        if !feasible {
                            continue;
                        }
                        if RELEASE && cross_weight != 0 && released != [0, 0] {
                            // A note let go here crosses nothing at this attack.
                            let mut kept = *old;
                            for (hand, bits) in kept.hands.iter_mut().zip(released) {
                                for (j, held) in hand.held.iter_mut().enumerate() {
                                    if bits >> j & 1 == 1 {
                                        *held = None;
                                    }
                                }
                            }
                            value += cross_weight * new_inversions(&kept, &ns);
                        } else {
                            value += cross;
                        }

                        if upper
                            .as_ref()
                            .is_some_and(|(bound, _)| value + suffix[end] > *bound)
                        {
                            continue;
                        }
                        let mut candidate = [0u8; 10];
                        for (h, fs) in [r, l].into_iter().enumerate() {
                            for ((i, _), f) in groups[h].iter().zip(fs) {
                                candidate[ids.iter().position(|j| j == i).unwrap()] =
                                    (h * 5 + f) as u8;
                            }
                        }
                        let k = if let Some(&k) = index.get(&state) {
                            if value < dest[k].1 {
                                dest[k] = (state, value, *parent, candidate);
                            }
                            k
                        } else {
                            if dest.len() >= 10_000 {
                                return Err(if beam.is_some() {
                                    Failure::StateLimit { tick: on }
                                } else {
                                    Failure::Budget
                                });
                            }
                            index.insert(state, dest.len());
                            dest.push((state, value, *parent, candidate));
                            if limit > 1 {
                                extensions.push(Vec::new());
                            }
                            dest.len() - 1
                        };
                        if limit > 1 {
                            extend_prefixes(
                                &mut extensions[k],
                                &histories[source],
                                value - score,
                                mask,
                                candidate,
                                capacity,
                            );
                        }
                    }
                }
            }
        }
        if dest.is_empty() {
            return Err(if beam.is_some() {
                Failure::BeamExhausted {
                    tick: on,
                    pitches: ids.iter().map(|&i| notes[i].p).collect(),
                }
            } else {
                Failure::Infeasible
            });
        }
        if let Some(width) = beam {
            // Select using the original insertion index as a unique tie-break.
            let mut ranked: Vec<_> = (0..dest.len()).collect();
            let key = |&i: &usize| (dest[i].1, i);
            if diverse && ranked.len() > width {
                ranked.sort_unstable_by_key(key);
                ranked = keep_holdings(&ranked, |i| &dest[i].0, width);
            } else if ranked.len() > width {
                ranked.select_nth_unstable_by_key(width, key);
                ranked.truncate(width);
            }
            ranked.sort_unstable_by_key(key);
            if limit > 1 {
                extensions = ranked
                    .iter()
                    .map(|&i| std::mem::take(&mut extensions[i]))
                    .collect();
            }
            dest = ranked.into_iter().map(|i| dest[i]).collect();
        }
        layer.clear();
        histories.clear();
        // Intern exact (prior history, current hand mask) pairs once per
        // retained layer. Finger variants share an id even across states.
        let mut ids = HashMap::new();
        for (k, (state, value, parent, assignment)) in dest.into_iter().enumerate() {
            let added = if limit == 1 { 1 } else { extensions[k].len() };
            if trace.len() + added > TRACE_LIMIT {
                return Err(if beam.is_some() {
                    Failure::TraceLimit { tick: on }
                } else {
                    Failure::Budget
                });
            }
            layer.push((state, value, trace.len()));
            if limit == 1 {
                trace.push((parent, start, assignment));
            } else {
                let mut group = Vec::with_capacity(extensions[k].len());
                for e in &extensions[k] {
                    let next_id = ids.len();
                    let history = *ids.entry(e.key).or_insert(next_id);
                    group.push(Prefix {
                        cost: e.cost,
                        trace: trace.len(),
                        history,
                    });
                    trace.push((e.parent, start, e.assignment));
                }
                histories.push(group);
            }
        }
        start = end;
    }
    // Beam layers are already in stable cost order. Exact callers request one path.
    if beam.is_none() {
        let best = layer
            .into_iter()
            .min_by_key(|v| v.1)
            .ok_or(Failure::Infeasible)?;
        layer = vec![best];
    }
    let finalists = if limit > 1 {
        let mut all: Vec<_> = histories.into_iter().flatten().collect();
        all.sort_by_key(|p| p.cost);
        let mut seen = std::collections::HashSet::new();
        all.into_iter()
            .filter(|p| seen.insert(p.history))
            .map(|p| (p.cost, p.trace))
            .collect::<Vec<_>>()
    } else {
        layer.into_iter().map(|(_, cost, id)| (cost, id)).collect()
    };
    let mut paths: Vec<Candidate> = Vec::new();
    for (total, mut id) in finalists.into_iter().take(limit) {
        let mut path = vec![(0, 0); notes.len()];
        let mut end = order.len();
        while id != usize::MAX {
            let (parent, start, assignment) = trace[id];
            for (&i, &f) in order[start..end].iter().zip(&assignment) {
                path[i] = (usize::from(f / 5), usize::from(f % 5));
            }
            end = start;
            id = parent;
        }
        paths.push((total, path));
    }
    if paths.is_empty() {
        return Err(Failure::Infeasible);
    }
    Ok(paths)
}

#[test]
fn event_dp_matches_oracle() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for seed in 0..24 {
        let notes: Vec<_> = (0..4)
            .map(|i| Note {
                p: 48 + (seed * 7 + i * 11) % 37,
                on: (i / 2) * 4,
                off: (i / 2) * 4 + 1 + (seed + i) % 7,
            })
            .collect();
        let pins = [None, Some((seed % 5) as usize), None, None];
        let expected = oracle(&notes, &pins, &clock, DEFAULT, 16);
        let actual = event_dp(&notes, &pins, &clock, DEFAULT, 1_000_000);
        assert_eq!(
            actual.as_ref().map(|v| v.0),
            expected.as_ref().map(|v| v.0),
            "seed={seed}"
        );
        if let Ok((c, ref path)) = actual {
            assert_eq!(replay_joint(&notes, &pins, path, &clock, DEFAULT), Some(c));
        }
        assert_eq!(actual, event_dp(&notes, &pins, &clock, DEFAULT, 1_000_000));
    }
    let notes = [
        Note {
            p: 25,
            on: 0,
            off: 2,
        },
        Note {
            p: 74,
            on: 0,
            off: 2,
        },
    ];
    assert_eq!(
        event_dp(&notes, &[None; 2], &clock, DEFAULT, 1),
        Err(Failure::Budget)
    );
    let (_, path) = event_dp(&notes, &[None; 2], &clock, DEFAULT, 1000).unwrap();
    assert_ne!(path[0].0, path[1].0);
}

fn hand_notes(notes: &[Note], path: &[(usize, usize)], hand: usize) -> Vec<(usize, Note)> {
    let mut group: Vec<_> = notes
        .iter()
        .copied()
        .enumerate()
        .filter(|(i, _)| path[*i].0 == hand)
        .map(|(i, mut n)| {
            if hand == 1 {
                n.p = 124 - n.p;
            }
            (i, n)
        })
        .collect();
    group.sort_by_key(|(i, n)| (n.on, n.p, *i));
    group
}

// A bidirectional network needs a complete, ordered sequence for each hand.
// Keep the beam's hand decisions and solve each finger sequence under hard constraints.
/// A learned history model, with the factor that scales BEM weights beside it.
#[derive(Clone, Copy)]
pub(crate) struct ScaledHistory<'a> {
    pub(crate) learned: &'a history::Learned,
    pub(crate) scale: i64,
}

pub(crate) struct JointCache {
    order: Vec<usize>,
    notes: Vec<Note>,
    times: Vec<(i64, i64)>,
    state: Vec<f32>,
    odds: Vec<f32>,
}

impl JointCache {
    pub(crate) fn search_costs(&self) -> Vec<[i64; 2]> {
        let mut costs = vec![[0; 2]; self.order.len()];
        for (&i, &z) in self.order.iter().zip(&self.odds) {
            costs[i] =
                [z, -z].map(|v| (100. * f64::from(super::kernel::sigmoid(v))).round() as i64);
        }
        costs
    }
    pub(crate) fn hand_cost(&self, path: &[(usize, usize)]) -> i64 {
        self.order
            .iter()
            .zip(&self.odds)
            .map(|(&i, &z)| {
                let wrong = if path[i].0 == 1 { -z } else { z };
                (1000. * f64::from(super::kernel::sigmoid(wrong))).round() as i64
            })
            .sum()
    }
}

pub(crate) fn joint_cache(
    learned: &history::Learned,
    notes: &[Note],
    clock: &Clock,
) -> Result<Option<JointCache>, String> {
    let history::Learned::Joint(w) = learned else {
        return Ok(None);
    };
    let mut order: Vec<_> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, notes[i].p, i));
    let notes: Vec<_> = order.iter().map(|&i| notes[i]).collect();
    let times: Vec<_> = notes
        .iter()
        .map(|n| {
            let a = clock.micros(n.on);
            (a, clock.micros(n.off).max(a.saturating_add(1)))
        })
        .collect();
    let (state, odds) = super::joint_weights::encode_timed(w, &notes, &times)?;
    Ok(Some(JointCache {
        order,
        notes,
        times,
        state,
        odds,
    }))
}

pub(crate) fn refinger(
    notes: &[Note],
    pins: &[Option<usize>],
    path: &mut [(usize, usize)],
    clock: &Clock,
    weights: Features,
    model: ScaledHistory<'_>,
    output: (Option<&mut [i8]>, Option<&JointCache>),
) -> Result<(i64, i64), String> {
    let (mut alternative, joint_cache) = output;
    let ScaledHistory { learned, scale } = model;
    let joint_prob = if let history::Learned::Joint(w) = learned {
        let cache = joint_cache.ok_or("missing Joint encoder cache")?;
        let hands: Vec<_> = cache.order.iter().map(|&i| path[i].0 == 1).collect();
        let p = super::joint_weights::decode_hands(
            w,
            &cache.notes,
            &cache.times,
            &cache.state,
            &cache.odds,
            Some(&hands),
        )?;
        let mut result = vec![[0.; 5]; notes.len()];
        for (&i, p) in cache.order.iter().zip(p) {
            result[i] = p;
        }
        Some(result)
    } else {
        None
    };
    let mut total = 0;
    for hand in 0..2 {
        let group = hand_notes(notes, path, hand);
        if group.is_empty() {
            continue;
        }
        let ns: Vec<_> = group.iter().map(|(_, n)| *n).collect();
        let ps: Vec<_> = group.iter().map(|(i, _)| pins[*i]).collect();
        let other: Vec<_> = hand_notes(notes, path, 1 - hand)
            .iter()
            .map(|(_, n)| *n)
            .collect();
        let mut costs = if let Some(p) = &joint_prob {
            let rows: Vec<_> = group.iter().map(|(i, _)| p[*i]).collect();
            history::Potentials {
                notes: &ns,
                source: super::recurrent::costs(&rows)?,
            }
        } else {
            learned.potentials(&ns, &other, &ps, clock)?
        };
        let decode = |potentials: &history::Potentials| {
            solve_learned(
                &ns,
                &ps,
                clock,
                None,
                weights.map(|w| w * scale),
                false,
                potentials,
            )
            .map_err(|e| format!("joint history hand {hand}: {e}"))
        };
        let plan = decode(&costs)?;
        // Diagnostic counterfactual only. Reuse the recurrent marginals,
        // charging 0.25 expected matches per repeated primary decision.
        if let Some(alt) = alternative.as_deref_mut() {
            let history::Source::Network { pair, .. } = &mut costs.source else {
                return Err("expected recurrent potentials".into());
            };
            for (row, &f) in pair.iter_mut().zip(&plan.path) {
                for g in 0..5 {
                    row[5 * g + f] += 250;
                }
            }
            let other = decode(&costs)?;
            for ((i, _), f) in group.iter().zip(other.path) {
                alt[*i] = (f as i8 + 1) * if hand == 0 { 1 } else { -1 };
            }
        }
        total += plan.total_cost;
        for ((i, _), f) in group.into_iter().zip(plan.path) {
            path[i].1 = f;
        }
    }
    let base = replay_joint(notes, pins, path, clock, weights).ok_or("invalid history path")?;
    Ok((base, total))
}

// Replay each hand independently, without joint-state merging or traceback.
fn replay_joint(
    notes: &[Note],
    pins: &[Option<usize>],
    path: &[(usize, usize)],
    clock: &Clock,
    weights: Features,
) -> Option<i64> {
    if notes.len() != path.len()
        || pins.len() != path.len()
        || path.iter().any(|&(h, f)| h > 1 || f > 4)
    {
        return None;
    }
    let mut total = 0;
    for hand in 0..2 {
        let group = hand_notes(notes, path, hand);
        let ns: Vec<_> = group.iter().map(|(_, n)| *n).collect();
        let ps: Vec<_> = group.iter().map(|(i, _)| pins[*i]).collect();
        let fs: Vec<_> = group.iter().map(|(i, _)| path[*i].1).collect();
        if !valid(&ns, &ps, &fs) {
            return None;
        }
        let mut state = State::default();
        let mut start = 0;
        let mut prev = 0;
        while start < ns.len() {
            let on = ns[start].on;
            let end = start + ns[start..].partition_point(|n| n.on == on);
            let mut fingers = [0; 5];
            if end - start > 5 {
                return None;
            }
            fingers[..end - start].copy_from_slice(&fs[start..end]);
            let attack = Attack {
                notes: &ns[start..end],
                ms: clock.ms(prev, on),
                next: ns.get(end).map_or(i32::MAX, |n| n.on),
            };
            let (next, phi) = attack.advance(state, fingers)?;
            total += cost(phi, weights);
            state = next;
            prev = on;
            start = end;
        }
    }
    Some(total)
}

#[test]
fn joint_trace_replay_tempos_and_idle() {
    let mut clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    clock.changes.insert(5, 80.);
    clock.changes.insert(13, 160.);
    for seed in 0..16 {
        let mut notes: Vec<_> = (0..5)
            .map(|i| Note {
                p: 36 + (seed * 7 + i * 19) % 55,
                on: i * 4,
                off: i * 4 + 1 + (seed + i) % 8,
            })
            .collect();
        notes.swap(0, 4);
        let pins = [None, Some(2), None, None, None];
        let weights = if seed % 2 == 0 {
            DEFAULT
        } else {
            [1, 3, 2, 7, 0, 4, 8, 2, 9]
        };
        let actual = event_dp(&notes, &pins, &clock, weights, 1_000_000);
        let expected = oracle(&notes, &pins, &clock, weights, 32);
        assert_eq!(
            actual.as_ref().map(|v| v.0),
            expected.as_ref().map(|v| v.0),
            "seed={seed}"
        );
        if let Ok((c, path)) = actual {
            assert_eq!(replay_joint(&notes, &pins, &path, &clock, weights), Some(c));
        }
    }
    assert_eq!(event_dp(&[], &[], &clock, DEFAULT, 1), Ok((0, vec![])));
}

// Physical-key contract: callers must normalize simultaneous duplicate attacks
// before solving. Distinct overlapping attacks on one key cannot be represented
// by this held-key model, regardless of hand assignment.
fn physical_event_dp(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    validate_physical(notes, pins, clock, weights, budget)?;
    event_dp(notes, pins, clock, weights, budget)
}

fn validate_physical(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<(), Failure> {
    validate_joint_input(notes, pins, clock, weights)?;
    if notes.len() > 128 || budget == 0 || budget > 1_000_000 {
        return Err(Failure::Budget);
    }
    validate_shared_keys(notes)
}

fn validate_joint_input(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
) -> Result<(), Failure> {
    if notes.len() != pins.len()
        || notes
            .iter()
            .any(|n| n.on < 0 || n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
        || weights.iter().any(|w| !(0..=1000).contains(w))
        || clock.divisions < 0
        || clock
            .changes
            .iter()
            .any(|(&t, &b)| t < 0 || !b.is_finite() || b <= 0.)
        || clock
            .override_bpm
            .is_some_and(|b| !b.is_finite() || b <= 0.)
    {
        return Err(Failure::Invalid);
    }
    Ok(())
}

fn validate_hands(notes: &[Note], hands: &[Option<usize>]) -> Result<(), Failure> {
    let sized = hands.is_empty() || hands.len() == notes.len();
    if !sized || hands.iter().flatten().any(|&h| h > 1) {
        return Err(Failure::Invalid);
    }
    Ok(())
}

fn validate_shared_keys(notes: &[Note]) -> Result<(), Failure> {
    let mut order: Vec<_> = notes.iter().collect();
    order.sort_by_key(|n| (n.p, n.on, n.off));
    if order
        .windows(2)
        .any(|w| w[0].p == w[1].p && w[0].off > w[1].on)
    {
        return Err(Failure::Infeasible);
    }
    Ok(())
}

#[test]
fn physical_key_collision_contract() {
    let clock = Clock::default();
    let a = Note {
        p: 60,
        on: 0,
        off: 4,
    };
    for b in [
        Note {
            p: 60,
            on: 0,
            off: 2,
        },
        Note {
            p: 60,
            on: 2,
            off: 6,
        },
    ] {
        assert!(event_dp(&[a, b], &[None; 2], &clock, DEFAULT, 10000).is_ok());
        assert_eq!(
            physical_event_dp(&[b, a], &[None; 2], &clock, DEFAULT, 10000),
            Err(Failure::Infeasible)
        );
    }
    for b in [
        Note {
            p: 60,
            on: 4,
            off: 6,
        },
        Note {
            p: 61,
            on: 2,
            off: 6,
        },
    ] {
        let notes = [b, a];
        let result = physical_event_dp(&notes, &[None; 2], &clock, DEFAULT, 10000).unwrap();
        assert_eq!(
            replay_joint(&notes, &[None; 2], &result.1, &clock, DEFAULT),
            Some(result.0)
        );
        assert_eq!(
            result.0,
            oracle(&notes, &[None; 2], &clock, DEFAULT, 4).unwrap().0
        );
    }
    assert_eq!(
        physical_event_dp(&[a], &[], &clock, DEFAULT, 100),
        Err(Failure::Invalid)
    );
}

// Fixed pitch partitions provide feasible upper bounds, never lower bounds.
// The caller validates input before invoking this helper.
fn incumbent(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
) -> Option<(i64, Vec<(usize, usize)>)> {
    let mut best = None;
    for threshold in [21, 48, 55, 60, 64, 72, 84, 109] {
        let mut path = vec![(0, 0); notes.len()];
        let mut total = 0;
        let mut feasible = true;
        for h in 0..2 {
            let mut group: Vec<_> = notes
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, n)| usize::from(n.p < threshold) == h)
                .map(|(i, mut n)| {
                    if h == 1 {
                        n.p = 124 - n.p;
                    }
                    (i, n)
                })
                .collect();
            group.sort_by_key(|(i, n)| (n.on, n.p, *i));
            if group.is_empty() {
                continue;
            }
            let ns: Vec<_> = group.iter().map(|(_, n)| *n).collect();
            let ps: Vec<_> = group.iter().map(|(i, _)| pins[*i]).collect();
            // Bounded beam for the incumbent only; it cannot certify optimality.
            let Some(plan) = solve(&ns, &ps, clock, Some(32), weights) else {
                feasible = false;
                break;
            };
            total += cost(plan.features, weights);
            for ((i, _), f) in group.into_iter().zip(plan.path) {
                path[i] = (h, f);
            }
        }
        if feasible
            && best.as_ref().is_none_or(|(c, _)| total < *c)
            && replay_joint(notes, pins, &path, clock, weights) == Some(total)
        {
            best = Some((total, path));
        }
    }
    best
}

#[test]
fn incumbent_pruning_matches_oracle() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for seed in 0..24 {
        let notes: Vec<_> = (0..4)
            .map(|i| Note {
                p: 48 + (seed * 7 + i * 11) % 37,
                on: (i / 2) * 4,
                off: (i / 2) * 4 + 1 + (seed + i) % 7,
            })
            .collect();
        let pins = [None, Some((seed % 5) as usize), None, None];
        let expected = oracle(&notes, &pins, &clock, DEFAULT, 16);
        let actual = event_dp_impl(&notes, &pins, &clock, DEFAULT, 1_000_000, true);
        assert_eq!(actual.as_ref().map(|v| v.0), expected.as_ref().map(|v| v.0));
        if let Ok((c, path)) = actual {
            assert_eq!(replay_joint(&notes, &pins, &path, &clock, DEFAULT), Some(c));
        }
    }
}

#[test]
#[ignore = "manual release benchmark"]
fn incumbent_benchmark() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for n in [4, 6, 8, 12, 16, 32, 64, 128] {
        let notes: Vec<_> = (0..n)
            .map(|i| Note {
                p: 48 + (i * 7) % 25,
                on: i * 4,
                off: i * 4 + 3,
            })
            .collect();
        let pins = vec![None; notes.len()];
        for prune in [false, true] {
            let mut times = Vec::new();
            let mut expected = None;
            for rep in 0..6 {
                let start = std::time::Instant::now();
                let result = event_dp_impl(&notes, &pins, &clock, DEFAULT, 1_000_000, prune);
                let elapsed = start.elapsed().as_micros();
                if let Ok((c, ref path)) = result {
                    assert_eq!(replay_joint(&notes, &pins, path, &clock, DEFAULT), Some(c));
                }
                let status = result.map(|v| v.0);
                if rep == 0 {
                    expected = Some(status);
                } else {
                    assert_eq!(expected.as_ref(), Some(&status));
                    times.push(elapsed);
                }
            }
            times.sort_unstable();
            println!(
                "n={n} prune={prune} result={expected:?} median_us={}",
                times[2]
            );
        }
    }
}

fn event_dp_full_path(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    if notes.len() != pins.len()
        || notes
            .iter()
            .any(|n| n.on < 0 || n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
        || weights.iter().any(|w| !(0..=1000).contains(w))
        || clock.divisions < 0
        || clock
            .changes
            .iter()
            .any(|(&t, &b)| t < 0 || !b.is_finite() || b <= 0.)
        || clock
            .override_bpm
            .is_some_and(|b| !b.is_finite() || b <= 0.)
    {
        return Err(Failure::Invalid);
    }

    if notes.len() > 128 || budget > 1_000_000 || budget == 0 {
        return Err(Failure::Budget);
    }
    let mut order: Vec<_> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, notes[i].p, i));
    let mut layer = vec![(JointState::default(), 0i64, vec![(0, 0); notes.len()])];
    let mut remaining = budget;
    let mut start = 0;
    while start < order.len() {
        let on = notes[order[start]].on;
        let end = start + order[start..].partition_point(|&i| notes[i].on == on);
        let ids = &order[start..end];
        if ids.len() > 10 {
            return Err(Failure::Infeasible);
        }
        let next = order.get(end).map_or(i32::MAX, |&i| notes[i].on);
        let mut dest = Vec::<(JointState, i64, Vec<(usize, usize)>)>::new();
        let mut index = HashMap::<JointState, usize>::new();
        for mask in 0..(1usize << ids.len()) {
            let mut groups = [Vec::new(), Vec::new()];
            for (j, &i) in ids.iter().enumerate() {
                let h = (mask >> j) & 1;
                let mut n = notes[i];
                if h == 1 {
                    n.p = 124 - n.p;
                }
                groups[h].push((i, n));
            }
            if groups.iter().any(|g| g.len() > 5) {
                continue;
            }
            for g in &mut groups {
                g.sort_by_key(|(i, n)| (n.p, *i));
            }
            let ns = groups
                .each_ref()
                .map(|g| g.iter().map(|(_, n)| *n).collect::<Vec<_>>());
            let cs = groups.each_ref().map(|g| {
                if g.is_empty() {
                    vec![[0; 5]]
                } else {
                    choices(&g.iter().map(|(i, _)| pins[*i]).collect::<Vec<_>>())
                }
            });
            for (old, score, path) in &layer {
                for &r in &cs[0] {
                    for &l in &cs[1] {
                        remaining = remaining.checked_sub(1).ok_or(Failure::Budget)?;
                        let mut state = *old;
                        let mut value = *score;
                        let mut feasible = true;
                        for (h, fs) in [r, l].into_iter().enumerate() {
                            if ns[h].is_empty() {
                                for held in &mut state.hands[h].held {
                                    if held.is_some_and(|n| n.off <= next) {
                                        *held = None;
                                    }
                                }
                            } else {
                                let attack = Attack {
                                    notes: &ns[h],
                                    ms: clock.ms(old.last[h], on),
                                    next,
                                };
                                let Some((s, phi)) = attack.advance(old.hands[h], fs) else {
                                    feasible = false;
                                    break;
                                };
                                state.hands[h] = s;
                                state.last[h] = on;
                                value += cost(phi, weights);
                            }
                        }
                        if !feasible {
                            continue;
                        }
                        let mut candidate = path.clone();
                        for (h, fs) in [r, l].into_iter().enumerate() {
                            for ((i, _), f) in groups[h].iter().zip(fs) {
                                candidate[*i] = (h, f);
                            }
                        }
                        if let Some(&k) = index.get(&state) {
                            if (value, &candidate) < (dest[k].1, &dest[k].2) {
                                dest[k] = (state, value, candidate);
                            }
                        } else {
                            if dest.len() >= 10_000 {
                                return Err(Failure::Budget);
                            }
                            index.insert(state, dest.len());
                            dest.push((state, value, candidate));
                        }
                    }
                }
            }
        }
        if dest.is_empty() {
            return Err(Failure::Infeasible);
        }
        layer = dest;
        start = end;
    }
    layer
        .into_iter()
        .map(|(_, c, p)| (c, p))
        .min()
        .ok_or(Failure::Infeasible)
}

#[test]
#[ignore = "manual release benchmark"]
fn joint_benchmark() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for n in [4, 6, 8, 12, 16] {
        let notes: Vec<_> = (0..n)
            .map(|i| Note {
                p: 48 + (i * 7) % 25,
                on: i * 4,
                off: i * 4 + 3,
            })
            .collect();
        let pins = vec![None; notes.len()];
        let mut times = [Vec::new(), Vec::new()];
        for rep in 0..11 {
            let mut results = [None, None];
            for k in [rep % 2, 1 - rep % 2] {
                let start = std::time::Instant::now();
                let result = if k == 0 {
                    event_dp_full_path(&notes, &pins, &clock, DEFAULT, 1_000_000)
                } else {
                    event_dp(&notes, &pins, &clock, DEFAULT, 1_000_000)
                };
                let elapsed = start.elapsed().as_micros();
                if rep > 0 {
                    times[k].push(elapsed);
                }
                results[k] = Some(result.map(|v| v.0));
            }
            assert_eq!(results[0], results[1]);
            if rep == 0 {
                println!("notes={n} result={:?}", results[0]);
            }
        }
        for t in &mut times {
            t.sort_unstable();
        }
        println!(
            "notes={n} full_us={:?} backpointer_us={:?}",
            times[0], times[1]
        );
    }
}

#[derive(Debug, PartialEq, Eq)]
enum JointOutcome {
    Exact(i64, Vec<(usize, usize)>),
    FeasibleBudget(i64, Vec<(usize, usize)>),
}

// A budget failure is not an infeasibility proof. Return a replayed witness
// only after validating the physical shared-key constraint.
fn physical_anytime(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<JointOutcome, Failure> {
    validate_physical(notes, pins, clock, weights, budget)?;
    let upper = incumbent(notes, pins, clock, weights);
    match search_with_incumbent(
        notes,
        pins,
        clock,
        weights,
        SearchOptions {
            hand_costs: &[],
            hands: &[],
            budget,
            upper: upper.as_ref(),
            lower: false,
            beam: None,
            cross_weight: 0,
            limit: 1,
            diverse: false,
            release: false,
        },
    )
    .map(|mut paths| paths.remove(0))
    {
        Ok((c, path)) => Ok(JointOutcome::Exact(c, path)),
        Err(Failure::Budget) => upper
            .map(|(c, path)| JointOutcome::FeasibleBudget(c, path))
            .ok_or(Failure::Budget),
        Err(e) => Err(e),
    }
}

#[test]
fn anytime_status_and_witness() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    let notes: Vec<_> = (0..32)
        .map(|i| Note {
            p: 48 + (i * 7) % 25,
            on: i * 4,
            off: i * 4 + 3,
        })
        .collect();
    let pins = vec![None; notes.len()];
    let result = physical_anytime(&notes, &pins, &clock, DEFAULT, 1).unwrap();
    let JointOutcome::FeasibleBudget(c, path) = result else {
        panic!("expected budget witness");
    };
    assert!(c > 0);
    assert_eq!(replay_joint(&notes, &pins, &path, &clock, DEFAULT), Some(c));
    assert_eq!(
        physical_anytime(&notes, &pins, &clock, DEFAULT, 0),
        Err(Failure::Budget)
    );
    assert_eq!(
        physical_anytime(&notes, &[], &clock, DEFAULT, 1),
        Err(Failure::Invalid)
    );
    assert_eq!(
        physical_anytime(&[notes[0], notes[0]], &[None; 2], &clock, DEFAULT, 1),
        Err(Failure::Infeasible)
    );
    assert!(matches!(
        physical_anytime(&notes[..4], &pins[..4], &clock, DEFAULT, 1_000_000),
        Ok(JointOutcome::Exact(0, _))
    ));
    let impossible = [
        Note {
            p: 21,
            on: 0,
            off: 4,
        },
        Note {
            p: 60,
            on: 0,
            off: 4,
        },
        Note {
            p: 108,
            on: 0,
            off: 4,
        },
    ];
    assert_eq!(
        physical_anytime(&impossible, &[None; 3], &clock, DEFAULT, 1_000_000),
        Err(Failure::Infeasible)
    );
}

// Bounded-size heuristic entry point, independent of the exact DP note cap.
// A missing witness is not a proof of infeasibility.
fn long_incumbent(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    validate_joint_input(notes, pins, clock, weights)?;
    if notes.len() > 4096 {
        return Err(Failure::Budget);
    }
    validate_shared_keys(notes)?;
    incumbent(notes, pins, clock, weights).ok_or(Failure::Budget)
}

#[test]
fn long_incumbent_contract() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    let notes: Vec<_> = (0..1024)
        .map(|i| Note {
            p: 48 + (i * 7) % 25,
            on: i * 4,
            off: i * 4 + 3,
        })
        .collect();
    let pins = vec![None; notes.len()];
    let (c, path) = long_incumbent(&notes, &pins, &clock, DEFAULT).unwrap();
    assert_eq!(replay_joint(&notes, &pins, &path, &clock, DEFAULT), Some(c));
    assert_eq!(
        long_incumbent(&notes, &pins[..1], &clock, DEFAULT),
        Err(Failure::Invalid)
    );
    assert_eq!(
        long_incumbent(&[notes[0]; 2], &[None; 2], &clock, DEFAULT),
        Err(Failure::Infeasible)
    );
    assert_eq!(
        long_incumbent(&vec![notes[0]; 4097], &vec![None; 4097], &clock, DEFAULT),
        Err(Failure::Budget)
    );
}

// Only costs intrinsic to newly attacked notes: held notes can change wrist
// posture, so no wrist term is included in this relaxation.
fn attack_lower_bound(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    ids: &[usize],
    weights: Features,
) -> Option<i64> {
    if ids.len() > 10 {
        return None;
    }
    let mut best = None;
    for mask in 0..(1usize << ids.len()) {
        if !hands.is_empty() && !split_allowed(mask, ids, hands) {
            continue;
        }
        let mut groups = [vec![], vec![]];
        for (j, &i) in ids.iter().enumerate() {
            let h = (mask >> j) & 1;
            let p = if h == 1 { 124 - notes[i].p } else { notes[i].p };
            groups[h].push((p, i));
        }
        let mut total = 0;
        let mut feasible = true;
        for g in &mut groups {
            if g.is_empty() {
                continue;
            }
            if g.len() > 5 {
                feasible = false;
                break;
            }
            g.sort_unstable();
            let mut minimum = None;
            for fs in choices(&g.iter().map(|&(_, i)| pins[i]).collect::<Vec<_>>()) {
                let mut c = 0;
                let mut valid = true;
                for (j, &(p, _)) in g.iter().enumerate() {
                    if matches!(fs[j], 0 | 4) && matches!(p % 12, 1 | 3 | 6 | 8 | 10) {
                        c += weights[4];
                    }
                    for k in 0..j {
                        if let Some(v) = span(fs[k], fs[j], gap(g[k].0, p)) {
                            c += v * weights[0];
                        } else {
                            valid = false;
                            break;
                        }
                    }
                }
                if valid {
                    minimum = Some(minimum.map_or(c, |m: i64| m.min(c)));
                    if c == 0 {
                        break;
                    }
                }
            }
            if let Some(c) = minimum {
                total += c;
            } else {
                feasible = false;
                break;
            }
        }
        if feasible {
            if total == 0 {
                return Some(0);
            }
            best = Some(best.map_or(total, |m: i64| m.min(total)));
        }
    }
    best
}

#[test]
fn intrinsic_bound_is_admissible() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for seed in 0..32 {
        let notes: Vec<_> = (0..4)
            .map(|i| Note {
                p: 48 + (seed * 7 + i * 9) % 37,
                on: (i / 2) * 4,
                off: (i / 2) * 4 + 1 + (seed + i) % 7,
            })
            .collect();
        let pins = [Some(0), None, Some(4), None];
        for weights in [DEFAULT, [0; 9], [1, 3, 2, 7, 9, 4, 8, 2, 9]] {
            let expected = oracle(&notes, &pins, &clock, weights, 16);
            let actual = event_dp_bounds(&notes, &pins, &clock, weights, 1_000_000, true, true);
            assert_eq!(actual.as_ref().map(|v| v.0), expected.as_ref().map(|v| v.0));
            if let Ok((c, path)) = actual {
                let lb = attack_lower_bound(&notes, &pins, &[], &[0, 1], weights).unwrap()
                    + attack_lower_bound(&notes, &pins, &[], &[2, 3], weights).unwrap();
                assert!(lb <= c);
                assert_eq!(replay_joint(&notes, &pins, &path, &clock, weights), Some(c));
            }
        }
    }
}

#[test]
#[ignore = "manual release benchmark"]
fn suffix_benchmark() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for chord in [false, true] {
        for n in [8, 16, 32, 64] {
            let notes: Vec<_> = (0..n)
                .map(|i| Note {
                    p: 48 + (i * 7) % 25,
                    on: if chord { (i / 2) * 4 } else { i * 4 },
                    off: if chord { (i / 2) * 4 + 3 } else { i * 4 + 3 },
                })
                .collect();
            let pins: Vec<_> = (0..n)
                .map(|i| if chord && i % 3 == 0 { Some(0) } else { None })
                .collect();
            let mut times = [vec![], vec![]];
            let mut results = [None, None];
            for rep in 0..6 {
                for k in [rep % 2, 1 - rep % 2] {
                    let start = std::time::Instant::now();
                    let result =
                        event_dp_bounds(&notes, &pins, &clock, DEFAULT, 1_000_000, true, k == 1);
                    let us = start.elapsed().as_micros();
                    if let Ok((c, ref path)) = result {
                        assert_eq!(replay_joint(&notes, &pins, path, &clock, DEFAULT), Some(c));
                    }
                    let status = result.map(|v| v.0);
                    if rep == 0 {
                        results[k] = Some(status);
                    } else {
                        assert_eq!(results[k].as_ref(), Some(&status));
                        times[k].push(us);
                    }
                }
            }
            if let [Some(Ok(a)), Some(Ok(b))] = &results {
                assert_eq!(a, b);
            }
            for t in &mut times {
                t.sort_unstable();
            }
            println!(
                "chord={chord} n={n} results={results:?} median_us={:?}",
                [times[0][2], times[1][2]]
            );
        }
    }
}

pub(crate) fn joint_beam(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    width: usize,
    budget: usize,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    joint_beam_cross(notes, pins, clock, weights, width, budget, 0)
}
pub(crate) fn joint_beam_cross(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    width: usize,
    budget: usize,
    cross_weight: i64,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    let limits = JointLimits {
        width,
        budget,
        candidates: 1,
        diverse: false,
    };
    joint_candidates(notes, pins, clock, weights, cross_weight, limits)
        .map(|mut paths| paths.remove(0))
}

pub(crate) const MAX_CANDIDATES: usize = 8;

/// Resource limits of a joint beam search, and how many candidates it returns.
#[derive(Clone, Copy)]
pub(crate) struct JointLimits {
    pub(crate) width: usize,
    pub(crate) budget: usize,
    pub(crate) candidates: usize,
    pub(crate) diverse: bool,
}

pub(crate) fn joint_candidates(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    cross_weight: i64,
    limits: JointLimits,
) -> Result<Vec<Candidate>, Failure> {
    joint_candidates_with_hands(notes, pins, &[], clock, weights, cross_weight, limits)
}

/// `joint_candidates` where `hands[i]`, when set, fixes note `i` to the right
/// (0) or left (1) hand. Empty `hands` pins nothing.
pub(crate) fn joint_candidates_with_hands(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    cross_weight: i64,
    limits: JointLimits,
) -> Result<Vec<Candidate>, Failure> {
    candidates_impl(
        notes,
        pins,
        hands,
        clock,
        weights,
        cross_weight,
        limits,
        false,
        &[],
    )
    .map(|(paths, _)| paths)
}

pub(crate) fn joint_candidates_guided(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    cross_weight: i64,
    guidance: (JointLimits, &[[i64; 2]]),
) -> Result<Vec<Candidate>, Failure> {
    let (limits, hand_costs) = guidance;
    candidates_impl(
        notes,
        pins,
        hands,
        clock,
        weights,
        cross_weight,
        limits,
        false,
        hand_costs,
    )
    .map(|(paths, _)| paths)
}

/// A held note let go early: its index and the onset of the attack it ends at.
pub(crate) type Release = (usize, i32);

/// `joint_candidates_with_hands` that may let go of a held note where it blocks an
/// attack of its hand, at the penalty of an early release in the fixed-hand
/// search for each. Returns the candidates with the release of each such note
/// (its index and the attack's onset); the costs are those of the notes ended
/// there, without the penalty. The releases are those of the cheapest candidate,
/// and only the candidates that are valid with them are kept.
pub(crate) fn joint_candidates_releasing(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    cross_weight: i64,
    limits: JointLimits,
) -> Result<(Vec<Candidate>, Vec<Release>), Failure> {
    candidates_impl(
        notes,
        pins,
        hands,
        clock,
        weights,
        cross_weight,
        limits,
        true,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
fn candidates_impl(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    cross_weight: i64,
    limits: JointLimits,
    release: bool,
    hand_costs: &[[i64; 2]],
) -> Result<(Vec<Candidate>, Vec<Release>), Failure> {
    if !hand_costs.is_empty()
        && (hand_costs.len() != notes.len()
            || hand_costs
                .iter()
                .flatten()
                .any(|&c| !(0..=100).contains(&c)))
    {
        return Err(Failure::Invalid);
    }
    let learned_cost = |path: &[(usize, usize)]| -> i64 {
        path.iter()
            .enumerate()
            .map(|(i, &(h, _))| hand_costs.get(i).map_or(0, |c| c[h]))
            .sum()
    };
    validate_hands(notes, hands)?;
    let JointLimits {
        width,
        budget,
        candidates: limit,
        diverse,
    } = limits;
    if !(1..=MAX_CANDIDATES).contains(&limit) || !(0..=1000).contains(&cross_weight) {
        return Err(Failure::Invalid);
    }
    validate_joint_input(notes, pins, clock, weights)?;
    if notes.len() > 4096 || !(1..=128).contains(&width) || !(1..=20_000_000).contains(&budget) {
        return Err(Failure::Budget);
    }
    validate_shared_keys(notes)?;
    let mut paths = search_with_incumbent(
        notes,
        pins,
        clock,
        weights,
        SearchOptions {
            hand_costs,
            hands,
            budget,
            upper: None,
            lower: false,
            beam: Some(width),
            cross_weight,
            limit,
            diverse,
            release,
        },
    )?;
    let mut releases = vec![];
    // The usual search checks its candidates against the notes as given, uncopied.
    let mut ended = std::borrow::Cow::Borrowed(notes);
    if release {
        let (_, first) = paths.first().ok_or(Failure::Invalid)?;
        releases = blocking_releases(notes, first).ok_or(Failure::Invalid)?;
        let owned = ended.to_mut();
        for &(i, at) in &releases {
            owned[i].off = at;
        }
        let penalty = relaxed_cost(RELAXATION, weights, [releases.len() as i64, 0]);
        let mut kept = vec![];
        for (rank, (c, path)) in paths.into_iter().enumerate() {
            // Another candidate is kept only if it is valid with these releases.
            let Some(base) = replay_joint(&ended, pins, &path, clock, weights) else {
                if rank == 0 {
                    return Err(Failure::Invalid);
                }
                continue;
            };
            let crossed = inverted_pairs(&ended, &path).ok_or(Failure::Invalid)? as i64;
            let total = base + cross_weight * crossed + learned_cost(&path);
            if rank == 0 && total + penalty != c {
                return Err(Failure::Invalid);
            }
            kept.push((total, path));
        }
        // Stable: equal costs keep the search's order.
        kept.sort_by_key(|(c, _)| *c);
        paths = kept;
    }
    for (c, path) in &paths {
        let pinned = path
            .iter()
            .enumerate()
            .all(|(i, &(h, _))| hands.get(i).copied().flatten().is_none_or(|p| p == h));
        if !pinned {
            return Err(Failure::Invalid);
        }
        if replay_joint(&ended, pins, path, clock, weights)
            .zip(inverted_pairs(&ended, path))
            .map(|(base, n)| base + cross_weight * n as i64 + learned_cost(path))
            != Some(*c)
        {
            return Err(Failure::Invalid);
        }
    }
    Ok((paths, releases))
}

/// The held notes that `path` lets go of where they block an attack of their
/// hand, as the joint search with releases does: each note's index and the onset
/// of that attack, in the order of the notes. None if `path` does not fit `notes`.
fn blocking_releases(notes: &[Note], path: &[(usize, usize)]) -> Option<Vec<Release>> {
    if notes.len() != path.len() || path.iter().any(|&(h, f)| h > 1 || f > 4) {
        return None;
    }
    let mut releases = vec![];
    for hand in 0..2 {
        let group = hand_notes(notes, path, hand);
        let mut held: [Option<usize>; 5] = [None; 5];
        let mut start = 0;
        while start < group.len() {
            let on = group[start].1.on;
            let end = start + group[start..].partition_point(|(_, n)| n.on == on);
            if end - start > 5 {
                return None;
            }
            for h in &mut held {
                if h.is_some_and(|k| group[k].1.off <= on) {
                    *h = None;
                }
            }
            let mut fingers = [0; 5];
            for (slot, (i, _)) in fingers.iter_mut().zip(&group[start..end]) {
                *slot = path[*i].1;
            }
            let ns: Vec<_> = group[start..end].iter().map(|(_, n)| *n).collect();
            let mut keys = [None; 5];
            for (key, k) in keys.iter_mut().zip(held) {
                *key = k.map(|k| group[k].1);
            }
            let attack = Attack {
                notes: &ns,
                ms: 0,
                next: i32::MAX,
            };
            let released = attack.release_blocking(&mut keys, fingers);
            for (j, h) in held.iter_mut().enumerate() {
                if released >> j & 1 == 1 {
                    let k = h.take()?;
                    releases.push((group[k].0, on));
                }
            }
            for (k, &f) in (start..end).zip(&fingers) {
                held[f] = Some(k);
            }
            start = end;
        }
    }
    releases.sort_unstable();
    Some(releases)
}

#[test]
fn distinct_histories_survive_state_merges() {
    // A final two-hand chord erases differences in both hands' previous
    // positions. With pinned fingers there are only two final states.
    let notes =
        [(60, 0), (62, 1), (61, 2), (36, 3), (84, 3)].map(|(p, on)| Note { p, on, off: on + 1 });
    let pins = [Some(0); 5];
    let clock = Clock::default();
    let run = |k| {
        let limits = JointLimits {
            width: 128,
            budget: 100_000,
            candidates: k,
            diverse: false,
        };
        joint_candidates(&notes, &pins, &clock, DEFAULT, 20, limits).unwrap()
    };
    let paths = run(8);
    assert_eq!(paths.len(), 8);
    assert_eq!(paths, run(8));
    assert_eq!(paths[..1], run(1));
    // Enumerate every hand sequence, including crossing costs. All states
    // fit the beam here, so the best eight costs must match exactly.
    let mut expected = Vec::new();
    for mask in 0..32 {
        let path: Vec<_> = (0..5).map(|i| ((mask >> i) & 1usize, 0usize)).collect();
        if let Some(c) = replay_joint(&notes, &pins, &path, &clock, DEFAULT) {
            expected.push(c + 20 * inverted_pairs(&notes, &path).unwrap() as i64);
        }
    }
    expected.sort();
    assert_eq!(paths.iter().map(|p| p.0).collect::<Vec<_>>(), expected[..8]);
    let hands: std::collections::HashSet<Vec<_>> = paths
        .iter()
        .map(|(_, path)| path.iter().map(|p| p.0).collect())
        .collect();
    assert_eq!(hands.len(), 8);
    assert!(matches!(
        joint_candidates(
            &notes,
            &pins,
            &clock,
            DEFAULT,
            20,
            JointLimits {
                width: 128,
                budget: 1,
                candidates: 8,
                diverse: false,
            },
        ),
        Err(Failure::TransitionLimit { tick: 0 })
    ));
}

#[test]
fn prefix_budget_preserves_the_full_physical_beam() {
    assert_eq!(prefix_capacity(8, 64, 1000), 8);
    assert_eq!(prefix_capacity(8, 128, 4096), 1);
    for onsets in [1, 975, 1954, 4096] {
        for width in 1..=128 {
            assert!(prefix_capacity(8, width, onsets) * width * onsets <= TRACE_LIMIT);
        }
    }
}

#[test]
fn joint_beam_long_replay() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    let notes: Vec<_> = (0..1024)
        .map(|i| Note {
            p: 48 + (i * 7) % 25,
            on: i * 4,
            off: i * 4 + 3,
        })
        .collect();
    let pins = vec![None; notes.len()];
    let result = joint_beam(&notes, &pins, &clock, DEFAULT, 16, 2_000_000).unwrap();
    assert_eq!(
        replay_joint(&notes, &pins, &result.1, &clock, DEFAULT),
        Some(result.0)
    );
    assert_eq!(
        joint_beam(&notes, &pins, &clock, DEFAULT, 16, 2_000_000),
        Ok(result)
    );
    assert_eq!(
        joint_beam(&notes, &pins, &clock, DEFAULT, 16, 1),
        Err(Failure::TransitionLimit { tick: 0 })
    );
}

// Ten notes of C. P. E. Bach H.186 held 80 ms longer, as in a legato performance:
// at tick 480 the left hand still holds 53 and 61 and the right 80 while 45 and 85
// are struck. Held, no split reaches both.
#[cfg(test)]
fn held_into_a_leap() -> Vec<Note> {
    [
        (53, 0, 240),
        (56, 0, 317),
        (85, 0, 137),
        (83, 60, 317),
        (81, 240, 377),
        (53, 240, 557),
        (61, 240, 557),
        (80, 300, 557),
        (85, 480, 677),
        (45, 480, 1037),
    ]
    .map(|(p, on, off)| Note { p, on, off })
    .to_vec()
}

#[test]
fn releasing_lets_go_only_of_the_notes_that_block() {
    let notes = held_into_a_leap();
    let pins = vec![None; notes.len()];
    let clock = Clock {
        divisions: 480,
        ..Clock::default()
    };
    let limits = |diverse| JointLimits {
        width: 16,
        budget: 20_000_000,
        candidates: 1,
        diverse,
    };
    for diverse in [false, true] {
        assert_eq!(
            joint_candidates_with_hands(&notes, &pins, &[], &clock, DEFAULT, 20, limits(diverse)),
            Err(Failure::BeamExhausted {
                tick: 480,
                pitches: vec![45, 85]
            })
        );
    }
    let (paths, releases) =
        joint_candidates_releasing(&notes, &pins, &[], &clock, DEFAULT, 20, limits(false)).unwrap();
    let (cost, path) = &paths[0];
    // The left hand lets go of 53 and 61 to reach 45; the right keeps 80 under 85.
    assert_eq!(releases, [(5, 480), (6, 480)]);
    assert_eq!(
        path.iter().map(|&(h, _)| h).collect::<Vec<_>>(),
        [1, 1, 0, 0, 0, 1, 1, 0, 0, 1]
    );
    assert_eq!(blocking_releases(&notes, path), Some(releases.clone()));
    // The cost is that of the notes ended there, without the penalty.
    let mut ended = notes.clone();
    for &(i, at) in &releases {
        ended[i].off = at;
    }
    let crossed = inverted_pairs(&ended, path).unwrap() as i64;
    assert_eq!(
        Some(*cost),
        replay_joint(&ended, &pins, path, &clock, DEFAULT).map(|c| c + 20 * crossed)
    );
    // With them ended there, the usual search needs no release.
    assert!(
        joint_candidates_with_hands(&ended, &pins, &[], &clock, DEFAULT, 20, limits(false)).is_ok()
    );
    assert_eq!(blocking_releases(&ended, path), Some(vec![]));
    // Pins still bind, here at the cost of a crossing and one more release.
    let mut hands = vec![None; notes.len()];
    hands[9] = Some(0);
    let (pinned, more) =
        joint_candidates_releasing(&notes, &pins, &hands, &clock, DEFAULT, 20, limits(false))
            .unwrap();
    assert_eq!(pinned[0].1[9].0, 0);
    assert_eq!(more, [(5, 480), (6, 480), (7, 480)]);
    // A path that does not fit the notes has no releases.
    assert_eq!(blocking_releases(&notes, &path[1..]), None);
}

#[test]
fn releasing_never_widens_one_attack() {
    // A chord wider than one hand can stretch is not made playable by letting go.
    let notes = [(40, 0, 100), (60, 0, 100), (61, 0, 100)].map(|(p, on, off)| Note { p, on, off });
    let pins = [Some(0), Some(4), None];
    let hands = [Some(1), Some(1), Some(1)];
    let limits = JointLimits {
        width: 16,
        budget: 1_000_000,
        candidates: 1,
        diverse: false,
    };
    assert!(matches!(
        joint_candidates_releasing(&notes, &pins, &hands, &Clock::default(), DEFAULT, 0, limits),
        Err(Failure::BeamExhausted { tick: 0, .. })
    ));
}

#[test]
fn wide_final_chord_intrinsic_infeasibility() {
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    let notes: Vec<_> = [38, 45, 54, 62, 66, 69, 74]
        .into_iter()
        .map(|p| Note { p, on: 0, off: 8 })
        .collect();
    let pins = vec![None; notes.len()];
    let ids: Vec<_> = (0..notes.len()).collect();
    assert_eq!(attack_lower_bound(&notes, &pins, &[], &ids, DEFAULT), None);
    assert_eq!(
        oracle(&notes, &pins, &clock, DEFAULT, 128),
        Err(Failure::Infeasible)
    );
    assert_eq!(
        event_dp(&notes, &pins, &clock, DEFAULT, 1_000_000),
        Err(Failure::Infeasible)
    );
}

// Diagnostic only: count inverted simultaneous key pairs, not anatomical collisions.
// Endpoints are half-open; each pair is counted once.
pub(crate) fn inverted_pairs(notes: &[Note], path: &[(usize, usize)]) -> Option<usize> {
    if !diagnostic_input(notes, path) {
        return None;
    }
    let mut order: Vec<_> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, i));
    let mut active: Vec<usize> = vec![];
    let mut count = 0;
    for i in order {
        let n = notes[i];
        active.retain(|&j| notes[j].off > n.on);
        for &j in &active {
            let (a, b) = (path[i].0, path[j].0);
            if (a == 0 && b == 1 && n.p < notes[j].p) || (a == 1 && b == 0 && n.p > notes[j].p) {
                count += 1;
            }
        }
        active.push(i);
    }
    Some(count)
}
/// Notes and a path that the pair diagnostics accept: one hand and finger per
/// note, keys of the piano, positive lengths.
fn diagnostic_input(notes: &[Note], path: &[(usize, usize)]) -> bool {
    notes.len() == path.len()
        && notes.len() <= 4096
        && notes
            .iter()
            .all(|n| n.on >= 0 && n.off > n.on && (21..=108).contains(&n.p))
        && path.iter().all(|&(h, f)| h <= 1 && f <= 4)
}

/// Pairs of notes sounding together in different hands whose keys are in order
/// (left below right) but whose hands still overlap even at their most
/// compressed: the right thumb is at least `thumb_min_distance` below its finger,
/// the left thumb at least that far above its finger, and the two thumbs cross by
/// a semitone or more (#313). Each pair as the onsets of its earlier and later
/// attack. Sounding together is half-open, as in `inverted_pairs`; a diagnostic,
/// not a cost. The distances are Parncutt's practical minimums in semitones,
/// whatever span table the search used, and an overlap is no proof of a
/// collision: one hand can pass over the other at a different depth on the keys.
pub(crate) fn finger_overlaps(notes: &[Note], path: &[(usize, usize)]) -> Option<Vec<(i32, i32)>> {
    if !diagnostic_input(notes, path) {
        return None;
    }
    let mut order: Vec<usize> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, i));
    let mut active: Vec<usize> = vec![];
    let mut found = vec![];
    for i in order {
        let n = notes[i];
        active.retain(|&j| notes[j].off > n.on);
        for &j in &active {
            let (right, left) = match (path[i].0, path[j].0) {
                (0, 1) => (i, j),
                (1, 0) => (j, i),
                _ => continue,
            };
            let (r, l) = (notes[right], notes[left]);
            if l.p > r.p {
                continue; // counted by `inverted_pairs`
            }
            let right_thumb = r.p - super::thumb_min_distance(path[right].1);
            let left_thumb = l.p + super::thumb_min_distance(path[left].1);
            if left_thumb > right_thumb {
                found.push((notes[j].on, n.on));
            }
        }
        active.push(i);
    }
    Some(found)
}
#[test]
fn finger_overlaps_contract() {
    let note = |p, on, off| Note { p, on, off };
    // A4 and G#4 together: index fingers of both hands collide, thumbs do not.
    let notes = [note(69, 0, 4), note(68, 2, 6)];
    assert_eq!(
        finger_overlaps(&notes, &[(0, 1), (1, 1)]),
        Some(vec![(0, 2)])
    );
    assert_eq!(finger_overlaps(&notes, &[(0, 0), (1, 1)]), Some(vec![]));
    assert_eq!(finger_overlaps(&notes, &[(0, 1), (1, 0)]), Some(vec![]));
    // Same hand, or not sounding together (half-open), is no pair.
    assert_eq!(finger_overlaps(&notes, &[(0, 1), (0, 2)]), Some(vec![]));
    let apart = [note(69, 0, 2), note(68, 2, 6)];
    assert_eq!(finger_overlaps(&apart, &[(0, 1), (1, 1)]), Some(vec![]));
    // A whole tone apart leaves room for both compressed hands.
    let tone = [note(70, 0, 4), note(68, 0, 4)];
    assert_eq!(finger_overlaps(&tone, &[(0, 1), (1, 1)]), Some(vec![]));
    // Inverted keys are `inverted_pairs`, not overlaps.
    assert_eq!(finger_overlaps(&notes, &[(1, 1), (0, 1)]), Some(vec![]));
    assert_eq!(finger_overlaps(&notes, &[(0, 1)]), None);
}
#[test]
fn inverted_pairs_contract() {
    let notes = [
        Note {
            p: 72,
            on: 0,
            off: 4,
        },
        Note {
            p: 60,
            on: 2,
            off: 6,
        },
        Note {
            p: 50,
            on: 4,
            off: 8,
        },
    ];
    assert_eq!(inverted_pairs(&notes, &[(1, 0), (0, 0), (0, 1)]), Some(1));
    assert_eq!(inverted_pairs(&notes, &[(0, 0), (1, 0), (1, 1)]), Some(0));
    assert_eq!(inverted_pairs(&notes, &[(0, 0)]), None);
}

fn new_inversions(old: &JointState, ns: &[Vec<Note>; 2]) -> i64 {
    let mut n = 0;
    for r in &ns[0] {
        for l in &ns[1] {
            n += i64::from(r.p < 124 - l.p);
        }
        for l in old.hands[1].held.iter().flatten() {
            n += i64::from(r.p < 124 - l.p);
        }
    }
    for l in &ns[1] {
        for r in old.hands[0].held.iter().flatten() {
            n += i64::from(r.p < 124 - l.p);
        }
    }
    n
}
#[test]
fn crossing_penalty_replay() {
    let notes: Vec<_> = (0..24)
        .map(|i| Note {
            p: 48 + (i * 11) % 36,
            on: i * 2,
            off: i * 2 + 3,
        })
        .collect();
    let pins = vec![None; notes.len()];
    let clock = Clock {
        divisions: 8,
        ..Default::default()
    };
    for w in [0, 1, 10, 100] {
        let (c, path) = joint_beam_cross(&notes, &pins, &clock, DEFAULT, 16, 2_000_000, w).unwrap();
        assert_eq!(
            c,
            replay_joint(&notes, &pins, &path, &clock, DEFAULT).unwrap()
                + w * inverted_pairs(&notes, &path).unwrap() as i64
        );
    }
}

#[test]
fn beam_exhaustion_diagnostic() {
    let notes = [
        Note {
            p: 21,
            on: 4,
            off: 8,
        },
        Note {
            p: 60,
            on: 4,
            off: 8,
        },
        Note {
            p: 108,
            on: 4,
            off: 8,
        },
    ];
    assert_eq!(
        joint_beam(
            &notes,
            &[None; 3],
            &Clock {
                divisions: 4,
                ..Default::default()
            },
            DEFAULT,
            16,
            100000
        ),
        Err(Failure::BeamExhausted {
            tick: 4,
            pitches: vec![21, 60, 108]
        })
    );
}

/// Necessary condition only: ignore held notes and transitions.
pub(crate) fn preflight_attacks(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
) -> Result<(), Failure> {
    preflight_attacks_with_hands(notes, pins, &[], clock, weights)
}

/// `preflight_attacks` that only tries hand splits respecting `hands`.
pub(crate) fn preflight_attacks_with_hands(
    notes: &[Note],
    pins: &[Option<usize>],
    hands: &[Option<usize>],
    clock: &Clock,
    weights: Features,
) -> Result<(), Failure> {
    validate_joint_input(notes, pins, clock, weights)?;
    validate_hands(notes, hands)?;
    if notes.len() > 4096 {
        return Err(Failure::Budget);
    }
    validate_shared_keys(notes)?;
    let mut order: Vec<_> = (0..notes.len()).collect();
    order.sort_by_key(|&i| (notes[i].on, notes[i].p, i));
    let mut cache = std::collections::HashSet::new();
    let mut start = 0;
    while start < order.len() {
        let tick = notes[order[start]].on;
        let end = start + order[start..].partition_point(|&i| notes[i].on == tick);
        let ids = &order[start..end];
        // Single notes always admit a valid finger under validated inputs.
        let signature: Vec<_> = ids
            .iter()
            .map(|&i| (notes[i].p, pins[i], hands.get(i).copied().flatten()))
            .collect();
        if ids.len() > 1
            && cache.insert(signature)
            && attack_lower_bound(notes, pins, hands, ids, [0; 9]).is_none()
        {
            return Err(Failure::IntrinsicAttack {
                tick,
                pitches: ids.iter().map(|&i| notes[i].p).collect(),
            });
        }
        start = end;
    }
    Ok(())
}
#[test]
fn preflight_attack_contract() {
    let clock = Clock {
        divisions: 4,
        ..Clock::default()
    };
    let notes = [
        Note {
            p: 21,
            on: 4,
            off: 8,
        },
        Note {
            p: 60,
            on: 4,
            off: 8,
        },
        Note {
            p: 108,
            on: 4,
            off: 8,
        },
    ];
    assert_eq!(
        preflight_attacks(&notes, &[None; 3], &clock, DEFAULT),
        Err(Failure::IntrinsicAttack {
            tick: 4,
            pitches: vec![21, 60, 108]
        })
    );
    assert_eq!(
        preflight_attacks(&notes[..2], &[None; 2], &clock, DEFAULT),
        Ok(())
    );
}

#[test]
fn preflight_matches_exhaustive_single_attacks() {
    let clock = Clock {
        divisions: 4,
        ..Clock::default()
    };
    for seed in 0..96 {
        let mut notes: Vec<_> = (0..4)
            .map(|i| Note {
                p: 21 + (seed * 13 + i * 17) % 88,
                on: 4,
                off: 8,
            })
            .collect();
        notes.sort_by_key(|n| n.p);
        let pins: Vec<_> = (0..4)
            .map(|i| {
                if (seed + i) % 3 == 0 {
                    Some(((seed + i) % 5) as usize)
                } else {
                    None
                }
            })
            .collect();
        let expected = oracle(&notes, &pins, &clock, DEFAULT, 16).is_ok();
        assert_eq!(
            preflight_attacks(&notes, &pins, &clock, DEFAULT).is_ok(),
            expected,
            "seed {seed}"
        );
    }
}

#[test]
fn hand_pins_restrict_joint_splits() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let notes = [(60, 0), (64, 4), (67, 8)].map(|(p, on)| Note { p, on, off: on + 4 });
    let pins = [None; 3];
    let limits = JointLimits {
        width: 16,
        budget: 1_000_000,
        candidates: 1,
        diverse: false,
    };
    let free = joint_candidates(&notes, &pins, &clock, DEFAULT, 0, limits).unwrap();
    assert_eq!(free[0].1[0].0, 0);
    let hands = [Some(1), None, None];
    let pinned =
        joint_candidates_with_hands(&notes, &pins, &hands, &clock, DEFAULT, 0, limits).unwrap();
    assert_eq!(pinned[0].1[0].0, 1);
    // Pins may only be empty or one per note, each 0 or 1.
    for bad in [&[Some(1)][..], &[Some(2), None, None][..]] {
        assert_eq!(
            joint_candidates_with_hands(&notes, &pins, bad, &clock, DEFAULT, 0, limits),
            Err(Failure::Invalid)
        );
        assert_eq!(
            preflight_attacks_with_hands(&notes, &pins, bad, &clock, DEFAULT),
            Err(Failure::Invalid)
        );
    }
    // A wide chord passes the preflight only when its split is free.
    let chord = [(24, 0), (74, 0)].map(|(p, on)| Note { p, on, off: on + 4 });
    assert!(preflight_attacks(&chord, &[None; 2], &clock, DEFAULT).is_ok());
    assert!(matches!(
        preflight_attacks_with_hands(&chord, &[None; 2], &[Some(0), Some(0)], &clock, DEFAULT),
        Err(Failure::IntrinsicAttack { tick: 0, .. })
    ));
}
