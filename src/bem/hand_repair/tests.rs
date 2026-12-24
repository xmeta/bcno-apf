use super::*;

fn zeros(n: usize) -> String {
    vec!["0"; n].join(" ")
}
fn row(v: &[f32]) -> String {
    v.iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}
fn hand_model(bias: &str) -> Hands {
    let mut rows = vec!["BEM-1-hands-v1".into(), "1 1 1".into()];
    rows.extend([
        zeros(98 * 96),
        zeros(96),
        zeros(96 * 4),
        zeros(4),
        zeros(4),
        zeros(96 * 4),
        zeros(4),
        zeros(4),
        zeros(2),
        bias.into(),
    ]);
    Hands::decode(rows.join("\n").as_bytes()).unwrap()
}
fn cross_model() -> Learned {
    // A minimal, opaque coefficient fixture with one opposite-side feature.
    let mut rows = vec!["BEM-1-networks-v1".into(), "1".into(), "lstm 1 1 1".into()];
    let mut inner = vec![0.; 118 * 96];
    inner[(98 + 5) * 96] = 1.;
    let mut forward = vec![0.; 96 * 4];
    forward[2] = 8.;
    let mut output = vec![0.; 60];
    output[0] = 8.;
    rows.extend([
        row(&inner),
        zeros(96),
        row(&forward),
        zeros(4),
        row(&[4., -4., 0., 4.]),
        zeros(96 * 4),
        zeros(4),
        zeros(4),
        row(&output),
        zeros(30),
        zeros(2 * 49 * 4 * 25),
        zeros(49 * 125),
    ]);
    Learned::decode(rows.join("\n").as_bytes()).unwrap()
}
fn clock() -> Clock {
    let mut c = Clock {
        divisions: 480,
        ..Clock::default()
    };
    c.changes.insert(2, 83.);
    c
}
fn limits(transitions: u64) -> RepairLimits {
    RepairLimits {
        transitions,
        states: 1000,
        trace: 1_000_000,
        candidates: 256,
        queue: 1000,
        indices: 100_000,
    }
}

// Existing public strict API, with a separate direct scatter and no new budget.
fn legacy(
    p: &Prepared,
    scores: &[Score],
    hands: &[bool],
    c: &Clock,
    model: &Learned,
) -> Option<Verified> {
    let parts = parts(&p.canonical, hands).ok()?;
    let mut assignments = vec![None; hands.len()];
    let mut native_cost = [0; 2];
    for h in 0..2 {
        let part = &parts[h];
        let plan = super::super::solve_history(
            &part.notes,
            &part.pins,
            c,
            None,
            super::super::DEFAULT,
            false,
            Some((model, &parts[1 - h].notes)),
        )
        .ok()?;
        if !plan.relaxed.is_empty() || plan.path.len() != part.order.len() {
            return None;
        }
        native_cost[h] = plan.total_cost;
        for (&i, f) in part.order.iter().zip(plan.path) {
            assignments[i] = Some(Assignment {
                attack: p.canonical.attacks()[i],
                hand: h == 1,
                finger: u8::try_from(f).ok()?,
            });
        }
    }
    let output = p
        .canonical
        .scatter(hands, &assignments.into_iter().collect::<Option<Vec<_>>>()?)
        .ok()?;
    let loss = scores
        .iter()
        .zip(hands)
        .filter(|(s, h)| (s.logit > 0.) != **h)
        .fold(Loss::ZERO, |a, (s, _)| {
            a.checked_add(Loss::from_f32(s.logit).unwrap()).unwrap()
        });
    Some(Verified {
        output,
        native_cost,
        hand_loss: loss,
    })
}

fn reference(p: &Prepared, hm: &Hands, c: &Clock, model: &Learned) -> Verdict {
    let scores = p.score(hm, c).unwrap();
    let base = hm.assign(&p.input, c).unwrap();
    assert_eq!(base, scores.iter().map(|s| s.baseline).collect::<Vec<_>>());
    if let Some(v) = legacy(p, &scores, &base, c, model) {
        return Verdict::Preserved(v);
    }
    let best = (0..1usize << scores.len())
        .filter_map(|m| {
            let hands = (0..scores.len())
                .map(|i| m >> i & 1 != 0)
                .collect::<Vec<_>>();
            if scores
                .iter()
                .zip(&hands)
                .any(|(s, h)| s.attack.lock.is_some_and(|a| a != *h))
            {
                return None;
            }
            let v = legacy(p, &scores, &hands, c, model)?;
            Some((v.hand_loss, hands, v))
        })
        .min_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    match best {
        Some((_, _, v)) => Verdict::RepairedOptimal(v),
        None => Verdict::Rejected(Failure::GeometryInfeasible),
    }
}

#[test]
fn strict_first_actual_model_and_shared_budget() {
    let model = cross_model();
    let right = hand_model("-1");
    let left = hand_model("1");
    let c = clock();
    let weights = super::super::DEFAULT;
    let mut seed = 1234567u32;
    let mut rand = |n: u32| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 12) % n
    };
    let mut counts = [0; 3];
    let mut exacts = 0;
    let mut lows = 0;
    let mut ids = 0;
    for k in 0..130u64 {
        let hm = if k % 2 == 0 { &right } else { &left };
        let mut src = vec![];
        for i in 0..(1 + rand(5)) {
            let on = rand(5) as i32;
            let off = on + 1 + rand(3) as i32;
            let p = 46 + rand(33) as i32;
            let pin = (rand(3) == 0).then(|| rand(5) as u8);
            src.push(Source {
                id: k * 100 + i as u64 * 2,
                on,
                off,
                p,
                pin,
                lock: None,
            });
            if rand(3) == 0 {
                src.push(Source {
                    id: k * 100 + i as u64 * 2 + 1,
                    on,
                    off,
                    p,
                    pin: None,
                    lock: None,
                });
            }
        }
        if k % 13 == 0 {
            let locked = k % 2 == 1;
            src = vec![
                Source {
                    id: k * 100,
                    on: 0,
                    off: 3,
                    p: 60,
                    pin: Some(0),
                    lock: Some(locked),
                },
                Source {
                    id: k * 100 + 1,
                    on: 1,
                    off: 3,
                    p: 65,
                    pin: Some(0),
                    lock: Some(locked),
                },
            ];
        }
        let Ok(p) = Prepared::new(&src) else {
            continue;
        };
        let want = reference(&p, hm, &c, &model);
        let got = solve(&src, hm, Some(&model), &c, weights, limits(1_000_000));
        assert_eq!(got.verdict, want, "case {k}");
        let u = got.usage;
        assert_eq!(u.baseline + u.geometry + u.replay + u.remaining, 1_000_000);
        match &got.verdict {
            Verdict::Preserved(v) => {
                counts[0] += 1;
                assert!(!u.repair_attempted && u.geometry == 0 && u.replay == 0);
                ids += v.output.len();
            }
            Verdict::RepairedOptimal(v) => {
                counts[1] += 1;
                assert!(u.repair_attempted);
                ids += v.output.len();
            }
            Verdict::Rejected(Failure::GeometryInfeasible) => {
                counts[2] += 1;
                assert!(u.repair_attempted && u.replay == 0);
            }
            _ => panic!("{got:?}"),
        }
        let spent = u.baseline + u.geometry + u.replay;
        if spent > 0 {
            let exact = solve(&src, hm, Some(&model), &c, weights, limits(spent));
            assert_eq!(exact.verdict, got.verdict);
            assert_eq!(exact.usage.remaining, 0);
            exacts += 1;
        }
        if let Verdict::Preserved(v) | Verdict::RepairedOptimal(v) = &got.verdict {
            for (s, o) in src.iter().zip(&v.output) {
                assert_eq!(s.id, o.id);
                assert!(s.pin.is_none_or(|f| f == o.finger));
                assert!(s.lock.is_none_or(|h| h == o.hand));
            }
            if spent > 1 {
                let low = solve(&src, hm, Some(&model), &c, weights, limits(spent - 1));
                assert!(matches!(
                    low.verdict,
                    Verdict::Rejected(Failure::NativeLimit { .. } | Failure::GeometryLimit { .. })
                ));
                lows += 1;
            }
        }
        if u.baseline > 1 {
            let low = solve(&src, hm, Some(&model), &c, weights, limits(u.baseline - 1));
            assert!(matches!(
                low.verdict,
                Verdict::Rejected(Failure::NativeLimit {
                    stage: Stage::Baseline,
                    ..
                })
            ));
            assert!(
                !low.usage.repair_attempted && low.usage.geometry == 0 && low.usage.replay == 0
            );
        }
    }
    assert_eq!(counts, [70, 43, 12]);
    assert_eq!(exacts, 125);
    assert_eq!(lows, 103);
    assert_eq!(ids, 451);
}

#[test]
fn explicit_locks_and_source_errors_are_not_repaired() {
    let hm = hand_model("-1");
    let c = clock();
    let w = super::super::DEFAULT;
    let source = Source {
        id: 1,
        on: 0,
        off: 2,
        p: 60,
        pin: Some(0),
        lock: Some(true),
    };
    let go = |src: &[Source], limits: RepairLimits| solve(src, &hm, None, &c, w, limits);
    let r = go(&[source], limits(99));
    assert_eq!(r.verdict, Verdict::Rejected(Failure::BaselineLockMismatch));
    assert_eq!(
        r.usage,
        Usage {
            baseline: 0,
            geometry: 0,
            replay: 0,
            remaining: 99,
            repair_attempted: false
        }
    );
    for (other, want) in [
        (
            Source {
                on: 2,
                off: 3,
                ..source
            },
            Failure::DuplicateId,
        ),
        (
            Source {
                id: 2,
                on: 1,
                off: 3,
                ..source
            },
            Failure::UnsupportedOverlap,
        ),
        (
            Source {
                id: 2,
                pin: Some(1),
                ..source
            },
            Failure::PinConflict,
        ),
        (
            Source {
                id: 2,
                lock: Some(false),
                ..source
            },
            Failure::LockConflict,
        ),
    ] {
        let r = go(&[source, other], limits(99));
        assert_eq!(r.verdict, Verdict::Rejected(want));
        assert_eq!(r.usage.remaining, 99);
        assert!(!r.usage.repair_attempted);
    }
    assert_eq!(
        go(&[], limits(0)).verdict,
        Verdict::Rejected(Failure::InvalidInput)
    );
    let empty = go(&[], limits(99));
    assert!(
        matches!(empty.verdict,Verdict::Preserved(Verified{ref output,..}) if output.is_empty())
    );
    assert_eq!(empty.usage.remaining, 99);
}

#[test]
fn unproven_repair_is_not_published() {
    let hm = hand_model("-1");
    let c = clock();
    let weights = super::super::DEFAULT;
    let source = [
        Source {
            id: 1,
            on: 0,
            off: 4,
            p: 60,
            pin: Some(0),
            lock: None,
        },
        Source {
            id: 2,
            on: 1,
            off: 4,
            p: 64,
            pin: Some(0),
            lock: None,
        },
    ];
    let mut seen = false;
    for cap in 1..=6 {
        let r = solve(
            &source,
            &hm,
            None,
            &c,
            weights,
            RepairLimits {
                candidates: cap,
                ..limits(1000)
            },
        );
        if matches!(
            r.verdict,
            Verdict::Rejected(Failure::GeometryLimit {
                feasible_unproven: true
            })
        ) {
            seen = true;
            assert!(r.usage.repair_attempted && r.usage.replay == 0);
        }
    }
    assert!(
        seen,
        "the tied repair requires proving the equal-loss alternatives"
    );
}
