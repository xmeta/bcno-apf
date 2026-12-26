//! Read-only fixed-hand native parsed-clock/physical-attack comparison.
//! No conversion, solver or music generation.
use crate::bem::Clock;

pub(super) type DiagnosticResult<T> = Result<T, String>;

pub(super) fn incomparable(reason: &str) -> String {
    format!("INCOMPARABLE: {reason}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Attack {
    pub(super) on: i32,
    pub(super) pitch: i32,
    pub(super) off: i32,
    pub(super) left: bool,
}

pub(super) struct Snapshot {
    ppqn: i32,
    tempos: Vec<(i32, u64)>,
    attacks: Vec<Attack>,
}

pub(super) fn snapshot(clock: &Clock, mut attacks: Vec<Attack>) -> DiagnosticResult<Snapshot> {
    if clock.divisions <= 0
        || clock.override_bpm.is_some()
        || clock
            .changes
            .iter()
            .any(|(&tick, &bpm)| tick < 0 || !bpm.is_finite() || !(1.0..=1000.0).contains(&bpm))
    {
        return Err(incomparable("invalid or unsupported BEM-2 clock"));
    }
    let mut tempos = Vec::new();
    if !clock.changes.contains_key(&0) {
        tempos.push((0, 120.0f64.to_bits()));
    }
    // Compare complete parsed change-point map by native float bits. Include
    // the effective default at tick 0; don't infer tempo from endpoints.
    tempos.extend(
        clock
            .changes
            .iter()
            .map(|(&tick, &bpm)| (tick, bpm.to_bits())),
    );
    attacks.sort_unstable();
    let mut ends = [-1; 88];
    if attacks.is_empty() {
        return Err(incomparable("no physical attacks"));
    }
    for n in &attacks {
        if !(21..=108).contains(&n.pitch) || n.on < 0 || n.off <= n.on {
            return Err(incomparable("invalid physical attack"));
        }
        let end = &mut ends[(n.pitch - 21) as usize];
        if *end > n.on {
            // A key is physical, even across tracks/channels/hands. Do not
            // use XML simultaneous coalescing to pretend multiplicity matches.
            return Err(incomparable("overlapping copies of one physical key"));
        }
        *end = n.off;
    }
    Ok(Snapshot {
        ppqn: clock.divisions,
        tempos,
        attacks,
    })
}

pub(super) fn compare(a: &Snapshot, b: &Snapshot) -> DiagnosticResult<String> {
    if a.ppqn != b.ppqn {
        return Err(incomparable(
            "different PPQN/divisions; no retiming inferred",
        ));
    }
    if a.tempos != b.tempos {
        return Err("MISMATCH: effective native clock change points".into());
    }
    if a.attacks != b.attacks {
        return Err("MISMATCH: fixed-hand physical attack tuples".into());
    }
    let left = a.attacks.iter().filter(|r| r.left).count();
    Ok(format!(
        r#"{{"version":1,"status":"ALIGNED","ppqn":{},"tempo_entries":{},"physical_attacks":{},"left":{},"right":{}}}"#,
        a.ppqn,
        a.tempos.len(),
        a.attacks.len(),
        left,
        a.attacks.len() - left
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn clock() -> Clock {
        Clock {
            divisions: 480,
            ..Default::default()
        }
    }
    fn row(on: i32, off: i32, pitch: i32, left: bool) -> Attack {
        Attack {
            on,
            off,
            pitch,
            left,
        }
    }
    #[test]
    fn clock_and_physical_tuple_contract() {
        // Abstract comparison tuples from the previously existing parity test.
        let a = vec![
            row(1, 480, 48, true),
            row(1, 241, 72, false),
            row(241, 721, 74, false),
        ];
        let mut c = clock();
        c.changes.insert(123, 60_000_000. / 666667.0);
        c.changes.insert(480, 60_000_000. / 420000.);
        let x = snapshot(&c, a.clone()).unwrap();
        let mut d = c.clone();
        d.changes.insert(0, 120.);
        let y = snapshot(&d, a.iter().copied().rev().collect()).unwrap();
        assert_eq!(
            compare(&x, &y).unwrap(),
            r#"{"version":1,"status":"ALIGNED","ppqn":480,"tempo_entries":3,"physical_attacks":3,"left":1,"right":2}"#
        );
        d.divisions = 960;
        assert!(compare(&x, &snapshot(&d, a.clone()).unwrap())
            .unwrap_err()
            .starts_with("INCOMPARABLE:"));
        d.divisions = 480;
        d.changes.insert(123, 90.);
        assert!(compare(&x, &snapshot(&d, a.clone()).unwrap())
            .unwrap_err()
            .starts_with("MISMATCH: effective native clock"));
        let mut b = a.clone();
        b[0].left = false;
        assert!(compare(&x, &snapshot(&c, b).unwrap())
            .unwrap_err()
            .starts_with("MISMATCH: fixed-hand"));
    }
    #[test]
    fn repeated_key_half_open_and_clock_boundaries() {
        let c = clock();
        let a = [row(0, 1, 60, false), row(1, 2, 60, true)];
        assert!(snapshot(&c, a.to_vec()).is_ok());
        for b in [
            vec![a[0], a[0]],
            vec![row(0, 2, 60, false), a[1]],
            vec![row(0, 0, 60, false)],
            vec![],
        ] {
            assert!(snapshot(&c, b).is_err());
        }
        for bpm in [0., 1000.00001, f64::NAN, f64::INFINITY] {
            let mut d = c.clone();
            d.changes.insert(0, bpm);
            assert!(snapshot(&d, a.to_vec()).is_err());
        }
        let mut d = c.clone();
        d.changes.insert(0, 1.);
        d.changes.insert(1, 1000.);
        assert!(snapshot(&d, a.to_vec()).is_ok());
    }
}
