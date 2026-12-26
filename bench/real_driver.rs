const DATA_MAGIC: &[u8; 8] = b"BCNOPC01";

struct DataReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> DataReader<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self.pos.checked_add(N).ok_or("truncated benchmark data")?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or("truncated benchmark data")?;
        self.pos = end;
        let mut out = [0; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn i32(&mut self) -> Result<i32, String> {
        self.take::<4>().map(i32::from_le_bytes)
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.take::<4>().map(u32::from_le_bytes)
    }

    fn f64(&mut self) -> Result<f64, String> {
        self.take::<8>().map(f64::from_le_bytes)
    }
}

fn push_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn prepare_piece(input: &str, output: &str, mode: &str) -> Result<(), String> {
    let two_parts = match mode {
        "staff" => false,
        "two-parts" => true,
        other => return Err(format!("unknown hand mode: {other}")),
    };
    let piece = score::benchmark_prepare(input, two_parts)?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(DATA_MAGIC);
    push_i32(&mut bytes, piece.clock.divisions);
    match piece.clock.override_bpm {
        Some(bpm) => {
            bytes.push(1);
            push_f64(&mut bytes, bpm);
        }
        None => bytes.push(0),
    }
    push_u32(&mut bytes, piece.clock.changes.len() as u32);
    for (&tick, &bpm) in &piece.clock.changes {
        push_i32(&mut bytes, tick);
        push_f64(&mut bytes, bpm);
    }
    for hand in 0..2 {
        push_u32(&mut bytes, piece.notes[hand].len() as u32);
        for note in &piece.notes[hand] {
            push_i32(&mut bytes, note.p);
            push_i32(&mut bytes, note.on);
            push_i32(&mut bytes, note.off);
        }
        for pin in &piece.pins[hand] {
            push_i32(&mut bytes, pin.map_or(-1, |finger| finger as i32));
        }
    }
    std::fs::write(output, bytes).map_err(|e| e.to_string())?;
    println!(
        "prepared\t{}\t{}",
        piece.notes[0].len(),
        piece.notes[1].len()
    );
    Ok(())
}

fn read_piece(
    path: &str,
) -> Result<(bem::Clock, [Vec<Note>; 2], [Vec<Option<usize>>; 2]), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut reader = DataReader {
        bytes: &bytes,
        pos: 0,
    };
    if reader.take::<8>()? != *DATA_MAGIC {
        return Err("bad benchmark data magic".into());
    }
    let divisions = reader.i32()?;
    let override_bpm = match reader.take::<1>()?[0] {
        0 => None,
        1 => Some(reader.f64()?),
        _ => return Err("bad override_bpm tag".into()),
    };
    let change_count = reader.u32()? as usize;
    let mut changes = std::collections::BTreeMap::new();
    for _ in 0..change_count {
        changes.insert(reader.i32()?, reader.f64()?);
    }
    let clock = bem::Clock {
        divisions,
        changes,
        override_bpm,
    };
    let mut notes: [Vec<Note>; 2] = [Vec::new(), Vec::new()];
    let mut pins: [Vec<Option<usize>>; 2] = [Vec::new(), Vec::new()];
    for hand in 0..2 {
        let count = reader.u32()? as usize;
        notes[hand].reserve(count);
        for _ in 0..count {
            notes[hand].push(Note {
                p: reader.i32()?,
                on: reader.i32()?,
                off: reader.i32()?,
            });
        }
        pins[hand].reserve(count);
        for _ in 0..count {
            let pin = reader.i32()?;
            let pin = match pin {
                -1 => None,
                0..=4 => Some(pin as usize),
                _ => return Err("bad pin".into()),
            };
            pins[hand].push(pin);
        }
    }
    if reader.pos != bytes.len() {
        return Err("trailing benchmark data".into());
    }
    Ok((clock, notes, pins))
}

fn announce(line: &str) {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").unwrap();
    out.flush().unwrap();
}

fn wait_for_parent() {
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
}

fn bem1_failure(failure: &bem::SearchFailure) -> (&'static str, i32) {
    match failure {
        bem::SearchFailure::TransitionLimit { tick, .. } => ("transition_limit", *tick),
        bem::SearchFailure::StateLimit { tick, .. } => ("state_limit", *tick),
        bem::SearchFailure::TraceLimit { tick, .. } => ("trace_limit", *tick),
        bem::SearchFailure::NoFeasibleState { tick, .. } => ("no_feasible", *tick),
        bem::SearchFailure::VerificationFailed => ("verification_failed", -1),
    }
}

fn bem2_failure(error: &bem::context::ContextError) -> (&'static str, i32) {
    match error {
        bem::context::ContextError::InvalidInput => ("invalid_input", -1),
        bem::context::ContextError::Infeasible { tick, .. } => ("no_feasible", *tick),
        bem::context::ContextError::TransitionLimit { tick } => ("transition_limit", *tick),
        bem::context::ContextError::StateLimit { tick } => ("state_limit", *tick),
        bem::context::ContextError::TraceLimit { tick } => ("trace_limit", *tick),
        bem::context::ContextError::NumericalError => ("verification_failed", -1),
        bem::context::ContextError::BeamExhausted { tick, .. } => ("beam_exhausted", *tick),
    }
}

fn path_digits(path: &[usize]) -> String {
    let mut output = String::with_capacity(path.len());
    for &finger in path {
        output.push(char::from(b'0' + finger as u8));
    }
    output
}

fn clean_detail(detail: &str) -> String {
    detail.replace(['\t', '\n', '\r'], " ")
}

struct Failure {
    hand: usize,
    reason: &'static str,
    tick: i32,
    detail: String,
}

fn run_solver(data: &str, model: &str) -> Result<(), String> {
    if model != "bem" && model != "bem2" {
        return Err(format!("unknown model: {model}"));
    }
    let (clock, notes, pins) = read_piece(data)?;
    // Setup, file reading and decoding happen before timing and READY.
    announce("READY");
    wait_for_parent();
    let start = Instant::now();
    let mut solutions = Vec::with_capacity(2);
    let mut failure = None;
    for hand in 0..2 {
        let solved: Result<(Vec<usize>, i64), Failure> = if model == "bem" {
            match bem::solve_detailed(&notes[hand], &pins[hand], &clock, None, bem::DEFAULT) {
                Ok(plan) => Ok((plan.path, plan.total_cost)),
                Err(error) => {
                    let (reason, tick) = bem1_failure(&error);
                    Err(Failure {
                        hand,
                        reason,
                        tick,
                        detail: error.to_string(),
                    })
                }
            }
        } else {
            match bem::context::solve(
                &notes[hand],
                &pins[hand],
                &clock,
                None,
                [bem::DEFAULT; 4],
            ) {
                Ok(plan) => Ok((plan.path, plan.total_cost)),
                Err(error) => {
                    let (reason, tick) = bem2_failure(&error);
                    Err(Failure {
                        hand,
                        reason,
                        tick,
                        detail: error.to_string(),
                    })
                }
            }
        };
        match solved {
            Ok(solution) => solutions.push(solution),
            Err(error) => {
                failure = Some(error);
                break;
            }
        }
    }
    let us = start.elapsed().as_micros();
    // Tell the parent that solving stopped so it samples peak working set
    // before result formatting and path serialization allocate memory.
    announce("SOLVED");
    wait_for_parent();
    if let Some(error) = failure {
        announce(&format!(
            "error\t{us}\t{}\t{}\t{}\t{}",
            error.hand,
            error.reason,
            error.tick,
            clean_detail(&error.detail)
        ));
        return Ok(());
    }
    // Exact per-hand paths and costs are serialized outside the timed interval
    // and after the peak working set sample.
    announce(&format!(
        "ok\t{us}\t{}\t{}\t{}\t{}",
        solutions[0].1,
        solutions[1].1,
        path_digits(&solutions[0].0),
        path_digits(&solutions[1].0)
    ));
    Ok(())
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("prepare") if args.len() == 5 => prepare_piece(&args[2], &args[3], &args[4]),
        Some("run") if args.len() == 4 => run_solver(&args[2], &args[3]),
        _ => Err("usage: real_driver prepare IN OUT staff|two-parts | run DATA bem|bem2".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
