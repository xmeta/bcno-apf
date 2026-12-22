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

fn hash_path(path: &[usize], hash: &mut u64) {
    for &finger in path {
        *hash ^= finger as u64;
        *hash = hash.wrapping_mul(0x100000001b3);
    }
    *hash ^= u64::MAX;
    *hash = hash.wrapping_mul(0x100000001b3);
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
    for hand in 0..2 {
        let solved = if model == "bem" {
            bem::solve_diagnostic(&notes[hand], &pins[hand], &clock, None, bem::DEFAULT)
                .map(|plan| (plan.path, plan.total_cost))
        } else {
            bem::context::solve(
                &notes[hand],
                &pins[hand],
                &clock,
                None,
                [bem::DEFAULT; 4],
            )
            .map(|plan| (plan.path, plan.total_cost))
            .map_err(|e| e.to_string())
        };
        match solved {
            Ok(solution) => solutions.push(solution),
            Err(error) => {
                let us = start.elapsed().as_micros();
                announce(&format!("error\t{us}\t{}", error.replace(['\t', '\n'], " ")));
                wait_for_parent();
                return Ok(());
            }
        }
    }
    let us = start.elapsed().as_micros();
    let total_cost: i64 = solutions.iter().map(|(_, cost)| cost).sum();
    let mut hash = 0xcbf29ce484222325u64;
    for (path, _) in &solutions {
        hash_path(path, &mut hash);
    }
    announce(&format!("ok\t{us}\t{total_cost}\t{hash:016x}"));
    wait_for_parent();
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
