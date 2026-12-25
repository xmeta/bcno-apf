use std::{fs, path::PathBuf, process::Command};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-legato-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// Type 0 MIDI, PPQN 480, of eighth notes from `pitches`; each but the last is
/// held `overlap` ticks into the next.
fn scale(pitches: &[u8], overlap: u32) -> Vec<u8> {
    let mut events = vec![];
    for (i, &p) in pitches.iter().enumerate() {
        let on = i as u32 * 240;
        let extra = if i + 1 < pitches.len() { overlap } else { 0 };
        events.push((on, 1, 0x90, p, 64));
        events.push((on + 240 + extra, 0, 0x80, p, 0));
    }
    events.sort();
    let mut track = vec![];
    let mut last = 0;
    for (at, _, status, p, v) in events {
        let mut delta = at - last;
        let mut bytes = vec![(delta & 0x7f) as u8];
        delta >>= 7;
        while delta > 0 {
            bytes.insert(0, (delta & 0x7f) as u8 | 0x80);
            delta >>= 7;
        }
        track.extend(bytes);
        track.extend([status, p, v]);
        last = at;
    }
    track.extend([0, 0xff, 0x2f, 0]);
    let mut file = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0MTrk".to_vec();
    file.extend((track.len() as u32).to_be_bytes());
    file.extend(track);
    file
}

fn run(input: &PathBuf, output: &PathBuf, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(input)
        .arg(output)
        .arg("--auto-hands")
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn release_legato_is_opt_in_and_reports_each_release() {
    let root = temp_root("report");
    let pitches = [60, 62, 64, 65, 67];
    let input = root.join("legato.mid");
    fs::write(&input, scale(&pitches, 60)).unwrap();

    let plain = root.join("plain.json");
    let result = run(&input, &plain, &[]);
    assert!(result.status.success(), "{result:?}");
    let plain = fs::read_to_string(plain).unwrap();
    assert!(!plain.contains("legato_releases"), "{plain}");

    let released = root.join("released.json");
    let result = run(&input, &released, &["--release-legato"]);
    assert!(result.status.success(), "{result:?}");
    let json = fs::read_to_string(released).unwrap();
    // One hand plays all five notes, so the first four are released at the next.
    assert!(json.contains(r#""legato_releases":[{"pitch":60,"onset_tick":0,"previous_end_tick":300,"release_tick":240},"#), "{json}");
    assert_eq!(json.matches(r#""release_tick""#).count(), 4, "{json}");
    assert!(
        json.contains(r#""onset_tick":0,"end_tick":300,"physical_end_tick":240"#),
        "{json}"
    );
    assert!(String::from_utf8_lossy(&result.stderr).contains("4音"));

    // Without overlaps, the option releases nothing and changes no finger.
    let flat = root.join("flat.mid");
    fs::write(&flat, scale(&pitches, 0)).unwrap();
    let a = root.join("a.json");
    let b = root.join("b.json");
    assert!(run(&flat, &a, &[]).status.success());
    assert!(run(&flat, &b, &["--release-legato"]).status.success());
    let b = fs::read_to_string(b).unwrap();
    let none = r#""legato_releases":[],"legato_searches":0,"legato_hands_pinned":false,"legato_retry_failed":false,"#;
    assert!(b.contains(none), "{b}");
    assert_eq!(fs::read_to_string(a).unwrap(), b.replace(none, ""));
}

#[test]
fn release_legato_needs_midi_and_auto_hands() {
    let root = temp_root("usage");
    let input = root.join("legato.mid");
    fs::write(&input, scale(&[60, 62], 60)).unwrap();
    let out = root.join("out.json");
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(&out)
        .args(["--split-midi", "48", "--release-legato"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr)
        .contains("--release-legato requires MIDI --auto-hands"));
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(&input)
        .arg(&out)
        .args(["--auto-hands", "--release-legato", "--hand-candidates", "2"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr)
        .contains("--release-legato cannot be combined with --hand-candidates"));
    let score = root.join("score.musicxml");
    fs::copy(
        concat!(env!("CARGO_MANIFEST_DIR"), "/examples/scale.musicxml"),
        &score,
    )
    .unwrap();
    let result = run(&score, &out, &["--release-legato"]);
    assert!(!result.status.success());
    assert!(!out.exists());
}
