use std::{fs, path::PathBuf, process::Command};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-blocked-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// Type 0 MIDI, PPQN 480 at 120 BPM, of (pitch, onset tick, end tick).
fn midi(notes: &[(u8, u32, u32)]) -> Vec<u8> {
    let mut events = vec![];
    for &(p, on, off) in notes {
        events.push((on, 1, 0x90, p, 64));
        events.push((off, 0, 0x80, p, 0));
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

// Ten notes of C. P. E. Bach H.186, each held 80 ms past its written end: at tick
// 480 the left hand still holds 53 and 61 and the right hand 80 while 45 and 85
// are struck. Held, neither hand reaches what it must.
const HELD: [(u8, u32, u32); 10] = [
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
];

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
fn a_blocked_midi_search_lets_go_of_the_blocking_notes() {
    let root = temp_root("held");
    let input = root.join("held.mid");
    fs::write(&input, midi(&HELD)).unwrap();
    for (name, extra) in [("fixed", &[][..]), ("adaptive", &["--adaptive-beam"][..])] {
        let out = root.join(format!("{name}.json"));
        let result = run(&input, &out, extra);
        assert!(result.status.success(), "{result:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("2音をその打鍵で離して解きました"),
            "{stderr}"
        );
        let json = fs::read_to_string(out).unwrap();
        assert!(json.contains(r#""blocked_releases":[{"pitch":53,"onset_tick":240,"previous_end_tick":557,"release_tick":480},{"pitch":61,"onset_tick":240,"previous_end_tick":557,"release_tick":480}],"#), "{json}");
        // The read end stays; the release is the physical end.
        assert!(
            json.contains(r#""pitch":53,"onset_tick":240,"end_tick":557,"physical_end_tick":480,"#),
            "{json}"
        );
        assert!(
            json.contains(r#""pitch":80,"onset_tick":300,"end_tick":557,"physical_end_tick":557,"#),
            "{json}"
        );
        // The width that kept each way to hold the keys did not solve it.
        assert!(!json.contains("diverse_beam"), "{json}");
        assert!(json.contains(r#""blocked_release_beams":[16],"#), "{json}");
    }

    // --strict keeps every held note and stops, as before.
    let strict = root.join("strict.json");
    let result = run(&input, &strict, &["--strict"]);
    assert!(!result.status.success(), "{result:?}");
    assert!(!strict.exists());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("BeamExhausted { tick: 480"), "{stderr}");
    assert!(!stderr.contains("letting go"), "{stderr}");

    // With the notes ending as written, nothing is let go and nothing is reported.
    let written: Vec<_> = HELD
        .iter()
        .map(|&(p, on, off)| (p, on, if off > 480 && on < 480 { 480 } else { off }))
        .collect();
    let input = root.join("written.mid");
    fs::write(&input, midi(&written)).unwrap();
    let out = root.join("written.json");
    let result = run(&input, &out, &[]);
    assert!(result.status.success(), "{result:?}");
    assert!(result.stderr.is_empty(), "{result:?}");
    assert!(!fs::read_to_string(out)
        .unwrap()
        .contains("blocked_releases"));
}

#[test]
fn release_on_block_keeps_its_own_single_retry() {
    let root = temp_root("on-block");
    let input = root.join("held.mid");
    fs::write(&input, midi(&HELD)).unwrap();
    let out = root.join("out.json");
    let result = run(&input, &out, &["--release-on-block"]);
    assert!(result.status.success(), "{result:?}");
    let json = fs::read_to_string(out).unwrap();
    assert!(json.contains(r#""early_releases":[{"pitch":53,"#), "{json}");
    assert!(!json.contains("blocked_releases"), "{json}");
}

#[test]
fn release_legato_starts_from_the_released_search() {
    // The first search lets go of the blocking notes; --release-legato then
    // releases by its hands and solves again from the notes as read.
    let root = temp_root("legato");
    let input = root.join("held.mid");
    fs::write(&input, midi(&HELD)).unwrap();
    let out = root.join("out.json");
    let result = run(&input, &out, &["--release-legato"]);
    assert!(result.status.success(), "{result:?}");
    let json = fs::read_to_string(out).unwrap();
    assert!(json.contains(r#""legato_releases":[{"#), "{json}");
    assert!(json.contains(r#""legato_retry_failed":false"#), "{json}");
}

#[test]
fn strict_auto_hands_needs_midi() {
    let root = temp_root("strict");
    let input = root.join("score.musicxml");
    fs::write(&input, r#"<score-partwise><part id="P"><measure number="1"><attributes><divisions>1</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration></note></measure></part></score-partwise>"#).unwrap();
    let result = run(&input, &root.join("out.json"), &["--strict"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr)
        .contains("--strict cannot be combined with --classic or MusicXML --auto-hands"));
}

#[test]
fn hand_candidates_keep_only_those_valid_with_the_releases() {
    // A history model whose tables are all zero: BEM alone ranks the candidates.
    let root = temp_root("candidates");
    let zero = |n: usize| vec!["0"; n].join(" ");
    let model = root.join("zero.model");
    fs::write(
        &model,
        format!("BEM-1-history-v1\n{}\n{}\n", zero(4900), zero(6125)),
    )
    .unwrap();
    let input = root.join("held.mid");
    fs::write(&input, midi(&HELD)).unwrap();
    let out = root.join("out.json");
    let model = model.to_str().unwrap();
    let result = run(
        &input,
        &out,
        &["--history-model", model, "--hand-candidates", "8"],
    );
    assert!(result.status.success(), "{result:?}");
    let json = fs::read_to_string(out).unwrap();
    assert!(
        json.contains(r#""blocked_releases":[{"pitch":53,"#),
        "{json}"
    );
    assert!(json.contains(r#""selected_hand_candidate":1,"#), "{json}");
    assert!(json.contains(r#""hand_candidate_scores":["#), "{json}");
}

#[test]
fn strict_refuses_the_options_that_end_held_notes_earlier() {
    let root = temp_root("strict-combined");
    let input = root.join("held.mid");
    fs::write(&input, midi(&HELD)).unwrap();
    for extra in ["--release-on-block", "--release-legato", "--allow-reattack"] {
        let out = root.join("out.json");
        let result = run(&input, &out, &["--strict", extra]);
        assert!(!result.status.success(), "{extra}: {result:?}");
        assert!(!out.exists());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(
                "--strict cannot be combined with --release-on-block, --release-legato or --allow-reattack"
            ),
            "{extra}: {result:?}"
        );
    }
}
