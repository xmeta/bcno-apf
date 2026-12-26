use std::{fs, path::PathBuf, process::Command};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-midi-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

/// Type 0, PPQN 480: C4 is struck again while still held, then released twice.
const RESTRIKE: &[u8] = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0\
MTrk\x00\x00\x00\x17\x00\x90\x3c\x40\x81\x70\x90\x3c\x40\x81\x70\x80\x3c\x00\x81\x70\x80\x3c\x00\x00\xff\x2f\x00";

fn bcno(args: &[&std::ffi::OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn repair_midi_is_opt_in_and_reports_its_changes() {
    let root = temp_root("finger");
    let input = root.join("restrike.mid");
    fs::write(&input, RESTRIKE).unwrap();

    let strict = root.join("strict.json");
    let result = bcno(&[
        input.as_os_str(),
        strict.as_os_str(),
        "--split-midi".as_ref(),
        "48".as_ref(),
    ]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("overlapping MIDI note-on"));
    assert!(!strict.exists());

    let repaired = root.join("repaired.json");
    let result = bcno(&[
        input.as_os_str(),
        repaired.as_os_str(),
        "--split-midi".as_ref(),
        "48".as_ref(),
        "--repair-midi".as_ref(),
    ]);
    assert!(result.status.success(), "{result:?}");
    let json = fs::read_to_string(&repaired).unwrap();
    assert!(
        json.contains(r#""midi_repairs":{"overlapping_note_ons":1,"retriggered_notes":1,"#),
        "{json}"
    );
    assert!(json.contains(r#""onset_tick":0,"end_tick":240"#), "{json}");
    assert!(
        json.contains(r#""onset_tick":240,"end_tick":720"#),
        "{json}"
    );

    let timeline = root.join("timeline.json");
    let result = bcno(&[
        "midi-timeline".as_ref(),
        input.as_os_str(),
        timeline.as_os_str(),
        "--repair-midi".as_ref(),
    ]);
    assert!(result.status.success(), "{result:?}");
    let json = fs::read_to_string(&timeline).unwrap();
    assert!(
        json.starts_with(r#"{"version":1,"ppqn":480,"midi_repairs":{"#),
        "{json}"
    );

    // Without the option the timeline still rejects the file.
    let plain = root.join("plain.json");
    let result = bcno(&[
        "midi-timeline".as_ref(),
        input.as_os_str(),
        plain.as_os_str(),
    ]);
    assert!(!result.status.success());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn repair_midi_requires_midi_input() {
    let result = bcno(&[
        "missing.xml".as_ref(),
        "unused.xml".as_ref(),
        "--repair-midi".as_ref(),
    ]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("--repair-midi requires MIDI input"));
    let result = bcno(&[
        "midi-timeline".as_ref(),
        "--repair-midi".as_ref(),
        "in.mid".as_ref(),
        "out.json".as_ref(),
    ]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr)
        .contains("midi-timeline INPUT.mid OUTPUT.json [--repair-midi]"));
}

#[test]
fn timeline_tempo_map_flag_preserves_existing_repair_output() {
    let root = temp_root("tempo-map");
    let input = root.join("restrike.mid");
    // Reuse the unchanged preexisting technical fixture.
    fs::write(&input, RESTRIKE).unwrap();
    let run = |path: &std::path::Path, opts: &[&std::ffi::OsStr]| {
        let mut args = vec![
            "midi-timeline".as_ref(),
            input.as_os_str(),
            path.as_os_str(),
        ];
        args.extend_from_slice(opts);
        bcno(&args)
    };
    let legacy = root.join("legacy.json");
    let one = root.join("one.json");
    let two = root.join("two.json");
    assert!(run(&legacy, &["--repair-midi".as_ref()]).status.success());
    assert!(
        run(&one, &["--repair-midi".as_ref(), "--tempo-map".as_ref()])
            .status
            .success()
    );
    assert!(
        run(&two, &["--tempo-map".as_ref(), "--repair-midi".as_ref()])
            .status
            .success()
    );
    let base = fs::read_to_string(&legacy).unwrap();
    let with = fs::read_to_string(&one).unwrap();
    assert_eq!(with, fs::read_to_string(&two).unwrap());
    let field = r#""tempo_map":[{"tick":0,"microseconds_per_quarter":500000,"explicit":false}],"#;
    assert!(with.contains(field));
    assert!(!base.contains("tempo_map"));
    assert_eq!(with.replace(field, ""), base);
    for (i, opts) in [
        vec!["--tempo-map".as_ref()],
        vec!["--tempo-map".as_ref(), "--tempo-map".as_ref()],
        vec!["--tempo-map".as_ref(), "--unknown".as_ref()],
        vec![
            "--repair-midi".as_ref(),
            "--repair-midi".as_ref(),
            "--tempo-map".as_ref(),
        ],
    ]
    .iter()
    .enumerate()
    {
        let failed = root.join(format!("failed-{i}.json"));
        assert!(!run(&failed, opts).status.success());
        assert!(!failed.exists());
    }
    fs::remove_dir_all(root).unwrap();
}
