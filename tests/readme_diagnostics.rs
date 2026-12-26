//! The messages shown in the README section on failures and notices
//! ("解けないときと注意の表示") come from these runs.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const WIDE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/wide.musicxml");

fn temp_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "apf-readme-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

fn bcno(input: &Path, output: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg(input)
        .arg(output)
        .args(extra)
        .output()
        .unwrap()
}

fn stderr(result: &Output) -> String {
    String::from_utf8_lossy(&result.stderr).into_owned()
}

#[test]
fn relaxed_run_names_the_measure() {
    let root = temp_root();
    let result = bcno(WIDE.as_ref(), &root.join("wide-relaxed.musicxml"), &[]);
    assert!(result.status.success(), "{}", stderr(&result));
    assert!(
        stderr(&result).contains(
            "注意: 右手は手の制約を満たす運指がないため、制約を緩めました（早めに離す音 0、開きの超過 6半音：小節 2）"
        ),
        "{}",
        stderr(&result)
    );
}

#[test]
fn failures_name_the_measure_and_notes() {
    let root = temp_root();
    for (output, extra, expected) in [
        (
            "wide-strict.musicxml",
            &["--strict"][..],
            "エラー: 右手: 小節 2 の G4, E6 で止まりました。詳細: hand=right: tick=8, model pitches=[67, 88], ",
        ),
        (
            "wide-classic.musicxml",
            &["--classic", "--beam", "2"][..],
            "エラー: 右手の運指が見つかりません（探索幅 2 では 小節 2 の G4, E6 で解けなくなります。幅を広げるか外すと解ける場合があります）。音の重なり、指番号、探索幅を確認してください",
        ),
        (
            "wide-hands.json",
            &["--auto-hands"][..],
            "エラー: 両手: 小節 2 の C3, G4, E6 で止まりました。左右どちらにどう分けても、この打鍵は手の制約を満たせません。詳細: joint preflight: IntrinsicAttack { tick: 8, pitches: [48, 67, 88] }",
        ),
    ] {
        let path = root.join(output);
        let result = bcno(WIDE.as_ref(), &path, extra);
        assert!(!result.status.success(), "{extra:?} succeeded");
        assert!(stderr(&result).contains(expected), "{extra:?}: {}", stderr(&result));
        assert!(!path.exists(), "{extra:?} wrote {}", path.display());
    }
}

/// G4 and E6 struck together at tick 0 in an SMF type 1 file.
fn wide_midi() -> Vec<u8> {
    let mut track = vec![0, 0x90, 67, 80, 0, 0x90, 88, 80];
    track.extend([0x83, 0x60, 0x80, 67, 0, 0, 0x80, 88, 0, 0, 0xff, 0x2f, 0]);
    let mut smf = b"MThd\0\0\0\x06\0\x01\0\x01\x01\xe0MTrk".to_vec();
    smf.extend((track.len() as u32).to_be_bytes());
    smf.extend(track);
    smf
}

#[test]
fn midi_failure_gives_the_tick() {
    let root = temp_root();
    let input = root.join("wide.mid");
    fs::write(&input, wide_midi()).unwrap();
    let result = bcno(
        &input,
        &root.join("wide.json"),
        &["--split-midi", "60", "--strict"],
    );
    assert!(!result.status.success());
    assert!(
        stderr(&result).contains(
            "エラー: MIDI hand 0: no fingering (or beam exhausted): tick=0, model pitches=[67, 88], "
        ),
        "{}",
        stderr(&result)
    );
    let result = bcno(&input, &root.join("relaxed.json"), &["--split-midi", "60"]);
    assert!(result.status.success(), "{}", stderr(&result));
    assert!(
        stderr(&result).contains(
            "注意: 右手は手の制約を満たす運指がないため、制約を緩めました（早めに離す音 0、開きの超過 6半音）"
        ),
        "{}",
        stderr(&result)
    );
}
