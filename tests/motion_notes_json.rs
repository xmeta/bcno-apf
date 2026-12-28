//! `motion --notes-json` writes the notes the motion was computed from, so the
//! motion UI can play exactly those notes instead of parsing the score again.
use std::io::Write;
use std::{fs, process::Command};

// One part, two staves. Measure 1 (divisions 2, tempo 60): a C4+E4 chord, then
// D4; a backup returns to the start for C3 on staff 2. Measure 2 changes the
// tempo to 120 before G4. (A change of divisions mid-score is rejected by the
// score reader; see the second test.)
const SCORE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1"><attributes><divisions>2</divisions><staves>2</staves></attributes>
<direction><sound tempo="60"/></direction>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
<backup><duration>4</duration></backup>
<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>
</measure>
<measure number="2">
<direction><sound tempo="120"/></direction>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
</measure>
</part></score-partwise>"#;

fn mxl(path: &std::path::Path, score: &str) {
    let mut zip = zip::ZipWriter::new(fs::File::create_new(path).unwrap());
    let options = zip::write::SimpleFileOptions::default();
    // A decoy score comes first; only container.xml names the real one.
    zip.start_file("decoy.xml", options).unwrap();
    zip.write_all(b"<score-partwise/>").unwrap();
    zip.start_file("META-INF/container.xml", options).unwrap();
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?><container><rootfiles><rootfile full-path="music/real.musicxml" media-type="application/vnd.recordare.musicxml+xml"/></rootfiles></container>"#,
    )
    .unwrap();
    zip.start_file("music/real.musicxml", options).unwrap();
    zip.write_all(score.as_bytes()).unwrap();
    zip.finish().unwrap();
}

fn field(note: &str, key: &str) -> f64 {
    let at = note.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
    let rest = &note[at..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end].trim_matches('"').parse().unwrap()
}

#[test]
fn notes_json_follows_chords_backup_tempo_and_container() {
    let dir = std::env::temp_dir().join(format!("bcno-motion-notes-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let input = dir.join("score.mxl");
    mxl(&input, SCORE);
    let csv = dir.join("out.csv");
    let json = dir.join("notes.json");
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg("motion")
        .args([&input, &csv])
        .arg("--notes-json")
        .arg(&json)
        .output()
        .unwrap();
    let text = fs::read_to_string(&json);
    let csv_exists = csv.is_file();
    // A second run must not overwrite an existing notes file.
    let again = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg("motion")
        .arg(&input)
        .arg(dir.join("out2.csv"))
        .arg("--notes-json")
        .arg(&json)
        .output()
        .unwrap();
    fs::remove_dir_all(&dir).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(csv_exists);
    assert!(!again.status.success());
    let text = text.unwrap();
    let body = text.trim().trim_start_matches('[').trim_end_matches(']');
    let mut notes: Vec<(i64, f64, f64)> = body
        .split("},{")
        .map(|n| (field(n, "pitch") as i64, field(n, "start"), field(n, "end")))
        .collect();
    notes.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let expect = [
        (48, 0.0, 2.0), // C3 after the backup
        (60, 0.0, 1.0), // C4
        (64, 0.0, 1.0), // E4, same onset as the chord's first note
        (62, 1.0, 2.0), // D4
        (67, 2.0, 2.5), // G4 after the tempo change
    ];
    assert_eq!(notes.len(), expect.len(), "{text}");
    for ((p, s, e), (ep, es, ee)) in notes.iter().zip(expect) {
        assert_eq!(*p, ep, "{text}");
        assert!((s - es).abs() < 1e-6 && (e - ee).abs() < 1e-6, "{text}");
    }
    for n in body.split("},{") {
        let finger = field(n, "finger");
        assert!((1.0..=5.0).contains(&finger), "{text}");
        assert!(n.contains("\"hand\":\"L\"") || n.contains("\"hand\":\"R\""));
    }
}

#[test]
fn notes_json_is_not_written_for_a_divisions_change() {
    let dir = std::env::temp_dir().join(format!("bcno-motion-div-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let input = dir.join("score.mxl");
    let score = SCORE.replace(
        "<measure number=\"2\">",
        "<measure number=\"2\"><attributes><divisions>4</divisions></attributes>",
    );
    mxl(&input, &score);
    let json = dir.join("notes.json");
    let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .arg("motion")
        .arg(&input)
        .arg(dir.join("out.csv"))
        .arg("--notes-json")
        .arg(&json)
        .output()
        .unwrap();
    let written = json.exists();
    fs::remove_dir_all(&dir).unwrap();
    assert!(!result.status.success());
    assert!(!written);
    assert!(String::from_utf8_lossy(&result.stderr).contains("divisions"));
}
