use std::{fs, process::Command};

#[test]
fn event_text_and_packed_cli_match() {
    let root = std::env::temp_dir().join(format!("bcno-event-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let text = root.join("event.txt");
    let packed = root.join("event.packed");
    let payload = include_str!("../src/bem/event_full_fixture.txt")
        .lines()
        .take(58)
        .collect::<Vec<_>>()
        .join("\n");
    let zero = |n| vec!["0"; n].join(" ");
    fs::write(
        &text,
        format!(
            "BEM-1-networks-v1\n1\nevent-v1 12 3 0\n{payload}\n{}\n{}\n",
            zero(9800),
            zero(6125)
        ),
    )
    .unwrap();
    let ensemble = root.join("ensemble.txt");
    let ensemble_packed = root.join("ensemble.packed");
    let legacy = [98 * 96, 96, 96 * 4, 4, 4, 96 * 4, 4, 4, 60, 30, 9800, 6125]
        .map(zero)
        .join("\n");
    let mut mixed_sizes = vec![12 * 98, 12, 65 * 3, 49 * 3, 21 * 3, 4 * 3];
    mixed_sizes.extend([
        12,
        12,
        12 * 36,
        36,
        144,
        12,
        12,
        12,
        288,
        24,
        108,
        12,
        12,
        12,
        144,
        12,
        12,
        12,
        288,
        24,
        288,
        12,
    ]);
    mixed_sizes.extend([12, 12, 360, 30, 9800, 6125]);
    let mixed = mixed_sizes
        .into_iter()
        .map(zero)
        .collect::<Vec<_>>()
        .join("\n");
    let event = fs::read_to_string(&text).unwrap();
    fs::write(
        &ensemble,
        format!(
            "BEM-1-networks-v1\n3\n{}\nlstm 1 1 0\n{legacy}\nmixed 12 1 3 0\n{mixed}\n",
            event.lines().skip(2).collect::<Vec<_>>().join("\n")
        ),
    )
    .unwrap();
    let bin = env!("CARGO_BIN_EXE_bcno-apf");
    let run = Command::new(bin)
        .arg("pack-model")
        .arg(&text)
        .arg(&packed)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run = Command::new(bin)
        .arg("pack-model")
        .arg(&ensemble)
        .arg(&ensemble_packed)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let original = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scale.musicxml");
    let score = root.join("pinned.musicxml");
    let xml = fs::read_to_string(original).unwrap().replacen(
        "</staff></note>",
        "</staff><notations><technical><fingering>1</fingering></technical></notations></note>",
        1,
    );
    fs::write(&score, xml).unwrap();
    for [text, packed] in [[&text, &packed], [&ensemble, &ensemble_packed]] {
        for flags in [&[][..], &["--auto-hands"][..]] {
            let results = [text, packed].map(|model| {
                let output = root.join(format!(
                    "{}-{}.musicxml",
                    model.file_name().unwrap().to_str().unwrap(),
                    if flags.is_empty() { "fixed" } else { "auto" }
                ));
                let run = Command::new(bin)
                    .arg(&score)
                    .arg(&output)
                    .arg("--history-model")
                    .arg(model)
                    .args(flags)
                    .output()
                    .unwrap();
                assert!(
                    run.status.success(),
                    "{}",
                    String::from_utf8_lossy(&run.stderr)
                );
                fs::read(output).unwrap()
            });
            assert_eq!(results[0], results[1]);
            let xml = String::from_utf8(results[0].clone()).unwrap();
            let doc = roxmltree::Document::parse_with_options(
                &xml,
                roxmltree::ParsingOptions {
                    allow_dtd: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let first = doc.descendants().find(|n| n.has_tag_name("note")).unwrap();
            assert_eq!(
                first
                    .descendants()
                    .find(|n| n.has_tag_name("fingering"))
                    .and_then(|n| n.text()),
                Some("1")
            );
        }
    }
    fs::remove_dir_all(root).unwrap();
}
