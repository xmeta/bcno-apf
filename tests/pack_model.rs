use std::{fs, path::Path, process::Command};

fn run(args: &[&Path]) -> (bool, String) {
    let run = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
        .args(args)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&run.stderr).into_owned();
    (run.status.success(), error)
}

/// Artificial numbers, not trained weights.
fn model() -> String {
    let row = |n: usize| {
        let numbers = (0..n).map(|i| format!("{}", (i % 7) as f32 * 0.05 - 0.15));
        numbers.collect::<Vec<_>>().join(" ")
    };
    let lstm = [96 * 4, 4, 4];
    let sizes = [
        &[98 * 96, 96][..],
        &lstm,
        &lstm,
        &[60, 30, 2 * 49 * 4 * 25, 49 * 125],
    ];
    let rows = sizes.concat().into_iter().map(row);
    let head = ["BEM-1-recurrent-v1", "1 1 1"].map(String::from);
    head.into_iter().chain(rows).collect::<Vec<_>>().join("\n")
}

#[test]
fn packed_models_give_the_same_file_and_replace_none() {
    let root = std::env::temp_dir().join(format!("bcno-pack-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let [text, packed, kept, bad, absent] =
        ["text", "packed", "kept", "bad", "absent"].map(|name| root.join(name));
    fs::write(&text, model()).unwrap();
    fs::write(&kept, "kept").unwrap();
    fs::write(&bad, "\n".repeat(1 << 20)).unwrap();
    let pack = Path::new("pack-model");

    let (done, error) = run(&[pack, &text, &packed]);
    assert!(done, "{error}");
    let bytes = fs::read(&packed).unwrap();
    // No existing file is replaced, be it another, the result or the input.
    for output in [&kept, &packed, &text] {
        assert!(!run(&[pack, &text, output]).0);
    }
    assert_eq!(fs::read(&kept).unwrap(), b"kept");
    assert!(fs::read(&packed).unwrap() == bytes);
    assert!(fs::read_to_string(&text).unwrap() == model());
    // Nothing is written for files that are no text model.
    for input in [&bad, &kept, &packed] {
        assert!(!run(&[pack, input, &absent]).0);
        assert!(!absent.exists());
    }

    let score = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scale.musicxml");
    let results = [&text, &packed].map(|model| {
        let output = model.with_extension("musicxml");
        let (done, error) = run(&[&score, &output, Path::new("--history-model"), model]);
        assert!(done, "{error}");
        fs::read(output).unwrap()
    });
    assert!(results[0] == results[1]);
    // The temporary files are gone too.
    assert_eq!(fs::read_dir(&root).unwrap().count(), 6);
    fs::remove_dir_all(root).unwrap();
}
