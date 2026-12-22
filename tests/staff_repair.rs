use std::process::Command;

#[test]
fn repair_rejects_incompatible_cli_modes_before_io() {
    for (input, flags) in [
        ("missing.xml", vec!["--left"]),
        ("missing.xml", vec!["--split-midi", "60"]),
        ("missing.xml", vec!["--two-parts"]),
        ("missing.xml", vec!["--classic"]),
        ("missing.xml", vec!["--auto-hands"]),
        ("missing.mid", vec![]),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_bcno-apf"))
            .args([input, "unused.xml", "--repair-staff-overlaps"])
            .args(&flags)
            .output()
            .unwrap();
        assert!(!result.status.success(), "{flags:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("--repair-staff-overlaps requires"),
            "{flags:?}: {:?}",
            result
        );
    }
}
