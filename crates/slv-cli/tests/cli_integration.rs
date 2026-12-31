use std::process::Command;

#[test]
fn cli_modes_and_error_handling() {
    let bin = env!("CARGO_BIN_EXE_slv");

    let help = Command::new(bin).arg("--help").output().expect("help");
    assert!(help.status.success());

    for mode in &["parity", "ssvi-dupire", "slv-calibrate", "fdm-price"] {
        let out = Command::new(bin)
            .args(["--mode", mode])
            .output()
            .expect("cli run");
        assert!(
            out.status.success(),
            "mode {mode} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.trim_start().starts_with('{'));
    }

    let mc = Command::new(bin)
        .args(["--mode", "mc-exotics", "--paths", "2048", "--steps", "24"])
        .output()
        .expect("mc-exotics");
    assert!(mc.status.success());

    let bad = Command::new(bin)
        .args(["--mode", "nonexistent-mode"])
        .output()
        .expect("bad mode");
    assert!(!bad.status.success());
}
