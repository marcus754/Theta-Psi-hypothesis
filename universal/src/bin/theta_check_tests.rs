#[test]
fn command_line_reports_unimplemented_and_unknown() {
    let bin = env!("CARGO_BIN_EXE_theta-check");
    let output = std::process::Command::new(bin)
        .args(["--run", "all"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.matches("\"status\":\"unsupported\"").count(), 9);
    let unknown = std::process::Command::new(bin)
        .args(["--run", "missing"])
        .output()
        .unwrap();
    assert_eq!(unknown.status.code(), Some(3));
}
#[test]
fn output_does_not_overwrite_existing_file() {
    let path = std::env::temp_dir().join(format!("theta-architecture-{}.json", std::process::id()));
    let bin = env!("CARGO_BIN_EXE_theta-check");
    let args = ["--run", "all", "--output", path.to_str().unwrap()];
    let first = std::process::Command::new(bin).args(args).output().unwrap();
    assert_eq!(first.status.code(), Some(2));
    let before = std::fs::read(&path).unwrap();
    let second = std::process::Command::new(bin).args(args).output().unwrap();
    assert_eq!(second.status.code(), Some(3));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    std::fs::remove_file(path).unwrap();
}
