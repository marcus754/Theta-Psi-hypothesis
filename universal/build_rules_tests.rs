#[path = "build_rules.rs"]
mod build_rules;

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "theta-build-rules-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn boundary_includes_blank_lines_comments_and_last_line() {
    assert!(build_rules::check_text(Path::new("empty.rs"), "").is_ok());
    assert!(build_rules::check_text(Path::new("a.rs"), &"// comment\n".repeat(500)).is_ok());
    assert!(build_rules::check_text(Path::new("a.rs"), &("\n".repeat(499) + "last")).is_ok());
    let error = build_rules::check_text(Path::new("a.rs"), &"\n".repeat(501)).unwrap_err();
    assert!(error.contains("501"));
    assert!(error.contains("500"));
    assert!(error.contains("a.rs"));
    assert!(build_rules::check_text(Path::new("a.rs"), &"x\r\n".repeat(500)).is_ok());
}
#[test]
fn nested_sources_tests_and_shader_are_checked() {
    let root = Fixture::new();
    fs::create_dir_all(root.0.join("src/nested")).unwrap();
    for file in [
        "build.rs",
        "src/nested/part.rs",
        "src/nested/part_tests.rs",
        "src/test.wgsl",
    ] {
        fs::write(root.0.join(file), "\n".repeat(501)).unwrap();
    }
    let sources = build_rules::collect(&root.0).unwrap();
    assert_eq!(sources.files.len(), 4);
    let error = build_rules::validate(&sources.files).unwrap_err();
    for name in ["build.rs", "part.rs", "part_tests.rs", "test.wgsl"] {
        assert!(error.contains(name));
    }
}
#[test]
fn generated_output_and_non_code_are_ignored() {
    let root = Fixture::new();
    fs::create_dir(root.0.join("target")).unwrap();
    fs::write(root.0.join("target/generated.rs"), "\n".repeat(700)).unwrap();
    fs::write(root.0.join("Cargo.lock"), "\n".repeat(700)).unwrap();
    fs::write(root.0.join("notes.md"), "\n".repeat(700)).unwrap();
    let sources = build_rules::collect(&root.0).unwrap();
    assert!(sources.files.is_empty());
    assert!(build_rules::validate(&sources.files).is_ok());
}
#[test]
fn newly_added_file_is_discovered() {
    let root = Fixture::new();
    assert!(build_rules::collect(&root.0).unwrap().files.is_empty());
    fs::write(root.0.join("new.rs"), "\n".repeat(501)).unwrap();
    assert!(build_rules::validate(&build_rules::collect(&root.0).unwrap().files).is_err());
}
#[cfg(unix)]
#[test]
fn source_symlink_cannot_bypass_check() {
    let root = Fixture::new();
    fs::write(root.0.join("a.rs"), "").unwrap();
    std::os::unix::fs::symlink(root.0.join("a.rs"), root.0.join("b.rs")).unwrap();
    assert!(build_rules::collect(&root.0).is_err());
}
