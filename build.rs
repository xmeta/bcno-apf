use std::path::{Path, PathBuf};
use std::process::Command;

fn git(manifest: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(manifest)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()
        .map(|s| s.trim().to_string())
}

fn sanitize(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(96)
        .collect();
    if cleaned.is_empty() {
        "unknown".into()
    } else {
        cleaned
    }
}

fn rerun_if_exists(manifest: &Path, path: &str) {
    let path = Path::new(path);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        manifest.join(path)
    };
    if joined.exists() {
        let resolved = std::fs::canonicalize(&joined).unwrap_or(joined);
        println!("cargo:rerun-if-changed={}", resolved.display());
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=BCNO_GIT_COMMIT");
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"));
    for path in [
        "src",
        "tests",
        "examples",
        "bench",
        "docs",
        "evaluation",
        "Cargo.toml",
        "Cargo.lock",
        "build.rs",
        "README.md",
    ] {
        rerun_if_exists(&manifest, path);
    }
    if manifest.join(".git").is_file() {
        rerun_if_exists(&manifest, ".git");
    }
    if let Some(tracked) = git(&manifest, &["ls-files", "-z"]) {
        for path in tracked.split('\0').filter(|path| !path.is_empty()) {
            rerun_if_exists(&manifest, path);
        }
    }
    // Track Git state so incremental builds refresh the embedded commit and
    // dirty suffix after commits, checkouts, branch updates and packed-ref
    // changes, including linked worktrees and restored Cargo caches.
    for name in ["HEAD", "index", "packed-refs", "logs/HEAD", "refs/heads"] {
        if let Some(path) = git(&manifest, &["rev-parse", "--git-path", name]) {
            rerun_if_exists(&manifest, &path);
        }
    }
    if let Some(reference) = git(&manifest, &["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git(&manifest, &["rev-parse", "--git-path", &reference]) {
            rerun_if_exists(&manifest, &path);
        }
    }
    let commit = if let Some(raw) = std::env::var("BCNO_GIT_COMMIT")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
        sanitize(&raw)
    } else if let Some(commit) = git(&manifest, &["rev-parse", "HEAD"]) {
        let suffix = match git(
            &manifest,
            &["status", "--porcelain", "--untracked-files=no"],
        ) {
            Some(status) if !status.is_empty() => "-dirty",
            Some(_) => "",
            None => "-dirty-unknown",
        };
        sanitize(&format!("{commit}{suffix}"))
    } else {
        "unknown".into()
    };
    println!("cargo:rustc-env=BCNO_GIT_COMMIT={commit}");
}
