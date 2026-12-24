use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn find_git_dir(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git);
        }
        if dot_git.is_file()
            && let Ok(content) = std::fs::read_to_string(&dot_git)
            && let Some(rel) = content.trim().strip_prefix("gitdir:")
        {
            let rel_path = Path::new(rel.trim());
            return Some(if rel_path.is_absolute() {
                rel_path.to_path_buf()
            } else {
                dir.join(rel_path)
            });
        }
        cur = dir.parent();
    }
    None
}

fn format_utc8_minute() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
        + 8 * 3600;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;

    // Howard Hinnant's civil-from-days conversion (proleptic Gregorian).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + i64::from(m <= 2);

    format!("{y:04}-{m:02}-{d:02} {hour:02}:{minute:02}")
}

fn run_git(repo_dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PLAYLESS_BUILD_CHANNEL");
    println!("cargo:rerun-if-env-changed=PLAYLESS_BUILD_TIME");
    println!("cargo:rerun-if-env-changed=PLAYLESS_GIT_SHA");

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    if let Some(git_dir) = find_git_dir(&manifest_dir) {
        let head = git_dir.join("HEAD");
        if head.exists() {
            println!("cargo:rerun-if-changed={}", head.display());
            if let Ok(head_text) = std::fs::read_to_string(&head)
                && let Some(ref_rel) = head_text.trim().strip_prefix("ref:")
            {
                let ref_path = git_dir.join(ref_rel.trim());
                if ref_path.exists() {
                    println!("cargo:rerun-if-changed={}", ref_path.display());
                }
            }
        }
        let packed_refs = git_dir.join("packed-refs");
        if packed_refs.exists() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
        let index = git_dir.join("index");
        if index.exists() {
            println!("cargo:rerun-if-changed={}", index.display());
        }
    }

    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".to_string());
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".to_string());
    let channel = std::env::var("PLAYLESS_BUILD_CHANNEL").unwrap_or_default();
    let is_dev = match channel.trim().to_ascii_lowercase().as_str() {
        "dev" => true,
        "release" => false,
        _ => profile == "debug",
    };

    let build_time = std::env::var("PLAYLESS_BUILD_TIME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(format_utc8_minute);

    let (sha, dirty) = match run_git(&manifest_dir, &["rev-parse", "--short", "HEAD"])
        .filter(|s| !s.is_empty())
    {
        Some(git_sha) => {
            let is_dirty = run_git(&manifest_dir, &["status", "--porcelain"])
                .is_some_and(|s| !s.is_empty());
            (git_sha, if is_dirty { "*" } else { "" })
        }
        None => {
            // Allow source-snapshot builds (e.g. scp without `.git`) to pass `PLAYLESS_GIT_SHA=59737f5*`.
            let fallback = std::env::var("PLAYLESS_GIT_SHA")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_default();
            if is_dev && fallback.is_empty() {
                println!(
                    "cargo:warning=playless-build-info: git commit hash unavailable (no .git repository and PLAYLESS_GIT_SHA is unset)"
                );
            }
            (fallback, "")
        }
    };

    let stamp = if is_dev {
        if sha.is_empty() {
            format!("v{version}-dev · {build_time}")
        } else {
            format!("v{version}-dev · {build_time} · {sha}{dirty}")
        }
    } else {
        format!("v{version}")
    };

    println!("cargo:rustc-env=PLAYLESS_VERSION={version}");
    println!("cargo:rustc-env=PLAYLESS_BUILD_TIME={build_time}");
    println!("cargo:rustc-env=PLAYLESS_GIT_SHA={sha}{dirty}");
    println!("cargo:rustc-env=PLAYLESS_IS_DEV={is_dev}");
    println!("cargo:rustc-env=PLAYLESS_BUILD_STAMP={stamp}");
}
