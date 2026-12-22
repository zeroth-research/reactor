//! Type-checking Lean code in the tests, with Lean and the Mathlib of the Lake
//! package cache.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::{env, fs};

/// Type-checks `source`, the text of a Lean file, with `lean` (through elan,
/// in the toolchain that the `lean-toolchain` of the cache's Mathlib names,
/// which the packages of the cache are built with) against the packages built
/// in the Lake package cache `$REACTOR_LAKE_CACHE`, which hold Mathlib.
///
/// Returns `false`, having said so, when no cache is set, as there is then no
/// Mathlib to check against, and `true` when Lean accepts the code, warnings
/// and all, which it then shows. Panics with Lean's messages, and the code
/// with its line numbers, when Lean rejects it.
pub fn lean(source: &str) -> bool {
    let Some(cache) = env::var_os("REACTOR_LAKE_CACHE").filter(|c| !c.is_empty()) else {
        eprintln!("not type-checked: no Lake package cache, $REACTOR_LAKE_CACHE, holds Mathlib");
        return false;
    };
    let packages = Path::new(&cache).join("packages");
    let entries = fs::read_dir(&packages)
        .unwrap_or_else(|e| panic!("cannot list the packages {}: {e}", packages.display()));
    let built = entries
        .map(|entry| {
            entry
                .expect("a package")
                .path()
                .join(".lake/build/lib/lean")
        })
        .filter(|dir| dir.is_dir());
    let lean_path = env::join_paths(built).expect("package paths without separators");

    let mut child = Command::new("lean")
        .arg("--stdin")
        .current_dir(packages.join("mathlib"))
        .env("LEAN_PATH", lean_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("`lean` on the PATH, as elan installs it");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(source.as_bytes())
        .expect("Lean reads the code");
    let out = child.wait_with_output().expect("Lean runs");
    if !out.status.success() {
        let numbered: Vec<String> = source
            .lines()
            .enumerate()
            .map(|(i, line)| format!("{:4} {line}", i + 1))
            .collect();
        panic!(
            "Lean rejects the code:\n{}{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            numbered.join("\n")
        );
    }
    let messages = String::from_utf8_lossy(&out.stdout);
    if !messages.is_empty() {
        eprintln!("Lean accepts the code, saying:\n{messages}");
    }
    true
}
