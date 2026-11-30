//! Points the linker at the libtorch of the Python that maturin builds for.
//!
//! torch-sys finds libtorch through the `python` on PATH, but reruns its build script only
//! when a `LIBTORCH_*` variable changes, so within a build profile it keeps the libtorch of
//! the first environment that built it. uv builds in throwaway environments that it deletes
//! afterwards, so a later build would search a directory that is gone. This script reruns
//! whenever the interpreter changes (`PYO3_PYTHON`, which maturin sets).
//!
//! It sets no rpath: `reactor/__init__.py` imports torch before the extension module, which
//! then binds to the libtorch already loaded, in whichever environment that is.

use std::env;
use std::process::Command;

const PRINT_TORCH_LIB: &str =
    "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))";

fn main() {
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    println!("cargo:rerun-if-env-changed=VIRTUAL_ENV");
    let python = env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let output = Command::new(&python)
        .args(["-c", PRINT_TORCH_LIB])
        .output()
        .unwrap_or_else(|e| panic!("could not run {python}: {e}"));
    if !output.status.success() {
        panic!(
            "could not import torch with {python}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let torch_lib = String::from_utf8(output.stdout).expect("torch's path is not UTF-8");
    println!("cargo:rustc-link-search=native={}", torch_lib.trim());
}
