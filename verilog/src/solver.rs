/*!
# SMT solvers

The solvers the comparison with Yosys ([`crate::miter`]) can ask: z3 (see
[`crate::z3`]) or Bitwuzla. Both read an SMT-LIB script on standard input
and answer each `check-sat` and `get-value` on a line of their own, so a
script for one is a script for the other. Bitwuzla decides bit-vector
equalities through wide multiplications much faster than z3 (seconds
where z3 gives up after half an hour, in the PID controllers of the
flight controller), z3 is the default.

Bitwuzla is looked up as `$BITWUZLA_BIN` (the binary itself), then
`~/tools/oss-cad-suite/bin/bitwuzla`, then `bitwuzla` on the `PATH`. It
runs as `bitwuzla --lang smt2 --produce-models [--time-limit-per=MS]`,
reading the script from standard input. Unlike z3, Bitwuzla stops at the
first error in a script.
*/

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// A solver binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Solver {
    Z3(PathBuf),
    Bitwuzla(PathBuf),
}

/// The Bitwuzla binary, or `None` if there is none.
pub fn find_bitwuzla() -> Option<PathBuf> {
    crate::find_tool("BITWUZLA_BIN", "bitwuzla", "--version")
}

impl Solver {
    /// The solver called `name` (`z3` or `bitwuzla`), found as its module
    /// docs say, or why there is none.
    pub fn find(name: &str) -> Result<Self, String> {
        match name {
            "z3" => crate::z3::find()
                .map(Solver::Z3)
                .ok_or("z3 not found (set $Z3_BIN)".into()),
            "bitwuzla" => find_bitwuzla()
                .map(Solver::Bitwuzla)
                .ok_or("bitwuzla not found (set $BITWUZLA_BIN)".into()),
            _ => Err(format!("unknown solver `{name}` (`z3` or `bitwuzla`)")),
        }
    }

    /// The solver's name, for messages.
    pub fn name(&self) -> &'static str {
        match self {
            Solver::Z3(_) => "z3",
            Solver::Bitwuzla(_) => "bitwuzla",
        }
    }

    /// Runs the solver on `script` and returns its output lines (`sat`,
    /// `unsat`, `unknown`, values, errors, …). With a `timeout`, the solver
    /// gives up on every single `check-sat` that takes longer and answers
    /// `unknown` for it. Fails as [`run_tool`] says.
    pub fn run_with(&self, script: &str, timeout: Option<Duration>) -> Result<Vec<String>, String> {
        let ms = timeout.map(|t| t.as_millis().max(1));
        match self {
            Solver::Z3(bin) => {
                // z3 reads `-t:0` as no limit
                let mut args = vec!["-smt2".to_string(), "-in".to_string()];
                args.extend(ms.map(|ms| format!("-t:{ms}")));
                run_tool(bin, &args, "z3", script)
            }
            Solver::Bitwuzla(bin) => {
                let mut args = vec![
                    "--lang".to_string(),
                    "smt2".to_string(),
                    "--produce-models".to_string(),
                ];
                args.extend(ms.map(|ms| format!("--time-limit-per={ms}")));
                run_tool(bin, &args, "bitwuzla", script)
            }
        }
    }
}

/// Runs the binary `bin` (called `label` in messages) with the arguments
/// `args` on `script`, given on standard input, and returns its output
/// lines (retrying for up to a second while the binary is busy, being
/// written). Fails if it cannot be started, if it stops before it has read the
/// whole script, or if a signal ends it; the message then gives its exit
/// status and what it wrote to standard error. Another exit status is no
/// failure: a solver reports errors in the script in its output.
pub fn run_tool(
    bin: &Path,
    args: &[String],
    label: &str,
    script: &str,
) -> Result<Vec<String>, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", bin.display());
    let spawn = || {
        Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    };
    // a binary just written may still be open for writing in a process
    // that another thread is starting (until it executes): wait for it
    let mut tries = 0;
    let mut child = loop {
        match spawn() {
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 100 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(10));
            }
            started => break started.map_err(fail)?,
        }
    };
    let mut stdin = child.stdin.take().expect("piped");
    // a writer thread, so that the solver can write while it reads a long
    // script
    let script = script.to_string();
    let writer = std::thread::spawn(move || stdin.write_all(script.as_bytes()));
    let out = child.wait_with_output().map_err(fail)?;
    let written = writer.join().expect("writer");
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    let stopped = |why: String| {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let mut msg = format!("{}: {why} ({})", bin.display(), out.status);
        for (what, text) in [
            ("standard error", stderr.trim()),
            ("output", &lines.join("\n")),
        ] {
            if !text.is_empty() {
                msg += &format!("\n{what}:\n{text}");
            }
        }
        msg
    };
    if let Err(e) = written {
        return Err(stopped(format!(
            "{label} stopped before reading the whole script: {e}"
        )));
    }
    if out.status.code().is_none() {
        return Err(stopped(format!("{label} was ended by a signal")));
    }
    Ok(lines)
}
