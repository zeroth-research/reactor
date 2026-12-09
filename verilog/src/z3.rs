/*!
# Running z3

Finds the z3 binary and runs it on an SMT-LIB script given as text. z3 is
looked up as `$Z3_BIN` (the binary itself), then
`~/tools/oss-cad-suite/bin/z3`, then `z3` on the `PATH`.
*/

use std::path::{Path, PathBuf};
use std::time::Duration;

/// The z3 binary, or `None` if there is none.
pub fn find() -> Option<PathBuf> {
    crate::find_tool("Z3_BIN", "z3", "--version")
}

/// Runs the z3 binary `bin` on `script` and returns its output lines
/// (`sat`, `unsat`, `unknown`, errors, values, …), with no time limit.
/// See [`run_with`].
pub fn run(bin: &Path, script: &str) -> Result<Vec<String>, String> {
    run_with(bin, script, None)
}

/// Runs the z3 binary `bin` on `script` and returns its output lines.
/// With a `timeout`, z3 gives up on every single `check-sat` that takes
/// longer (z3's `-t:` option, in milliseconds) and answers `unknown` for
/// it; the other `check-sat`s of the script still run.
///
/// Fails if z3 cannot be started, if it stops before it has read the
/// whole script, or if a signal ends it; the message then gives z3's exit
/// status and what it wrote to standard error. A script with errors is no
/// failure: z3 reports them in its output and goes on.
pub fn run_with(
    bin: &Path,
    script: &str,
    timeout: Option<Duration>,
) -> Result<Vec<String>, String> {
    crate::solver::Solver::Z3(bin.to_path_buf()).run_with(script, timeout)
}
