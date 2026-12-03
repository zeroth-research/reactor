//! Helpers shared by the integration tests: finding the external tools,
//! temporary directories, translating sources and checking errors, the
//! examples, random values and traces, and the checks every accepted
//! design must pass (the translated module against the AST semantics on
//! random traces, and against Yosys's translation with the miter).
//!
//! Every test binary includes this module and uses a part of it.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use num_bigint::BigUint;
use verilog::ast::{Dir, Edge, Error, ErrorKind, Item, Override, Ty};
use verilog::ast_interp::{Interp, Values};
use verilog::elab::{self, Inst};
use verilog::iverilog::{bit_line, shown, simulator_differs, testbench};
use verilog::lower::{Translation, init_name, lower_inst};
use verilog::miter::{self, Verdict};
use verilog::rm_sim::{Sim, Valuation};
use verilog::{BitVec, constant, export, frontend, iverilog, qfbv, typing, yosys, z3};

// ---------------------------------------------------------------------
// external tools

/// Whether the environment variable `V2RM_ALLOW_MISSING_TOOLS` is `1`:
/// then a test that needs an external tool (Yosys, z3, iverilog) skips its
/// work with a message when the tool is not found. Without it the test
/// fails, so that a passing run means the independent checks with the
/// tools ran.
pub fn missing_tools_allowed() -> bool {
    std::env::var_os("V2RM_ALLOW_MISSING_TOOLS").is_some_and(|v| v == "1")
}

/// Fails the running test because `tool` was not found and it needs it for
/// `what` (all of its work, or a part). With `V2RM_ALLOW_MISSING_TOOLS=1`
/// (see [`missing_tools_allowed`]) it reports the skip instead, once per
/// test, and returns.
///
/// The message is written to the standard error stream directly, not with
/// `eprintln!`: the test harness captures `eprintln!` (shown only for
/// failed tests or with `--nocapture`), but not writes to the stream
/// itself, so a skip shows in every run of `cargo test`.
pub fn missing(tool: &str, what: &str) {
    static REPORTED: Mutex<BTreeSet<(String, String, String)>> = Mutex::new(BTreeSet::new());
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("?");
    if !missing_tools_allowed() {
        panic!(
            "{tool} not found, needed for {what}; install it (see `{tool}::find` for where it is \
             looked for) or set V2RM_ALLOW_MISSING_TOOLS=1 to skip this work"
        );
    }
    let key = (test.to_string(), tool.to_string(), what.to_string());
    if !REPORTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key)
    {
        return;
    }
    let _ = writeln!(
        std::io::stderr(),
        "SKIPPED in {test}: {what}: {tool} not found (allowed by V2RM_ALLOW_MISSING_TOOLS=1)"
    );
}

/// Yosys and z3; if one is missing, fails the test, or returns `None` when
/// missing tools are allowed (see [`missing`]); `what` is the work left out.
pub fn tools_for(what: &str) -> Option<(PathBuf, PathBuf)> {
    let (y, z) = (yosys::find(), z3::find());
    if y.is_none() {
        missing("yosys", what);
    }
    if z.is_none() {
        missing("z3", what);
    }
    Some((y?, z?))
}

/// Yosys and z3 for the whole test (see [`tools_for`]).
pub fn tools() -> Option<(PathBuf, PathBuf)> {
    tools_for("the whole test")
}

// ---------------------------------------------------------------------
// temporary files

/// A new empty directory below the test target's temporary directory,
/// named after `label`, the process and a counter, so that runs at the
/// same time (two `cargo test`, or tests of one run) never share files.
/// Removed with its contents when dropped, unless the test fails (then it
/// stays for inspection).
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_TARGET_TMPDIR"));
        std::fs::create_dir_all(root).unwrap();
        loop {
            let k = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!("{label}-{}-{k}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("{}: {e}", path.display()),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn join(&self, name: impl AsRef<Path>) -> PathBuf {
        self.0.join(name)
    }

    /// Writes `text` to the file `name` in the directory; its path.
    pub fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

// ---------------------------------------------------------------------
// translating sources

/// The translation of the design `src` (its top module and every
/// instance below it), from a file `test.sv`.
pub fn translate(src: &str) -> Result<Translation, Error> {
    let inst = elab::load(src, "test.sv")?;
    lower_inst(&inst)
}

/// Translates `src` and expects an error at the first occurrence of
/// `needle` in line `line` of `src`, with a message containing `msg`.
pub fn rejects(src: &str, line: usize, needle: &str, msg: &str) {
    let err = match translate(src) {
        Ok(_) => panic!("accepted:\n{src}"),
        Err(e) => e,
    };
    assert!(err.msg.contains(msg), "{src}\n{err}\nexpected: {msg}");
    let text = src.lines().nth(line - 1).unwrap();
    let col = text
        .find(needle)
        .unwrap_or_else(|| panic!("`{needle}` not in `{text}`"))
        + 1;
    assert_eq!(
        (err.span.unwrap().line, err.span.unwrap().col),
        (line, col),
        "{src}\n{err}\nexpected at `{needle}`"
    );
}

/// A module `name` with the port list `ports` and the body `body`; the
/// body starts in line 2.
pub fn module(name: &str, ports: &str, body: &str) -> String {
    format!("module {name}({ports});\n{body}\nendmodule\n")
}

// ---------------------------------------------------------------------
// the examples

/// The example designs `examples/*.sv`, sorted.
pub fn examples() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "sv"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty());
    paths
}

/// The file name of `path` without its extension.
pub fn stem(path: &Path) -> String {
    path.file_stem().unwrap().to_string_lossy().into_owned()
}

/// The hierarchy and the translation of the design in the file `path`.
pub fn load(path: &Path) -> (Inst, Translation) {
    let inst = elab::load_file(path).unwrap_or_else(|e| panic!("{}:{e}", path.display()));
    let t = lower_inst(&inst).unwrap_or_else(|e| panic!("{}:{e}", path.display()));
    (inst, t)
}

/// Every register of a hierarchy, by path, with its type.
pub fn registers(inst: &Inst) -> BTreeMap<String, Ty> {
    inst.registers()
        .into_iter()
        .map(|path| {
            let (prefix, q) = match path.rsplit_once('.') {
                Some((p, q)) => (format!("{p}."), q.to_string()),
                None => (String::new(), path.clone()),
            };
            let env = typing::env(&inst.at(&prefix).module).unwrap();
            let ty = env[&q].ty;
            (path, ty)
        })
        .collect()
}

/// The registers of a hierarchy without an initial value (those whose
/// power-on value is free), by path, with their types.
pub fn uninitialized(inst: &Inst) -> BTreeMap<String, Ty> {
    let initialized = inst.initialized();
    registers(inst)
        .into_iter()
        .filter(|(p, _)| !initialized.contains(p))
        .collect()
}

/// `name=hex …` as values of the signals' widths.
pub fn values(text: &str, width: impl Fn(&str) -> usize) -> Values {
    text.split_whitespace()
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap();
            let n = BigUint::parse_bytes(v.as_bytes(), 16).unwrap();
            (k.to_string(), BitVec::new(width(k), n).unwrap())
        })
        .collect()
}

pub use verilog::iverilog::design_inputs;

/// The asynchronous resets of the hierarchy, by name (see
/// `Inst::naming`), with their edges (`posedge` for an active-high reset).
pub fn resets(inst: &Inst) -> BTreeMap<String, Edge> {
    let naming: BTreeMap<String, String> = inst.naming().into_iter().collect();
    let mut out = BTreeMap::new();
    let mut walk = vec![(inst, String::new())];
    while let Some((i, prefix)) = walk.pop() {
        for item in &i.module.items {
            if let Item::AlwaysFf { reset: Some(r), .. } = item {
                out.insert(naming[&format!("{prefix}{}", r.name)].clone(), r.edge);
            }
        }
        for (u, child) in &i.children {
            walk.push((child, format!("{prefix}{u}.")));
        }
    }
    out
}

// ---------------------------------------------------------------------
// random values

/// A seed for the randomness of one design, from `base` and the design's
/// name (FNV-1a): each design gets its own sequence, which adding or
/// removing another design does not change.
pub fn seed(base: u64, name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    base ^ h
}

/// A pseudo-random generator (64-bit LCG).
pub struct Rand(pub u64);

impl Rand {
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 16
    }

    /// A number below `n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A value of the given width, biased towards the edge cases 0, 1, all
    /// ones, the most negative and the largest signed value, and small
    /// values, to hit equalities, carries and overflows.
    pub fn bits(&mut self, width: usize) -> BitVec {
        match self.below(10) {
            0 => BitVec::zero(width),
            1 => BitVec::wrap(width, 1u8),
            2 => BitVec::from_signed(width, -1),
            3 => BitVec::wrap(width, BigUint::from(1u8) << (width - 1)),
            4 => BitVec::wrap(width, (BigUint::from(1u8) << (width - 1)) - 1u8),
            5 => BitVec::wrap(width, self.below(4)),
            _ => {
                let mut v = BigUint::from(0u8);
                for _ in 0..width.div_ceil(48) {
                    v = (v << 48) | BigUint::from(self.next());
                }
                BitVec::wrap(width, v)
            }
        }
    }

    /// A value for every input of the design (see [`design_inputs`]),
    /// clocks included.
    pub fn inputs(&mut self, inst: &Inst) -> Values {
        design_inputs(inst)
            .into_iter()
            .map(|(name, ty, _)| (name, self.bits(ty.width)))
            .collect()
    }

    /// A value for every register without an initial value, by path.
    pub fn registers(&mut self, inst: &Inst) -> Values {
        uninitialized(inst)
            .into_iter()
            .map(|(q, ty)| (q, self.bits(ty.width)))
            .collect()
    }

    /// `rounds` values for every input of the top of `inst`, with the
    /// clocks `clocks` driven as `gen` says. With a generator, the inputs
    /// that are asynchronous resets are active in the first two rounds and
    /// then in one round of eight on average (random values would keep
    /// them active half the time).
    pub fn trace(
        &mut self,
        inst: &Inst,
        clocks: &[String],
        clocking: Gen,
        rounds: usize,
    ) -> Vec<Values> {
        let resets = resets(inst);
        // per clock: its period (in rounds per level) and first level
        let shapes: Vec<(usize, u64)> = clocks
            .iter()
            .map(|_| {
                let period = match clocking {
                    Gen::Toggle => 1,
                    _ => 1 + (self.next() % 3) as usize,
                };
                (period, self.next() % 2)
            })
            .collect();
        (0..rounds)
            .map(|k| {
                let mut v = self.inputs(inst);
                if clocking != Gen::Random {
                    for (c, (period, first)) in clocks.iter().zip(&shapes) {
                        let level = (first + (k / period) as u64) % 2;
                        v.insert(c.clone(), BitVec::new(1, level as u128).unwrap());
                    }
                    for (r, edge) in &resets {
                        if let Some(w) = v.get(r).map(BitVec::width) {
                            let active = k < 2 || self.next().is_multiple_of(8);
                            let level = active == (*edge == Edge::Pos);
                            v.insert(r.clone(), BitVec::new(w, level as u128).unwrap());
                        }
                    }
                }
                v
            })
            .collect()
    }
}

/// How a trace drives the clocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gen {
    /// A random level in every round, like every other input.
    Random,
    /// Every clock toggles in every round, all at once.
    Toggle,
    /// Every clock toggles with its own period of 1 to 3 rounds.
    Periods,
}

impl Gen {
    /// The generators, in turn.
    pub fn nth(k: usize) -> Self {
        [Gen::Random, Gen::Toggle, Gen::Periods][k % 3]
    }
}

// ---------------------------------------------------------------------
// checks of accepted designs

/// The translated module `t` of `inst` computes the same values as the
/// AST semantics, from the same initial register values (given to
/// `q@init` in the first round, and random values without effect in later
/// rounds), on `runs` random traces of `rounds` rounds, with clocks at
/// random levels or driven by generators (resets then in pulses). `label`
/// names the design in a failure.
pub fn rm_matches_ast(
    label: &str,
    (inst, t): (&Inst, &Translation),
    rand: &mut Rand,
    runs: usize,
    rounds: usize,
) {
    for run in 0..runs {
        let init = rand.registers(inst);
        let mut interp = Interp::new(inst, &init).unwrap();
        let mut sim = Sim::new(&t.module);
        let trace = rand.trace(inst, &t.clocks, Gen::nth(run), rounds);
        for (k, inputs) in trace.iter().enumerate() {
            let expected = interp.step(inputs).unwrap();
            let regs = if k == 0 {
                init.clone()
            } else {
                rand.registers(inst)
            };
            let extl: Valuation = inputs
                .iter()
                .map(|(n, v)| (t.var(n), v.clone()))
                .chain(regs.iter().map(|(q, v)| (t.var(&init_name(q)), v.clone())))
                .filter(|(var, _)| t.module.extl().contains(var))
                .collect();
            let got = sim.step(&extl).unwrap();
            let mut compared = BTreeSet::new();
            for (var, value) in &got {
                let name = t.name(var);
                if name.contains('@') {
                    continue;
                }
                assert_eq!(
                    value, &expected[name],
                    "{label}: `{name}` in round {k} from {init:?} with inputs {inputs:?}"
                );
                compared.insert(name);
            }
            // the only signals without a variable: the inputs and the
            // blackbox outputs that nothing reads
            let external: BTreeSet<&str> = t.module.extl().iter().map(|v| t.name(v)).collect();
            let unread: BTreeSet<&str> = (t.unread_inputs.iter())
                .chain(&t.blackbox_outputs)
                .map(String::as_str)
                .filter(|n| !external.contains(n))
                .collect();
            let missing: BTreeSet<&str> = (expected.keys())
                .map(String::as_str)
                .filter(|n| !compared.contains(n))
                .collect();
            assert_eq!(missing, unread, "{label}: signals without a variable");
        }
    }
}

/// Whether the miter of our translation `t` of the design in `files` and
/// Yosys's proves the init round and one update round equal on every
/// controlled variable; if not, the queries not proved equal.
pub fn miter_equal(
    (yosys, z3): (&Path, &Path),
    files: &[&Path],
    t: &Translation,
) -> Result<(), String> {
    let ys = yosys::run(yosys, files, &t.name, &[]).map_err(|e| format!("Yosys: {e}"))?;
    let m = miter::build(t, &ys)?;
    let differ: Vec<String> = miter::check(z3, &m)?
        .into_iter()
        .filter(|(_, _, v)| *v != Verdict::Equal)
        .map(|(phase, name, v)| format!("`{name}` in {phase:?}: {v:?}"))
        .collect();
    if differ.is_empty() {
        Ok(())
    } else {
        Err(differ.join("\n"))
    }
}

/// Rewrites the module of `t` into the SMT-LIB bit-vector op set
/// ([`qfbv::bridge`]) and checks with z3 that its init and update rounds
/// compute what those of `t` compute; then exports it into the operations
/// of the `theory` crate and checks that the result is the same module
/// ([`exported_equal`]). Returns the bridged module, or `None` if `t` has
/// words too wide for the op set. The z3 check needs z3 (see [`missing`]).
/// `label` names the design in a failure.
pub fn bridge_equal(label: &str, t: &Translation) -> Option<qfbv::Bridged> {
    let b = match qfbv::bridge(t) {
        Ok(b) => b,
        Err(e) if e.kind == ErrorKind::Unsupported => return None,
        Err(e) => panic!("{label}bridging: {e}"),
    };
    match z3::find() {
        Some(z3) => {
            let differ =
                qfbv::bridge::check(&z3, t, &b).unwrap_or_else(|e| panic!("{label}z3: {e}"));
            assert!(
                differ.is_empty(),
                "{label}the bridged module differs: {differ:?}"
            );
        }
        None => missing("z3", "the check of the bridged modules"),
    }
    exported_equal(label, &b);
    Some(b)
}

/// The matrix of a constant in tests: the value and width, printed as
/// `w'dv` like the constants of [`qfbv`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Num(pub u64, pub usize);

impl theory::Matrix for Num {
    fn shape(&self) -> [usize; 2] {
        [1, 1]
    }
}

impl std::fmt::Display for Num {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}'d{}", self.1, self.0)
    }
}

/// An op's name without case and punctuation: `ZERO_EXTEND[3]` of
/// [`qfbv`] and `ZeroExtend(3)` of `theory` are the same.
fn op_name(op: &impl std::fmt::Display) -> String {
    let s = op.to_string().to_lowercase();
    s.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'')
        .collect()
}

/// Exports `b` into the operations of the `theory` crate and checks that
/// the result is `b` renamed: the same variables (by sort and class),
/// atoms, blocks and terms, each term with the op of the same name (up to
/// case and punctuation) on wires of the same sorts, a wire written or read
/// in two places in one of the same in the other.
pub fn exported_equal(label: &str, b: &qfbv::Bridged) -> export::Exported<Num> {
    let e = export::export(b, Num).unwrap_or_else(|e| panic!("{label}export: {e}"));
    let (m, n) = (&b.module, &e.module);
    for (ours, theirs) in [
        (m.extl(), n.extl()),
        (m.intf(), n.intf()),
        (m.prvt(), n.prvt()),
    ] {
        let mapped: BTreeSet<_> = ours.iter().map(|v| e.vars[v].clone()).collect();
        let theirs: BTreeSet<_> = theirs.iter().cloned().collect();
        assert_eq!(mapped, theirs, "{label}exported variables");
    }
    for (v, x) in &e.vars {
        assert_eq!(
            export::sort(*v.dtype()),
            *x.dtype(),
            "{label}sort of a variable"
        );
    }
    assert_eq!(m.atoms().len(), n.atoms().len(), "{label}exported atoms");
    let mut wires = std::collections::HashMap::new();
    for (a, x) in m.atoms().iter().zip(n.atoms()) {
        assert_eq!(
            a.ctrl().len(),
            x.ctrl().len(),
            "{label}controlled variables"
        );
        let blocks = [
            (
                a.init().iter().collect::<Vec<_>>(),
                x.init().iter().collect::<Vec<_>>(),
            ),
            (a.update().iter().collect(), x.update().iter().collect()),
        ];
        for (ours, theirs) in blocks {
            assert_eq!(ours.len(), theirs.len(), "{label}exported block");
            for (t, u) in ours.iter().zip(theirs) {
                assert_eq!(op_name(t.itype()), op_name(u.itype()), "{label}exported op");
                assert_eq!(t.write().len(), u.write().len(), "{label}written wires");
                assert_eq!(t.read().len(), u.read().len(), "{label}read wires");
                let pairs = t
                    .write()
                    .iter()
                    .zip(u.write())
                    .chain(t.read().iter().zip(u.read()));
                for (w, y) in pairs {
                    assert_eq!(export::sort(*w.dtype()), *y.dtype(), "{label}wire sort");
                    assert_eq!(
                        *wires.entry(*w).or_insert_with(|| y.clone()),
                        *y,
                        "{label}wire renamed twice"
                    );
                }
            }
        }
    }
    e
}

// ---------------------------------------------------------------------
// iverilog

/// Whether iverilog's output line `got` agrees with the expected `line`
/// (both as [`bit_line`] prints them, every signal at its width). In a
/// signal whose entry of `x` is set (see [`may_be_x`]), a bit that iverilog
/// prints as x agrees with either bit: iverilog gives x to bits read outside
/// a signal, where we read 0. Other signals must agree exactly.
pub fn agrees(got: &str, line: &str, x: &[bool]) -> bool {
    let got: Vec<&str> = got.split(' ').collect();
    let line: Vec<&str> = line.split(' ').collect();
    got.len() == line.len()
        && got.iter().zip(&line).zip(x).all(|((g, e), &x)| {
            g == e
                || x && g.len() == e.len()
                    && g.chars().zip(e.chars()).all(|(g, e)| g == e || g == 'x')
        })
}

/// For each signal of [`shown`], whether iverilog may give it x bits where
/// we compute values: whether it depends, through any item (registers
/// included, which keep an x once they latch it), on a read that may select
/// bits outside a signal (the reads of `t.out_of_range`). Each such read is
/// found by its position, in the instance its warning names. Dependence is
/// syntactic, per assignment: its targets depend on the reads of its
/// right-hand side, of the indices of its target and of the conditions and
/// `case` selectors around it.
pub fn may_be_x(inst: &Inst, t: &Translation) -> Vec<bool> {
    use verilog::ast::{Span, Stmt, StmtKind};
    let naming: BTreeMap<String, String> = inst.naming().into_iter().collect();
    // the out-of-range reads: instance prefix and position
    let mut unseen: BTreeSet<(String, Span)> = t
        .out_of_range
        .iter()
        .map(|w| {
            let prefix = match w.msg.rsplit_once(" (in instance `") {
                Some((_, p)) => format!("{}.", p.trim_end_matches("`)")),
                None => String::new(),
            };
            (prefix, w.span)
        })
        .collect();
    let oor = unseen.clone();
    // the assignments of a block: targets and reads (with positions)
    type Dep<'a> = (Vec<&'a String>, Vec<(&'a String, Span)>);
    fn deps<'a>(s: &'a Stmt, around: &mut Vec<(&'a String, Span)>, out: &mut Vec<Dep<'a>>) {
        match &s.kind {
            StmtKind::Block(ss) => ss.iter().for_each(|s| deps(s, around, out)),
            StmtKind::If(c, a, b) => {
                let n = around.len();
                c.reads(around);
                deps(a, around, out);
                deps(b, around, out);
                around.truncate(n);
            }
            StmtKind::Case {
                sel,
                items,
                default,
                ..
            } => {
                let n = around.len();
                sel.reads(around);
                for i in items {
                    i.labels.iter().for_each(|l| l.reads(around));
                }
                for i in items {
                    deps(&i.body, around, out);
                }
                if let Some(d) = default {
                    deps(d, around, out);
                }
                around.truncate(n);
            }
            StmtKind::NonBlocking { lhs, rhs } | StmtKind::Blocking { lhs, rhs } => {
                let mut targets = Vec::new();
                lhs.targets(&mut targets);
                let mut reads = around.clone();
                rhs.reads(&mut reads);
                lhs.reads(&mut reads);
                out.push((targets, reads));
            }
            StmtKind::Unknown { .. } => {}
        }
    }
    // every assignment, by name; the targets of the ones with an
    // out-of-range read
    let mut edges: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    let mut x: BTreeSet<String> = BTreeSet::new();
    let mut walk = vec![(inst, String::new())];
    while let Some((i, prefix)) = walk.pop() {
        let canon = |n: &str| naming[&format!("{prefix}{n}")].clone();
        for item in &i.module.items {
            let mut assignments: Vec<Dep> = Vec::new();
            match item {
                Item::Instance(u) => {
                    for (c, _) in u.conns(Dir::Input).filter(|(_, f)| !f.blackbox) {
                        let Some(e) = &c.actual else { continue };
                        let mut reads = Vec::new();
                        e.reads(&mut reads);
                        let port = format!("{}.{}", u.name, c.port);
                        let hit = reads
                            .iter()
                            .any(|(_, s)| oor.contains(&(prefix.clone(), *s)));
                        if hit {
                            x.insert(canon(&port));
                        }
                        let read = reads.iter().map(|(n, _)| canon(n)).collect();
                        edges.push((vec![canon(&port)], read));
                        for (_, s) in reads {
                            unseen.remove(&(prefix.clone(), s));
                        }
                    }
                    continue;
                }
                Item::Assign { lhs, rhs, .. } => {
                    let mut targets = Vec::new();
                    lhs.targets(&mut targets);
                    let mut reads = Vec::new();
                    rhs.reads(&mut reads);
                    lhs.reads(&mut reads);
                    assignments.push((targets, reads));
                }
                Item::AlwaysFf { body, .. } | Item::AlwaysComb { body, .. } => {
                    deps(body, &mut Vec::new(), &mut assignments)
                }
            }
            for (targets, reads) in assignments {
                let targets: Vec<String> = targets.into_iter().map(|q| canon(q)).collect();
                if reads
                    .iter()
                    .any(|(_, s)| oor.contains(&(prefix.clone(), *s)))
                {
                    x.extend(targets.iter().cloned());
                }
                for (_, s) in &reads {
                    unseen.remove(&(prefix.clone(), *s));
                }
                let read = reads.iter().map(|(n, _)| canon(n)).collect();
                edges.push((targets, read));
            }
        }
        for (u, child) in &i.children {
            walk.push((child, format!("{prefix}{u}.")));
        }
    }
    assert!(
        unseen.is_empty(),
        "out-of-range reads in no item: {unseen:?}"
    );
    loop {
        let before = x.len();
        for (targets, read) in &edges {
            if read.iter().any(|r| x.contains(r)) {
                x.extend(targets.iter().cloned());
            }
        }
        if x.len() == before {
            break;
        }
    }
    shown(inst).iter().map(|s| x.contains(s)).collect()
}

/// Compiles and runs a testbench for the design at `path`, and returns
/// its output lines.
pub fn run_iverilog(bin: &Path, path: &Path, tb: &str) -> Vec<String> {
    iverilog::simulate(bin, &[path], tb).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The AST semantics agree with iverilog on a random trace of `rounds`
/// rounds of the design in `files`, round by round, up to the x bits
/// [`agrees`] allows. iverilog gets the parameter values `overrides` of
/// the top module (name and value as source text) as `defparam`s. `label`
/// names the design in a failure.
pub fn ast_matches_iverilog(
    label: &str,
    bin: &Path,
    (files, overrides): (&[&Path], &[(&str, &str)]),
    (inst, t): (&Inst, &Translation),
    rand: &mut Rand,
    rounds: usize,
) {
    let init = rand.registers(inst);
    let clocking = Gen::nth(rand.below(3));
    let trace = rand.trace(inst, &t.clocks, clocking, rounds);
    let mut interp = Interp::new(inst, &init).unwrap();
    let expected: Vec<String> = trace
        .iter()
        .map(|v| bit_line(inst, &interp.step(v).unwrap()))
        .collect();
    let defparams: String = (overrides.iter())
        .map(|(name, value)| format!("  defparam dut.{name} = {value};\n"))
        .collect();
    let tb = testbench(inst, &init, &trace).replacen(
        "module tb;\n",
        &format!("module tb;\n{defparams}"),
        1,
    );
    let got = iverilog::simulate(bin, files, &tb).unwrap_or_else(|e| panic!("{label}{e}"));
    assert_eq!(got.len(), expected.len(), "{label}{got:?}");
    let x = may_be_x(inst, t);
    for (k, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert!(
            agrees(g, e, &x),
            "{label}iverilog vs AST in round {k} = {:?} from {init:?}\n{g}\n{e}",
            trace[k]
        );
    }
}

/// How an accepted design is checked by [`accepted_with`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Check {
    /// Against the AST semantics and Yosys.
    All,
    /// Not against Yosys, for the reason given (the AST semantics is still
    /// checked against iverilog): Yosys reads the design otherwise than the
    /// standard, or the miter cannot compare what Yosys makes of it.
    NotYosys(&'static str),
    /// Against the AST semantics only, neither against Yosys nor against
    /// iverilog, for the reason given: both tools reject the design.
    AstOnly(&'static str),
}

/// The check of a design translated with its initial values dropped
/// (see [`accepted_files`]).
pub const KEEPS_INITIAL_VALUES: Check =
    Check::NotYosys("Yosys keeps the initial values that the translation drops");

/// Translates the accepted design `src` (panics if it is rejected) and
/// checks the translation: against the AST semantics on random traces,
/// and against Yosys's translation with the miter (which needs Yosys and
/// z3, see [`missing`]). The AST semantics is checked against iverilog on
/// a random trace (needs iverilog), except on designs where a simulator
/// schedules derived clocks otherwise ([`simulator_differs`]).
pub fn accepted(src: &str) -> Translation {
    accepted_with(src, Check::All)
}

/// If `V2RM_SNIPPETS` names a directory, writes the accepted design `src`
/// there as `<hash>.sv`, for the Python tests (`python/tests/test_verilog.py`)
/// to run as well.
fn dump_snippet(src: &str) {
    let Some(dir) = std::env::var_os("V2RM_SNIPPETS") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    // FNV-1a: the same name for the same text in every run
    let hash = (src.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    std::fs::write(dir.join(format!("{hash:016x}.sv")), src).unwrap();
}

/// [`accepted`], with the checks `check`.
pub fn accepted_with(src: &str, check: Check) -> Translation {
    dump_snippet(src);
    let dir = TempDir::new("accepted");
    let path = dir.write("test.sv", src);
    accepted_files(&[path], &[], false, check)
}

/// [`accepted_with`] for the design in `files` (one design, as for the
/// command line), its top module elaborated with the parameter values
/// `overrides` (name and value as source text, as `-G` gives them) and, if
/// `ignore_initializers`, with the initial values of registers dropped
/// ([`Inst::ignore_initializers`]).
///
/// iverilog gets the overrides as `defparam`s, and keeps the initial
/// values: its testbench sets every register the AST semantics starts free
/// before the first edge. Yosys is given neither, so a design with either
/// is checked with [`Check::NotYosys`] or [`Check::AstOnly`].
pub fn accepted_files(
    files: &[impl AsRef<Path>],
    overrides: &[(&str, &str)],
    ignore_initializers: bool,
    check: Check,
) -> Translation {
    let files: Vec<&Path> = files.iter().map(AsRef::as_ref).collect();
    let src: String = (files.iter())
        .map(|f| std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: {e}", f.display())))
        .collect();
    let label = format!("accepted design\n{src}\n");
    assert!(
        check != Check::All || (overrides.is_empty() && !ignore_initializers),
        "{label}Yosys is given neither parameter values nor dropped initial values: \
         check with `Check::NotYosys`"
    );
    let overrides_ast: Vec<Override> = (overrides.iter())
        .map(|(name, value)| Override {
            name: name.to_string(),
            value: constant::parse(value).unwrap_or_else(|e| panic!("{label}{name}: {e}")),
            span: None,
        })
        .collect();
    let d = frontend::parse_design_files(&files).unwrap_or_else(|e| panic!("{label}{e}"));
    let top = d.top().unwrap_or_else(|e| panic!("{label}{e}"));
    let mut inst =
        elab::elaborate(&d, &top, &overrides_ast).unwrap_or_else(|e| panic!("{label}{e}"));
    if ignore_initializers {
        inst.ignore_initializers();
    }
    let t = lower_inst(&inst).unwrap_or_else(|e| panic!("{label}{e}"));
    let mut rand = Rand(seed(0x9e37_79b9_7f4a_7c15, &src));
    rm_matches_ast(&label, (&inst, &t), &mut rand, 3, 30);
    match (check, simulator_differs(&inst)) {
        (Check::AstOnly(_), _) => {}
        (_, Some(why)) => eprintln!("{label}not compared with iverilog: {why}"),
        (_, None) => match iverilog::find() {
            Some(bin) => ast_matches_iverilog(
                &label,
                &bin,
                (&files, overrides),
                (&inst, &t),
                &mut rand,
                100,
            ),
            None => missing(
                "iverilog",
                "the comparison of accepted designs with iverilog",
            ),
        },
    }
    bridge_equal(&label, &t);
    if check == Check::All
        && let Some((yosys, z3)) = tools_for("the comparison of accepted designs with Yosys")
        && let Err(e) = miter_equal((&yosys, &z3), &files, &t)
    {
        panic!("{label}differs from Yosys:\n{e}");
    }
    t
}
