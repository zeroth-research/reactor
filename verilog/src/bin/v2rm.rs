//! `v2rm [--top NAME] [-G NAME=VALUE]… [--ignore-initializers] [--out-of-range wrap|zero] [--instances | --sized | --smt | --smt-init | --yosys [-t:MS] [--no-iverilog] [--slang] [--solver z3|bitwuzla]] FILE.sv…`:
//! translates the top module of a SystemVerilog design (with its
//! instances) and prints the reactive module. A design of several files is
//! read as if the files were one, in the order given (a file of blackbox
//! stubs, say); errors name the file they are in. Warnings (on standard
//! error) name the inputs nothing reads, every instance of a blackbox with
//! the signals it leaves free (see the crate docs, "The boundary of a
//! design"), reads that may select bits outside a signal or array, writes
//! to an element whose index wraps (see `--out-of-range`), and bits of
//! registers that no assignment writes (they keep their power-on value). `-G` sets a parameter of the top module
//! to a literal (`8`, `-3`, `4'hf`), taken as the parameter's declaration
//! takes a value. `--instances` first prints the module of every
//! instance as it is composed into its parent, children before parents.
//! `--sized` prints the design instead with every implicit resize written
//! out, as SystemVerilog in the explicit-width fragment (see the `sizing`
//! module of the library). `--smt` prints an update round of the module as
//! an SMT-LIB script instead, `--smt-init` the init round.
//!
//! `--ignore-initializers` drops the initial values of registers
//! (`logic q = c;`, `initial q = c;`, files loaded into written arrays), so
//! that they start with any value, as on hardware that does not keep
//! initial values (ASICs); constants and ROMs keep their values.
//!
//! `--out-of-range wrap|zero` chooses what an element of an unpacked
//! array is when its variable index is no address of the array (see
//! `OutOfRange` in the `ast` module of the library): with `wrap`, the
//! default, the low address bits of the index pick the element, in reads
//! and in writes, as in Verilator, Yosys and synthesized hardware; with
//! `zero`, all bits of the index form the address. Either way an address
//! beyond the last element reads 0 and writes nothing.
//!
//! `--yosys` compares the translation with Yosys's instead (see the
//! `miter` module of the library): for every variable on which the two
//! differ, in the init or in the update round, it prints a counterexample
//! and the replay of it in both interpreters, saying which side the
//! reference semantics agrees with. Needs Yosys and z3 (found as in the
//! `yosys` and `z3` modules), and does not take `-G` or
//! `--ignore-initializers` (Yosys keeps initial values). It refuses, before
//! running Yosys, a design with register bits that no assignment writes
//! (Yosys leaves them undriven). It warns if Yosys
//! is not the version the format of its output was checked with. `-t:MS` gives z3
//! at most `MS` milliseconds for each query (no limit without it); a query
//! that runs out of time is reported as `unknown:`. If iverilog is found
//! (as in the `iverilog` module) and `--no-iverilog` is not given, the step
//! of each counterexample is also simulated in iverilog, a second reference
//! independent of this crate's frontend, and its value printed with the
//! side it agrees with ("Yosys and iverilog agree against us" when both
//! differ from our module the same way); without iverilog a note on
//! standard error says the differences have no second opinion. A
//! counterexample, replay or opinion that cannot be made is reported under
//! its query, and the other queries are still reported. `--slang` makes
//! Yosys read the design with `read_slang` instead of `read_verilog` (see
//! the `yosys` module of the library), for SystemVerilog that
//! `read_verilog` does not read: array ports, assignment patterns, … Its
//! netlist reads x, so 0, for an element at an index beyond its array,
//! where ours wraps by default: compare such a design with
//! `--out-of-range zero`. `--solver bitwuzla` asks Bitwuzla instead of z3
//! (see the `solver` module of the library), which decides equalities
//! through wide multiplications much faster; `-t:MS` then limits each of
//! its queries likewise.
//!
//! The parser recurses once per operand of a chain of binary operators and
//! per level of parentheses, with about 10 KB of stack each, so the 8 MB of
//! the main thread end at about 800 operands in one expression. When a
//! file may hold such an expression (more than 400 characters that can
//! start an operator or open a parenthesis between two semicolons), and
//! always under `--yosys` (whose replay recurses along chains of
//! combinational signals), v2rm runs on a thread with a stack of 1 GiB
//! (reserved, used only as deep as the recursion goes). There the limit is
//! about 100 000 operands, far beyond what the parser handles in
//! reasonable time and memory (both grow with the square of the length of
//! a chain: 10 000 operands take minutes and gigabytes). Not always: on a
//! thread other than the main one the parser runs about 8 % slower. Should
//! the thread not start (a limit on virtual memory), v2rm runs on the main
//! thread. A macro that expands into a deep expression is not foreseen.
//!
//! Exit status: 0 when the module was printed, or under `--yosys` when
//! every query is equal; 1 under `--yosys` when a variable differs or z3
//! gave up on a query; 2 on an error in the design, in running Yosys or
//! z3, or in the arguments (each problem with the arguments gets a message
//! of its own, then the usage). `-h`/`--help` prints the usage.

use std::process::ExitCode;
use verilog::ast::{Error, ErrorKind, OutOfRange, Override, Warning};
use verilog::elab::Inst;
use verilog::lower::Translation;
use verilog::miter::{self, Verdict};
use verilog::smt::{self, Phase};
use verilog::solver::Solver;
use verilog::{constant, elab, frontend, iverilog, lower, sizing, yosys};

const USAGE: &str = "usage: v2rm [--top NAME] [-G NAME=VALUE]... [--ignore-initializers] \
                     [--out-of-range wrap|zero] [--instances | --sized | --smt | --smt-init | --yosys [-t:MS] [--no-iverilog] \
                     [--slang] [--solver z3|bitwuzla]] FILE.sv...";

/// Exit status: the translation was printed, or every query of `--yosys`
/// is equal.
const EQUAL: u8 = 0;
/// Exit status of `--yosys` when a variable differs or z3 gave up on a query.
const DIFFERS: u8 = 1;
/// Exit status on an error in the design or in running the tools, and on
/// wrong arguments.
const ERROR: u8 = 2;

/// What `v2rm` prints.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Print,
    Instances,
    Sized,
    Smt(Phase),
    Yosys,
}

impl Mode {
    fn flag(self) -> &'static str {
        match self {
            Mode::Print => "",
            Mode::Instances => "--instances",
            Mode::Sized => "--sized",
            Mode::Smt(Phase::Update) => "--smt",
            Mode::Smt(Phase::Init) => "--smt-init",
            Mode::Yosys => "--yosys",
        }
    }
}

/// The command line, checked.
#[derive(Clone)]
struct Options {
    top: Option<String>,
    params: Vec<String>,
    paths: Vec<String>,
    mode: Mode,
    ignore: bool,
    out_of_range: Option<OutOfRange>,
    timeout: Option<std::time::Duration>,
    /// Whether `--yosys` asks iverilog for a second opinion on each
    /// difference (not with `--no-iverilog`).
    iverilog: bool,
    /// Whether Yosys reads the design with `read_slang` (`--slang`).
    slang: bool,
    /// The solver of `--yosys` (`--solver`): `z3` or `bitwuzla`.
    solver: Option<&'static str>,
}

/// Reads the arguments (without the program name), or every problem with
/// them, one message each. `Ok(None)` for `--help`.
fn options(args: impl IntoIterator<Item = String>) -> Result<Option<Options>, Vec<String>> {
    let mut args = args.into_iter();
    let mut problems = Vec::new();
    let mut top: Option<String> = None;
    let mut params = Vec::new();
    let mut paths = Vec::new();
    let mut mode = Mode::Print;
    let mut ignore = false;
    let mut out_of_range = None;
    let mut timeout = None;
    let mut time_flag = None;
    let mut iverilog = true;
    let mut slang = false;
    let mut solver: Option<&'static str> = None;
    // an option's value: the next argument, unless it is missing or an option
    let value =
        |args: &mut dyn Iterator<Item = String>| args.next().filter(|v| !v.starts_with('-'));
    while let Some(a) = args.next() {
        let chosen = match a.as_str() {
            "--instances" => Some(Mode::Instances),
            "--sized" => Some(Mode::Sized),
            "--smt" => Some(Mode::Smt(Phase::Update)),
            "--smt-init" => Some(Mode::Smt(Phase::Init)),
            "--yosys" => Some(Mode::Yosys),
            _ => None,
        };
        if let Some(m) = chosen {
            if mode != Mode::Print && mode != m {
                problems.push(format!(
                    "`{}` and `{}` cannot be combined: each chooses what v2rm prints",
                    mode.flag(),
                    m.flag()
                ));
            } else {
                mode = m;
            }
            continue;
        }
        match a.as_str() {
            "-h" | "--help" => return Ok(None),
            "--top" => match value(&mut args) {
                Some(_) if top.is_some() => problems.push("`--top` given twice".into()),
                Some(t) => top = Some(t),
                None => problems.push("`--top` needs the name of a module".into()),
            },
            "--ignore-initializers" => ignore = true,
            "--out-of-range" => match value(&mut args).as_deref() {
                _ if out_of_range.is_some() => problems.push("`--out-of-range` given twice".into()),
                Some("wrap") => out_of_range = Some(OutOfRange::Wrap),
                Some("zero") => out_of_range = Some(OutOfRange::Zero),
                _ => problems.push("`--out-of-range` needs `wrap` or `zero`".into()),
            },
            "--no-iverilog" => iverilog = false,
            "--slang" => slang = true,
            "--solver" => match value(&mut args).as_deref() {
                _ if solver.is_some() => problems.push("`--solver` given twice".into()),
                Some("z3") => solver = Some("z3"),
                Some("bitwuzla") => solver = Some("bitwuzla"),
                _ => problems.push("`--solver` needs `z3` or `bitwuzla`".into()),
            },
            "-G" => match value(&mut args) {
                Some(p) => params.push(p),
                None => problems.push("`-G` needs NAME=VALUE".into()),
            },
            _ if a.starts_with("-G") => params.push(a[2..].to_string()),
            _ if a.starts_with("-t:") => match a[3..].parse::<u64>() {
                Ok(ms) if ms > 0 => {
                    timeout = Some(std::time::Duration::from_millis(ms));
                    time_flag = Some(a);
                }
                _ => problems.push(format!(
                    "`{a}`: the time limit must be a positive number of milliseconds"
                )),
            },
            _ if !a.starts_with('-') => paths.push(a),
            _ => problems.push(format!("unknown option `{a}`")),
        }
    }
    if paths.is_empty() {
        problems.push("no input file".into());
    }
    if mode == Mode::Yosys && ignore {
        problems.push(
            "`--ignore-initializers` cannot be used with `--yosys`: Yosys keeps initial values"
                .into(),
        );
    }
    if let Some(t) = time_flag.filter(|_| mode != Mode::Yosys) {
        problems.push(format!("`{t}` limits z3's queries, it needs `--yosys`"));
    }
    if !iverilog && mode != Mode::Yosys {
        problems
            .push("`--no-iverilog` is about the replay of `--yosys`, it needs `--yosys`".into());
    }
    if solver.is_some() && mode != Mode::Yosys {
        problems.push("`--solver` chooses the solver of `--yosys`, it needs `--yosys`".into());
    }
    if slang && mode != Mode::Yosys {
        problems.push("`--slang` chooses how Yosys reads the design, it needs `--yosys`".into());
    }
    if problems.is_empty() {
        Ok(Some(Options {
            top,
            params,
            paths,
            mode,
            ignore,
            out_of_range,
            timeout,
            iverilog,
            slang,
            solver,
        }))
    } else {
        Err(problems)
    }
}

/// The stack of the thread v2rm runs on (see the module docs).
const STACK: usize = 1 << 30;

fn main() -> ExitCode {
    let o = match options(std::env::args().skip(1)) {
        Ok(Some(o)) => o,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::from(EQUAL);
        }
        Err(problems) => {
            for p in problems {
                eprintln!("v2rm: {p}");
            }
            eprintln!("{USAGE}");
            return ExitCode::from(ERROR);
        }
    };
    if o.mode != Mode::Yosys && !deep(&o.paths) {
        return run(o);
    }
    let thread = std::thread::Builder::new()
        .name("v2rm".to_string())
        .stack_size(STACK);
    let copy = o.clone();
    match thread.spawn(move || run(o)) {
        Ok(t) => t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
        // on the main thread, if the thread does not start
        Err(_) => run(copy),
    }
}

/// Whether the files may hold an expression nested deeper than the main
/// thread's stack allows the parser (see the module docs): some text
/// between two semicolons has more than 400 characters that can start an
/// operator or open a parenthesis. An upper bound on the depth of the
/// expressions written out (not of those a macro expands into); a file
/// that cannot be read counts as shallow (reading it fails later).
fn deep(paths: &[String]) -> bool {
    paths.iter().any(|p| {
        let text = std::fs::read(p).unwrap_or_default();
        text.split(|&b| b == b';').any(|stretch| {
            let ops = stretch.iter().filter(|&&b| b"+-*/%&|^~!<>=?(".contains(&b));
            ops.count() > 400
        })
    })
}

fn run(o: Options) -> ExitCode {
    let Options {
        top,
        params,
        paths,
        mode,
        ignore,
        out_of_range,
        timeout,
        iverilog,
        slang,
        solver,
    } = o;
    let path = paths[0].clone();
    // the design, once parsed, to locate errors in their files
    let mut design = None;
    let result = (|| {
        let d = design.insert(frontend::parse_design_files(&paths)?);
        let top = match top {
            Some(t) => t,
            None => d.top()?,
        };
        let overrides = overrides(&params)?;
        let mut inst = elab::elaborate(d, &top, &overrides)?;
        if ignore {
            inst.ignore_initializers();
        }
        if let Some(mode) = out_of_range {
            inst.set_out_of_range(mode);
        }
        let t = if mode == Mode::Instances {
            lower::lower_with_instances(&inst)?
        } else {
            lower::lower_inst(&inst)?
        };
        Ok::<_, Error>((inst, t, overrides))
    })();
    // `FILE:L:C: message`, with the file of the error (the first file if
    // the design does not say)
    let located = |e: Error| {
        let e = match &design {
            Some(d) => d.located(e),
            None => e,
        };
        match e.file {
            Some(_) => e.to_string(),
            None => e.in_file(&path).to_string(),
        }
    };
    // `FILE:L:C: warning: message`
    let located_warning = |w: Warning| {
        let w = match &design {
            Some(d) => d.located_warning(w),
            None => w,
        };
        let file = w.file.map_or(path.clone(), |f| f.display().to_string());
        format!("{file}:{}: warning: {}", w.span, w.msg)
    };
    match result {
        Ok((inst, t, overrides)) => {
            for name in &t.unread_inputs {
                let port = inst.module.ports.iter().find(|p| p.decl.name == *name);
                match port {
                    Some(p) => eprintln!(
                        "{}",
                        located_warning(Warning::new(
                            p.decl.span,
                            format!("input `{name}` is never read and is left out")
                        ))
                    ),
                    None => {
                        eprintln!("{path}: warning: input `{name}` is never read and is left out")
                    }
                }
            }
            let repairs = design.as_ref().map(|d| d.warnings()).unwrap_or_default();
            for w in repairs
                .iter()
                .chain(&inst.warnings())
                .chain(&t.blackboxes)
                .chain(&t.out_of_range)
            {
                eprintln!("{}", located_warning(w.clone()));
            }
            for u in &t.unwritten {
                eprintln!("{}", located_warning(u.warning()));
            }
            let check = Check {
                timeout,
                iverilog,
                slang,
                solver,
            };
            let code = output(mode, &paths, &inst, &t, &overrides, check, &located);
            ExitCode::from(code)
        }
        Err(e) => {
            eprintln!("{}", located(e));
            ExitCode::from(ERROR)
        }
    }
}

/// The parameter overrides that `-G NAME=VALUE` arguments give.
fn overrides(params: &[String]) -> Result<Vec<Override>, Error> {
    let mut overrides = Vec::new();
    for p in params {
        let err = |msg: String| Error::unlocated(ErrorKind::User, format!("-G {p}: {msg}"));
        let (name, value) = p
            .split_once('=')
            .filter(|(name, _)| !name.is_empty())
            .ok_or_else(|| err("expected NAME=VALUE".into()))?;
        let value = constant::parse(value).map_err(err)?;
        overrides.push(Override {
            name: name.to_string(),
            value,
            span: None,
        });
    }
    Ok(overrides)
}

/// How `--yosys` compares: z3's time per query, and whether iverilog is
/// asked about each difference.
#[derive(Clone, Copy)]
struct Check {
    timeout: Option<std::time::Duration>,
    iverilog: bool,
    slang: bool,
    solver: Option<&'static str>,
}

/// Prints what `mode` asks for of the translation `t` of `inst`; returns
/// the exit code. `located` formats an error with its file.
fn output(
    mode: Mode,
    paths: &[String],
    inst: &Inst,
    t: &Translation,
    overrides: &[Override],
    check: Check,
    located: &dyn Fn(Error) -> String,
) -> u8 {
    let path = &paths[0];
    match mode {
        Mode::Yosys => match yosys_check(paths, inst, t, overrides, check) {
            Ok(true) => EQUAL,
            Ok(false) => DIFFERS,
            Err(e) => {
                eprintln!("{path}: {e}");
                ERROR
            }
        },
        Mode::Sized => match sizing::print(inst) {
            Ok(text) => {
                print!("{text}");
                EQUAL
            }
            Err(e) => {
                eprintln!("{}", located(e));
                ERROR
            }
        },
        Mode::Smt(phase) => {
            print!("(set-logic QF_BV)\n{}", smt::round(t, phase).text);
            EQUAL
        }
        Mode::Instances | Mode::Print => {
            if mode == Mode::Instances {
                for part in &t.instances {
                    println!("{}", t.print_part(part));
                }
            }
            print!("{}", t.print());
            EQUAL
        }
    }
}

/// Compares `t`, lowered from `inst`, with Yosys's translation of the
/// files at `paths`, printing every difference with its counterexample and
/// replay (and iverilog's opinion, if `check` asks for it and iverilog is
/// found), giving z3 at most `check.timeout` per query. `Ok(true)` if every
/// variable is equal in both rounds. A counterexample, replay or opinion
/// that fails is reported in the block of its query, and the other queries
/// are still reported; it does not change the result.
fn yosys_check(
    paths: &[String],
    inst: &Inst,
    t: &Translation,
    overrides: &[Override],
    check: Check,
) -> Result<bool, String> {
    miter::comparable(t)?;
    let yosys = yosys::find().ok_or("yosys not found (set $YOSYS_BIN)")?;
    if let Some(w) = yosys::version_warning(&yosys::version(&yosys)) {
        eprintln!("{}: warning: {w}", paths[0]);
    }
    let solver = Solver::find(check.solver.unwrap_or("z3"))?;
    let files: Vec<&std::path::Path> = paths.iter().map(|p| p.as_ref()).collect();
    let reading = yosys::Reading::of(inst, t, check.slang);
    let ys = yosys::run_with(&yosys, &files, &t.name, overrides, &reading)?;
    let mut m = miter::build(t, &ys)?;
    m.timeout = check.timeout;
    let simulator = if check.iverilog {
        iverilog::find()
    } else {
        None
    };
    let verdicts = miter::check_with(&solver, &m)?;
    let round = |phase| match phase {
        Phase::Init => "init",
        Phase::Update => "update",
    };
    // a message of several lines, indented under its query
    let indent = |e: String| e.replace('\n', "\n    ");
    let mut equal = 0;
    for (phase, name, verdict) in &verdicts {
        match verdict {
            Verdict::Equal => equal += 1,
            Verdict::Unknown => println!("unknown: `{name}` in the {} round", round(*phase)),
            Verdict::Differs => {
                println!("differs: `{name}` in the {} round", round(*phase));
                let cex = m
                    .queries
                    .iter()
                    .find(|q| q.phase == *phase && &q.name == name)
                    .ok_or_else(|| format!("the miter has no query of `{name}`"))
                    .and_then(|q| miter::counterexample_with(&solver, &m, q));
                match cex {
                    Err(e) => println!("  no counterexample: {}", indent(e)),
                    Ok(cex) => {
                        println!("  {cex}");
                        match miter::replay(inst, t, &cex) {
                            Ok(replay) => {
                                println!("  {replay}");
                                let Some(bin) = &simulator else { continue };
                                match miter::second_opinion(bin, &files, inst, t, &cex, &replay) {
                                    Ok(Some(opinion)) => println!("  {opinion}"),
                                    Ok(None) => {}
                                    Err(e) => println!("  no second opinion: {}", indent(e)),
                                }
                            }
                            Err(e) => println!("  no replay: {}", indent(e)),
                        }
                    }
                }
            }
        }
    }
    if check.iverilog && simulator.is_none() && equal < verdicts.len() {
        eprintln!(
            "{}: note: iverilog not found (set $IVERILOG_BIN to its directory), so the \
             differences have no second opinion",
            paths[0]
        );
    }
    println!(
        "{}: {equal} of {} queries equal (every controlled variable, in the init and \
         the update round)",
        paths.join(" "),
        verdicts.len()
    );
    Ok(equal == verdicts.len())
}
