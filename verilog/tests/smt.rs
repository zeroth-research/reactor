//! The SMT-LIB printer against `value::eval`: random ops on random values,
//! printed as closed terms; z3 must prove each term equal to the literal of
//! the value `eval` gives. Shifts are also checked exhaustively on small
//! widths. Skipped (with a message) if z3 is not found in `$Z3_BIN`,
//! `~/tools/oss-cad-suite/bin` or the `PATH` (a failure instead with
//! `V2RM_REQUIRE_TOOLS=1`, see `common::missing`). And the exact text of a few
//! rounds of examples, which pins the documented format (what the rounds of
//! all examples mean is checked in `examples.rs`).

mod common;

use common::{Rand, TempDir};
use std::path::Path;
use verilog::smt::Phase;
use verilog::value::eval;
use verilog::{BitVec, Sort, SvOp, elab, lower, smt, z3};

/// Draws for the cases of the ops, beyond the shared values.
impl Rand {
    /// A width, mostly small, sometimes around 32, 64 and 128 bits.
    fn width(&mut self) -> usize {
        const WIDE: [usize; 9] = [16, 31, 32, 33, 63, 64, 65, 100, 130];
        if self.below(4) == 0 {
            WIDE[self.below(WIDE.len())]
        } else {
            1 + self.below(9)
        }
    }

    fn nonzero(&mut self, width: usize) -> BitVec {
        loop {
            let v = self.bits(width);
            if !v.is_zero() {
                return v;
            }
        }
    }

    /// A shift amount: of any width, mostly around the shifted width `w`.
    fn amount(&mut self, w: usize) -> BitVec {
        let k = match self.below(3) {
            0 => self.width(),
            _ => 1 + self.below(8),
        };
        if self.below(2) == 0 {
            BitVec::wrap(k, w.saturating_sub(2) + self.below(5))
        } else {
            self.bits(k)
        }
    }
}

/// Every op but `Havoc` and `Zero`; the parameters are placeholders,
/// [`random_case`] picks them.
fn ops() -> Vec<SvOp> {
    use SvOp::*;
    let lit = Lit(BitVec::zero(1));
    #[rustfmt::skip]
    let ops = vec![
        lit, Id, Not, And, Or, Xor, Neg, Add, Sub, Mul, UDiv, URem, SDiv, SRem,
        Eq, Ne, ULt, ULe, SLt, SLe, RedAnd, RedOr, RedXor, Ite, Shl, LShr, AShr,
        Extract { hi: 0, lo: 0 }, Concat, ZExt(0), SExt(0),
    ];
    ops
}

/// An application of an op like `template` to random operands of a random
/// width.
fn random_case(rand: &mut Rand, template: &SvOp) -> (SvOp, Vec<BitVec>) {
    use SvOp::*;
    let w = rand.width();
    let a = rand.bits(w);
    match template {
        Lit(_) => (Lit(a), vec![]),
        Id | Not | Neg | RedAnd | RedOr | RedXor => (template.clone(), vec![a]),
        UDiv | URem | SDiv | SRem => (template.clone(), vec![a, rand.nonzero(w)]),
        Ite => {
            let c = rand.bits(1);
            (Ite, vec![c, a, rand.bits(w)])
        }
        Shl | LShr | AShr => (template.clone(), vec![a, rand.amount(w)]),
        Extract { .. } => {
            let lo = rand.below(w);
            let hi = lo + rand.below(w - lo);
            (Extract { hi, lo }, vec![a])
        }
        Concat => {
            let v = rand.width();
            (Concat, vec![a, rand.bits(v)])
        }
        ZExt(_) | SExt(_) => {
            let to = w + [0, 1, 2, rand.below(70)][rand.below(4)];
            let ext = if matches!(template, ZExt(_)) {
                ZExt(to)
            } else {
                SExt(to)
            };
            (ext, vec![a])
        }
        _ => (template.clone(), vec![a, rand.bits(w)]),
    }
}

/// All shifts of every value by every amount, for value and amount widths
/// 1 to 4.
fn shift_cases() -> Vec<(SvOp, Vec<BitVec>)> {
    let mut cases = vec![];
    for op in [SvOp::Shl, SvOp::LShr, SvOp::AShr] {
        for w in 1..=4 {
            for k in 1..=4 {
                for a in 0..1usize << w {
                    for b in 0..1usize << k {
                        let args = vec![BitVec::wrap(w, a), BitVec::wrap(k, b)];
                        cases.push((op.clone(), args));
                    }
                }
            }
        }
    }
    cases
}

/// Checks each case with z3: the printed term differs from the literal of
/// its value must be unsatisfiable. One line of the script per case, after
/// a one-line header, so a z3 error names the case by its line.
fn check(bin: &Path, cases: &[(SvOp, Vec<BitVec>)]) {
    let mut script = String::from("(set-logic QF_BV)\n");
    let mut shown = vec![];
    for (op, args) in cases {
        let operands: Vec<(String, Sort)> = args.iter().map(|v| (smt::lit(v), v.sort())).collect();
        let term = smt::apply(op, &operands);
        let value = eval(op, args).unwrap();
        script += &format!(
            "(push) (assert (distinct {term} {})) (check-sat) (pop)\n",
            smt::lit(&value)
        );
        let args: Vec<String> = args.iter().map(BitVec::to_string).collect();
        let term = match term.char_indices().nth(300) {
            Some((i, _)) => format!("{}…", &term[..i]),
            None => term,
        };
        shown.push(format!(
            "{op}({}) = {value}, printed as {term}",
            args.join(", ")
        ));
    }
    let out = z3::run(bin, &script).unwrap();
    if let Some(e) = out.iter().find(|l| l.starts_with("(error")) {
        panic!("z3: {e}\n(line 2 is the first case)");
    }
    assert_eq!(out.len(), cases.len(), "z3 output: {out:?}");
    let wrong: Vec<&String> = out
        .iter()
        .zip(&shown)
        .filter(|(answer, _)| *answer != "unsat")
        .map(|(_, case)| case)
        .collect();
    assert!(
        wrong.is_empty(),
        "{} of {} cases differ, e.g.:\n{}",
        wrong.len(),
        cases.len(),
        wrong
            .iter()
            .take(5)
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn ops_match_eval() {
    let Some(bin) = z3::find() else {
        common::missing("z3", "the whole test");
        return;
    };
    let mut rand = Rand(0x9e37_79b9_7f4a_7c15);
    let cases: Vec<_> = ops()
        .iter()
        .flat_map(|op| std::iter::repeat_n(op, 150))
        .map(|op| random_case(&mut rand, op))
        .collect();
    check(&bin, &cases);
}

#[test]
fn shifts_match_eval() {
    let Some(bin) = z3::find() else {
        common::missing("z3", "the whole test");
        return;
    };
    check(&bin, &shift_cases());
}

#[test]
fn printed_forms() {
    use SvOp::*;
    let x = |w: usize| (format!("|x{w}|"), Sort(w));
    assert_eq!(smt::sort(Sort(8)), "(_ BitVec 8)");
    assert_eq!(smt::lit(&BitVec::wrap(8, 5u8)), "#b00000101");
    assert_eq!(smt::symbol("u.q@init"), "|u.q@init|");
    assert_eq!(
        smt::apply(&Ite, &[x(1), x(8), x(8)]),
        "(ite (= |x1| #b1) |x8| |x8|)"
    );
    assert_eq!(
        smt::apply(&ULt, &[x(8), x(8)]),
        "(ite (bvult |x8| |x8|) #b1 #b0)"
    );
    assert_eq!(smt::apply(&Shl, &[x(4), x(4)]), "(bvshl |x4| |x4|)");
    assert_eq!(
        smt::apply(&Shl, &[x(4), x(2)]),
        "(bvshl |x4| ((_ zero_extend 2) |x2|))"
    );
    assert_eq!(
        smt::apply(&AShr, &[x(2), x(3)]),
        "(bvashr |x2| (ite (bvult |x3| #b010) ((_ extract 1 0) |x3|) #b10))"
    );
    assert_eq!(smt::apply(&SExt(8), &[x(8)]), "|x8|");
    assert_eq!(smt::apply(&RedXor, &[x(1)]), "|x1|");
}

#[test]
#[should_panic(expected = "cannot be an SMT-LIB symbol")]
fn symbol_rejects_bar() {
    smt::symbol("a|b");
}

/// A `Havoc` term declares its wire (lowering produces none yet, so no
/// example has one).
#[test]
fn round_declares_havoc() {
    use reactive::var::X;
    use std::collections::{BTreeMap, HashMap};
    use verilog::lower::Translation;
    use verilog::{Atom, Module, Var, Wire};
    let (a, y) = (Var::new(Sort(8)), Var::new(Sort(8)));
    let h = Wire::new(Sort(8));
    let assign = [
        verilog::term(SvOp::Havoc(Sort(8)), [h], []).unwrap(),
        verilog::term(SvOp::Xor, [X(y)], [X(a), h]).unwrap(),
    ];
    let atom = Atom::combinatorial(&[a, y], assign).unwrap();
    let t = Translation {
        name: "noise".into(),
        module: Module::observable([atom]).unwrap(),
        vars: BTreeMap::from([("a".into(), a), ("y".into(), y)]).into(),
        paths: BTreeMap::from([("a".into(), "a".into()), ("y".into(), "y".into())]),
        clocks: vec![],
        registers: vec![],
        reset_registers: vec![],
        initialized: vec![],
        register_widths: Default::default(),
        unread_inputs: vec![],
        blackbox_outputs: vec![],
        blackboxes: vec![],
        unwritten: vec![],
        out_of_range: vec![],
        wire_names: HashMap::new(),
        instances: vec![],
    };
    let expected = "\
; v2rm-input a 8
(declare-const |X(a)| (_ BitVec 8))
; atom controls y
(declare-const |%1| (_ BitVec 8))
; v2rm-next y 8 interface
(define-fun |X(y)| () (_ BitVec 8) (bvxor |X(a)| |%1|))
";
    for phase in [Phase::Init, Phase::Update] {
        let r = smt::round(&t, phase);
        assert_eq!(r.text, expected);
        assert_eq!(
            (r.latched.len(), r.inputs, r.next),
            (0, vec!["a".to_string()], vec!["y".to_string()])
        );
    }
}

/// The round of an example, with the exact text of the format.
fn example_round(name: &str, phase: Phase) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("examples/{name}.sv"));
    let inst = elab::load_file(&path).unwrap();
    smt::round(&lower::lower_inst(&inst).unwrap(), phase).text
}

/// Latched values and inputs, the comments, and the init round.
#[test]
fn round_counter() {
    assert_eq!(
        example_round("counter", Phase::Update),
        "\
; v2rm-latched clk 1
(declare-const |*clk| (_ BitVec 1))
; v2rm-latched en 1
(declare-const |*en| (_ BitVec 1))
; v2rm-latched q 8
(declare-const |*q| (_ BitVec 8))
; v2rm-input clk 1
(declare-const |X(clk)| (_ BitVec 1))
; atom controls q
(define-fun |%1| () (_ BitVec 1) (bvnot |*clk|))
(define-fun |clk@pos| () (_ BitVec 1) (bvand |%1| |X(clk)|))
(define-fun |%2| () (_ BitVec 8) #b00000001)
(define-fun |%3| () (_ BitVec 8) (bvadd |*q| |%2|))
(define-fun |%4| () (_ BitVec 8) (ite (= |*en| #b1) |%3| |*q|))
; v2rm-next q 8 interface
(define-fun |X(q)| () (_ BitVec 8) (ite (= |clk@pos| #b1) |%4| |*q|))
; atom controls full
; v2rm-next full 1 interface
(define-fun |X(full)| () (_ BitVec 1) (ite (= |X(q)| #b11111111) #b1 #b0))
"
    );
    assert_eq!(
        example_round("counter", Phase::Init),
        "\
; v2rm-input q@init 8
(declare-const |X(q@init)| (_ BitVec 8))
; atom controls q
; v2rm-next q 8 interface
(define-fun |X(q)| () (_ BitVec 8) |X(q@init)|)
; atom controls full
; v2rm-next full 1 interface
(define-fun |X(full)| () (_ BitVec 1) (ite (= |X(q)| #b11111111) #b1 #b0))
"
    );
}

/// The intermediate values `sum@1`, `sum@2`, … of an `always_comb` block.
#[test]
fn round_satadd() {
    assert_eq!(
        example_round("satadd", Phase::Update),
        "\
; v2rm-input a 8
(declare-const |X(a)| (_ BitVec 8))
; v2rm-input b 8
(declare-const |X(b)| (_ BitVec 8))
; atom controls y, sat, sum
(define-fun |sum@1| () (_ BitVec 8) (bvadd |X(a)| |X(b)|))
(define-fun |sat@1| () (_ BitVec 1) (ite (bvult |sum@1| |X(a)|) #b1 #b0))
(define-fun |sum@2| () (_ BitVec 8) #b11111111)
; v2rm-next sum 8 private
(define-fun |X(sum)| () (_ BitVec 8) (ite (= |sat@1| #b1) |sum@2| |sum@1|))
; v2rm-next sat 1 interface
(define-fun |X(sat)| () (_ BitVec 1) |sat@1|)
; v2rm-next y 8 interface
(define-fun |X(y)| () (_ BitVec 8) |X(sum)|)
"
    );
}

/// A composed design: path names (also of the edge tests), the variable
/// `m1.l.d` of a connection, and `%k` numbered across atoms.
#[test]
fn round_nest() {
    assert_eq!(
        example_round("nest", Phase::Update),
        "\
; v2rm-latched clk 1
(declare-const |*clk| (_ BitVec 1))
; v2rm-latched m1.q 4
(declare-const |*m1.q| (_ BitVec 4))
; v2rm-latched m1.l.d 4
(declare-const |*m1.l.d| (_ BitVec 4))
; v2rm-latched m2.q 4
(declare-const |*m2.q| (_ BitVec 4))
; v2rm-latched m2.l.d 4
(declare-const |*m2.l.d| (_ BitVec 4))
; v2rm-input clk 1
(declare-const |X(clk)| (_ BitVec 1))
; v2rm-input a 4
(declare-const |X(a)| (_ BitVec 4))
; atom controls m1.q
(define-fun |%1| () (_ BitVec 1) (bvnot |*clk|))
(define-fun |m1.l.clk@pos| () (_ BitVec 1) (bvand |%1| |X(clk)|))
; v2rm-next m1.q 4 private
(define-fun |X(m1.q)| () (_ BitVec 4) (ite (= |m1.l.clk@pos| #b1) |*m1.l.d| |*m1.q|))
; atom controls m2.q
(define-fun |%2| () (_ BitVec 1) (bvnot |*clk|))
(define-fun |m2.l.clk@pos| () (_ BitVec 1) (bvand |%2| |X(clk)|))
; v2rm-next m2.q 4 private
(define-fun |X(m2.q)| () (_ BitVec 4) (ite (= |m2.l.clk@pos| #b1) |*m2.l.d| |*m2.q|))
; atom controls m1.s
(define-fun |%3| () (_ BitVec 4) #b0010)
; v2rm-next m1.s 4 private
(define-fun |X(m1.s)| () (_ BitVec 4) (bvadd |X(m1.q)| |%3|))
; atom controls m2.s
(define-fun |%4| () (_ BitVec 4) #b0111)
; v2rm-next m2.s 4 private
(define-fun |X(m2.s)| () (_ BitVec 4) (bvadd |X(m2.q)| |%4|))
; atom controls y
; v2rm-next y 4 interface
(define-fun |X(y)| () (_ BitVec 4) (bvadd |X(m1.s)| |X(m1.q)|))
; atom controls m1.l.d
; v2rm-next m1.l.d 4 private
(define-fun |X(m1.l.d)| () (_ BitVec 4) (bvxor |X(a)| |X(m1.s)|))
; atom controls z
; v2rm-next z 4 interface
(define-fun |X(z)| () (_ BitVec 4) (bvadd |X(m2.s)| |X(m2.q)|))
; atom controls m2.l.d
; v2rm-next m2.l.d 4 private
(define-fun |X(m2.l.d)| () (_ BitVec 4) (bvxor |X(y)| |X(m2.s)|))
"
    );
}

/// A z3 that stops before it has read the whole script, or that a signal
/// ends, is an error that gives z3's exit status and its standard error,
/// not just the broken pipe of the script that could not be written.
#[cfg(unix)]
#[test]
fn z3_stopping_early_is_reported() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = TempDir::new("smt");
    let dir = tmp.join("z3-stub");
    std::fs::create_dir_all(&dir).unwrap();
    let stub = |name: &str, body: &str| {
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    };
    // larger than a pipe's buffer, so that writing it must fail
    let script = "(check-sat)\n".repeat(100_000);
    let quits = stub("quits", "echo 'out of memory' >&2; exit 3");
    let e = z3::run(&quits, &script).unwrap_err();
    assert!(e.contains("stopped before reading the whole script"), "{e}");
    assert!(
        e.contains("exit status: 3") && e.contains("out of memory"),
        "{e}"
    );
    let killed = stub(
        "killed",
        "cat >/dev/null; echo sat; echo dying >&2; kill -9 $$",
    );
    let e = z3::run(&killed, "(check-sat)\n").unwrap_err();
    assert!(
        e.contains("ended by a signal") && e.contains("dying") && e.contains("sat"),
        "{e}"
    );
    let fine = stub("fine", "cat >/dev/null; echo sat; exit 1");
    assert_eq!(z3::run(&fine, &script).unwrap(), ["sat"]);
    // a binary that is not there
    let missing = dir.join("no-such-z3");
    let e = z3::run(&missing, "(check-sat)\n").unwrap_err();
    assert!(e.starts_with(&format!("{}: ", missing.display())), "{e}");
    // the time limit is z3's `-t:` in milliseconds, at least 1 (0 would
    // mean no limit)
    let args = stub("args", "cat >/dev/null; echo \"$@\"");
    assert_eq!(z3::run(&args, "").unwrap(), ["-smt2 -in"]);
    for (limit, arg) in [(2500, "-t:2500"), (0, "-t:1")] {
        let t = std::time::Duration::from_millis(limit);
        let out = z3::run_with(&args, "", Some(t)).unwrap();
        assert_eq!(out, [format!("-smt2 -in {arg}")]);
    }
}

/// A script with errors is no failure of `z3::run`: z3 reports the errors
/// in its output and goes on with the rest of the script.
#[test]
fn z3_reports_script_errors_in_its_output() {
    let Some(bin) = z3::find() else {
        common::missing("z3", "the whole test");
        return;
    };
    let out = z3::run(&bin, "(assert x)\n(check-sat)\n").unwrap();
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out[0].starts_with("(error "), "{out:?}");
    assert_eq!(out[1], "sat");
}

/// `Solver::Bitwuzla` runs the binary as `bitwuzla --lang smt2
/// --produce-models`, with the time limit per query in milliseconds; an
/// unknown solver name is refused.
#[cfg(unix)]
#[test]
fn bitwuzla_arguments() {
    use std::os::unix::fs::PermissionsExt;
    use verilog::solver::Solver;
    let tmp = TempDir::new("smt");
    let dir = tmp.join("bitwuzla-stub");
    std::fs::create_dir_all(&dir).unwrap();
    let args = dir.join("args");
    std::fs::write(&args, "#!/bin/sh\ncat >/dev/null; echo \"$@\"\n").unwrap();
    std::fs::set_permissions(&args, std::fs::Permissions::from_mode(0o755)).unwrap();
    let solver = Solver::Bitwuzla(args);
    assert_eq!(
        solver.run_with("", None).unwrap(),
        ["--lang smt2 --produce-models"]
    );
    let t = std::time::Duration::from_millis(2500);
    assert_eq!(
        solver.run_with("", Some(t)).unwrap(),
        ["--lang smt2 --produce-models --time-limit-per=2500"]
    );
    let e = Solver::find("cvc5").unwrap_err();
    assert!(e.contains("unknown solver `cvc5`"), "{e}");
}

/// Bitwuzla answers the `check-sat`s and `get-value`s of a script, between
/// `push` and `pop`, as z3 does.
#[test]
fn bitwuzla_answers_like_z3() {
    use verilog::solver::Solver;
    let Ok(solver) = Solver::find("bitwuzla") else {
        common::missing("bitwuzla", "the whole test");
        return;
    };
    let script = "(declare-const x (_ BitVec 4))\n\
                  (assert (= (bvmul x #x3) #x9))\n(check-sat)\n(get-value (x))\n\
                  (push 1)\n(assert (= x #x0))\n(check-sat)\n(pop 1)\n(check-sat)\n";
    let out = solver.run_with(script, None).unwrap();
    assert_eq!(out, ["sat", "((x #b0011))", "unsat", "sat"]);
}
