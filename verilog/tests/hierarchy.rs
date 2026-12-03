//! Parameters, module instances and their errors.

mod common;

use common::{Check, KEEPS_INITIAL_VALUES, TempDir, accepted, accepted_files, translate};
use verilog::elab;
use verilog::frontend;
use verilog::lower::lower_with_instances;

/// A register and a combinational path, for instantiating.
const CHILD: &str = "
module child #(parameter int W = 4, parameter logic [3:0] K = 4'd1) (
  input  logic         clk,
  input  logic [W-1:0] a,
  output logic [W-1:0] q, y
);
  always_ff @(posedge clk) q <= a;
  assign y = a + W'(K);
endmodule
";

/// Translates `top` (a module, numbered from line 1) together with
/// `CHILD`, and expects an error at the first occurrence of `needle` in line
/// `line` of `top`, with a message containing `msg`.
fn rejects(top: &str, line: usize, needle: &str, msg: &str) {
    common::rejects(&format!("{top}{CHILD}"), line, needle, msg);
}

/// A top module with the usual ports and `body`.
fn top(body: &str) -> String {
    let ports = "input logic clk, input logic [3:0] a, output logic [3:0] q, y";
    common::module("top", ports, body)
}

#[test]
fn accepted_instances() {
    // shorthand connections, an omitted output, parameter values
    let t = accepted(&format!(
        "{}{CHILD}",
        top("  child #(.K(4'd3)) u (.clk, .a, .q, .y);")
    ));
    let printed = t.print();
    assert!(printed.contains("u.q@init : bv4"), "{printed}");
    assert!(printed.contains("4'd3"), "{printed}");
    assert_eq!(t.registers, ["u.q"]);
    // `y` of the instance is unconnected: a private signal `u.y`
    let t = accepted(&format!(
        "{}{CHILD}",
        top("  child u (.clk, .a, .q);\n  assign y = q;")
    ));
    let printed = t.print();
    assert!(printed.contains("  private\n    u.y : bv4"), "{printed}");
    // an input connected to an expression gets its own signal
    let t = accepted(&format!(
        "{}{CHILD}",
        top("  child u (.clk, .a(~a), .q, .y);")
    ));
    let printed = t.print();
    assert!(printed.contains("X(u.a) := NOT X(a)"), "{printed}");
}

/// Derived clocks across instances: passed down to a clock port, made in
/// an instance and used by the parent, read across the related domains.
#[test]
fn accepted_derived_clocks() {
    // `u` runs on a divided clock, `v` on the input clock reads `u`'s
    // register
    let t = accepted(&format!(
        "{}{CHILD}",
        top(
            "  logic s;\n  logic [3:0] w;\n  always_ff @(posedge clk) s <= !s;\n  \
             child u (.clk(s), .a, .q(w), .y);\n  child v (.clk, .a(w), .q, .y());"
        )
    ));
    assert_eq!(t.clocks, ["clk"]);
    // the divider is an instance; its output, a bit of it and a copy are
    // clocks of the parent
    let src = "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, y);
  logic s, b, c;
  logic [1:0] n;
  div d (.c(clk), .s, .n);
  assign b = n[1];
  assign c = b;
  child u (.clk(s), .a, .q, .y());
  always_ff @(negedge c) y <= q;
endmodule
module div(input logic c, output logic s, output logic [1:0] n);
  always_ff @(posedge c) begin s <= !s; n <= n + 2'd1; end
endmodule
";
    let t = accepted(&format!("{src}{CHILD}"));
    assert_eq!(t.clocks, ["clk"]);
}

/// A clock that reaches a module through an input port connected to an
/// expression (a bit of a counter) and is copied there before it clocks a
/// block: the chain of the clock continues through the connection, for its
/// root, for reads of the chain, for blocking races and for asynchronous
/// resets on the chain.
#[test]
fn clocks_through_port_connections() {
    let child = |edge: &str| {
        format!(
            "module child(input logic ci, input logic [3:0] a, output logic [3:0] q);
  logic c;
  assign c = ci;
  always_ff @({edge} c) q <= q + a;
endmodule
"
        )
    };
    let head = "module top(input logic clk, input logic rst, input logic [3:0] a, \
                output logic [3:0] q, cnt, b);\n";
    let counter = "  always_ff @(posedge clk) cnt <= cnt + 4'd1;\n";
    let t = accepted(&format!(
        "{head}{counter}  assign b = a;\n  child u (.ci(cnt[3]), .a, .q);\nendmodule\n{}",
        child("posedge")
    ));
    assert_eq!(t.clocks, ["clk"]);
    // the child reads the counter its clock is a bit of
    common::rejects(
        &format!(
            "{head}{counter}  assign b = a;\n  child u (.ci(cnt[3]), .a(cnt), .q);\nendmodule\n{}",
            child("posedge")
        ),
        9,
        "a;",
        "`q` (clocked by `c`) reads `a`, from which its clock is derived",
    );
    // a block in the parent on the same edge of the same bit assigns what
    // the child reads with a blocking `=`
    common::rejects(
        &format!(
            "{head}{counter}  logic k;\n  assign k = cnt[3];\n  always_ff @(posedge k) b = a;\n  \
             child u (.ci(cnt[3]), .a(b), .q);\nendmodule\n{}",
            child("posedge")
        ),
        11,
        "a;",
        "`q` (clocked by `c`) reads `a`, assigned with a blocking `=` at 5:26 in another \
         `always_ff` block that runs at the same clock edge",
    );
    // resetting the counter to 0 makes a falling edge of its bit 3 at a
    // time unrelated to `clk`
    common::rejects(
        &format!(
            "{head}  always_ff @(posedge clk or posedge rst) if (rst) cnt <= 4'd0; \
             else cnt <= cnt + 4'd1;\n  always_ff @(posedge clk) b <= a;\n  \
             child u (.ci(cnt[3]), .a(b), .q);\nendmodule\n{}",
            child("negedge")
        ),
        9,
        "a;",
        "`q` (clocked by `u.c`, derived from `clk`) reads `a`, which depends on registers on \
         other clocks or edges, but the asynchronous reset `rst` of `cnt` sets bit 3 of it to \
         0, a falling edge at a time unrelated to `clk`",
    );
}

#[test]
fn overrides_from_outside() {
    let dir = TempDir::new("overrides");
    let path = dir.write("test.sv", CHILD);
    let t = accepted_files(
        &[path],
        &[("W", "6")],
        false,
        Check::NotYosys("Yosys is not given parameter values from outside the design"),
    );
    assert!(t.print().contains("a : bv6"), "{}", t.print());
}

#[test]
fn rejected_instances() {
    let cases = [
        (
            "  child u (.clk, .a, .q, .y);\n  nothing v (.a);",
            "v (",
            "no module `nothing`",
        ),
        (
            "  child u (.clk, .a, .q, .y, .z(a));",
            "z(a",
            "`child` has no port `z`",
        ),
        (
            "  child u (.clk, .a, .a, .q, .y);",
            "a, .q",
            "port `a` connected twice",
        ),
        (
            "  child u (.clk, .q, .y);",
            "u (",
            "input `a` of `u` is not connected",
        ),
        (
            "  child u (.clk, .a(), .q, .y);",
            "u (",
            "input `a` of `u` is not connected",
        ),
        (
            "  child u (clk, a, q, y);",
            "clk, a",
            "positional port connections",
        ),
        ("  child u (.*);", ".*", "`.*` not supported"),
        (
            "  child #(4) u (.clk, .a, .q, .y);",
            "4)",
            "positional parameter values",
        ),
        (
            "  child u (.clk, .a, .q(y[3:0]), .y(q));",
            "y[3:0]",
            "must be connected to a signal name",
        ),
        // an output drives a whole signal of its width: no implicit resize
        (
            "  logic [7:0] w;\n  child u (.clk, .a, .q(w), .y);\n  assign q = w[3:0];",
            "w),",
            "port `q` of `u` has 4 bits, `w` 8",
        ),
        (
            "  child u (.clk, .a, .q, .y);\n  assign y = a;",
            "y = a",
            "`y` already driven",
        ),
        (
            "  child u (.clk, .a, .q, .y);\n  child v (.clk, .a, .q(y), .y(q));",
            "y), ",
            "`y` already driven",
        ),
        (
            "  logic [3:0] y2;\n  child u (.clk(a[0]), .a, .q, .y);",
            "a[0]",
            "must be connected to a clock input",
        ),
        (
            "  logic g;\n  assign g = clk & a[0];\n  child u (.clk(g), .a, .q, .y);",
            "g)",
            "the clock `g` is computed combinationally: gated clocks are not supported",
        ),
        (
            "  logic [3:0] w;\n  logic s;\n  assign s = w[0] ^ w[1];\n  child u (.clk, .a, .q(w), .y);\n  \
             child v (.clk(s), .a, .q, .y());",
            "s)",
            "the clock `s` is computed combinationally",
        ),
        (
            "  child #(.Z(1)) u (.clk, .a, .q, .y);",
            "Z(",
            "`child` has no parameter `Z`",
        ),
        (
            "  child #(.K(4'd1), .K(4'd2)) u (.clk, .a, .q, .y);",
            "K(4'd2",
            "parameter `K` given twice",
        ),
        (
            "  defparam u.W = 4;\n  child u (.clk, .a, .q, .y);",
            "defparam",
            "`defparam` not supported",
        ),
        (
            "  child u [1:0] (.clk, .a, .q, .y);",
            "[1:0]",
            "instance array",
        ),
        (
            "  logic u;\n  child u (.clk, .a, .q, .y);",
            "u (",
            "`u` already declared",
        ),
    ];
    for (body, needle, msg) in cases {
        let line = 2 + body.lines().position(|l| l.contains(needle)).unwrap();
        rejects(&top(body), line, needle, msg);
    }
    // a clock driven by an instance output: followed into the instance
    rejects(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, y);
  logic g;
  one o (.y(g));
  child u (.clk(g), .a, .q, .y);
endmodule
module one(output logic y);
  assign y = 1'b1;
endmodule
",
        4,
        "g)",
        "the clock `g` comes from `o.y`, computed combinationally at 7:10: gated clocks are not \
         supported",
    );
    // a clock loop through two dividers (reported without the clock)
    rejects(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, y);
  logic s1, s2;
  div d1 (.c(s2), .s(s1));
  div d2 (.c(s1), .s(s2));
  child u (.clk, .a, .q, .y);
endmodule
module div(input logic c, output logic s);
  always_ff @(posedge c) s <= !s;
endmodule
",
        3,
        "d1",
        "combinational loop through instances: s1 -> s2 -> s1",
    );
    // a register assigned with a blocking `=`, read at the same edge in
    // another instance
    rejects(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, y);
  logic [3:0] w;
  always_ff @(posedge clk) w = a;
  child u (.clk, .a(w), .q, .y);
endmodule
",
        8 + 4,
        "a;",
        "`q` (clocked by `clk`) reads `a`, assigned with a blocking `=` at 3:28 in another \
         `always_ff` block that runs at the same clock edge",
    );
    // the clock passed to an instance as data too, read by the block it
    // runs
    rejects(
        &top("  child u (.clk, .a({3'd0, clk}), .q, .y);"),
        6 + 4,
        "a;",
        "`q` (clocked by `clk`) reads `a`, which depends on its clock: that value changes in \
         the time step of the edge that runs the block",
    );
    // a register of one clock domain read in another, through instances
    rejects(
        "module top(input logic clk, clk2, input logic [3:0] a, output logic [3:0] q, y);
  logic [3:0] w;
  child u (.clk, .a, .q(w), .y());
  child v (.clk(clk2), .a(w), .q, .y);
endmodule
",
        8 + 4,
        "a;",
        "`q` (clocked by `clk2`) reads `a`, which depends on registers clocked by `clk`: \
         crossings between unrelated clocks are not supported yet (in instance `v`)",
    );
}

/// Initial values of signals driven by instances, and of instance signals.
#[test]
fn initial_values_and_instances() {
    // an output of an instance is no register of the parent
    rejects(
        &top("  initial q = 4'd1;\n  child u (.clk, .a, .q, .y);"),
        2,
        "q",
        "`q` is driven by the instance `u` at 3:23, which computes it in every time step",
    );
    // an initialized signal connected to an input of an instance only is
    // a constant; registers of instances keep their initial values
    let t = accepted(&format!(
        "{}{CHILD}",
        top("  logic [3:0] k = 4'd6;\n  child u (.clk, .a(k), .q, .y);")
    ));
    assert!(t.print().contains("X(k) := 4'd6"), "{}", t.print());
    let src = "module top(input logic clk, output logic [3:0] q);
  sub u (.clk, .q);
endmodule
module sub(input logic clk, output logic [3:0] q);
  logic [3:0] r = 4'd2;
  always_ff @(posedge clk) r <= r + 4'd1;
  assign q = r;
endmodule
";
    assert_eq!(elab::load(src, "test.sv").unwrap().initialized(), ["u.r"]);
    assert_eq!(accepted(src).initialized, ["u.r"]);
    let dir = TempDir::new("ignore-initializers");
    let path = dir.write("test.sv", src);
    let t = accepted_files(&[path], &[], true, KEEPS_INITIAL_VALUES);
    assert!(t.initialized.is_empty() && t.vars.contains_key("u.r@init"));
}

#[test]
fn rejected_loops_and_recursion() {
    // a loop through an instance: y = u.y = a + K = x = y
    let src = format!(
        "{}{CHILD}",
        "module top(input logic clk, output logic [3:0] q, y);
  logic [3:0] x;
  assign x = y;
  child u (.clk, .a(x), .q, .y);
endmodule
"
    );
    let err = translate(&src).err().expect("rejected");
    assert!(
        err.msg.contains("combinational loop through instances"),
        "{err}"
    );
    assert_eq!(err.span.unwrap().line, 4, "{err}");
    // an output fed back into an input of the same instance
    let src = format!("{}{CHILD}", top("  child u (.clk, .a(y), .q, .y);"));
    let err = translate(&src).err().expect("rejected");
    assert!(
        err.msg
            .contains("combinational loop: y -> y (in instance `u`)"),
        "{err}"
    );
    // recursion below the top module
    let src = "module top(input logic a, output logic y);
  r u (.a, .y);
endmodule
module r(input logic a, output logic y);
  r v (.a, .y);
endmodule
";
    let err = translate(src).err().expect("rejected");
    assert!(err.msg.contains("recursive instantiation of `r`"), "{err}");
    assert!(err.msg.contains("(in instance `u`)"), "{err}");
    assert_eq!((err.span.unwrap().line, err.span.unwrap().col), (5, 5));
    // two tops, duplicate modules
    let src = "module a(input logic x, output logic y); assign y = x; endmodule
module b(input logic x, output logic y); assign y = x; endmodule
";
    let err = translate(src).err().expect("rejected");
    assert!(err.msg.contains("several top modules (`a`, `b`)"), "{err}");
    let src = "module a(input logic x, output logic y); assign y = x; endmodule
module a(input logic x, output logic y); assign y = ~x; endmodule
";
    let err = translate(src).err().expect("rejected");
    assert!(
        err.msg.contains("module `a` already declared at 1:8"),
        "{err}"
    );
    assert_eq!(err.span.unwrap().line, 2);
}

/// Translates a single module with header `header` and body `body`, and
/// expects an error at `needle` in line `line`.
fn rejects_module(header: &str, body: &str, line: usize, needle: &str, msg: &str) {
    common::rejects(&format!("{header}\n{body}\nendmodule\n"), line, needle, msg);
}

#[test]
fn accepted_parameters() {
    let src =
        "module m #(parameter int N = 6, W = $clog2(N) + 1, parameter logic [W-1:0] K = W'(N - 1))
  (input logic [W-1:0] a, output logic [W-1:0] y, output logic [2*W:0] z, output logic b);
  localparam S = 2'd2;
  localparam int P = 2 ** (W - 1) % 5;
  assign y = a + K;
  assign z = {{(N / 2){a[W-1 -: 1]}}, a[W-2:0], {(W - 2){1'b0}}, a[N - 6]};
  assign b = S == $unsigned(2'(P));
endmodule
";
    let m = frontend::parse(src, "test.sv").unwrap();
    let params: Vec<(String, String)> = m
        .params
        .iter()
        .map(|p| (p.name.clone(), format!("{} {}", p.ty, p.value.unsigned())))
        .collect();
    let expected = [
        ("N", "logic signed [31:0] 6"),
        ("W", "logic signed [31:0] 4"),
        ("K", "logic [3:0] 5"),
        ("S", "logic [1:0] 2"),
        ("P", "logic signed [31:0] 3"),
    ];
    assert_eq!(
        params,
        expected
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect::<Vec<_>>()
    );
    accepted(src);
}

/// Typed parameters take their values as in an assignment, and integer
/// constants are operands like any other.
#[test]
fn accepted_standard_parameters() {
    let src =
        "module m #(parameter int N = 8) (input logic [7:0] a, output logic [7:0] y, z, w, v);
  localparam logic [3:0] K = 5, M = -1;
  localparam int L = 4'd5;
  localparam logic signed [7:0] S = 4'sb1000;
  localparam logic [7:0] U = 4'sb1000;
  assign y = a == N - 1 ? a : 8'd0;
  assign z = a + 1;
  assign w = a + (2 + 3);
  assign v = N;
endmodule
";
    let m = frontend::parse(src, "test.sv").unwrap();
    let params: Vec<(String, String)> = m
        .params
        .iter()
        .map(|p| (p.name.clone(), format!("{} {}", p.ty, p.value.unsigned())))
        .collect();
    let expected = [
        ("N", "logic signed [31:0] 8"),
        ("K", "logic [3:0] 5"),
        ("M", "logic [3:0] 15"),
        ("L", "logic signed [31:0] 5"),
        ("S", "logic signed [7:0] 248"),
        // extended by the value's sign, not the parameter's
        ("U", "logic [7:0] 248"),
    ];
    assert_eq!(
        params,
        expected
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect::<Vec<_>>()
    );
    accepted(src);
}

#[test]
fn rejected_parameters() {
    let h = "module m #(parameter int N = 8) (input logic [7:0] a, output logic [7:0] y);";
    let cases = [
        // an integer constant expression is exact where it has no type
        ("  localparam K = N / (N - 8);", "/ (", "division by zero"),
        (
            "  localparam K = N * 1000000000;",
            "* 1",
            "overflows 32 bits",
        ),
        // a typed parameter is assigned its value, at its type
        (
            "  localparam int K = N / (N - 8);",
            "- 8",
            "the divisor must be a nonzero constant",
        ),
        ("  localparam K = a;", "a;", "`a` is not a parameter"),
        ("  localparam K = $;", "$;", "`$` not supported"),
        ("  localparam N = 3;", "N =", "`N` already declared"),
        ("  logic N;", "N;", "`N` already declared"),
        ("  assign y = a[N];", "a[N]", "out of range"),
        ("  assign y = N[7:0];", "N[7:0]", "select of parameter `N`"),
        (
            "  assign y = a ** 8'd2;",
            "**",
            "`**` only between constants",
        ),
        ("  assign y = {(N - 9){a}};", "(N - 9", "is negative"),
        (
            "  localparam type T = logic;",
            "localparam",
            "type parameters",
        ),
        (
            "  localparam byte B = 1;",
            "byte",
            "parameter type `byte` not supported",
        ),
    ];
    for (body, needle, msg) in cases {
        rejects_module(h, body, 2, needle, msg);
    }
    rejects_module(
        "module m #(parameter N) (input logic a, output logic y);",
        "  assign y = a;",
        1,
        "N)",
        "parameter `N` has no value",
    );
    rejects_module(
        "module m (input logic [7:0] a, output logic [7:0] y);",
        "  generate if (1) assign y = a; endgenerate",
        2,
        "generate",
        "generate regions not supported",
    );
}

#[test]
fn instance_modules() {
    // every instance keeps its module before composition, children first,
    // titled with its parameter values and printed with the design's names
    let src = format!(
        "{}{CHILD}",
        top("  child #(.K(4'd3)) u (.clk, .a(~a), .q, .y);")
    );
    accepted(&src);
    let inst = elab::load(&src, "test.sv").unwrap();
    let t = lower_with_instances(&inst).unwrap();
    let titles: Vec<&str> = t.instances.iter().map(|p| p.title.as_str()).collect();
    assert_eq!(titles, ["child #(.W(4), .K(4'd3))"]);
    let printed = t.print_part(&t.instances[0]);
    assert!(
        printed.starts_with("module child #(.W(4), .K(4'd3)) u\n"),
        "{printed}"
    );
    // the connection signal `u.a` is computed by the parent, so the instance
    // reads it; the clock is the parent's, and the edge test is named after
    // the instance's port
    assert!(
        printed.contains("  external\n    clk : bv1\n    u.a : bv4"),
        "{printed}"
    );
    assert!(
        printed.contains("      u.clk@pos := AND (%1, X(clk))\n"),
        "{printed}"
    );
}

/// A reset passed to an instance must be a name of a reset-capable
/// signal: an inverted reset is computed.
#[test]
fn rejected_reset_ports() {
    let child = "
module rc (
  input  logic       clk, rst,
  output logic [3:0] q
);
  always_ff @(posedge clk or posedge rst)
    if (rst) q <= 4'd0;
    else q <= q + 4'd1;
endmodule
";
    let src = format!(
        "module top(input logic clk, input logic rst_n, output logic [3:0] q);\n  \
         rc u (.clk, .rst(!rst_n), .q);\nendmodule\n{child}"
    );
    let err = translate(&src)
        .err()
        .unwrap_or_else(|| panic!("accepted:\n{src}"));
    assert_eq!(
        err.to_string(),
        "9:38: the reset `rst` comes from `u.rst`, computed combinationally at 2:16: \
         computed asynchronous resets are not supported (they could glitch) (in instance `u`)"
    );
    // through a name it is fine
    let src = src.replace(".rst(!rst_n)", ".rst(rst_n)");
    let t = accepted(&src);
    assert_eq!(t.reset_registers, ["u.q"]);
}

/// A divider whose output `s` also clocks a register inside it.
const DIV: &str = "module div(input logic clk, output logic s, output logic [1:0] c);
  always_ff @(posedge clk) s <= !s;
  always_ff @(posedge s) c <= c + 2'd1;
endmodule
(* blackbox *) module bb(output logic o); endmodule
";

#[test]
fn outputs_used_as_clocks_drive() {
    // the output is the only driver of `s` in the parent
    let src = format!(
        "module top(input logic clk, output logic s, output logic [1:0] c);
  div u(.clk(clk), .s(s), .c(c));
endmodule
{DIV}"
    );
    let t = accepted(&src);
    assert_eq!(t.clocks, ["clk"]);
    // a second driver: an `assign`, a blackbox output, another output of
    // the same instance
    let cases = [
        (
            "  logic w;\n  div u(.clk(clk), .s(w), .c(c));\n  assign w = clk;",
            3,
            "w = clk",
            "`w` already driven",
        ),
        (
            "  logic w;\n  div u(.clk(clk), .s(w), .c(c));\n  bb b(.o(w));",
            3,
            "w)",
            "`w` already driven",
        ),
    ];
    for (body, line, needle, msg) in cases {
        let src =
            format!("module top(input logic clk, output logic [1:0] c);\n{body}\nendmodule\n{DIV}");
        common::rejects(&src, line + 1, needle, msg);
    }
    // wired to an input of the parent
    let src = format!(
        "module top(input logic clk, input logic a, output logic [1:0] c);
  div u(.clk(clk), .s(a), .c(c));
endmodule
{DIV}"
    );
    common::rejects(&src, 2, "a), .c", "input `a` is assigned");
    // the output used as a clock must have 1 bit in the parent too
    let src = format!(
        "module top(input logic clk, output logic [1:0] w, output logic [1:0] c);
  div u(.clk(clk), .s(w), .c(c));
endmodule
{DIV}"
    );
    common::rejects(&src, 2, "w), .c", "has 1 bits, `w` 2");
}

#[test]
fn two_outputs_on_one_signal() {
    let src = "module top(input logic clk, output logic w);
  pair u(.clk(clk), .o1(w), .o2(w));
endmodule
module pair(input logic clk, output logic o1, output logic o2);
  always_ff @(posedge clk) begin o1 <= !o1; o2 <= o1; end
endmodule
";
    common::rejects(src, 2, "w));", "`w` already driven");
}

#[test]
fn signing_without_range() {
    // a parameter with a signing but no range is signed or unsigned as
    // declared and has the width of its final value (IEEE 1800-2017
    // §6.20.2), the value of an override too; the bits are kept
    let src = "module top(input logic [7:0] a, output logic [15:0] y, output logic r);
  c u(.a, .y, .r);
  c #(.P(8'd200), .U(4'sd7), .Q(100)) v(.a, .y(), .r());
endmodule
module c #(parameter signed P = -3, parameter unsigned U = -3, parameter signed Q = 4'hc)
  (input logic [7:0] a, output logic [15:0] y, output logic r);
  localparam unsigned R = 8'sd5;
  localparam signed S = 4'b1010;
  assign y = a + P;
  assign r = a > P;
endmodule
";
    accepted(src);
    let inst = elab::load(src, "test.sv").unwrap();
    let params = |i: &elab::Inst| -> Vec<String> {
        i.module
            .params
            .iter()
            .map(|p| format!("{} {} {}", p.name, p.ty, p.value.unsigned()))
            .collect()
    };
    assert_eq!(
        params(&inst.children[0].1),
        [
            "P logic signed [31:0] 4294967293",
            "U logic [31:0] 4294967293",
            "Q logic signed [3:0] 12",
            "R logic [7:0] 5",
            "S logic signed [3:0] 10",
        ]
    );
    assert_eq!(
        params(&inst.children[1].1),
        [
            "P logic signed [7:0] 200",
            "U logic [3:0] 7",
            "Q logic signed [31:0] 100",
            "R logic [7:0] 5",
            "S logic signed [3:0] 10",
        ]
    );
    let text = verilog::sizing::print(&inst).unwrap();
    // `P` is 32-bit -3 in `u` (the unsigned context makes it 2^32 - 3),
    // 8-bit 200 in `v`
    assert!(
        text.contains("assign y = 16'((32'(unsigned'(a)) + 32'd4294967293));")
            && text.contains("assign r = (32'(unsigned'(a)) > 32'd4294967293);")
            && text.contains("assign r = (a > 8'd200);"),
        "{text}"
    );
    accepted(src);
}
