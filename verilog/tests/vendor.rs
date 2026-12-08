//! Designs written for a vendor flow (Quartus, Verilator) rather than for
//! the standard alone: non-ANSI port lists, unnamed instances, unconnected
//! inputs, array ports and whole-array assignments, out-of-range element
//! reads, open-drain pins, `case`s over every member of an enum, signals
//! driven bit by bit. Each is translated with the meaning those tools give
//! it, checked against the AST semantics, and against Yosys where Yosys
//! reads it the same way.

mod common;

use common::{Check, TempDir, accepted, accepted_with, rejects};
use verilog::elab;
use verilog::frontend;
use verilog::lower::lower_inst;

/// The warnings of elaborating `src` (from the modules and the instances)
/// and of reading it (the repairs of its text).
fn warnings(src: &str) -> Vec<String> {
    let dir = TempDir::new("vendor");
    let path = dir.write("test.sv", src);
    let d = frontend::parse_design(src, &path).unwrap_or_else(|e| panic!("{src}\n{e}"));
    let inst = elab::elaborate(&d, &d.top().unwrap(), &[]).unwrap_or_else(|e| panic!("{e}"));
    let t = lower_inst(&inst).unwrap_or_else(|e| panic!("{e}"));
    (d.warnings()
        .iter()
        .chain(&inst.warnings())
        .chain(&t.out_of_range))
    .map(|w| format!("{}: {}", w.span, w.msg))
    .collect()
}

/// Whether one of `ws` contains `part`.
fn warned(ws: &[String], part: &str) -> bool {
    ws.iter().any(|w| w.contains(part))
}

#[test]
fn nonansi_ports() {
    // Verilog-style redeclarations, an `output` with an initial value
    // (which `sv-parser` reads only with `var` inserted), use before the
    // declaration
    let src = "module m(clk, a, q, y);
  input logic clk;
  input [3:0] a;
  output reg [3:0] q;
  output logic [3:0] y = 4'd5;
  assign y2 = a;
  wire [3:0] y2;
  always_ff @(posedge clk) begin q <= y2; y <= y + 4'd1; end
endmodule
";
    let t = accepted(src);
    let printed = t.print();
    assert!(printed.contains("X(y) := 4'd5"), "{printed}");
    assert!(warnings(src).is_empty(), "{:?}", warnings(src));
    rejects(
        "module m(clk, q);\n  input logic clk;\nendmodule\n",
        1,
        "q)",
        "port `q` has no declaration",
    );
    // positions after a repaired line are those of the text as written
    rejects(
        "module m(clk, q);\n  input logic clk;\n  output logic [3:0] q = 4'd0; wire w = zz;\nendmodule\n",
        3,
        "zz",
        "`zz` is not declared",
    );
}

/// A child for the instances below.
const CHILD: &str = "
module child (input logic clk, input logic [3:0] a, output logic [3:0] q);
  always_ff @(posedge clk) q <= a;
endmodule
";

#[test]
fn unnamed_instances() {
    let src = format!(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, r);
  child (.clk, .a, .q);
  child (clk, a + 4'd1, r);
endmodule
{CHILD}"
    );
    let t = accepted_with(&src, Check::NotYosys("Yosys requires instance names"));
    assert!(t.print().contains("child_2.q"), "{}", t.print());
    let ws = warnings(&src);
    assert!(
        warned(&ws, "2:3: this instance of `child` has no name") && warned(&ws, "`child_1`"),
        "{ws:?}"
    );
    // an error after the inserted name, on the same line, is at its place
    // in the text as written
    rejects(
        &format!(
            "module top(input logic clk, input logic [3:0] a, output logic [3:0] q);
  child (.clk, .a(zz), .q);
endmodule
{CHILD}"
        ),
        2,
        "zz",
        "`zz` is not declared",
    );
    // a name the text uses is skipped
    let src = format!(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, r);
  logic [3:0] child_1;
  assign child_1 = a;
  child (.clk, .a(child_1), .q);
  assign r = a;
endmodule
{CHILD}"
    );
    accepted_with(&src, Check::NotYosys("Yosys requires instance names"));
    assert!(warned(&warnings(&src), "`child_2`"), "{:?}", warnings(&src));
}

#[test]
fn unconnected_inputs() {
    // an unconnected input reads 0; an unconnected clock has no edges, so
    // the registers it clocks keep their power-on values
    let src = format!(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] q, r);
  child u (.clk, .q);
  child v (.a, .q(r));
endmodule
{CHILD}"
    );
    let t = accepted_with(
        &src,
        Check::NotYosys("Yosys leaves an unconnected input undriven"),
    );
    let printed = t.print();
    assert!(printed.contains("v.q@init"), "{printed}");
    let ws = warnings(&src);
    assert!(
        warned(&ws, "input `a` of `u` is not connected: it reads 0"),
        "{ws:?}"
    );
    assert!(
        warned(
            &ws,
            "input `clk` of `v` is not connected: it reads 0 here, so it has no edges"
        ),
        "{ws:?}"
    );
}

#[test]
fn array_ports_and_whole_arrays() {
    // array ports, connected by position, whole-array and slice
    // assignments, assignment patterns
    let src = "module top(input logic clk, input logic [3:0] a, output logic [3:0] y);
  logic [3:0] m [0:2];
  logic [3:0] d [0:1];
  logic [3:0] o [0:1];
  sel u (clk, d, o);
  assign d = m[1:2];
  always_ff @(posedge clk) m <= '{a, m[0], m[1]};
  assign y = o[0] ^ o[1];
endmodule

module sel(input logic clk, input logic [3:0] d [0:1], output logic [3:0] o [0:1]);
  logic [3:0] r [0:1] = '{default: 4'd3};
  always_ff @(posedge clk) r <= d;
  assign o = r;
endmodule
";
    let t = accepted_with(src, Check::NotYosys("Yosys has no unpacked array ports"));
    let printed = t.print();
    assert!(printed.contains("X(u.r[1]) := 4'd3"), "{printed}");
    // the shapes must agree
    rejects(
        "module top(input logic clk, input logic [3:0] a, output logic [3:0] y);
  logic [3:0] m [0:2];
  assign m = '{a, a};
  assign y = m[0];
endmodule
",
        3,
        "'{",
        "",
    );
}

#[test]
fn out_of_range_element_reads() {
    // addresses 4 to 7 of the index are no elements: they read 0
    let src = "module m(input logic clk, input logic [7:0] a, input logic [2:0] i, \
               input logic [1:0] j, output logic [7:0] y, z);
  logic [7:0] t [4];
  always_ff @(posedge clk) t[j] <= a;
  assign y = t[i];
  assign z = t[32'(i) - 1];
endmodule
";
    accepted_with(
        src,
        Check::NotYosys("Yosys reads x beyond the last element"),
    );
    let ws = warnings(src);
    assert!(
        warned(
            &ws,
            "`t[i]` may address beyond the last element of `t` (3), with its index of 3 bits: such a read gives 0"
        ),
        "{ws:?}"
    );
}

#[test]
fn open_drain_pins() {
    let src = "module top(input logic clk, input logic o, inout logic p, inout logic [1:0] b,
           output logic y, output logic [1:0] z);
  assign p = o ? 1'bz : 1'b0;
  assign b = !o ? z : 'z;
  assign y = p;
  assign z = b ^ 2'b01;
endmodule
";
    let t = accepted_with(src, Check::NotYosys("Yosys keeps the `inout` ports"));
    let printed = t.print();
    for v in [
        "p : bv1",
        "b : bv2",
        "p@oe : bv1",
        "p@out : bv1",
        "b@oe : bv1",
        "b@out : bv2",
    ] {
        assert!(printed.contains(v), "{v}\n{printed}");
    }
    assert!(printed.contains("X(p@oe) := NOT X(o)"), "{printed}");
    let top = |body: &str| {
        format!("module top(input logic c, inout logic p, output logic y);\n{body}\nendmodule\n")
    };
    rejects(
        &top("  assign p = c ? 1'bz : 1'bz;\n  assign y = c;"),
        2,
        "c ?",
        "with `'z` in exactly one branch",
    );
    rejects(
        &top("  assign p = c ? 1'bz : 1'b0;\n  assign p = c ? 1'b1 : 'z;\n  assign y = c;"),
        3,
        "p =",
        "`p` already driven at 2:10",
    );
    // only the top module's pins are the boundary of the design
    rejects(
        "module top(input logic c, inout logic p, output logic y);
  pad u (.c, .p);
  assign y = c;
endmodule

module pad(input logic c, inout logic p);
  assign p = c ? 'z : 1'b0;
endmodule
",
        2,
        "u (",
        "`pad` drives its `inout` port `p` as a tristate",
    );
}

#[test]
fn enum_cases() {
    // every member listed, no `default`: the other values of `s` give
    // `y` any value
    let src = "module m(input logic clk, input logic [1:0] a, output logic y, z);
  enum logic [1:0] {A, B, C} s;
  always_ff @(posedge clk) s <= a == 2'd0 ? A : a == 2'd1 ? B : C;
  always_comb begin
    case (s)
      A: y = 1'b0;
      B, C: y = 1'b1;
    endcase
    case (s)
      A: z = 1'b1;
      default: z = 1'b0;
    endcase
  end
endmodule
";
    let t = accepted_with(src, Check::NotYosys("Yosys makes `y` a latch"));
    let printed = t.print();
    assert!(printed.contains("y@any : bv1"), "{printed}");
    let ws = warnings(src);
    assert!(
        warned(
            &ws,
            "for the 1 other values of `s` (its power-on value may be one) `y` takes any value"
        ),
        "{ws:?}"
    );
    // a member missing: still a latch
    rejects(
        "module m(input logic clk, output logic y);
  enum logic [1:0] {A, B, C} s;
  always_ff @(posedge clk) s <= B;
  always_comb case (s) A: y = 1'b0; B: y = 1'b1; endcase
endmodule
",
        4,
        "case",
        "a latch",
    );
}

#[test]
fn merged_assigns() {
    // bit by bit, element by element: one driver each
    let src = "module m(input logic [2:0] a, output logic [2:0] y, output logic [2:0] z);
  logic [2:0] e [0:1];
  assign y[0] = ~a[0];
  assign y[2:1] = a[2:1];
  assign e[0] = a;
  assign e[1] = ~a;
  assign z = e[0] ^ e[1] ^ y;
endmodule
";
    accepted(src);
}
