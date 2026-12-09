//! Designs written for a vendor flow (Quartus, Verilator) rather than for
//! the standard alone: non-ANSI port lists, unnamed instances, unconnected
//! inputs, array ports and whole-array assignments, out-of-range element
//! reads and writes, open-drain pins, `case`s over every member of an enum, signals
//! driven bit by bit. Each is translated with the meaning those tools give
//! it, checked against the AST semantics, and against Yosys where Yosys
//! reads it the same way.

mod common;

use common::{Check, TempDir, accepted, accepted_in, accepted_with, rejects, values};
use std::collections::BTreeMap;
use verilog::ast::OutOfRange;
use verilog::ast_interp::{Interp, Values};
use verilog::lower::lower_inst;
use verilog::rm_sim::{Sim, Valuation};
use verilog::{BitVec, elab, frontend, typing};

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
    let t = accepted_with(&src, Check::All);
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
    let t = accepted_with(src, Check::Slang);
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

/// Arrays of 8, 5, 4 and 3 elements with 5-bit indices: reads `r8 = t8[i]`,
/// `r5 = t5[i]` of constant elements (`t8[k]` is `8'h10 + k`, `t5[k]` is
/// `8'h20 + k`), and writes `w4[i] = d`, `w3[i] = d` over elements that are
/// 0 otherwise.
const ELEMENTS: &str = "module m(input logic [4:0] i, input logic [7:0] d,
         output logic [7:0] r8, r5, output logic [31:0] o4, output logic [23:0] o3);
  logic [7:0] t8 [8];
  logic [7:0] t5 [5];
  logic [7:0] w4 [4];
  logic [7:0] w3 [3];
  always_comb begin
    t8[0] = 8'h10; t8[1] = 8'h11; t8[2] = 8'h12; t8[3] = 8'h13;
    t8[4] = 8'h14; t8[5] = 8'h15; t8[6] = 8'h16; t8[7] = 8'h17;
  end
  always_comb begin
    t5[0] = 8'h20; t5[1] = 8'h21; t5[2] = 8'h22; t5[3] = 8'h23; t5[4] = 8'h24;
  end
  always_comb begin
    w4[0] = 8'd0; w4[1] = 8'd0; w4[2] = 8'd0; w4[3] = 8'd0;
    w4[i] = d;
  end
  always_comb begin
    w3[0] = 8'd0; w3[1] = 8'd0; w3[2] = 8'd0;
    w3[i] = d;
  end
  assign r8 = t8[i];
  assign r5 = t5[i];
  assign o4 = {w4[3], w4[2], w4[1], w4[0]};
  assign o3 = {w3[2], w3[1], w3[0]};
endmodule
";

/// Inputs of [`ELEMENTS`] and its outputs under [`OutOfRange::Wrap`] and
/// [`OutOfRange::Zero`], in hex. The wrapped ones are Verilator's (5.054):
/// the low address bits of `i` pick the element, and an address beyond the
/// last element still reads 0 and writes nothing.
const ELEMENT_VECTORS: &[(&str, &str, &str)] = &[
    // in range everywhere
    (
        "i=2 d=aa",
        "r8=12 r5=22 o4=00aa0000 o3=aa0000",
        "r8=12 r5=22 o4=00aa0000 o3=aa0000",
    ),
    // 9 is 1 in 3 bits (t8, t5) and in 2 bits (w4, w3)
    (
        "i=9 d=bb",
        "r8=11 r5=21 o4=0000bb00 o3=00bb00",
        "r8=00 r5=00 o4=00000000 o3=000000",
    ),
    // 13 is 5 in 3 bits: an element of t8, none of t5; 1 in 2 bits
    (
        "i=d d=cc",
        "r8=15 r5=00 o4=0000cc00 o3=00cc00",
        "r8=00 r5=00 o4=00000000 o3=000000",
    ),
    // 7 has 3 bits: an element of t8 but not of t5; 3 in 2 bits: an
    // element of w4 but not of w3
    (
        "i=7 d=dd",
        "r8=17 r5=00 o4=dd000000 o3=000000",
        "r8=17 r5=00 o4=00000000 o3=000000",
    ),
    (
        "i=1f d=ee",
        "r8=17 r5=00 o4=ee000000 o3=000000",
        "r8=00 r5=00 o4=00000000 o3=000000",
    ),
];

/// The outputs of [`ELEMENTS`] under `mode` for the inputs `inputs`, from
/// the AST semantics and from the translated module, which must agree.
fn element_outputs(mode: OutOfRange, inputs: &str) -> BTreeMap<String, BitVec> {
    let mut inst = elab::load(ELEMENTS, "elements.sv").unwrap();
    inst.set_out_of_range(mode);
    let t = lower_inst(&inst).unwrap();
    let checked = typing::checked(&inst).unwrap();
    let env = checked.env();
    let inputs = values(inputs, |x| env[x].ty.width);
    let ast = Interp::new(&inst, &Values::new())
        .unwrap()
        .step(&inputs)
        .unwrap();
    let extl: Valuation = inputs.iter().map(|(n, v)| (t.var(n), v.clone())).collect();
    let rm: BTreeMap<String, BitVec> = Sim::new(&t.module)
        .step(&extl)
        .unwrap()
        .into_iter()
        .map(|(var, v)| (t.name(&var).to_string(), v))
        .collect();
    for (y, v) in &ast {
        assert_eq!(rm.get(y), Some(v), "`{y}` under {mode:?} with {inputs:?}");
    }
    rm
}

#[test]
fn out_of_range_elements() {
    let widths = |x: &str| {
        if x.starts_with('o') {
            8 * (x.as_bytes()[1] - b'0') as usize
        } else {
            8
        }
    };
    for (inputs, wrapped, zero) in ELEMENT_VECTORS {
        for (mode, expected) in [(OutOfRange::Wrap, wrapped), (OutOfRange::Zero, zero)] {
            let got = element_outputs(mode, inputs);
            for (y, v) in values(expected, widths) {
                assert_eq!(got[&y], v, "`{y}` under {mode:?} with {inputs}");
            }
        }
    }
}

#[test]
fn out_of_range_against_yosys() {
    // addresses 4 to 7 of a 3-bit index pick elements 0 to 3 (by default)
    // or none; a 32-bit one, its low 2 bits
    let src = "module m(input logic clk, input logic [7:0] a, input logic [2:0] i, \
               input logic [1:0] j, output logic [7:0] y, z);
  logic [7:0] t [4];
  always_ff @(posedge clk) t[j] <= a;
  assign y = t[i];
  assign z = t[32'(i) - 1];
endmodule
";
    // Yosys reads so too
    accepted(src);
    accepted_in(
        src,
        Check::NotYosys("Yosys reads the low address bits of the index"),
        OutOfRange::Zero,
    );
    let ws = warnings(src);
    assert!(
        warned(
            &ws,
            "`t[i]` may address beyond the last element of `t` (3), with its index of 3 bits: \
             such a read takes the element at the low 2 bits of the index here, as Verilator, \
             Yosys and synthesized hardware do; the standard reads x for a 4-state array"
        ),
        "{ws:?}"
    );
    // a write at a 4-bit index into the same array
    let src = "module m(input logic clk, input logic [7:0] a, input logic [3:0] k, \
               output logic [7:0] y);
  logic [7:0] t [4];
  always_ff @(posedge clk) t[k] <= a;
  assign y = t[2'd1];
endmodule
";
    accepted_with(
        src,
        Check::NotYosys(
            "Yosys's synthesis (`prep`) wraps too, narrowing the address of the write in \
             `wreduce`, but the script of the comparison compares all bits of the address",
        ),
    );
    accepted_in(src, Check::All, OutOfRange::Zero);
    let ws = warnings(src);
    assert!(
        warned(
            &ws,
            "`t[k]` may address beyond the last element of `t` (3), with its index of 4 bits: an \
             assignment to it writes the element at the low 2 bits of the index here"
        ),
        "{ws:?}"
    );
    // an array of 5: the 3 address bits of an index may still be no address
    let src =
        "module m(input logic [7:0] a, b, c, d, e, input logic [2:0] i, input logic [3:0] k, \
               output logic [7:0] y, z);
  logic [7:0] t [5];
  assign t = '{a, b, c, d, e};
  assign y = t[i];
  assign z = t[k];
endmodule
";
    accepted_with(
        src,
        Check::NotYosys("Yosys reads x beyond the last element"),
    );
    let ws = warnings(src);
    for w in [
        "`t[i]` may address beyond the last element of `t` (4), with its index of 3 bits: such a \
         read gives 0 here, as Verilator does (Yosys reads x)",
        "`t[k]` may address beyond the last element of `t` (4), with its index of 4 bits: such a \
         read takes the element at the low 3 bits of the index here, as Verilator, Yosys and \
         synthesized hardware do, and 0 where these bits are no address",
    ] {
        assert!(warned(&ws, w), "{ws:?}");
    }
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
    let t = accepted_with(src, Check::Slang);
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
    let t = accepted_with(src, Check::Slang);
    let printed = t.print();
    assert!(printed.contains("y@any : bv1"), "{printed}");
    // in `always @*`, which Yosys (with either frontend) makes a latch
    let star = src.replace("always_comb", "always @*");
    accepted(&star);
    accepted_with(&star, Check::Slang);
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
