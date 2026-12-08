//! Designs written for a vendor flow (Quartus, Verilator) rather than for
//! the standard alone: out-of-range element reads. Each is translated with
//! the meaning those tools give it, checked against the AST semantics, and
//! against Yosys where Yosys reads it the same way.

mod common;

use common::{Check, TempDir, accepted_with};
use verilog::elab;
use verilog::frontend;
use verilog::lower::lower_inst;

/// The warnings of translating `src`.
fn warnings(src: &str) -> Vec<String> {
    let dir = TempDir::new("vendor");
    let path = dir.write("test.sv", src);
    let d = frontend::parse_design(src, &path).unwrap_or_else(|e| panic!("{src}\n{e}"));
    let inst = elab::elaborate(&d, &d.top().unwrap(), &[]).unwrap_or_else(|e| panic!("{e}"));
    let t = lower_inst(&inst).unwrap_or_else(|e| panic!("{e}"));
    (t.out_of_range.iter())
        .map(|w| format!("{}: {}", w.span, w.msg))
        .collect()
}

/// Whether one of `ws` contains `part`.
fn warned(ws: &[String], part: &str) -> bool {
    ws.iter().any(|w| w.contains(part))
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
