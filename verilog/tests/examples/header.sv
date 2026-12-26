// A module populating every element of an ANSI declaration and its header.
(* keep *) module automatic header import pkg::*; #(
    parameter int N = 1
) (
    input  logic a,
    output logic y
);
  timeunit 1ns;

  assign y = a;

endmodule : header
