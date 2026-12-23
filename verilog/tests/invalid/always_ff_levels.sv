// An always_ff under the levels `@(a or b)`, without a clock edge.
module always_ff_levels (
    input  logic a,
    input  logic b,
    output logic q
);
    always_ff @(a or b) ;
endmodule
