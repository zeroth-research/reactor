// An always_ff under the level `@(a)`, without a clock edge.
module always_ff_paren_level (
    input  logic a,
    output logic q
);
    always_ff @(a) ;
endmodule
