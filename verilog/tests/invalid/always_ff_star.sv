// An always_ff under `@*`, without a clock edge.
module always_ff_star (
    input  logic a,
    output logic q
);
    always_ff @* ;
endmodule
