// An always_ff under an edge and a level, `@(rst or posedge clk)`.
module always_ff_mixed (
    input  logic clk,
    input  logic rst,
    output logic q
);
    always_ff @(rst or posedge clk) ;
endmodule
