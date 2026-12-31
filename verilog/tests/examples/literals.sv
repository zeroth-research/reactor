// Literals and a parameter in expressions: sized, unsized, signed, and of each base.
module literals #(
    parameter int N = -1
) (
    input  logic        [7:0]  a,
    input  logic signed [7:0]  s,
    output logic        [7:0]  y,
    output logic signed [7:0]  z,
    output logic        [63:0] w
);
    assign y = a + 8'hff + 'b1 + 6'o7;
    assign z = s + 4'sd3 + 3;
    assign w = N;
endmodule
