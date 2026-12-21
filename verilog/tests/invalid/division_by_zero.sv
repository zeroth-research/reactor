// A division by zero, reached through a name, a comparison, a conditional, and
// parentheses: the else branch, which would divide by zero too, is not evaluated.
module division_by_zero #(
    parameter int A = 3,
    parameter int B = (A > 2) ? 8 / (A - 3) : 8 / 0
) (
    input logic a
);
endmodule
