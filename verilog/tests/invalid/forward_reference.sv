// A parameter whose default refers to a parameter declared after it.
module forward_reference #(
    parameter int B = A + 1,
    parameter int A = 1
) (
    input logic a
);
endmodule
