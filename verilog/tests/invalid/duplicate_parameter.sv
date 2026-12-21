// A parameter declared twice, once in each kind of parameter port declaration.
module duplicate_parameter #(
    parameter int N = 1,
    int N = 2
) (
    input logic a
);
endmodule
