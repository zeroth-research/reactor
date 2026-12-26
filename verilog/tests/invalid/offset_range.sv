// A port whose range does not start at bit 0.
module offset_range #(
    parameter int N = 4
) (
    input logic [N+3:N] a
);
endmodule
