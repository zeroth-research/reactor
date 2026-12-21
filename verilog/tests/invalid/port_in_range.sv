// A port whose range refers to the port before it, a variable, not a constant.
module port_in_range (
    input logic [3:0] a,
    input logic [a:0] b
);
endmodule
