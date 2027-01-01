// A two-way multiplexer: a combinational module.
module mux #(
    parameter int WIDTH = 8
) (
    input  logic             sel,
    input  logic [WIDTH-1:0] a,
    input  logic [WIDTH-1:0] b,
    output logic [WIDTH-1:0] y
);

  always_comb begin
    if (sel) y = b;
    else y = a;
  end

endmodule
