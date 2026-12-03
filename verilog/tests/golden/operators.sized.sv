module operators (
  input  logic [7:0] a,
  input  logic [7:0] b,
  output logic [3:0] red,
  output logic [1:0] ceq,
  output logic [7:0] oct,
  output logic [7:0] sh,
  output logic [5:0] fred,
  output logic [15:0] fbit,
  output logic [6:0] fcmp
);
  assign red = {(~&a), (~|a), (~^a), (~^a)};
  assign ceq = {(a === b), (a !== b)};
  assign oct = (a + 8'd15);
  assign fred = {1'd0, 1'd1, 1'd1, 1'd0, 1'd1, 1'd0};
  assign fbit = {4'd1, 4'd6, 4'd6, 4'd9};
  assign fcmp = {1'd0, 1'd1, 1'd1, 1'd0, 1'd1, 1'd0, 1'd1};
  assign sh = 8'sd224;
endmodule

