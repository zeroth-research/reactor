// Operators the other examples leave out: negated reductions, `===` and
// `!==`, an octal literal, and operators on constants only, which sizing
// folds into one constant. The constants are chosen so that changing one
// of them by one, or swapping an operator, changes the folded value.
module operators (
  input  logic [7:0]  a, b,
  output logic [3:0]  red,
  output logic [1:0]  ceq,
  output logic [7:0]  oct, sh,
  output logic [5:0]  fred,
  output logic [15:0] fbit,
  output logic [6:0]  fcmp
);
  assign red = {~&a, ~|a, ~^a, ^~a};
  assign ceq = {a === b, a !== b};
  assign oct = a + 8'o17;
  // 6'b010110
  assign fred = {&4'b1110, ~&4'b1110, |4'b0110, ~|4'b0110, ^4'b1011, ~^4'b1011};
  // 16'b0001_0110_0110_1001
  assign fbit = {4'b0101 & 4'b0011, 4'b0100 | 4'b0010, 4'b0101 ^ 4'b0011, 4'b0101 ~^ 4'b0011};
  // 7'b0110101: unsigned and signed `<`, `<=`, `!=`, `===`, `&&`, `||`
  assign fcmp = {4'd15 < 4'd15, 4'sb1111 < 4'sd0, 4'd15 <= 4'd15, 4'd3 != 4'd3,
                 4'd5 === 4'd5, 2'd0 && 2'd3, 2'd3 || 2'd0};
  // the signed operand is shifted arithmetically: 8'he0
  assign sh = 8'sb1000_0011 >>> 2;
endmodule
