module elemsel (
  input  logic clk,
  input  logic [1:0] i,
  input  logic [1:0] j,
  input  logic [7:0] d,
  input  logic [15:0] v,
  output logic b,
  output logic [3:0] n,
  output logic c,
  output logic [1:0] h,
  output logic [4:0] r,
  output logic [7:0] w,
  output logic [15:0] q
);
  logic [3:0] m [0:3];
  logic [7:0] p [0:1];
  logic [7:0] hx [0:3];
  initial $readmemh("rom.hex", hx);
  always_ff @(posedge clk) begin m[i] <= d[3:0]; q[m[j]] <= d[7]; end
  assign b = v[m[i]];
  assign n = v[m[j][2:0] +: 4];
  assign {p[1][7:4], p[1][3], p[1][2 -: 3], p[0]} = {d, v[7:0]};
  assign c = p[j[0]][m[i][2:0]];
  assign h = m[2][2:1];
  always_comb begin r = {1'd0, hx[2][3:0]}; r = ((r + 5'(unsigned'(hx[j][i]))) + 5'(unsigned'(p[i[0]][m[j][2:0]]))); end
  assign w = (p[1] ^ p[0]);
endmodule

