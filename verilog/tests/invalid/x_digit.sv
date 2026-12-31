// An x digit in a literal, which no 2-state word holds.
module x_digit (
    output logic [7:0] y
);
    assign y = 8'hxx;
endmodule
