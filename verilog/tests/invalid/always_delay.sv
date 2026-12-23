// A plain always under a delay, a clock of simulation.
module always_delay (
    output logic clk
);
    always #5 clk = ~clk;
endmodule
