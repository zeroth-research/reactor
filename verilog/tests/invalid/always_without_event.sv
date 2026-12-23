// A plain always without an event control at its head, looping in zero time.
module always_without_event (
    input  logic a,
    output logic y
);
    always y = a;
endmodule
