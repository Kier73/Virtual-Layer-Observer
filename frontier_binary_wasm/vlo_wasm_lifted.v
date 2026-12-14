// Auto-transpiled from opaque_target.wasm by VLO Binary WASM Lifter.
// Strictly zero-float 32-bit unsigned integer combinational RTL.
`timescale 1ns/1ps

module vlo_wasm_lifted (
    input  wire [31:0] x_in,
    output wire [31:0] y_out
);
    wire [31:0] lifted_res;
    assign lifted_res = ((((x_in * 32'd1103515245) + 32'd12345) ^ (x_in >> (32'd3 & 32'd31))) & 32'd65535);
    assign y_out = lifted_res;
endmodule
