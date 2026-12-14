module vlo_signal8_optical_acoustic_3mode (
    input wire clk,
    input wire rst,
    input wire [2:0] frame_gauge,
    output reg [2:0] phase_out [0:2]
);
    always @(posedge clk) begin
        if (rst) begin
            phase_out[0] <= (3'd2 + frame_gauge) & 3'd7;
            phase_out[1] <= (3'd5 + frame_gauge) & 3'd7;
            phase_out[2] <= (3'd1 + frame_gauge) & 3'd7;
        end else begin
            phase_out[0] <= (phase_out[0] + 3'd1) & 3'd7;
            phase_out[1] <= (phase_out[1] + 3'd3) & 3'd7;
            phase_out[2] <= (phase_out[2] + 3'd5) & 3'd7;
        end
    end
endmodule
