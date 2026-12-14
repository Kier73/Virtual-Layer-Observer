module vlo_audio_twin (
    input wire clk,
    input wire rst,
    input wire [8:0] sample_idx,
    input wire [2:0] frame_gauge,
    output reg [2:0] phase_out_0,
    output reg [2:0] phase_out_1,
    output reg [2:0] phase_out_2
);
    wire post_regime = (sample_idx >= 9'd128);
    wire [2:0] omega_2 = post_regime ? 3'd4 : 3'd3;
    always @(posedge clk) begin
        if (rst) begin
            phase_out_0 <= (3'd0 + frame_gauge) & 3'd7;
            phase_out_1 <= (3'd1 + frame_gauge) & 3'd7;
            phase_out_2 <= (3'd0 + frame_gauge) & 3'd7;
        end else begin
            phase_out_0 <= (phase_out_0 + 3'd1) & 3'd7;
            phase_out_1 <= (phase_out_1 + 3'd2) & 3'd7;
            phase_out_2 <= (phase_out_2 + omega_2) & 3'd7;
        end
    end
endmodule
