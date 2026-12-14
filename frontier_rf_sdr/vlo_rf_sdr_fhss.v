module vlo_rf_sdr_fhss (
    input wire clk,
    input wire rst,
    input wire [11:0] sample_idx,
    input wire [2:0] frame_gauge,
    output reg [2:0] phase_carrier_0,
    output reg [2:0] phase_carrier_1,
    output wire [1:0] active_segment
);
    wire in_seg2 = (sample_idx >= 12'd2560);
    wire in_seg1 = (!in_seg2) && (sample_idx >= 12'd1024);
    assign active_segment = in_seg2 ? 2'd2 : (in_seg1 ? 2'd1 : 2'd0);
    wire [2:0] omega_c0 = 3'd1;
    wire [2:0] omega_c1 = in_seg2 ? 3'd3 : (in_seg1 ? 3'd5 : 3'd2);
    always @(posedge clk) begin
        if (rst) begin
            phase_carrier_0 <= (3'd0 + frame_gauge) & 3'd7;
            phase_carrier_1 <= (3'd1 + frame_gauge) & 3'd7;
        end else begin
            phase_carrier_0 <= (phase_carrier_0 + omega_c0) & 3'd7;
            phase_carrier_1 <= (phase_carrier_1 + omega_c1) & 3'd7;
        end
    end
endmodule
