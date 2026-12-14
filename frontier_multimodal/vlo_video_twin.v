module vlo_video_twin (
    input wire [5:0] t,
    input wire [4:0] x,
    input wire [4:0] y,
    output reg [7:0] r_out,
    output reg [7:0] g_out,
    output reg [7:0] b_out
);
    wire post_regime = (t >= 6'd25);
    wire [2:0] ph_pre  = (x[2:0] + (y[2:0] << 1) + t[2:0] + 3'd0) & 3'd7;
    wire [2:0] ph_post = (x[2:0] + (y[2:0] << 1) + t[2:0] + (t[2:0] << 1) + 3'd0) & 3'd7;
    wire [2:0] ph = post_regime ? ph_post : ph_pre;
    always @(*) begin
        case (ph)
            3'd0: begin r_out = 8'd192; g_out = 8'd128; b_out = 8'd128; end
            3'd1: begin r_out = 8'd173; g_out = 8'd173; b_out = 8'd82; end
            3'd2: begin r_out = 8'd128; g_out = 8'd192; b_out = 8'd64; end
            3'd3: begin r_out = 8'd82; g_out = 8'd173; b_out = 8'd82; end
            3'd4: begin r_out = 8'd64; g_out = 8'd128; b_out = 8'd128; end
            3'd5: begin r_out = 8'd82; g_out = 8'd82; b_out = 8'd173; end
            3'd6: begin r_out = 8'd128; g_out = 8'd64; b_out = 8'd192; end
            3'd7: begin r_out = 8'd173; g_out = 8'd82; b_out = 8'd173; end
            default: begin r_out = 8'd128; g_out = 8'd128; b_out = 8'd128; end
        endcase
    end
endmodule
