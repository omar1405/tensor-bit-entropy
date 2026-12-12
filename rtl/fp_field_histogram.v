// -----------------------------------------------------------------------------
// fp_field_histogram: histogram of one bit field of floating-point words.
//
// field_split followed by stream_histogram. Words arrive on an AXI4-Stream
// input; the selected field of every word is counted. The transfer with
// s_tlast ends a frame and starts the readout of the 2^SYM_W counts (see
// stream_histogram.v).
//
// Parameters
//   FORMAT     0: FP32, 1: FP16, 2: BF16 (see field_split.v)
//   FIELD      0: sign                 SYM_W = 1
//              1: exponent             SYM_W = 8 (FP32, BF16) or 5 (FP16)
//              2: mantissa             SYM_W = 23, 10 or 7
//              3: {sign, exponent}     SYM_W = 9 (FP32, BF16) or 6 (FP16)
//   CNT_W      counter width in bits; counters saturate
//   CLEAR      1: each frame has its own histogram, 0: counts accumulate
//   BLOCK_RAM  1: block-RAM attribute on the counter memory, 0: tool's choice
//
// The counter memory has 2^SYM_W words, so FIELD = 2 with FORMAT = 0 (a
// 23-bit mantissa) asks for 8,388,608 counters and is not a practical
// configuration.
//
// Port widths: s_tdata is 32 bits for FP32 and 16 bits otherwise, m_tuser is
// SYM_W bits, m_tdata is CNT_W bits.
// -----------------------------------------------------------------------------
`default_nettype none

module fp_field_histogram (
    clk, rst,
    s_tdata, s_tvalid, s_tready, s_tlast,
    m_tdata, m_tuser, m_tvalid, m_tready, m_tlast
);
    parameter integer FORMAT    = 2;
    parameter integer FIELD     = 1;
    parameter integer CNT_W     = 32;
    parameter integer CLEAR     = 1;
    parameter integer BLOCK_RAM = 1;

    localparam integer W     = (FORMAT == 0) ? 32 : 16;
    localparam integer EXP_W = (FORMAT == 1) ? 5 : 8;
    localparam integer MAN_W = W - 1 - EXP_W;
    localparam integer SYM_W = (FIELD == 0) ? 1 :
                       (FIELD == 1) ? EXP_W :
                       (FIELD == 2) ? MAN_W : EXP_W + 1;

    input  wire             clk;
    input  wire             rst;        // synchronous, active high

    input  wire [W-1:0]     s_tdata;    // floating-point word
    input  wire             s_tvalid;
    output wire             s_tready;
    input  wire             s_tlast;    // last word of the frame

    output wire [CNT_W-1:0] m_tdata;    // count of bin m_tuser
    output wire [SYM_W-1:0] m_tuser;    // bin index (field value)
    output wire             m_tvalid;
    input  wire             m_tready;
    output wire             m_tlast;

    /* verilator lint_off UNUSED */   // the fields not selected by FIELD are left open
    wire             sign_d, sign_v, sign_l;
    wire [EXP_W-1:0] exp_d;
    wire             exp_v, exp_l;
    wire [MAN_W-1:0] man_d;
    wire             man_v, man_l;
    /* verilator lint_on UNUSED */

    wire             sym_ready;
    wire [SYM_W-1:0] sym_d;
    wire             sym_v, sym_l;

    // Outputs that are not counted are always ready. For FIELD = 3 the sign
    // and exponent outputs share one ready, so they stay aligned.
    wire sign_r = (FIELD == 0 || FIELD == 3) ? sym_ready : 1'b1;
    wire exp_r  = (FIELD == 1 || FIELD == 3) ? sym_ready : 1'b1;
    wire man_r  = (FIELD == 2)               ? sym_ready : 1'b1;

    field_split #(.FORMAT(FORMAT)) u_split (
        .clk(clk), .rst(rst),
        .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready), .s_tlast(s_tlast),
        .m_sign_tdata(sign_d), .m_sign_tvalid(sign_v), .m_sign_tready(sign_r), .m_sign_tlast(sign_l),
        .m_exp_tdata(exp_d),   .m_exp_tvalid(exp_v),   .m_exp_tready(exp_r),   .m_exp_tlast(exp_l),
        .m_man_tdata(man_d),   .m_man_tvalid(man_v),   .m_man_tready(man_r),   .m_man_tlast(man_l)
    );

    generate
        if (FIELD == 0) begin : g_sign
            assign sym_d = sign_d;
            assign sym_v = sign_v;
            assign sym_l = sign_l;
        end else if (FIELD == 1) begin : g_exp
            assign sym_d = exp_d;
            assign sym_v = exp_v;
            assign sym_l = exp_l;
        end else if (FIELD == 2) begin : g_man
            assign sym_d = man_d;
            assign sym_v = man_v;
            assign sym_l = man_l;
        end else begin : g_sign_exp
            assign sym_d = {sign_d, exp_d};
            assign sym_v = exp_v;
            assign sym_l = exp_l;
        end
    endgenerate

    stream_histogram #(
        .SYM_W(SYM_W), .CNT_W(CNT_W), .CLEAR(CLEAR), .BLOCK_RAM(BLOCK_RAM)
    ) u_hist (
        .clk(clk), .rst(rst),
        .s_tdata(sym_d), .s_tvalid(sym_v), .s_tready(sym_ready), .s_tlast(sym_l),
        .m_tdata(m_tdata), .m_tuser(m_tuser), .m_tvalid(m_tvalid), .m_tready(m_tready), .m_tlast(m_tlast)
    );

endmodule

`default_nettype wire
