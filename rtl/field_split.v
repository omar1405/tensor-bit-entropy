// -----------------------------------------------------------------------------
// field_split: split floating-point words into sign, exponent and mantissa.
//
// One AXI4-Stream input of whole words, three AXI4-Stream outputs that carry
// the three bit fields of each word. Every output has its own ready, so the
// three consumers may stall independently; a new word is loaded when all
// three outputs are free. s_tlast is copied to all three outputs.
//
// Parameters
//   FORMAT   0: FP32  (32-bit word,  8-bit exponent, 23-bit mantissa)
//            1: FP16  (16-bit word,  5-bit exponent, 10-bit mantissa)
//            2: BF16  (16-bit word,  8-bit exponent,  7-bit mantissa)
//
// Port widths follow FORMAT:
//   s_tdata        32 bits for FP32, 16 bits otherwise
//   m_exp_tdata    8, 5, 8 bits
//   m_man_tdata    23, 10, 7 bits
//
// Latency: one clock. Throughput: one word per clock while all three
// outputs are ready. All outputs are registered; a skid register keeps
// s_tready registered as well.
// -----------------------------------------------------------------------------
`default_nettype none

module field_split (
    clk, rst,
    s_tdata, s_tvalid, s_tready, s_tlast,
    m_sign_tdata, m_sign_tvalid, m_sign_tready, m_sign_tlast,
    m_exp_tdata,  m_exp_tvalid,  m_exp_tready,  m_exp_tlast,
    m_man_tdata,  m_man_tvalid,  m_man_tready,  m_man_tlast
);
    parameter integer FORMAT = 2;

    localparam integer W     = (FORMAT == 0) ? 32 : 16;
    localparam integer EXP_W = (FORMAT == 1) ? 5 : 8;
    localparam integer MAN_W = W - 1 - EXP_W;

    input  wire             clk;
    input  wire             rst;            // synchronous, active high

    input  wire [W-1:0]     s_tdata;        // {sign, exponent, mantissa}
    input  wire             s_tvalid;
    output wire             s_tready;
    input  wire             s_tlast;

    output wire             m_sign_tdata;
    output wire             m_sign_tvalid;
    input  wire             m_sign_tready;
    output wire             m_sign_tlast;

    output wire [EXP_W-1:0] m_exp_tdata;
    output wire             m_exp_tvalid;
    input  wire             m_exp_tready;
    output wire             m_exp_tlast;

    output wire [MAN_W-1:0] m_man_tdata;
    output wire             m_man_tvalid;
    input  wire             m_man_tready;
    output wire             m_man_tlast;

    // Output registers: one word and its last flag, one valid per output.
    reg [W-1:0] word_r;
    reg         last_r;
    reg         sign_v, exp_v, man_v;

    // Skid register: holds the word accepted in the clock where the outputs
    // turned out to be busy.
    reg [W-1:0] sk_word;
    reg         sk_last;
    reg         sk_valid;

    wire s_fire   = s_tvalid & ~sk_valid;
    wire all_free = (~sign_v | m_sign_tready) & (~exp_v | m_exp_tready) & (~man_v | m_man_tready);
    wire load     = sk_valid | s_fire;

    always @(posedge clk) begin
        if (rst) begin
            sign_v   <= 1'b0;
            exp_v    <= 1'b0;
            man_v    <= 1'b0;
            sk_valid <= 1'b0;
        end else if (all_free) begin
            sign_v   <= load;
            exp_v    <= load;
            man_v    <= load;
            sk_valid <= 1'b0;
        end else begin
            if (m_sign_tready) sign_v <= 1'b0;
            if (m_exp_tready)  exp_v  <= 1'b0;
            if (m_man_tready)  man_v  <= 1'b0;
            if (s_fire)        sk_valid <= 1'b1;
        end
    end

    always @(posedge clk) begin
        if (all_free) begin
            word_r <= sk_valid ? sk_word : s_tdata;
            last_r <= sk_valid ? sk_last : s_tlast;
        end
        if (~sk_valid) begin
            sk_word <= s_tdata;
            sk_last <= s_tlast;
        end
    end

    assign s_tready      = ~sk_valid;

    assign m_sign_tdata  = word_r[W-1];
    assign m_sign_tvalid = sign_v;
    assign m_sign_tlast  = last_r;

    assign m_exp_tdata   = word_r[W-2:MAN_W];
    assign m_exp_tvalid  = exp_v;
    assign m_exp_tlast   = last_r;

    assign m_man_tdata   = word_r[MAN_W-1:0];
    assign m_man_tvalid  = man_v;
    assign m_man_tlast   = last_r;

endmodule

`default_nettype wire
