// -----------------------------------------------------------------------------
// stream_histogram: histogram of a symbol stream, one symbol per clock.
//
// Symbols arrive on an AXI4-Stream input. Each symbol increments one counter
// in a RAM of 2^SYM_W counters. The transfer that carries s_tlast ends a
// frame: the block stops accepting symbols, sends the 2^SYM_W counts in
// order on the output stream (bin 0 first, m_tlast on the last bin) and, when
// CLEAR is 1, sets every counter back to zero as it is read. Then it accepts
// the next frame.
//
// Parameters
//   SYM_W      symbol width in bits (1 or more). The RAM has 2^SYM_W words.
//   CNT_W      counter width in bits (1 or more). Counters saturate at
//              2^CNT_W - 1.
//   CLEAR      1: counters are cleared by the readout, so each frame has its
//                 own histogram.
//              0: counters keep their value, so each readout is the histogram
//                 of all frames since reset.
//   BLOCK_RAM  1: the counter memory carries a block-RAM synthesis attribute.
//              0: no attribute, the tool picks block or distributed RAM.
//
// Pipeline (accumulate): the RAM has a registered read address and a
// registered output, and the incremented count is registered before it is
// written, so a counter is read in stage 1 and written in stage 4.
//
//   stage 1  a1          read address
//   stage 2  a2          RAM array output latched
//   stage 3  a3          RAM output register valid, count + 1 (saturating)
//   stage 4  a4, d4      write
//   stage 5  d5          kept for forwarding only
//
// A symbol equal to one of the three symbols ahead of it reads a counter that
// has not been written yet. The newer count is forwarded instead: from d4 for
// a symbol 1 or 2 clocks ahead and from d5 for a symbol 3 clocks ahead. The
// address comparisons are made in stage 1 and registered, so stage 3 is a
// 3-to-1 multiplexer and an incrementer. The RAM is never relied on to return
// a defined value when the same address is read and written in one clock.
//
// Timing facts (see the README for the derivation)
//   - one symbol per clock inside a frame: s_tready stays high from reset
//     release (after the clear sweep) until the s_tlast transfer;
//   - after the s_tlast transfer, bin 0 appears on the output 8 clocks later
//     and s_tready is low for 2^SYM_W + 6 clocks, if m_tready stays high;
//   - after reset, s_tready rises once all 2^SYM_W counters have been cleared.
// -----------------------------------------------------------------------------
`default_nettype none

module stream_histogram #(
    parameter integer SYM_W     = 8,
    parameter integer CNT_W     = 32,
    parameter integer CLEAR     = 1,
    parameter integer BLOCK_RAM = 1
) (
    input  wire             clk,
    input  wire             rst,       // synchronous, active high

    input  wire [SYM_W-1:0] s_tdata,   // symbol
    input  wire             s_tvalid,
    output wire             s_tready,
    input  wire             s_tlast,   // last symbol of the frame: start the readout

    output wire [CNT_W-1:0] m_tdata,   // count of bin m_tuser
    output wire [SYM_W-1:0] m_tuser,   // bin index, 0 to 2^SYM_W - 1 in order
    output wire             m_tvalid,
    input  wire             m_tready,
    output wire             m_tlast    // high with the last bin
);

    localparam integer DEPTH = 1 << SYM_W;

    localparam [1:0] ST_INIT  = 2'd0,  // clear sweep after reset
                     ST_ACC   = 2'd1,  // accept symbols
                     ST_DRAIN = 2'd2,  // let the last increments reach the RAM
                     ST_READ  = 2'd3;  // readout sweep

    // ------------------------------------------------------------------ state
    reg [1:0]       state;
    reg             ready_r;           // s_tready
    reg [1:0]       drain_cnt;
    reg             sw_run;            // the sweep still has addresses to issue
    reg [SYM_W-1:0] sw_cnt;            // next sweep address

    // Output stage (skid buffer): two registers, so that m_tready never
    // reaches the RAM or the pipeline enables combinationally.
    reg             out_valid;
    reg             out_last;
    reg [SYM_W-1:0] out_bin;
    reg [CNT_W-1:0] out_cnt;
    reg             sk_valid;
    reg             sk_last;
    reg [SYM_W-1:0] sk_bin;
    reg [CNT_W-1:0] sk_cnt;

    // The readout sweep stops while the skid register is occupied. The
    // accumulate path and the clear sweep after reset never stop.
    wire ce = ~((state == ST_READ) & sk_valid);

    // --------------------------------------------------------------- pipeline
    reg             v1, v2, v3;        // a symbol to count is in the stage
    reg             r1, r2, r3;        // a sweep address is in the stage
    reg             l1, l2, l3;        // it is the last sweep address
    reg [SYM_W-1:0] a1, a2, a3, a4;
    reg             v4;                // stage 4 writes a count
    reg             we4;               // RAM write enable (counts and clears)
    reg [CNT_W-1:0] d4, d5;
    reg             hit1_2, hit2_2, hit3_2;   // stage 2: same symbol 1, 2, 3 clocks ahead
    reg             hit1_3, fwd_3;            // stage 3: take d4 / take fwd_d3
    reg [CNT_W-1:0] fwd_d3;

    // ------------------------------------------------------------ counter RAM
    // Simple dual-port RAM template: registered read address (ram_q is the
    // array output) and an output register (ram_qr). The two branches differ
    // only in the synthesis attribute. "no_rw_check" tells Quartus that the
    // design does not depend on the value read during a write to the same
    // address, so it adds no bypass logic.
    reg [CNT_W-1:0] ram_q;
    reg [CNT_W-1:0] ram_qr;

    generate
        if (BLOCK_RAM != 0) begin : g_block
            (* ram_style = "block", ramstyle = "no_rw_check" *)
            reg [CNT_W-1:0] mem [0:DEPTH-1];
            always @(posedge clk) begin
                if (we4)
                    mem[a4] <= d4;
                if (ce) begin
                    ram_q  <= mem[a1];
                    ram_qr <= ram_q;
                end
            end
        end else begin : g_auto
            (* ramstyle = "no_rw_check" *)
            reg [CNT_W-1:0] mem [0:DEPTH-1];
            always @(posedge clk) begin
                if (we4)
                    mem[a4] <= d4;
                if (ce) begin
                    ram_q  <= mem[a1];
                    ram_qr <= ram_q;
                end
            end
        end
    endgenerate

    // ------------------------------------------------- stage 3: count + 1
    wire [CNT_W-1:0] old_cnt = hit1_3 ? d4 : (fwd_3 ? fwd_d3 : ram_qr);
    wire [CNT_W:0]   inc     = {1'b0, old_cnt} + 1'b1;
    wire [CNT_W-1:0] new_cnt = inc[CNT_W-1:0] | {CNT_W{inc[CNT_W]}};   // saturate

    wire s_fire    = s_tvalid & ready_r;
    wire last_exit = r3 & l3 & ce;     // the last sweep address leaves stage 3

    // Data path: no reset.
    always @(posedge clk) begin
        if (ce) begin
            a1 <= (state == ST_ACC) ? s_tdata : sw_cnt;
            a2 <= a1;
            a3 <= a2;
            fwd_d3 <= hit2_2 ? d4 : d5;
        end
        a4 <= a3;
        d4 <= v3 ? new_cnt : {CNT_W{1'b0}};
        d5 <= d4;
    end

    // Control: synchronous reset.
    always @(posedge clk) begin
        if (rst) begin
            state     <= ST_INIT;
            ready_r   <= 1'b0;
            drain_cnt <= 2'd0;
            sw_run    <= 1'b1;
            sw_cnt    <= {SYM_W{1'b0}};
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0;
            r1 <= 1'b0; r2 <= 1'b0; r3 <= 1'b0;
            l1 <= 1'b0; l2 <= 1'b0; l3 <= 1'b0;
            we4    <= 1'b0;
            hit1_2 <= 1'b0; hit2_2 <= 1'b0; hit3_2 <= 1'b0;
            hit1_3 <= 1'b0; fwd_3  <= 1'b0;
        end else begin
            // ---- stages 1 to 3 (stop with the readout sweep)
            if (ce) begin
                v1 <= (state == ST_ACC) & s_fire;
                r1 <= (state != ST_ACC) & sw_run;
                l1 <= &sw_cnt;
                v2 <= v1;  r2 <= r1;  l2 <= l1;
                v3 <= v2;  r3 <= r2;  l3 <= l2;
                // Compare the symbol in stage 1 with the three ahead of it.
                hit1_2 <= v1 & v2 & (a1 == a2);
                hit2_2 <= v1 & v3 & (a1 == a3);
                hit3_2 <= v1 & v4 & (a1 == a4);
                hit1_3 <= hit1_2;
                fwd_3  <= hit2_2 | hit3_2;
                if (sw_run) begin
                    sw_cnt <= sw_cnt + 1'b1;
                    if (&sw_cnt)
                        sw_run <= 1'b0;
                end
            end
            // ---- stage 4 (never stops)
            v4  <= v3;
            we4 <= v3 | (r3 & ce & ((CLEAR != 0) | (state == ST_INIT)));

            // ---- frame control
            case (state)
                ST_INIT: begin
                    if (last_exit) begin
                        state   <= ST_ACC;
                        ready_r <= 1'b1;
                    end
                end
                ST_ACC: begin
                    if (s_fire & s_tlast) begin
                        state     <= ST_DRAIN;
                        ready_r   <= 1'b0;
                        drain_cnt <= 2'd0;
                    end
                end
                ST_DRAIN: begin
                    // The last symbol is written 4 clocks after its transfer;
                    // the first sweep read is issued one clock after that.
                    drain_cnt <= drain_cnt + 2'd1;
                    if (drain_cnt == 2'd2) begin
                        state  <= ST_READ;
                        sw_run <= 1'b1;
                        sw_cnt <= {SYM_W{1'b0}};
                    end
                end
                default: begin   // ST_READ
                    if (last_exit) begin
                        state   <= ST_ACC;
                        ready_r <= 1'b1;
                    end
                end
            endcase
        end
    end

    // ------------------------------------------------------------ output stage
    wire in_fire  = (state == ST_READ) & r3 & ~sk_valid;   // a count leaves stage 3
    wire out_free = m_tready | ~out_valid;

    always @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            sk_valid  <= 1'b0;
        end else if (out_free) begin
            out_valid <= sk_valid | in_fire;
            sk_valid  <= 1'b0;
        end else if (in_fire) begin
            sk_valid  <= 1'b1;
        end
    end

    always @(posedge clk) begin
        if (out_free) begin
            out_cnt  <= sk_valid ? sk_cnt  : ram_qr;
            out_bin  <= sk_valid ? sk_bin  : a3;
            out_last <= sk_valid ? sk_last : l3;
        end
        if (~sk_valid) begin
            sk_cnt  <= ram_qr;
            sk_bin  <= a3;
            sk_last <= l3;
        end
    end

    assign s_tready = ready_r;
    assign m_tdata  = out_cnt;
    assign m_tuser  = out_bin;
    assign m_tvalid = out_valid;
    assign m_tlast  = out_last;

endmodule

`default_nettype wire
