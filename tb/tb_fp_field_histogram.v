// -----------------------------------------------------------------------------
// tb_fp_field_histogram: self-checking testbench for fp_field_histogram.
//
// Plays the floating-point words of IN_FILE into the DUT and writes every
// output transfer to OUT_FILE, which scripts/run_tests.py compares with the
// Python model (field split, then saturating bincount).
//
// IN_FILE has one hex word per input word: {gap[7:0], last, word[W-1:0]}.
// OUT_FILE gets one line per output transfer: "<bin> <count> <last>" in hex.
//
// Checked here, on every clock:
//   - no X on s_tready and m_tvalid, no X on the output data while valid;
//   - the output holds its value while m_tvalid is high and m_tready is low;
//   - bins come out in order, with m_tlast on the last bin only;
//   - one word per clock: after the third transfer of a frame, s_tready
//     stays high until the s_tlast transfer. (The first two words of a frame
//     can be taken into field_split while the histogram is still reading
//     out the previous frame, so s_tready may drop once before the third.)
// -----------------------------------------------------------------------------
`timescale 1ns/1ps

module tb_fp_field_histogram;
    parameter integer FORMAT    = 2;
    parameter integer FIELD     = 1;
    parameter integer CNT_W     = 32;
    parameter integer CLEAR     = 1;
    parameter integer N_SYM     = 16;
    parameter integer N_FRAMES  = 1;
    parameter integer STALL_PCT = 0;
    parameter integer SEED      = 1;
    parameter IN_FILE   = "in.hex";
    parameter OUT_FILE  = "out.hex";

    localparam integer W     = (FORMAT == 0) ? 32 : 16;
    localparam integer EXP_W = (FORMAT == 1) ? 5 : 8;
    localparam integer MAN_W = W - 1 - EXP_W;
    localparam integer SYM_W = (FIELD == 0) ? 1 :
                       (FIELD == 1) ? EXP_W :
                       (FIELD == 2) ? MAN_W : EXP_W + 1;
    localparam integer DEPTH = 1 << SYM_W;

    reg              clk = 1'b0;
    reg              rst = 1'b1;
    reg  [W-1:0]     s_tdata = {W{1'b0}};
    reg              s_tvalid = 1'b0;
    reg              s_tlast = 1'b0;
    wire             s_tready;
    wire [CNT_W-1:0] m_tdata;
    wire [SYM_W-1:0] m_tuser;
    wire             m_tvalid;
    wire             m_tlast;
    reg              m_tready = 1'b0;

    fp_field_histogram #(.FORMAT(FORMAT), .FIELD(FIELD), .CNT_W(CNT_W), .CLEAR(CLEAR)) dut (
        .clk(clk), .rst(rst),
        .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready), .s_tlast(s_tlast),
        .m_tdata(m_tdata), .m_tuser(m_tuser), .m_tvalid(m_tvalid), .m_tready(m_tready),
        .m_tlast(m_tlast)
    );

    always #1 clk = ~clk;

    reg [W+8:0] vec [0:N_SYM-1];
    integer fd;
    integer errors = 0;
    integer cyc = 0;

    initial begin
        $readmemh(IN_FILE, vec);
        fd = $fopen(OUT_FILE, "w");
        repeat (4) @(posedge clk);
        rst <= 1'b0;
    end

    // ------------------------------------------------------------ source
    integer idx = 0;
    integer gap_left = 0;
    wire s_fire = s_tvalid & s_tready & ~rst;
    wire m_fire = m_tvalid & m_tready & ~rst;
    wire [31:0] nidx = s_fire ? idx + 1 : idx;
    wire [W+8:0] nvec = vec[(nidx < N_SYM) ? nidx : 0];

    always @(posedge clk) begin
        if (rst) begin
            s_tvalid <= 1'b0;
        end else begin
            idx <= nidx;
            if (s_fire || !s_tvalid) begin
                if (nidx < N_SYM && (s_fire ? (nvec[W+8:W+1] == 8'd0) : (gap_left == 0))) begin
                    s_tvalid <= 1'b1;
                    s_tdata  <= nvec[W-1:0];
                    s_tlast  <= nvec[W];
                end else begin
                    s_tvalid <= 1'b0;
                    if (s_fire) gap_left <= nvec[W+8:W+1] - 1;
                    else if (gap_left != 0) gap_left <= gap_left - 1;
                end
            end
        end
    end

    // ------------------------------------------------------------ sink
    reg [31:0] lfsr = SEED * 32'd2654435761 + 32'd12345;
    always @(posedge clk) begin
        lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
        m_tready <= (STALL_PCT == 0) ? 1'b1 : ((lfsr[23:8] % 100) >= STALL_PCT);
    end

    // ------------------------------------------------------------ checks
    integer bin_exp = 0;
    integer outs = 0;
    integer frames_out = 0;
    integer in_frame_n = 0;           // transfers so far in the current frame
    reg              prev_stall = 1'b0;
    reg [CNT_W-1:0]  prev_data;
    reg [SYM_W-1:0]  prev_user;
    reg              prev_last;

    task fail;
        input [8*64-1:0] msg;
        begin
            errors = errors + 1;
            if (errors <= 10) $display("ERROR at clock %0d: %0s", cyc, msg);
        end
    endtask

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (!rst) begin
            if (s_tready === 1'bx) fail("s_tready is X");
            if (m_tvalid === 1'bx) fail("m_tvalid is X");

            if (in_frame_n >= 3 && !s_tready) fail("s_tready dropped inside a frame");
            if (s_fire) in_frame_n <= s_tlast ? 0 : in_frame_n + 1;

            if (prev_stall) begin
                if (!m_tvalid) fail("m_tvalid dropped without a transfer");
                if (m_tdata !== prev_data || m_tuser !== prev_user || m_tlast !== prev_last)
                    fail("output changed while stalled");
            end
            prev_stall <= m_tvalid & ~m_tready;
            prev_data  <= m_tdata;
            prev_user  <= m_tuser;
            prev_last  <= m_tlast;

            if (m_fire) begin
                if (^{m_tdata, m_tuser, m_tlast} === 1'bx) fail("X on the output while valid");
                if (m_tuser !== bin_exp[SYM_W-1:0]) fail("bins out of order");
                if (m_tlast !== (bin_exp == DEPTH - 1)) fail("m_tlast in the wrong place");
                $fdisplay(fd, "%h %h %b", m_tuser, m_tdata, m_tlast);
                outs <= outs + 1;
                if (bin_exp == DEPTH - 1) begin
                    bin_exp    <= 0;
                    frames_out <= frames_out + 1;
                end else
                    bin_exp <= bin_exp + 1;
            end
        end
    end

    // ------------------------------------------------------------ end of test
    integer idle = 0;
    integer quiet = 0;
    always @(posedge clk) begin
        if (!rst && idx >= N_SYM && frames_out >= N_FRAMES) idle <= idle + 1;
        if (idle == 16) begin
            if (outs != N_FRAMES * DEPTH) fail("wrong number of output transfers");
            if (m_tvalid) fail("output still valid after the last frame");
            $fclose(fd);
            if (errors == 0) $display("PASS words=%0d frames=%0d clocks=%0d", N_SYM, frames_out, cyc);
            else             $display("FAIL errors=%0d", errors);
            $finish;
        end
        // Watchdog: no transfer on either side for a long time.
        if (rst || s_fire || m_fire) quiet <= 0;
        else                         quiet <= quiet + 1;
        if (quiet > 2 * DEPTH + 4000) begin
            $display("FAIL timeout at clock %0d: %0d of %0d words, %0d of %0d frames out",
                     cyc, idx, N_SYM, frames_out, N_FRAMES);
            $fclose(fd);
            $finish;
        end
    end
endmodule
