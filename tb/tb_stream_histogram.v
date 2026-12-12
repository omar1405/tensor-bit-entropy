// -----------------------------------------------------------------------------
// tb_stream_histogram: self-checking testbench for stream_histogram.
//
// Plays the symbols of IN_FILE into the DUT and writes every output transfer
// to OUT_FILE, which scripts/run_tests.py compares with the Python model.
//
// IN_FILE has one hex word per symbol: {gap[7:0], last, symbol[SYM_W-1:0]}.
// `gap` is the number of idle clocks before the symbol is presented.
// OUT_FILE gets one line per output transfer: "<bin> <count> <last>" in hex.
//
// Checked here, on every clock:
//   - no X on s_tready and m_tvalid, no X on the output data while valid;
//   - the output holds its value while m_tvalid is high and m_tready is low;
//   - bins come out in order, with m_tlast on the last bin only;
//   - one symbol per clock: once a frame has started, s_tready stays high
//     until the s_tlast transfer;
//   - with STALL_PCT = 0: bin 0 transfers 8 clocks after the s_tlast transfer
//     and s_tready is low for exactly 2^SYM_W + 6 clocks; with stalls it is
//     low for at least that long;
//   - s_tready rises 2^SYM_W + 3 clocks after reset is released.
//
// RST_AFTER > 0 pulses reset after that many symbol transfers, to check that
// a reset in the middle of a frame discards the partial histogram.
// -----------------------------------------------------------------------------
`timescale 1ns/1ps

module tb_stream_histogram;
    parameter integer SYM_W     = 8;
    parameter integer CNT_W     = 32;
    parameter integer CLEAR     = 1;
    parameter integer N_SYM     = 16;        // symbols in IN_FILE
    parameter integer N_FRAMES  = 1;         // frames (s_tlast flags) in IN_FILE
    parameter integer STALL_PCT = 0;         // percent of clocks with m_tready low
    parameter integer SEED      = 1;
    parameter integer RST_AFTER = 0;
    parameter integer TRACE     = 0;         // 1: write one line per clock to TRACE_FILE
    parameter IN_FILE   = "in.hex";
    parameter OUT_FILE  = "out.hex";
    parameter TRACE_FILE = "trace.txt";

    localparam integer DEPTH = 1 << SYM_W;

    reg              clk = 1'b0;
    reg              rst = 1'b1;
    reg  [SYM_W-1:0] s_tdata = {SYM_W{1'b0}};
    reg              s_tvalid = 1'b0;
    reg              s_tlast = 1'b0;
    wire             s_tready;
    wire [CNT_W-1:0] m_tdata;
    wire [SYM_W-1:0] m_tuser;
    wire             m_tvalid;
    wire             m_tlast;
    reg              m_tready = 1'b0;

    stream_histogram #(.SYM_W(SYM_W), .CNT_W(CNT_W), .CLEAR(CLEAR)) dut (
        .clk(clk), .rst(rst),
        .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready), .s_tlast(s_tlast),
        .m_tdata(m_tdata), .m_tuser(m_tuser), .m_tvalid(m_tvalid), .m_tready(m_tready),
        .m_tlast(m_tlast)
    );

    always #1 clk = ~clk;

    reg [SYM_W+8:0] vec [0:N_SYM-1];
    integer fd, tfd;
    integer errors = 0;
    integer cyc = 0;

    initial begin
        $readmemh(IN_FILE, vec);
        fd = $fopen(OUT_FILE, "w");
        if (TRACE != 0) tfd = $fopen(TRACE_FILE, "w");
    end

    // ------------------------------------------------------------ reset
    integer xfers = 0;
    integer rst_cnt = 4;
    wire s_fire = s_tvalid & s_tready & ~rst;
    wire m_fire = m_tvalid & m_tready & ~rst;

    always @(posedge clk) begin
        if (rst_cnt != 0) begin
            rst_cnt <= rst_cnt - 1;
            if (rst_cnt == 1) rst <= 1'b0;
        end else if (RST_AFTER != 0 && s_fire && xfers + 1 == RST_AFTER) begin
            rst     <= 1'b1;
            rst_cnt <= 3;
        end
        if (s_fire) xfers <= xfers + 1;
    end

    // ------------------------------------------------------------ source
    integer idx = 0;                  // next symbol to transfer
    integer gap_left = 0;
    wire [31:0] nidx = s_fire ? idx + 1 : idx;
    wire [SYM_W+8:0] nvec = vec[(nidx < N_SYM) ? nidx : 0];

    always @(posedge clk) begin
        if (rst) begin
            s_tvalid <= 1'b0;
            gap_left <= 0;
        end else begin
            idx <= nidx;
            if (s_fire || !s_tvalid) begin
                if (nidx < N_SYM && (s_fire ? (nvec[SYM_W+8:SYM_W+1] == 8'd0) : (gap_left == 0))) begin
                    s_tvalid <= 1'b1;
                    s_tdata  <= nvec[SYM_W-1:0];
                    s_tlast  <= nvec[SYM_W];
                end else begin
                    s_tvalid <= 1'b0;
                    if (s_fire) gap_left <= nvec[SYM_W+8:SYM_W+1] - 1;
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
    reg              in_frame = 1'b0;
    reg              prev_stall = 1'b0;
    reg [CNT_W-1:0]  prev_data;
    reg [SYM_W-1:0]  prev_user;
    reg              prev_last;
    integer t_last = 0;
    reg     wait_first = 1'b0;
    reg     wait_ready = 1'b0;
    integer low_cnt = 0;
    integer init_cnt = 0;
    reg     init_done = 1'b0;

    task fail;
        input [8*64-1:0] msg;
        begin
            errors = errors + 1;
            if (errors <= 10) $display("ERROR at clock %0d: %0s", cyc, msg);
        end
    endtask

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (rst) begin
            in_frame   <= 1'b0;
            prev_stall <= 1'b0;
            wait_first <= 1'b0;
            wait_ready <= 1'b0;
            init_done  <= 1'b0;
            init_cnt   <= 0;
            bin_exp    <= 0;
        end else begin
            if (s_tready === 1'bx) fail("s_tready is X");
            if (m_tvalid === 1'bx) fail("m_tvalid is X");

            // reset recovery time
            if (!init_done) begin
                if (s_tready) begin
                    init_done <= 1'b1;
                    if (init_cnt != DEPTH + 3) fail("s_tready did not rise 2^SYM_W + 3 clocks after reset");
                end else
                    init_cnt <= init_cnt + 1;
            end

            // one symbol per clock inside a frame
            if (in_frame && !s_tready) fail("s_tready dropped inside a frame");
            if (s_fire) in_frame <= ~s_tlast;

            // readout timing
            if (wait_ready) begin
                if (s_tready) begin
                    wait_ready <= 1'b0;
                    if (STALL_PCT == 0 && low_cnt != DEPTH + 6) fail("s_tready was not low for 2^SYM_W + 6 clocks");
                    if (low_cnt < DEPTH + 6) fail("s_tready rose before the readout sweep ended");
                end else
                    low_cnt <= low_cnt + 1;
            end
            if (s_fire && s_tlast) begin
                t_last     <= cyc;
                wait_first <= 1'b1;
                wait_ready <= 1'b1;
                low_cnt    <= 0;
            end

            // output protocol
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
                if (wait_first && bin_exp == 0) begin
                    wait_first <= 1'b0;
                    if (STALL_PCT == 0 && cyc - t_last != 8) fail("bin 0 did not transfer 8 clocks after s_tlast");
                end
                $fdisplay(fd, "%h %h %b", m_tuser, m_tdata, m_tlast);
                outs <= outs + 1;
                if (bin_exp == DEPTH - 1) begin
                    bin_exp    <= 0;
                    frames_out <= frames_out + 1;
                end else
                    bin_exp <= bin_exp + 1;
            end
        end

        if (TRACE != 0)
            $fdisplay(tfd, "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d", cyc, rst, s_fire, s_tdata,
                      s_tready, dut.we4, dut.a4, dut.d4, dut.hit1_3, dut.fwd_3, m_fire, m_tuser);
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
            if (TRACE != 0) $fclose(tfd);
            if (errors == 0) $display("PASS symbols=%0d frames=%0d clocks=%0d", xfers, frames_out, cyc);
            else             $display("FAIL errors=%0d", errors);
            $finish;
        end
        // Watchdog: no transfer on either side for a long time.
        if (rst || s_fire || m_fire) quiet <= 0;
        else                         quiet <= quiet + 1;
        if (quiet > 2 * DEPTH + 4000) begin
            $display("FAIL timeout at clock %0d: %0d of %0d symbols, %0d of %0d frames out",
                     cyc, idx, N_SYM, frames_out, N_FRAMES);
            $fclose(fd);
            $finish;
        end
    end
endmodule
