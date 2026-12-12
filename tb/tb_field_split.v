// -----------------------------------------------------------------------------
// tb_field_split: self-checking testbench for field_split.
//
// Plays the words of IN_FILE into the DUT with the gaps given in the file and
// takes the three output streams with independent random backpressure.
//
// IN_FILE has one hex word per input word: {gap[7:0], last, word[W-1:0]}.
// OUT_FILE gets one line per output transfer: "<S|E|M> <data> <last>".
// scripts/run_tests.py compares the three streams with the Python model.
//
// Checked here, on every clock:
//   - no X on s_tready and the three valids, no X on data while valid;
//   - each output holds its value while its valid is high and its ready low;
//   - with no stalls on any output: s_tready is always high (one word per
//     clock) and all three outputs are valid exactly one clock after each
//     input transfer (latency 1).
// -----------------------------------------------------------------------------
`timescale 1ns/1ps

module tb_field_split;
    parameter integer FORMAT   = 2;
    parameter integer N_SYM    = 16;
    parameter integer STALL_S  = 0;          // percent of clocks with each ready low
    parameter integer STALL_E  = 0;
    parameter integer STALL_M  = 0;
    parameter integer SEED     = 1;
    parameter IN_FILE  = "in.hex";
    parameter OUT_FILE = "out.hex";

    localparam integer W     = (FORMAT == 0) ? 32 : 16;
    localparam integer EXP_W = (FORMAT == 1) ? 5 : 8;
    localparam integer MAN_W = W - 1 - EXP_W;
    localparam integer NO_STALL = (STALL_S == 0) && (STALL_E == 0) && (STALL_M == 0);

    reg              clk = 1'b0;
    reg              rst = 1'b1;
    reg  [W-1:0]     s_tdata = {W{1'b0}};
    reg              s_tvalid = 1'b0;
    reg              s_tlast = 1'b0;
    wire             s_tready;
    wire             sign_d, sign_v, sign_l;
    wire [EXP_W-1:0] exp_d;
    wire             exp_v, exp_l;
    wire [MAN_W-1:0] man_d;
    wire             man_v, man_l;
    reg              sign_r = 1'b0, exp_r = 1'b0, man_r = 1'b0;

    field_split #(.FORMAT(FORMAT)) dut (
        .clk(clk), .rst(rst),
        .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready), .s_tlast(s_tlast),
        .m_sign_tdata(sign_d), .m_sign_tvalid(sign_v), .m_sign_tready(sign_r), .m_sign_tlast(sign_l),
        .m_exp_tdata(exp_d),   .m_exp_tvalid(exp_v),   .m_exp_tready(exp_r),   .m_exp_tlast(exp_l),
        .m_man_tdata(man_d),   .m_man_tvalid(man_v),   .m_man_tready(man_r),   .m_man_tlast(man_l)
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

    // ------------------------------------------------------------ sinks
    reg [31:0] lfsr = SEED * 32'd2654435761 + 32'd12345;
    always @(posedge clk) begin
        lfsr   <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
        sign_r <= (STALL_S == 0) ? 1'b1 : ((lfsr[15:0]  % 100) >= STALL_S);
        exp_r  <= (STALL_E == 0) ? 1'b1 : ((lfsr[23:8]  % 100) >= STALL_E);
        man_r  <= (STALL_M == 0) ? 1'b1 : ((lfsr[31:16] % 100) >= STALL_M);
    end

    // ------------------------------------------------------------ checks
    integer n_s = 0, n_e = 0, n_m = 0;
    reg              ps_stall = 1'b0, pe_stall = 1'b0, pm_stall = 1'b0;
    reg              ps_d, ps_l, pe_l, pm_l;
    reg [EXP_W-1:0]  pe_d;
    reg [MAN_W-1:0]  pm_d;
    reg              prev_fire = 1'b0;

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
            if (^{s_tready, sign_v, exp_v, man_v} === 1'bx) fail("X on a handshake output");

            if (ps_stall && (!sign_v || sign_d !== ps_d || sign_l !== ps_l)) fail("sign output changed while stalled");
            if (pe_stall && (!exp_v  || exp_d  !== pe_d || exp_l  !== pe_l)) fail("exponent output changed while stalled");
            if (pm_stall && (!man_v  || man_d  !== pm_d || man_l  !== pm_l)) fail("mantissa output changed while stalled");
            ps_stall <= sign_v & ~sign_r;  ps_d <= sign_d;  ps_l <= sign_l;
            pe_stall <= exp_v  & ~exp_r;   pe_d <= exp_d;   pe_l <= exp_l;
            pm_stall <= man_v  & ~man_r;   pm_d <= man_d;   pm_l <= man_l;

            if (NO_STALL && cyc > 8) begin
                if (!s_tready) fail("s_tready low with all outputs ready");
                if (sign_v !== prev_fire || exp_v !== prev_fire || man_v !== prev_fire)
                    fail("outputs not valid exactly one clock after the input");
            end
            prev_fire <= s_fire;

            if (sign_v && sign_r) begin
                if (^{sign_d, sign_l} === 1'bx) fail("X on the sign output");
                $fdisplay(fd, "S %h %b", sign_d, sign_l);
                n_s <= n_s + 1;
            end
            if (exp_v && exp_r) begin
                if (^{exp_d, exp_l} === 1'bx) fail("X on the exponent output");
                $fdisplay(fd, "E %h %b", exp_d, exp_l);
                n_e <= n_e + 1;
            end
            if (man_v && man_r) begin
                if (^{man_d, man_l} === 1'bx) fail("X on the mantissa output");
                $fdisplay(fd, "M %h %b", man_d, man_l);
                n_m <= n_m + 1;
            end
        end
    end

    // ------------------------------------------------------------ end of test
    integer idle = 0;
    integer quiet = 0;
    always @(posedge clk) begin
        if (!rst && idx >= N_SYM && n_s >= N_SYM && n_e >= N_SYM && n_m >= N_SYM) idle <= idle + 1;
        if (idle == 8) begin
            if (n_s != N_SYM || n_e != N_SYM || n_m != N_SYM) fail("wrong number of output transfers");
            if (sign_v || exp_v || man_v) fail("an output is still valid at the end");
            $fclose(fd);
            if (errors == 0) $display("PASS words=%0d clocks=%0d", N_SYM, cyc);
            else             $display("FAIL errors=%0d", errors);
            $finish;
        end
        // Watchdog: no transfer on any port for a long time.
        if (rst || s_fire || (sign_v && sign_r) || (exp_v && exp_r) || (man_v && man_r)) quiet <= 0;
        else quiet <= quiet + 1;
        if (quiet > 4000) begin
            $display("FAIL timeout at clock %0d: %0d of %0d words in", cyc, idx, N_SYM);
            $fclose(fd);
            $finish;
        end
    end
endmodule
