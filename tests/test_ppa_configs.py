"""ppa/configs.txt is consistent with ppa/files.txt and the RTL parameters."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import synth_check  # noqa: E402


def test_configs_are_valid():
    configs = synth_check.validate()
    assert 5 <= len(configs) <= 10
    tops = {c[1] for c in configs}
    assert tops == {"stream_histogram", "field_split", "fp_field_histogram"}


def test_module_info_sees_ports_and_parameters():
    info = synth_check.module_info(synth_check.read_files())
    params, ports = info["stream_histogram"]
    assert {"SYM_W", "CNT_W", "CLEAR"} <= params
    assert {"clk", "rst", "s_tdata", "s_tvalid", "s_tready", "s_tlast",
            "m_tdata", "m_tuser", "m_tvalid", "m_tready", "m_tlast"} <= ports
    params, ports = info["fp_field_histogram"]
    assert {"FORMAT", "FIELD", "CNT_W", "CLEAR"} <= params and "clk" in ports
    params, ports = info["field_split"]
    assert params == {"FORMAT"}
    assert {"m_sign_tdata", "m_exp_tdata", "m_man_tdata", "clk"} <= ports
