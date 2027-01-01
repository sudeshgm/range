import importlib.util
from pathlib import Path

RULE = Path(__file__).resolve().parent / "kaggle_b2_v6" / "kernel_v63bevkin_dec_v1" / "launch_rule_v63bevkin_dec_v1.py"
PROBE = Path("/home/box/gpubot-ppr-r36/extracted/eval/probe/full_memzero.json")


def _load():
    spec = importlib.util.spec_from_file_location("launch_rule_v63bevkin_dec_v1", RULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_r36_probe_fails_g4_net_restore():
    mod = _load()
    net = mod.g4_net_restore(PROBE)
    assert net["net_restoring_right_lat_m4"] == 0
    assert net["pass"] is False
    assert net["min_net"] < 0.50
