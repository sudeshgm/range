"""Gate 0 CPU invariants and unit tests for r40 BEV-KIN-REC v1 (Branch A)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MARS_THREE = HERE.parent
if str(MARS_THREE) not in sys.path:
    sys.path.insert(0, str(MARS_THREE))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_gates_r40 as EV
import mirror_tied_model as MT
import train_r40_bevkinrec as TR
import visual_b2_model as B2
import visual_r40bevkinrec_model as R40
import registry
import warp_mask_r40 as WM
from adapters.visual_r40bevkinrec import VisualR40BevKinRecAdapter


class DummyPatchModel(torch.nn.Module):
    """Lightweight mirror-equivariant dummy trunk producing (B, 384, 18, 72) patch grids for CPU tests."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv2d(3, 384, kernel_size=14, stride=14, bias=False)
        with torch.no_grad():
            w = torch.randn(384, 3, 14, 7) * 0.02
            self.proj.weight.copy_(torch.cat([w, w.flip(-1)], dim=-1))

    def patch_grid(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 256, 1024) -> resize to (252, 1008) -> (B, 384, 18, 72)
        xr = torch.nn.functional.interpolate(x, size=(252, 1008), mode="bilinear", align_corners=False)
        return self.proj(xr)


class DummyR40(R40.VisualR40BevKinRec):
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk.patch_grid(x)


def run_all_checks() -> dict:
    results = {}
    torch.manual_seed(40)
    trunk = DummyPatchModel()
    for p in trunk.parameters():
        p.requires_grad_(False)
    head = R40.R40BevKinRecHead()
    model = DummyR40(trunk, head, mask_accel=True).float().eval()

    # 1. Exact fp32 mirror oddness
    x = torch.rand(2, 3, 256, 1024)
    u = torch.tensor([
        [0.0, 1.0, 0.0, 0.0, 6.0, 0.2, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 4.5, -0.3, 0.0, 0.0],
    ], dtype=torch.float32)
    vm = WM.symmetric_warp_mask(math.radians(5.0), 2.0)[1].repeat(2, 1, 1, 1)
    with torch.no_grad():
        p = model(x, u, bev_valid_mask=vm)
        pf = model(x.flip(-1), MT.mirror_status(u), bev_valid_mask=vm.flip(-1))
        dx = float((pf[:, :, 0] - p[:, :, 0]).abs().max().item())
        dy = float((pf[:, :, 1] + p[:, :, 1]).abs().max().item())
        dpsi = float((pf[:, :, 2] + p[:, :, 2]).abs().max().item())
    results["mirror_oddness"] = {
        "max_dx": dx, "max_dy": dy, "max_dpsi": dpsi,
        "pass": bool(max(dx, dy, dpsi) <= 1e-6),
    }

    # 2. cmd_bias == 0.0 under symmetric image + symmetric left/right cmd
    x_sym = torch.cat([x[:, :, :, :512], x[:, :, :, :512].flip(-1)], dim=-1)
    u_l = torch.tensor([[1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    u_r = torch.tensor([[0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        pl = model(x_sym[:1], u_l)
        pr = model(x_sym[:1], u_r)
        cmd_bias = float((pl[:, :, 1] + pr[:, :, 1]).abs().max().item())
    results["cmd_bias"] = {"max_abs_sum": cmd_bias, "pass": bool(cmd_bias <= 1e-6)}

    # 3. mask_accel == True
    results["mask_accel"] = {"value": bool(VisualR40BevKinRecAdapter.mask_accel), "pass": bool(VisualR40BevKinRecAdapter.mask_accel)}

    # 4. Zero scene constants / zero references to forbidden scene names
    forbidden = re.compile(r"\b(hellas|underwood|off_road_s|g4_net_restore|mars_gate)\b", re.IGNORECASE)
    files_to_scan = [
        MARS_THREE / "visual_r40bevkinrec_model.py",
        MARS_THREE / "adapters" / "visual_r40bevkinrec.py",
        HERE / "warp_mask_r40.py",
        HERE / "eval_gates_r40.py",
        HERE / "train_r40_bevkinrec.py",
    ]
    hits = {}
    for pth in files_to_scan:
        m = forbidden.findall(pth.read_text())
        if m:
            hits[pth.name] = m
    results["no_scene_constants"] = {"hits": hits, "pass": bool(len(hits) == 0)}

    # 5. Symmetric warp mask invariance
    m_pos, bev_pos = WM.symmetric_warp_mask(math.radians(6.0), 2.5)
    m_neg, bev_neg = WM.symmetric_warp_mask(-math.radians(6.0), -2.5)
    stitch_sym_diff = float(max(np.abs(m_pos[c].astype(np.float32) - m_neg[c].astype(np.float32)).max() for c in WM.CAMS))
    bev_sym_diff = float((bev_pos - bev_pos.flip(-1)).abs().max().item())
    bev_sign_diff = float((bev_pos - bev_neg).abs().max().item())
    no_replicate = "BORDER_REPLICATE" not in (HERE / "warp_mask_r40.py").read_text()
    results["symmetric_warp_mask"] = {
        "stitch_sign_diff": stitch_sym_diff,
        "bev_lr_sym_diff": bev_sym_diff,
        "bev_sign_diff": bev_sign_diff,
        "no_border_replicate": no_replicate,
        "pass": bool(stitch_sym_diff == 0.0 and bev_sym_diff == 0.0 and bev_sign_diff == 0.0 and no_replicate),
    }

    # 6. Cubic Hermite recovery boundary conditions
    ds = torch.full((1, 8), 2.0)  # s_total = 16 m, s_rec = 12 m >= L_FLOOR (4.5 m)
    z0 = torch.tensor([0.0])
    z_bias = torch.zeros((1, 8))
    p_zero = R40.integrate_hermite_unicycle(ds, z0, z0, z0, z0, z_bias)
    zero_err = float(p_zero[:, :, 1:].abs().max().item())
    p_lat = R40.integrate_hermite_unicycle(ds, z0, z0, torch.tensor([2.0]), z0, z_bias)
    y_at_trec = float(p_lat[0, 5, 1].item())
    y_at_end = float(p_lat[0, 7, 1].item())
    # Low speed L_FLOOR check: ds = 0.3 m -> s_rec = 1.8 m < 4.5 m -> partial recovery
    ds_slow = torch.full((1, 8), 0.3)
    p_slow = R40.integrate_hermite_unicycle(ds_slow, z0, z0, torch.tensor([2.0]), z0, z_bias)
    y_slow_trec = float(p_slow[0, 5, 1].item())
    results["hermite_layer"] = {
        "zero_err": zero_err,
        "y_at_trec_for_elat2": round(y_at_trec, 5),
        "y_at_end_for_elat2": round(y_at_end, 5),
        "y_slow_trec_with_Lfloor": round(y_slow_trec, 5),
        "pass": bool(zero_err < 1e-6 and y_at_trec < -1.5 and abs(y_at_end - y_at_trec) < 0.05 and -1.2 < y_slow_trec < -0.3),
    }

    # 7. Finite gradients on all trainable head params & zero grad on frozen trunk
    model.train()
    model.trunk.eval()
    with torch.no_grad():
        tok = model.tokens(x)
        tokm = model.tokens(x.flip(-1))
    parts = model.head.parts(tok, tokm, u, mask_accel=True, bev_valid_mask=vm)
    plan = R40.integrate_hermite_unicycle(
        parts["ds"], parts["kap_road"], parts["ramp_road"],
        parts["e_lat"], parts["e_yaw"], parts["dpsi_bias"],
    )
    loss = (
        plan.pow(2).mean()
        + parts["e_lat"].pow(2).mean()
        + parts["e_yaw"].pow(2).mean()
        + parts["kap_road"].pow(2).mean()
        + parts["ramp_road"].pow(2).mean()
        + parts["dpsi_bias"].pow(2).mean()
    )
    loss.backward()
    bad_grads = [n for n, p in model.head.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    trunk_grads = [n for n, p in model.trunk.named_parameters() if p.grad is not None]
    results["gradients"] = {
        "n_head_params": sum(p.numel() for p in model.head.parameters()),
        "bad_head_grads": bad_grads,
        "trunk_grads": trunk_grads,
        "pass": bool(len(bad_grads) == 0 and len(trunk_grads) == 0),
    }

    # 8. B=1 CPU latency (dummy trunk + real head)
    model.eval()
    with torch.no_grad():
        _ = model(x[:1], u[:1], bev_valid_mask=vm[:1])
        t0 = time.perf_counter()
        for _ in range(5):
            _ = model(x[:1], u[:1], bev_valid_mask=vm[:1])
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    results["cpu_latency_b1_ms"] = {"ms": round(dt_ms, 2), "pass": bool(dt_ms < 2000.0)}

    # 9. Real B2 v6.3 trunk + Adapter save/load/preprocess/infer smoke test
    b2_path = Path(os.environ.get("R40_B2_HEAD", "/home/box/gpubot-r39b-underwood-20270102/collected/input/head_B2v6_3.pt"))
    adapter_ok = False
    adapter_note = "skipped (no local B2 head)"
    real_mirror_max = None
    if b2_path.exists():
        ck_b2 = torch.load(b2_path, map_location="cpu", weights_only=True)
        real_trunk = B2.TrainableTrunk(None, k=0)
        real_trunk.load_state_dict(ck_b2["trunk_state_dict"], strict=True)
        real_model = R40.VisualR40BevKinRec(real_trunk, head, mask_accel=True).eval().float()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "head_R40BEVKINREC.pt"
            TR.save_head_checkpoint(real_model, ckpt, {"test": True})
            os.environ["VISUAL_R40BEVKINREC_HEAD"] = str(ckpt)
            ad = VisualR40BevKinRecAdapter(registry.ROVERS['visual_r40bevkinrec'], cache=Path(td))
            ad.setup()
            ad.load()
            frames = [{
                "cam_l0": np.zeros((256, 272, 3), dtype=np.uint8),
                "cam_f0": np.zeros((256, 480, 3), dtype=np.uint8),
                "cam_r0": np.zeros((256, 272, 3), dtype=np.uint8),
            }]
            ego = {"command": [0, 1, 0, 0], "velocity": [5.0, 0.0], "acceleration": [0.0, 0.0]}
            inp = ad.preprocess(frames, ego)
            plan, _extra = ad.forward(inp)
            # Also check exact mirror oddness on the REAL B2 v6.3 DINOv2 trunk!
            with torch.no_grad():
                xr = MT.stitch_to_trunk_input(x[:1]).float()
                p1 = real_model(xr, u[:1])
                p2 = real_model(xr.flip(-1), MT.mirror_status(u[:1]))
                real_mirror_max = float(max(
                    (p2[:, :, 0] - p1[:, :, 0]).abs().max().item(),
                    (p2[:, :, 1] + p1[:, :, 1]).abs().max().item(),
                    (p2[:, :, 2] + p1[:, :, 2]).abs().max().item(),
                ))
            adapter_ok = bool(plan.shape == (1, 8, 3) and torch.isfinite(plan).all() and real_mirror_max <= 1e-6)
            adapter_note = f"plan shape={plan.shape}, finite={torch.isfinite(plan).all()}, real_v63_trunk_mirror_err={real_mirror_max:.2e}"
    results["adapter_smoke"] = {"note": adapter_note, "pass": adapter_ok}

    # 10. Gate 1/2 bootstrap logic unit test
    a = np.linspace(0.55, 0.75, 100)
    pt, lo, hi = EV.bootstrap_ci(a, np.median, n_boot=500, seed=40)
    ov = EV.ci_overlap(0.50, 0.65, 0.60, 0.75)
    no_ov = EV.ci_overlap(0.50, 0.55, 0.60, 0.75)
    results["bootstrap_logic"] = {
        "pt": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "overlap_true": ov, "overlap_false": no_ov,
        "pass": bool(lo < pt < hi and ov and not no_ov),
    }

    results["gate0_pass"] = bool(all(v["pass"] for v in results.values()))
    return results


if __name__ == "__main__":
    res = run_all_checks()
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["gate0_pass"] else 1)
