"""SCR-CNCB v1 (Idea Creator's range_iter/r22_scr_command_neutral_bias_20261230.md), ROVER=visual_scr_cncb.

SCR v1 with the turn command removed from the status MLP (command-neutral ds, kap, ramp, off) and added back only as a
bounded, scene-independent command curvature bias b(command, vx) on kap.

Memory-free mirror-tied visual planner: unchanged frozen B2 v6.3 DINOv2 ViT-S/14 trunk (full 9x36 token grid) +
plan split into a sustained curve (kap, ramp) and a bounded heading correction off (one pass, no refinement). Trained on public OpenScene trainval (8 smallest camera shards, human labels only, no teacher / no
distillation, train_zoom = input_zoom = 1.00, mask_accel True).
The checkpoint head_CNCBv1.pt (format visual_scr_cncb-v1, arm CNCBv1, symmetric true) holds the head state_dict AND the
full frozen trunk_state_dict, placed at cache/weights/visual_scr_cncb/head.pt (or the path / filename in VISUAL_SCR_CNCB_HEAD).
Stateless: inherits Adapter.reset() no-op.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT
import provenance as H
import visual_b2_model as B2
import visual_scr_cncb_model as SCR
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

HEAD_FORMAT = SCR.HEAD_FORMAT
ARM = SCR.ARM
INPUT_ZOOM = SCR.INPUT_ZOOM
TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"


class VisualScrCncbAdapter(Adapter):
    def head_path(self) -> Path:
        return self.cache / "weights" / "visual_scr_cncb" / os.environ.get("VISUAL_SCR_CNCB_HEAD", "head.pt")

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained SCR-CNCB v1 checkpoint (head_CNCBv1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_SCR_CNCB_HEAD. No model is substituted."
            )
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys

            pins = self.cache / "pip_constraints_visual_scr_cncb.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        fmt = ck.get("format")
        if fmt != HEAD_FORMAT:
            raise RuntimeError(f"{self.head_path()}: format {fmt!r}, expected {HEAD_FORMAT}")
        if ck.get("arm") != ARM:
            raise RuntimeError(f"{self.head_path()}: arm {ck.get('arm')!r}, expected {ARM}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{self.head_path()}: symmetric {ck.get('symmetric')!r}, SCR-CNCB v1 is always mirror-tied")
        if "trunk_state_dict" not in ck:
            raise RuntimeError(f"{self.head_path()}: no trunk_state_dict (SCR-CNCB v1 carries its frozen v6.3 trunk)")
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("the SCR-CNCB v1 trunk was initialised from different public weights than the pinned DINOv2 revision")
        if "input_zoom" not in ck:
            raise RuntimeError(f"{self.head_path()}: {HEAD_FORMAT} checkpoint has no input_zoom")
        self.input_zoom = float(ck["input_zoom"])
        if abs(self.input_zoom - INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{self.head_path()}: input_zoom {self.input_zoom}, {HEAD_FORMAT} expects {INPUT_ZOOM}")
        head = SCR.CNCBHead()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = B2.TrainableTrunk(None, k=0)
        trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
        self.mask_accel = bool(ck.get("mask_accel", True))
        self.model = SCR.VisualScrCncb(trunk, head, mask_accel=self.mask_accel).eval().to(self.device)
        if self.device == "cuda":
            self.model.trunk.half()
        self.prepare_preprocess()
        self.info = {
            "head": self.head_path().name,
            "head_sha256": H.sha256_file(self.head_path()),
            "format": HEAD_FORMAT,
            "arm": ck["arm"],
            "symmetric": True,
            "trunk": TRUNK_MODEL_ID,
            "trunk_revision": TRUNK_REVISION,
            "trunk_init_sha256": TRUNK_SHA256,
            "trunk_unfrozen_in_training": tmeta.get("unfrozen", ""),
            "trunk_source": "trunk_state_dict inside the checkpoint (frozen v6.3 trunk)",
            "weights_sha256": H.sha256_file(self.head_path()),
            "device": self.device,
            "dtype": "fp16 trunk + fp32 head" if self.device == "cuda" else "fp32",
            "memory": "none",
            "input_zoom": self.input_zoom,
            "mask_accel": self.mask_accel,
            "d_model": SCR.D_MODEL,
            "k_scale": SCR.K_SCALE,
            "off_max_rad": SCR.OFF_MAX,
            "bias_max_rad_per_m": SCR.BIAS_MAX,
        }

    def prepare_preprocess(self) -> None:
        self.prep_ready = True

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        f = frames[-1]
        stitch = np.concatenate([f["cam_l0"], f["cam_f0"], f["cam_r0"]], axis=1)
        if stitch.shape != (LTF.CAM_H, LTF.CAM_W, 3):
            raise RuntimeError(f"visual_scr_cncb stitch {stitch.shape}, expected {(LTF.CAM_H, LTF.CAM_W, 3)}")
        stitch = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device)
        x = MT.stitch_to_trunk_input(st)
        if self.device == "cuda":
            x = x.half()
        plan = self.model(x, inputs["status"].to(self.device)).float().cpu()
        extra = {"mirror_tied": True, "visual_scr_cncb": {"memory": "none", "format": HEAD_FORMAT}}
        if os.environ.get("VISUAL_SCR_CNCB_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(inputs["status"].to(self.device))).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_scr_cncb plan {tuple(plan.shape)} or non-finite")
        return plan, extra

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2).astype(np.uint8)
        frames = [{"cam_l0": grad[:, :272], "cam_f0": grad[:, 272:752], "cam_r0": grad[:, 752:]}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        self.reset()
        plan, extra, _rec = self.step(frames, ego)
        return {
            "command": legacy_single_command(plan.trajectory),
            "state": "loaded",
            **self.info,
            "input": "gradient stitch, straight command, zero speed",
            "poses": int(plan.trajectory.shape[1]),
            "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()],
            **extra,
        }


class VisualCncb63Adapter(VisualScrCncbAdapter):
    """r27 CNCB head on the frozen v6.3 trunk, clean-only curve loss. Accepts only visual_cncb63-v1 / CNCB63v1 heads."""

    def head_path(self) -> Path:
        env = os.environ.get("VISUAL_CNCB63_HEAD", "head.pt").strip() or "head.pt"
        p = Path(env)
        if p.is_absolute():
            return p
        return self.cache / "weights" / "visual_cncb63" / env

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained CNCB63 v1 checkpoint (head_CNCB63v1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_CNCB63_HEAD. No model is substituted."
            )
        import importlib.util
        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys
            pins = self.cache / "pip_constraints_visual_cncb63.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        global HEAD_FORMAT, ARM
        old = (HEAD_FORMAT, ARM)
        HEAD_FORMAT, ARM = "visual_cncb63-v1", "CNCB63v1"
        try:
            super().load()
        finally:
            HEAD_FORMAT, ARM = old


class VisualCncb63snAdapter(VisualCncb63Adapter):
    """r28b CNCB63-SN: CNCB63 v1 with speed-neutral visual curvature (curve-branch vx = frozen public train-split median).
    Accepts only visual_cncb63sn-v1 / CNCB63SNv1 heads that carry curve_vx_constant."""

    def head_path(self) -> Path:
        env = os.environ.get("VISUAL_CNCB63SN_HEAD", "head.pt").strip() or "head.pt"
        p = Path(env)
        if p.is_absolute():
            return p
        return self.cache / "weights" / "visual_cncb63sn" / env

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained CNCB63-SN v1 checkpoint (head_CNCB63SNv1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_CNCB63SN_HEAD. No model is substituted."
            )
        import importlib.util
        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys
            pins = self.cache / "pip_constraints_visual_cncb63sn.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        import visual_cncb63sn_model as SN

        global HEAD_FORMAT, ARM
        old = (HEAD_FORMAT, ARM)
        HEAD_FORMAT, ARM = SN.HEAD_FORMAT, SN.ARM
        try:
            VisualScrCncbAdapter.load(self)
        finally:
            HEAD_FORMAT, ARM = old
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        v = ck.get("curve_vx_constant")
        if v is None or ck.get("curve_vx_frozen_before_epoch_1") is not True:
            raise RuntimeError(f"{self.head_path()}: CNCB63-SN head has no frozen curve_vx_constant")
        head = SN.CNCB63SNHead()
        head.load_state_dict(ck["state_dict"], strict=True)
        head.freeze_curve_vx(float(v))
        self.model.head = head.to(self.device).eval()
        self.curve_vx_constant = float(v)
        self.info["curve_vx_constant"] = float(v)
        self.info["curve_vx_source"] = ck.get("curve_vx_source")
        self.info["speed_neutral_curve"] = True


class VisualCncb63hetAdapter(VisualCncb63snAdapter):
    """r29b CNCB63-HET v1: K=4 heteroscedastic speed-neutral curve ensemble with public-prior shrinkage.
    Accepts only visual_cncb63het-v1 / CNCB63HETv1 heads that carry frozen curve_vx_constant and s2_prior."""

    def head_path(self) -> Path:
        env = os.environ.get("VISUAL_CNCB63HET_HEAD", "head.pt").strip() or "head.pt"
        p = Path(env)
        if p.is_absolute():
            return p
        return self.cache / "weights" / "visual_cncb63het" / env

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained CNCB63-HET v1 checkpoint (head_CNCB63HETv1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_CNCB63HET_HEAD. No model is substituted."
            )
        import importlib.util
        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys
            pins = self.cache / "pip_constraints_visual_cncb63het.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        import visual_cncb63het_model as HET

        global HEAD_FORMAT, ARM
        old = (HEAD_FORMAT, ARM)
        HEAD_FORMAT, ARM = HET.HEAD_FORMAT, HET.ARM
        old_head_cls = SCR.CNCBHead
        SCR.CNCBHead = lambda: HET.CNCB63HetEnsemble()  # parent load builds the head; swap in the K=4 ensemble
        try:
            VisualScrCncbAdapter.load(self)
        finally:
            SCR.CNCBHead = old_head_cls
            HEAD_FORMAT, ARM = old
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        v = ck.get("curve_vx_constant")
        s2 = ck.get("s2_prior")
        if v is None or ck.get("curve_vx_frozen_before_epoch_1") is not True:
            raise RuntimeError(f"{self.head_path()}: CNCB63-HET head has no frozen curve_vx_constant")
        if s2 is None or ck.get("s2_prior_frozen_before_epoch_1") is not True:
            raise RuntimeError(f"{self.head_path()}: CNCB63-HET head has no frozen s2_prior")
        head = HET.CNCB63HetEnsemble(k_members=int(ck.get("k_members", HET.K_MEMBERS)))
        head.load_state_dict(ck["state_dict"], strict=True)
        head.freeze_curve_vx(float(v))
        head.freeze_s2_prior(float(s2))
        self.model.head = head.to(self.device).eval()
        self.curve_vx_constant = float(v)
        self.s2_prior = float(s2)
        self.info["curve_vx_constant"] = float(v)
        self.info["curve_vx_source"] = ck.get("curve_vx_source")
        self.info["s2_prior"] = float(s2)
        self.info["s2_prior_source"] = ck.get("s2_prior_source")
        self.info["k_members"] = int(head.k_members)
        self.info["speed_neutral_curve"] = True
        self.info["het_ensemble"] = True


class VisualCncb63hetcalAdapter(VisualCncb63hetAdapter):
    """r30 CNCB63-HET-CAL v1: r29b ensemble with frozen public-held NLL temperature tau_cal on s2_ale.
    Accepts only visual_cncb63hetcal-v1 / CNCB63HETCALv1 heads that carry frozen curve_vx_constant, s2_prior and tau_cal."""

    def head_path(self) -> Path:
        env = os.environ.get("VISUAL_CNCB63HETCAL_HEAD", "head.pt").strip() or "head.pt"
        p = Path(env)
        if p.is_absolute():
            return p
        return self.cache / "weights" / "visual_cncb63hetcal" / env

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the calibrated CNCB63-HET-CAL v1 checkpoint (head_CNCB63HETCALv1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_CNCB63HETCAL_HEAD. No model is substituted."
            )
        import importlib.util
        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys
            pins = self.cache / "pip_constraints_visual_cncb63hetcal.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        import visual_cncb63het_model as HET
        import visual_cncb63hetcal_model as CAL

        global HEAD_FORMAT, ARM
        old = (HEAD_FORMAT, ARM)
        HEAD_FORMAT, ARM = CAL.HEAD_FORMAT, CAL.ARM
        old_head_cls = SCR.CNCBHead
        SCR.CNCBHead = lambda: CAL.CNCB63HetCalEnsemble()  # parent load builds the head; swap in the calibrated ensemble
        try:
            VisualScrCncbAdapter.load(self)
        finally:
            SCR.CNCBHead = old_head_cls
            HEAD_FORMAT, ARM = old
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        v = ck.get("curve_vx_constant")
        s2 = ck.get("s2_prior")
        tau = ck.get("tau_cal")
        if v is None or ck.get("curve_vx_frozen_before_epoch_1") is not True:
            raise RuntimeError(f"{self.head_path()}: CNCB63-HET-CAL head has no frozen curve_vx_constant")
        if s2 is None or ck.get("s2_prior_frozen_before_epoch_1") is not True:
            raise RuntimeError(f"{self.head_path()}: CNCB63-HET-CAL head has no frozen s2_prior")
        if tau is None or ck.get("tau_cal_frozen") is not True:
            raise RuntimeError(f"{self.head_path()}: CNCB63-HET-CAL head has no frozen tau_cal")
        if ck.get("tau_cal_set_from_mars_or_sim") is not False:
            raise RuntimeError(f"{self.head_path()}: CNCB63-HET-CAL head does not record tau_cal_set_from_mars_or_sim=false")
        head = CAL.CNCB63HetCalEnsemble(k_members=int(ck.get("k_members", HET.K_MEMBERS)))
        head.load_state_dict(ck["state_dict"], strict=True)
        head.freeze_curve_vx(float(v))
        head.freeze_s2_prior(float(s2))
        head.freeze_tau_cal(float(tau))
        self.model.head = head.to(self.device).eval()
        self.curve_vx_constant = float(v)
        self.s2_prior = float(s2)
        self.tau_cal = float(tau)
        self.info["curve_vx_constant"] = float(v)
        self.info["curve_vx_source"] = ck.get("curve_vx_source")
        self.info["s2_prior"] = float(s2)
        self.info["s2_prior_source"] = ck.get("s2_prior_source")
        self.info["tau_cal"] = float(tau)
        self.info["tau_cal_source"] = ck.get("tau_cal_source")
        self.info["tau_cal_set_from_mars_or_sim"] = ck.get("tau_cal_set_from_mars_or_sim")
        self.info["k_members"] = int(head.k_members)
        self.info["speed_neutral_curve"] = True
        self.info["het_ensemble"] = True
        self.info["het_calibrated"] = True


class VisualCncb63kinAdapter(VisualScrCncbAdapter):
    """r31 CNCB63-KIN v1: command-neutral time-step kinematic head (ds_t, dpsi_vis_t + dpsi_bias_t) on the frozen
    B2 v6.3 DINOv2 trunk, integrated with B2.unicycle_integrate, no shrinkage (w=1), FP32 only.
    Accepts only visual_cncb63kin-v1 / CNCB63KINv1 heads with train_zoom=input_zoom=1.00 and shrinkage=False."""

    def head_path(self) -> Path:
        env = os.environ.get("VISUAL_CNCB63KIN_HEAD", "head.pt").strip() or "head.pt"
        p = Path(env)
        if p.is_absolute():
            return p
        return self.cache / "weights" / "visual_cncb63kin" / env

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained CNCB63-KIN v1 checkpoint (head_CNCB63KINv1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_CNCB63KIN_HEAD. No model is substituted."
            )
        import importlib.util
        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys
            pins = self.cache / "pip_constraints_visual_cncb63kin.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        import visual_cncb63kin_model as KIN

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        fmt = ck.get("format")
        if fmt != KIN.HEAD_FORMAT:
            raise RuntimeError(f"{self.head_path()}: format {fmt!r}, expected {KIN.HEAD_FORMAT}")
        if ck.get("arm") != KIN.ARM:
            raise RuntimeError(f"{self.head_path()}: arm {ck.get('arm')!r}, expected {KIN.ARM}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{self.head_path()}: symmetric {ck.get('symmetric')!r}, CNCB63-KIN v1 is always mirror-tied")
        if "trunk_state_dict" not in ck:
            raise RuntimeError(f"{self.head_path()}: no trunk_state_dict (CNCB63-KIN v1 carries its frozen v6.3 trunk)")
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("the CNCB63-KIN v1 trunk was initialised from different public weights than the pinned DINOv2 revision")
        if "input_zoom" not in ck or abs(float(ck["input_zoom"]) - KIN.INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{self.head_path()}: input_zoom {ck.get('input_zoom')!r}, expected {KIN.INPUT_ZOOM}")
        if "train_zoom" not in ck or abs(float(ck["train_zoom"]) - KIN.TRAIN_ZOOM) > 1e-9:
            raise RuntimeError(f"{self.head_path()}: train_zoom {ck.get('train_zoom')!r}, expected {KIN.TRAIN_ZOOM}")
        if ck.get("shrinkage") is not False:
            raise RuntimeError(f"{self.head_path()}: shrinkage {ck.get('shrinkage')!r}, expected False")
        if ck.get("distillation") is not False or ck.get("teacher") is not None:
            raise RuntimeError(f"{self.head_path()}: distillation/teacher not allowed in CNCB63-KIN v1")
        self.input_zoom = float(ck["input_zoom"])
        self.train_zoom = float(ck["train_zoom"])
        self.mask_accel = bool(ck.get("mask_accel", True))
        if not self.mask_accel:
            raise RuntimeError(f"{self.head_path()}: mask_accel must be True")
        head = KIN.CNCB63KinHead()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = B2.TrainableTrunk(None, k=0)
        trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
        self.model = KIN.VisualCncb63Kin(trunk, head, mask_accel=self.mask_accel).eval().to(self.device)
        # Strictly FP32 on both CPU and CUDA
        self.model.float()
        self.prepare_preprocess()
        self.info = {
            "head": self.head_path().name,
            "head_sha256": H.sha256_file(self.head_path()),
            "format": KIN.HEAD_FORMAT,
            "arm": KIN.ARM,
            "symmetric": True,
            "trunk": TRUNK_MODEL_ID,
            "trunk_revision": TRUNK_REVISION,
            "trunk_init_sha256": TRUNK_SHA256,
            "trunk_unfrozen_in_training": tmeta.get("unfrozen", ""),
            "trunk_source": "trunk_state_dict inside the checkpoint (frozen v6.3 trunk)",
            "weights_sha256": H.sha256_file(self.head_path()),
            "device": self.device,
            "dtype": "fp32",
            "memory": "none",
            "train_zoom": self.train_zoom,
            "input_zoom": self.input_zoom,
            "mask_accel": self.mask_accel,
            "shrinkage": False,
            "d_model": KIN.D_MODEL,
            "bias_step_max_rad": KIN.BIAS_STEP_MAX,
            "n_head_params": sum(p.numel() for p in head.parameters()),
            "torch_version": ck.get("torch_version"),
        }

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        import visual_cncb63kin_model as KIN

        st = inputs["stitch"].to(self.device, dtype=torch.float32)
        x = MT.stitch_to_trunk_input(st).float()
        u = inputs["status"].to(self.device, dtype=torch.float32)
        plan = self.model(x, u).float().cpu()
        extra = {"mirror_tied": True, "visual_cncb63kin": {"memory": "none", "format": KIN.HEAD_FORMAT}}
        if os.environ.get("VISUAL_SCR_CNCB_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_cncb63kin plan {tuple(plan.shape)} or non-finite")
        return plan, extra
