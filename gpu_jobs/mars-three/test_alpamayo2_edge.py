#!/usr/bin/env python3
"""CPU checks for the Alpamayo 2 Edge adapter (adapters/alpamayo2_edge.py, adapters/nav_text.py), ROVER=alpamayo2_edge.

  python gpu_jobs/mars-three/test_alpamayo2_edge.py
  ALPAMAYO_META_CHECK=1 PYTHONPATH=<transformers 5.17 hydra-core 1.3.2 omegaconf 2.3.0 einops accelerate colorlog scipy> ...
      # + the official Alpamayo2Edge built on the meta device (no weights) has exactly the 907 tensors, with the same shapes,
      #   that the two safetensors headers on Hugging Face list (read with HTTP range requests, a few KB); needs the small
      #   non-weight files of nvidia/Alpamayo2-Edge in $ALPAMAYO_EDGE_FILES (config, tokenizer, chat template; 18 MB)

Always: registry entry (6 cameras, 64 x 0.1 s plan, sub_hz 10, two sha256-pinned safetensors), the navigation strings are
exactly "Turn left" / "Go straight" / "Turn right" per command with no digit or route text and do not change while the
command is unchanged, the 22-frame schedule and the 10 Hz buffer pick the right frames, the ego history is 20 poses ending in
the identity, and (with cache/alpamayo2-edge) the official validate_sample accepts the sample and the official prompt builder
puts "Navigation input is: <exact string>" in the prompt with the relative time labels of the official loader.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry  # noqa: E402
import adapters.alpamayo2_edge as E  # noqa: E402
import adapters.nav_text as NT  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "alpamayo2-edge"


def test_registry_entry():
    s = registry.get("alpamayo2_edge")
    assert s.repo_sha == "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e" and s.sub_hz == 10 and not s.lidar and not s.route_target
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (64, 0.1, "xyh")
    assert [c.name for c in s.cams] == [n for _, n in E.CAMERAS]
    assert [c.fov_deg for c in s.cams] == [120.0, 120.0, 120.0, 70.0, 70.0, 30.0]
    assert all((c.width, c.height) == (640, 360) for c in s.cams)
    w = s.weights[0]
    assert w.repo == "nvidia/Alpamayo2-Edge" and dict(w.known_sha256)["00000.safetensors"].startswith("d13c1a42")
    assert set(E.SAFETENSORS) <= set(dict(w.known_sha256))


def test_nav_text_strings():
    expect = {(1, 0, 0, 0): "Turn left", (0, 1, 0, 0): "Go straight", (0, 0, 1, 0): "Turn right", (0, 0, 0, 1): "Go straight",
              (0, 0, 0, 0): "Go straight"}
    for cmd, text in expect.items():
        got, idx = NT.nav_text_for(list(cmd))
        assert got == text, (cmd, got)
        assert not re.search(r"\d|\bin\b|\bm\b|metre|meter|km", got), got  # no distance, no route words
    assert NT.nav_text_for([0.0, 0.0, 1.0, 0.0])[0] == NT.nav_text_for([0, 0, 1, 0])[0]  # same string while the command is unchanged
    assert NT.NAV_TEXT_BY_COMMAND[:3] == ("Turn left", "Go straight", "Turn right")


def test_frame_schedule_and_buffer():
    a = make_adapter("alpamayo2_edge", CACHE)
    a.prepare_preprocess()
    ego = {"command": [0, 0, 1, 0], "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0], "history": [[-1.5, 0, 0], [-1.0, 0, 0], [-0.5, 0, 0], [0, 0, 0]]}
    seen = []
    for call in range(6):  # 5 new 10 Hz frames per call; frame value = its running index
        new = []
        for i in range(5):
            idx = call * 5 + i
            new.append({n: np.full((4, 6, 3), idx, dtype=np.uint8) for _, n in E.CAMERAS})
        seen.append(a.preprocess(new, ego))
    last = seen[-1]  # newest frame index 29
    assert len(a.buffer) == E.BUFFER == 21
    img, cams, stamps = last["image_frames"], last["camera_indices"], last["absolute_timestamps"]
    assert img.shape == (22, 1, 3, 4, 6) and cams.tolist().count(1) == 5 and cams.tolist().count(6) == 5
    assert sorted(set(cams.tolist())) == [0, 1, 2, 3, 5, 6] and all(cams.tolist().count(c) == 3 for c in (0, 2, 3, 5))
    front = img[cams == 1][:, 0, 0, 0, 0].tolist()
    assert front == [29 - b for b in (20, 10, 5, 1, 0)], front  # -2.0 -1.0 -0.5 -0.1 0 s
    other = img[cams == 0][:, 0, 0, 0, 0].tolist()
    assert other == [29 - b for b in (10, 1, 0)], other
    f = stamps[cams == 1].tolist()
    assert f == [E.T0_US - x for x in (2_000_000, 1_000_000, 500_000, 100_000, 0)]
    first = seen[0]["image_frames"][seen[0]["camera_indices"] == 1][:, 0, 0, 0, 0].tolist()
    assert first == [0, 0, 0, 3, 4], first  # a 5-frame buffer: older offsets repeat the oldest frame
    assert last["nav_text"] == ["Turn right"] and last["nav_text_exact"] == "Turn right" and last["nav_prompt"] == "Navigation input is: Turn right"
    for s in seen:  # constant while the command is unchanged
        assert s["nav_text"] == ["Turn right"]


def test_ego_history():
    hist = [[-1.5, 0.3, 0.05], [-1.0, 0.2, 0.03], [-0.5, 0.1, 0.01], [0.0, 0.0, 0.0]]
    xyz, rot = E.ego_history(hist)
    assert xyz.shape == (1, 20, 3) and rot.shape == (1, 20, 3, 3)
    assert torch.allclose(xyz[0, -1], torch.zeros(3), atol=1e-6) and torch.allclose(rot[0, -1], torch.eye(3), atol=1e-6)
    assert abs(xyz[0, 4, 0].item() - (-1.5)) < 1e-5  # t = -1.5 s is a knot (index 19 - 15 = 4)
    assert abs(xyz[0, 14, 0].item() - (-0.5)) < 1e-5
    assert xyz[0, 0, 0].item() < -1.5 and torch.isfinite(xyz).all()  # extrapolated to -1.9 s
    r = rot[0]
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand(20, 3, 3), atol=1e-5)


def test_official_sample_and_prompt():
    if not (REPO / "src" / "alpamayo2_edge" / "sample.py").exists():
        print("  SKIP official validation (cache/alpamayo2-edge missing)")
        return
    sys.path.insert(0, str(REPO / "src"))
    from alpamayo2_edge.chat_template import build_conversation
    from alpamayo2_edge.sample import canonicalize_sample, validate_sample

    a = make_adapter("alpamayo2_edge", CACHE)
    a.prepare_preprocess()
    ego = {"command": [1, 0, 0, 0], "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0], "history": [[-1.5, 0, 0], [-1.0, 0, 0], [-0.5, 0, 0], [0, 0, 0]]}
    frames = [{n: np.zeros((360, 640, 3), dtype=np.uint8) for _, n in E.CAMERAS} for _ in range(5)]
    data = {k: v for k, v in a.preprocess(frames, ego).items() if k not in ("nav_text_exact", "nav_prompt", "command_index")}
    validate_sample(data)
    conv = build_conversation(canonicalize_sample(data))
    texts = [c["text"] for m in conv for c in m["content"] if c["type"] == "text"]
    assert "Navigation input is: Turn left" in texts
    assert "<t=-2.0s>" in texts and "<t=-1.0s>" in texts and "<t=-0.1s>" in texts and "<t=0.0s>" in texts
    assert sum(1 for m in conv for c in m["content"] if c["type"] == "image") == 22
    print("  official validate_sample and build_conversation accept the sample; prompt line 'Navigation input is: Turn left'")


def test_architecture_matches_checkpoint_headers():
    if os.environ.get("ALPAMAYO_META_CHECK") != "1":
        print("  SKIP meta-device architecture check (ALPAMAYO_META_CHECK=1)")
        return
    import json
    import struct
    import urllib.request

    sys.path.insert(0, str(REPO / "src"))
    from alpamayo2_edge.config import Alpamayo2EdgeConfig, normalize_checkpoint_config
    from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge

    files = Path(os.environ["ALPAMAYO_EDGE_FILES"])
    cfg = Alpamayo2EdgeConfig(**normalize_checkpoint_config(json.loads((files / "config.json").read_text())))
    cfg._name_or_path = str(files)
    cfg.set_dtype("bfloat16")
    with torch.device("meta"):
        model = Alpamayo2Edge(cfg)
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    have = {}
    for name in E.SAFETENSORS:
        def rng(a, b):
            req = urllib.request.Request(f"https://huggingface.co/nvidia/Alpamayo2-Edge/resolve/main/{name}", headers={"Range": f"bytes={a}-{b}"})
            return urllib.request.urlopen(req).read()
        n = struct.unpack("<Q", rng(0, 7))[0]
        for k, v in json.loads(rng(8, 8 + n - 1)).items():
            if k != "__metadata__":
                have[k] = tuple(v["shape"])
    assert want == have, (len(want), len(have), [k for k in want if k not in have][:3], [k for k in have if k not in want][:3])
    print(f"  official Alpamayo2Edge (meta): {len(want)} tensors == the checkpoint headers, {sum(torch.Size(s).numel() for s in want.values()) / 1e9:.3f} B parameters")


def main():
    for t in [test_registry_entry, test_nav_text_strings, test_frame_schedule_and_buffer, test_ego_history,
              test_official_sample_and_prompt, test_architecture_matches_checkpoint_headers]:
        t()
        print("OK", t.__name__)
    print("OK 6 tests")


if __name__ == "__main__":
    main()
