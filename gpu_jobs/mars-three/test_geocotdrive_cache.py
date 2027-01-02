"""CPU regression: both GeoCoTDrive generation stages must use the KV cache.

The adapter builds Qwen2.5-VL directly from a config saved with use_cache=false.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("transformers")


@pytest.fixture()
def geo(monkeypatch):
    from transformers import Qwen2_5_VLConfig
    from adapters import geocotdrive as g

    counts = {"da3": 0}
    dm = types.ModuleType("depth_anything_3")
    cfg = types.ModuleType("depth_anything_3.cfg")
    reg = types.ModuleType("depth_anything_3.registry")

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pretrained = types.SimpleNamespace(embed_dim=16)
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x, **kw):
            counts["da3"] += 1
            z = x.float().mean().expand(x.shape[0], 1, 16, 16).to(x.dtype)
            return [[self.lin(z)]], None

    class DA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone()

    cfg.create_object = lambda x: DA()
    cfg.load_config = lambda x: x
    reg.MODEL_REGISTRY = {"da3metric-large": {}}
    for name, mod in (("depth_anything_3", dm), ("depth_anything_3.cfg", cfg),
                      ("depth_anything_3.registry", reg)):
        monkeypatch.setitem(sys.modules, name, mod)

    special = dict(bos_token_id=1, eos_token_id=2, pad_token_id=1)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, use_cache=False,
            rope_scaling={"rope_type": "default", "mrope_section": [4, 6, 6]}, **special),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=128, fullatt_block_indexes=[1]),
        image_token_id=500, video_token_id=501, vision_start_token_id=502, vision_end_token_id=503,
        use_cache=False, **special)
    config.geo_token_id = 499
    config.hidden_size = 128
    config.geometric_config = dict(roi_size=8, interleaved="local")
    torch.manual_seed(0)
    model = g.build_model_class()(config).float().eval()
    assert model.generation_config.use_cache is False
    g.enable_kv_cache(model)

    class Batch(dict):
        def to(self, device):
            return Batch({k: v.to(device) for k, v in self.items()})

    class Tok:
        pad_token_id = 1

        def convert_tokens_to_ids(self, t):
            return {g.GEO_COT: 498, g.GEO_TOKEN: 499}[t]

        def decode(self, ids, **kw):
            return g.GEO_COT

        def __call__(self, text, **kw):
            return {"input_ids": [11, 498]}

    torch.manual_seed(1)
    pv = torch.randn(16, 3 * 2 * 14 * 14)
    ids = torch.tensor([[10, 502, 500, 500, 500, 500, 503] + [11] * 20])

    class Proc:
        tokenizer = Tok()

        def apply_chat_template(self, *a, **kw):
            return "prompt"

        def __call__(self, **kw):
            return Batch(input_ids=ids.clone(), attention_mask=torch.ones_like(ids),
                         pixel_values=pv.clone(), image_grid_thw=torch.tensor([[1, 4, 4]]))

    adapter = g.GeoCoTDriveAdapter(SimpleNamespace(name="geocotdrive"), Path("/tmp"))
    monkeypatch.setattr(g, "_use_paths", lambda *a, **kw: None)
    original_load_model = g.load_model
    monkeypatch.setattr(g, "load_model", lambda w: (model, Proc(), {}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    adapter.deps_dir = adapter.repo = adapter.weights = Path("/tmp")
    adapter.load()

    records, vision, outputs, calls, logits = [], [], [], [], []
    real_generate = model.generate

    def generate(*a, **kw):
        calls.append(dict(kw))
        kw.pop("stop_strings", None)
        kw.pop("tokenizer", None)
        kw.update(max_new_tokens=5, min_new_tokens=5)
        out = real_generate(*a, **kw)
        outputs.append(out.detach().clone())
        return out

    monkeypatch.setattr(model, "generate", generate)

    def lm_hook(mod, args, kw):
        x = kw.get("inputs_embeds")
        if x is None:
            x = kw.get("input_ids")
        cache = kw.get("past_key_values")
        records.append((int(x.shape[1]), kw.get("use_cache"),
                        None if cache is None else int(cache.get_seq_length())))

    model.model.language_model.register_forward_pre_hook(lm_hook, with_kwargs=True)
    model.model.visual.register_forward_pre_hook(lambda mod, args: vision.append(1))
    model.lm_head.register_forward_hook(lambda mod, args, out: logits.append(tuple(out.shape)))
    return SimpleNamespace(g=g, adapter=adapter, model=model, real_generate=real_generate,
                           records=records, vision=vision, outputs=outputs, calls=calls,
                           counts=counts, logits=logits, original_load_model=original_load_model)


def test_both_stages_use_cache_and_match_uncached(geo):
    model = geo.model
    assert model.config.use_cache and model.config.text_config.use_cache
    assert model.generation_config.use_cache

    frame = np.full((56, 56, 3), 100, dtype=np.uint8)
    geo.adapter.forward(geo.adapter.preprocess([{"cam_f0": frame}], {"command": [0, 1, 0]}))

    assert len(geo.calls) == 2
    assert [c["max_new_tokens"] for c in geo.calls] == [256, 512]
    assert all(c["use_cache"] is True and c["do_sample"] is False for c in geo.calls)
    assert len(geo.records) == 10
    for stage in range(2):
        r = geo.records[stage * 5:(stage + 1) * 5]
        n = r[0][0]
        assert n > 1 and r[0][1:] == (True, 0)
        for j in range(1, 5):
            assert r[j] == (1, True, n + j - 1)
    assert all(shape[1] == 1 for shape in geo.logits)
    assert geo.counts["da3"] == 1
    # One vision pass in stage 1; stage 2 keeps the official two passes, only at prefill.
    assert len(geo.vision) == 3

    for call, cached in zip(geo.calls, geo.outputs):
        kw = dict(call)
        kw.pop("stop_strings", None)
        kw.pop("tokenizer", None)
        kw.update(max_new_tokens=5, min_new_tokens=5, use_cache=False)
        with torch.no_grad():
            reference = geo.real_generate(**kw)
        assert torch.equal(cached, reference)


def test_checkpoint_loader_enables_cache(geo, monkeypatch, tmp_path):
    import transformers
    from safetensors.torch import save_file

    g = geo.g
    model = geo.model
    config = model.config
    config.use_cache = False
    config.text_config.use_cache = False
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    state.pop("lm_head.weight", None)
    checkpoint = {}
    for k, v in state.items():
        if k.startswith("model.visual."):
            k = k[len("model."):]
        elif k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model."):]
        checkpoint[k] = v
    save_file(checkpoint, str(tmp_path / "model.safetensors"))

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: geo.adapter.proc)
    monkeypatch.setenv("GEOCOTDRIVE_FULL_CPU", "1")
    pytest.importorskip("accelerate")
    loaded, _, info = geo.original_load_model(tmp_path)
    assert info["missing"] == 0 and info["unexpected"] == 0
    assert loaded.config.use_cache is True
    assert loaded.config.text_config.use_cache is True
    assert loaded.generation_config.use_cache is True
