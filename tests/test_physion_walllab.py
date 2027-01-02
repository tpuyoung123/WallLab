import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from transformers import BatchFeature

from walllab import config
from walllab.__main__ import execute
from walllab.config import digest, load, write
from walllab.data import audit, rows, video, view
from walllab.evaluation import compare, evaluate, fit, generated, parse_readout, replay
from walllab.model import prepare
from walllab.training import supervised, train

ROOT = Path(__file__).resolve().parents[1]


def _make_cfg(tmp_path, **overrides):
    raw = yaml.safe_load((ROOT / "config" / "walllab.yaml").read_text())
    raw["data"]["frames"] = 6
    raw["data"]["cuts"] = [2, 4]
    raw["data"]["views"] = {"full": None, "middle_hidden": [2, 4], "late_only": [0, 4]}
    raw["data"]["manifest"] = str(tmp_path / "manifest.jsonl")
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(raw.get(k), dict):
            raw[k].update(v)
        else:
            raw[k] = v
    p = tmp_path / "physion.yaml"
    p.write_text(yaml.safe_dump(raw))
    return load(p)


@pytest.mark.parametrize(
    "change",
    [
        {"analysis": {"view": "middle_hidden"}},
        {"mapping": {"enabled": False}},
        {"concepts": {}},
        {"seed": -1},
        {"answers": [True, False]},
        {"data": {"frames": [0, 1, 2, 3, 4, 5]}},
        {"data": {"frames": 5}},
        {"data": {"cuts": [1, 3]}},
        {"data": {"views": {"bad": [[0, 4], [2, 6]]}}},
        {"training": {"view": "middle_hidden"}},
        {"training": {"views": ["unknown"]}},
        {"training": {"epochs": 0}},
        {"training": {"warmup_ratio": 1.0}},
        {"inference": {"generate": "true"}},
        {"replay": {"unknown": True}},
        {"replay": {"compare": ["only_one"]}},
    ],
)
def test_reject_legacy_and_invalid_configs(tmp_path, change):
    raw = yaml.safe_load((ROOT / "config" / "walllab.yaml").read_text())
    for k, v in change.items():
        if isinstance(v, dict) and isinstance(raw.get(k), dict):
            raw[k].update(v)
        else:
            raw[k] = v
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load(p)


def test_duplicate_keys_and_relative_paths(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text((ROOT / "config" / "walllab.yaml").read_text())
    c = load(p)
    assert Path(c["output"]) == (tmp_path / "../../outputs/physion_walllab/experiment").resolve()
    assert c["data"]["frames"] == 32
    assert c["data"]["views"] == {"full": None, "middle_hidden": [16, 24], "late_only": [0, 24]}
    p.write_text(p.read_text() + "\nseed: 2\n")
    with pytest.raises(ValueError, match="duplicate"):
        load(p)


def test_per_record_manifest_views_and_leakage(tmp_path):
    c = _make_cfg(tmp_path)
    x1 = np.arange(72, dtype=np.uint8).reshape(6, 2, 2, 3)
    x2 = (x1 + 1).astype(np.uint8)
    np.save(tmp_path / "a.npy", x1)
    np.save(tmp_path / "b.npy", x2)
    a = dict(id="a", split="train", video="a.npy", answer="YES", frames=[0, 2, 5, 8, 12, 18])
    b = dict(id="b", split="test", video="b.npy", answer="NO", frames=[0, 3, 7, 11, 20, 30])

    def write_manifest(items):
        Path(c["data"]["manifest"]).write_text("\n".join(map(json.dumps, items)))
        return rows(c)

    loaded = write_manifest([a, b])
    d = c["data"]
    assert np.array_equal(video(loaded[0], d), x1)
    assert (view(x1, d, "middle_hidden")[2:4] == d["gray"]).all()
    assert (view(x1, d, "late_only")[0:4] == d["gray"]).all()
    with pytest.raises(ValueError, match="unknown view"):
        view(x1, d, "B0")
    assert len(set(audit(c, loaded).values())) == 2

    # Identical pixels across splits rejected
    np.save(tmp_path / "b.npy", x1)
    with pytest.raises(ValueError, match="identical"):
        audit(c, loaded)
    np.save(tmp_path / "b.npy", x2)

    # Duplicate ID, cross-split video/group leakage, missing/invalid frames, legacy fields, prompt mismatch
    with pytest.raises(ValueError, match="duplicate"):
        write_manifest([a, a])
    with pytest.raises(ValueError, match="leakage"):
        write_manifest([a, dict(b, video="a.npy")])
    with pytest.raises(ValueError, match="leakage"):
        write_manifest([dict(a, group="g1"), dict(b, group="g1")])
    with pytest.raises(ValueError, match="frames"):
        write_manifest([a, dict(b, frames=[0, 1, 2])])
    with pytest.raises(ValueError, match="invalid manifest fields"):
        write_manifest([a, dict(b, strength=1)])
    with pytest.raises(ValueError, match="per-example prompts"):
        write_manifest([a, dict(b, prompt="Different question")])


def test_model_inputs_exclude_annotations(tmp_path, monkeypatch):
    c = _make_cfg(tmp_path)
    clip = np.arange(72, dtype=np.uint8).reshape(6, 2, 2, 3)
    np.save(tmp_path / "clip.npy", clip)
    row = dict(video=str(tmp_path / "clip.npy"), answer="YES", frames=[0, 2, 4, 6, 8, 10], truth={"d": 1.2})
    observed = []

    def fake_encode(proc, cfg, rgb, ix):
        observed.append((cfg["prompt"], rgb.tobytes(), ix))
        return None, {}

    monkeypatch.setattr("walllab.model.encode", fake_encode)
    prepare(None, c, row, "middle_hidden")
    prepare(None, c, dict(row, answer="NO", target="NO", pad="FAR", truth={}), "middle_hidden")
    assert observed[0] == observed[1] == (
        c["prompt"],
        view(clip, c["data"], "middle_hidden").tobytes(),
        [0, 2, 4, 6, 8, 10],
    )


def test_late_only_masking_and_multiview_training(tmp_path, monkeypatch):
    import peft

    adapter_dir = tmp_path / "prev_adapter"
    adapter_dir.mkdir()
    c = _make_cfg(
        tmp_path,
        training=dict(
            views=["full", "middle_hidden", "late_only"],
            init_adapter=str(adapter_dir),
            mask_late_only_answer=True,
            save_merger=True,
            warmup_ratio=0.1,
            epochs=2,
            accumulation=2,
            modules=["q_proj"],
        ),
    )

    vocab = {}

    def fake_encode(text, add_special_tokens=False):
        toks = []
        for piece in text.replace("\n", " \n ").split(" "):
            if piece == "":
                continue
            vocab.setdefault(piece, len(vocab) + 10)
            toks.append(vocab[piece])
        return toks

    tok = SimpleNamespace(encode=fake_encode, all_special_ids=[999], eos_token_id=999)
    proc = SimpleNamespace(tokenizer=tok)
    monkeypatch.setattr(
        "walllab.training.prepare", lambda *args: (BatchFeature(dict(input_ids=torch.tensor([[1, 2]]))), {})
    )
    row = dict(id="r1", split="train", target="EARLY_REBOUND: FAR\nLATE_PAD: NEAR\nANSWER: NO")
    x_full = supervised(proc, c, row, "full")
    assert (x_full["labels"][0, 2:] != -100).all()
    x_late = supervised(proc, c, row, "late_only")
    assert vocab["OCCLUDED"] in x_late["input_ids"][0].tolist()
    assert x_late["labels"][0, -2:].tolist() == [-100, -100]
    assert x_late["labels"][0, 2:-2].min().item() >= 10

    loaded_from = []

    class Tiny(torch.nn.Module):
        device = "cpu"

        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.language_model.layers[0].q_proj = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.ones_(self.language_model.layers[0].q_proj.weight)

        def gradient_checkpointing_enable(self, **kw):
            pass

        def forward(self, x, use_cache):
            return SimpleNamespace(loss=self.language_model.layers[0].q_proj(x).square().mean())

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)

    def fake_from_pretrained(base, path, is_trainable=False):
        loaded_from.append((path, is_trainable))
        return base

    monkeypatch.setattr(peft.PeftModel, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr(peft, "get_peft_model", lambda model, cfg: model)
    views_seen = []

    def fake_sup(proc, cfg, r, v):
        views_seen.append((r["split"], v))
        return BatchFeature(dict(x=torch.ones(1, 1)))

    monkeypatch.setattr("walllab.training.supervised", fake_sup)
    engine = SimpleNamespace(model=Tiny(), proc=proc)
    dataset = [dict(split="train"), dict(split="train"), dict(split="dev"), dict(split="test")]
    dry = train(engine, c, dataset, None, True)
    assert dry["optimizer_steps"] == 0 and dry["train_items"] == 6 and dry["dev_items"] == 3
    assert loaded_from[-1] == (str(adapter_dir.resolve()), True)

    out = tmp_path / "train_out"
    out.mkdir()
    rep = train(engine, c, dataset, out, False)
    assert rep["best_epoch"] == 2
    assert set(rep["history"][0]["dev_loss_by_view"]) == {"full", "middle_hidden", "late_only"}
    assert ("test", "full") not in views_seen and views_seen.count(("dev", "late_only")) == 2

    # Fresh LoRA branch (init_adapter=None)
    c_fresh = _make_cfg(tmp_path, training=dict(init_adapter=None, modules=["q_proj"], epochs=1, accumulation=2))
    dry_fresh = train(SimpleNamespace(model=Tiny(), proc=proc), c_fresh, dataset, None, True)
    assert dry_fresh["optimizer_steps"] == 0


def test_calibration_matched_pairs_readout_and_receipts(tmp_path):
    labels = ["YES", "NO"]
    assert fit([dict(split="dev", answer=k, margin=m) for k, m in zip(labels, [3.0, 1.0])], labels) == 2.0
    assert generated("EARLY_REBOUND: FAR\nLATE_PAD: NEAR\nANSWER: NO", labels) == "NO"
    assert generated("Yes.", labels) == "YES"
    for text in ("YES or NO", "none", "yesterday", ""):
        assert generated(text, labels) is None
    assert parse_readout("EARLY_REBOUND: OCCLUDED\nLATE_PAD: FAR\nANSWER: YES", labels) == (
        "OCCLUDED",
        "FAR",
        "YES",
    )

    c = _make_cfg(tmp_path, inference=dict(generate=True, max_new_tokens=40, calibrate=True))
    records = [
        dict(id="d0", split="dev", answer="YES", pad="FAR", group="dg0", truth=dict(early_far=1)),
        dict(id="d1", split="dev", answer="NO", pad="FAR", group="dg0", truth=dict(early_far=0)),
        dict(id="p0_0", split="test", answer="YES", pad="FAR", group="pair0", truth=dict(early_far=1)),
        dict(id="p0_1", split="test", answer="NO", pad="FAR", group="pair0", truth=dict(early_far=0)),
        dict(id="p1_0", split="test", answer="YES", pad="NEAR", group="pair1", truth=dict(early_far=0)),
        dict(id="p1_1", split="test", answer="NO", pad="NEAR", group="pair1", truth=dict(early_far=1)),
    ]
    pred = []
    for v in c["data"]["views"]:
        for r in records:
            if v == "late_only":
                txt = f"EARLY_REBOUND: OCCLUDED\nLATE_PAD: {r['pad']}\nANSWER: YES"
                m = 0.0
            else:
                e = "FAR" if r["truth"]["early_far"] else "NEAR"
                txt = f"EARLY_REBOUND: {e}\nLATE_PAD: {r['pad']}\nANSWER: {r['answer']}"
                m = 3.0 if r["answer"] == "YES" else 1.0
            pred.append(
                dict(
                    id=r["id"],
                    view=v,
                    margin=m,
                    logits=[m, 0.0],
                    text=txt,
                    pixel_sha="x",
                    input_sha="y",
                    answer_ids=[1, 2],
                )
            )
    rep = evaluate(c, records, pred)
    full_gen = rep["views"]["full"]["generated"]
    assert rep["threshold"] == 2.0
    assert rep["views"]["full"]["raw"]["accuracy"] == 0.5
    assert rep["views"]["full"]["calibrated"]["accuracy"] == 1.0
    assert full_gen["accuracy"] == 1.0
    assert full_gen["pairs"] == 2 and full_gen["both_correct"] == 1.0
    assert full_gen["pair_rank"] == 1.0 and full_gen["aligned_margin"] == 2.0
    assert full_gen["readout"]["pad_accuracy"] == 1.0
    assert full_gen["readout"]["early_accuracy"] == 1.0
    assert full_gen["readout"]["self_consistency"] == 1.0
    assert rep["views"]["late_only"]["generated"]["readout"]["occluded_rate"] == 1.0

    run = dict(config=c, records=records, pixels={})
    write(tmp_path / "run.json", run)
    write(tmp_path / "predictions.json", pred)
    write(tmp_path / "receipt.json", dict(sha256=digest([run, pred])))
    assert replay(tmp_path) == rep
    assert compare(tmp_path, tmp_path)["full"]["generated"] == 0
    write(tmp_path / "predictions.json", pred[:-1])
    with pytest.raises(ValueError, match="changed"):
        replay(tmp_path)


def test_cli_routing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    raw = yaml.safe_load((ROOT / "config/walllab.yaml").read_text())
    p = tmp_path / "exp.yaml"
    raw["task"] = "resolve"
    p.write_text(yaml.safe_dump(raw))
    assert config.config_path("exp") == config.config_path("config/exp.yaml") == p
    assert execute(SimpleNamespace(config="exp", command=None))["task"] == "resolve"
    raw["task"] = "compare"
    raw["replay"] = dict(compare=["a", "b"])
    p.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr("walllab.__main__.compare", lambda a, b: (a, b))
    assert execute(SimpleNamespace(config="exp", command=None)) == (tmp_path / "a", tmp_path / "b")
    with pytest.raises(ValueError):
        config.config_path(ROOT / "config/walllab.yaml")
