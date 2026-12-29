import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from walllab.config import digest, load, write
from walllab.data import audit, rows, video, view
from walllab.evaluation import compare, evaluate, fit, generated, replay
from walllab.training import supervised

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path):
    c = load(ROOT / "config" / "walllab.yaml")
    c["data"].update(
        manifest=str(tmp_path / "rows.jsonl"),
        frames=list(range(6)),
        cuts=[2, 4],
        views={"all": None, "hidden": [2, 4]},
    )
    return c


@pytest.mark.parametrize(
    "change",
    [
        {"alias": "old"},
        {"seed": -1},
        {"training": {}},
        {"answers": [True, False]},
        {"data": {"cuts": [1, 3]}},
        {"analysis": {"probe_layers": [-1]}},
        {"inference": {"generate": "true"}},
    ],
)
def test_reject_unknown_and_invalid(tmp_path, change):
    c = yaml.safe_load((ROOT / "config" / "walllab.yaml").read_text())
    for k, v in change.items():
        if isinstance(v, dict) and v:
            c[k].update(v)
        else:
            c[k] = v
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError):
        load(path)


def test_one_document_and_relative_paths(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text((ROOT / "config" / "walllab.yaml").read_text())
    c = load(path)
    assert Path(c["output"]) == (tmp_path / "../outputs/experiment").resolve()
    path.write_text(path.read_text() + "\nseed: 2\n")
    with pytest.raises(ValueError, match="duplicate"):
        load(path)


def test_manifest(cfg, tmp_path):
    x = np.arange(72, dtype=np.uint8).reshape(6, 2, 2, 3)
    for n in ["a", "b"]:
        np.save(tmp_path / f"{n}.npy", x)
    a = dict(id="a", split="train", video="a.npy", answer="YES")
    b = dict(id="b", split="test", video="b.npy", answer="NO")

    def manifest(r):
        Path(cfg["data"]["manifest"]).write_text("\n".join(map(json.dumps, [a, r])))
        return rows(cfg)

    data = manifest(b)
    d = cfg["data"]
    assert np.array_equal(video(data[0], d), x)
    assert (view(x, d, "hidden")[2:4] == d["gray"]).all() and x.max() < 127
    with pytest.raises(ValueError, match="timestamps"):
        video(dict(data[0], frames=[1]), d)
    with pytest.raises(ValueError, match="identical"):
        audit(cfg, data)
    with pytest.raises(ValueError, match="duplicate"):
        manifest(a)
    with pytest.raises(ValueError, match="leakage"):
        manifest(dict(b, video="a.npy"))


def test_calibration_and_parser():
    labels = ["YES", "NO"]
    dev = [dict(split="dev", answer=k, margin=m) for k, m in zip(labels, [3.0, 1.0])]
    assert fit(dev, labels) == 2.0
    dev[0]["split"] = "test"
    with pytest.raises(ValueError):
        fit(dev, labels)
    assert generated("Yes.", labels) == "YES"
    for text in ["YES or NO", "none", "yesterday", ""]:
        assert generated(text, labels) is None


def test_paired_replay_and_integrity(cfg, tmp_path):
    records = []
    pred = []
    for split in ["test", "dev"]:
        for s in [0, 1]:
            for p in [0, 1]:
                id = f"{split}{s}{p}"
                answer = cfg["answers"][int(s != p)]
                records.append(
                    dict(id=id, split=split, answer=answer, pad=["NEAR", "FAR"][p], strength=s, group=split)
                )
                for v in cfg["data"]["views"]:
                    m = 3 if s == p else 1
                    pred.append(
                        dict(
                            id=id,
                            view=v,
                            margin=m,
                            logits=[m, 0],
                            text=answer,
                            pixel_sha="x",
                            input_sha="y",
                            answer_ids=[1, 2],
                        )
                    )
    report = evaluate(cfg, records, pred)
    methods = report["views"]["all"]
    assert methods["calibrated"]["all_four"] == 1 and methods["raw"]["accuracy"] == 0.5
    assert methods["generated"]["by_pad"] == {"NEAR": 1, "FAR": 1}
    with pytest.raises(ValueError):
        evaluate(cfg, records, pred[1:])
    run = dict(config=cfg, records=records, pixels={})

    def save():
        write(tmp_path / "run.json", run)
        write(tmp_path / "predictions.json", pred)
        write(tmp_path / "receipt.json", dict(sha256=digest([run, pred])))

    save()
    assert replay(tmp_path) == report
    assert compare(tmp_path, tmp_path)["all"]["generated"] == 0
    write(tmp_path / "predictions.json", pred[:-1])
    with pytest.raises(ValueError, match="changed"):
        replay(tmp_path)


def test_assistant_only(monkeypatch, cfg):
    from transformers import BatchFeature

    tok = SimpleNamespace(encode=lambda *args, **kw: [3, 4], all_special_ids=[9], eos_token_id=9)
    proc = SimpleNamespace(tokenizer=tok)
    monkeypatch.setattr(
        "walllab.training.prepare", lambda *args: (BatchFeature(dict(input_ids=torch.tensor([[1, 2]]))), {})
    )
    x = supervised(proc, cfg, dict(target="example"))
    assert x.labels.tolist() == [[-100, -100, 3, 4, 9]]
    assert x.input_ids.tolist() == [[1, 2, 3, 4, 9]]


def test_training_loop_with_tiny_cpu_model(cfg, monkeypatch, tmp_path):
    import peft
    from transformers import BatchFeature

    from walllab.training import train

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
            path.mkdir()

    engine = SimpleNamespace(model=Tiny(), proc=None)
    log = []

    def batch(proc, c, r):
        log.append(r["split"])
        return BatchFeature(dict(x=torch.ones(1, 1)))

    monkeypatch.setattr("walllab.training.supervised", batch)
    monkeypatch.setattr(peft, "get_peft_model", lambda model, config: model)
    cfg["training"].update(modules=["q_proj"], epochs=2, accumulation=2)
    dataset = [dict(split=s) for s in ["train"] * 3 + ["dev", "test"]]
    assert train(engine, cfg, dataset, tmp_path, True)["optimizer_steps"] == 0
    assert not (tmp_path / "epoch-1").exists()
    report = train(engine, cfg, dataset, tmp_path, False)
    assert log.count("dev") == 2 and "test" not in log
    assert report["best_epoch"] == 2 and (tmp_path / "epoch-2").is_dir()
    assert report["history"][1]["dev_loss"] < report["history"][0]["dev_loss"]


def test_physical_targets_and_domains(cfg, tmp_path):
    item = dict(id="a", video="data.npy", split="test", domain="camera", answer="NO", truth=dict(speed=2.5))
    manifest = Path(cfg["data"]["manifest"])
    manifest.write_text(json.dumps(item))
    assert rows(cfg)[0]["truth"] == dict(speed=2.5)
    for bad in (float("nan"), float("inf"), True, "2"):
        item["truth"]["speed"] = bad
        manifest.write_text(json.dumps(item))
        with pytest.raises(ValueError, match="continuous"):
            rows(cfg)


def test_continuous_readouts_match_primal():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    from walllab.flow import ridge_apply, ridge_fit

    rng = np.random.default_rng(22)
    x = rng.normal(size=(20, 3, 2, 14))
    x[:, :, :, 0] = 3
    y = rng.normal(size=(20, 4))
    weights, offset = ridge_fit(x[:14], y[:14], 0.75)
    pred = ridge_apply(x[14:], weights, offset)
    for i, j in np.ndindex((3, 2)):
        scaler = StandardScaler().fit(x[:14, i, j])
        ridge = Ridge(alpha=0.75).fit(scaler.transform(x[:14, i, j]), y[:14])
        assert np.allclose(ridge.predict(scaler.transform(x[14:, i, j])), pred[:, i, j], atol=1e-5)


def test_grouped_behavior_and_same_class_quartet(cfg):
    from walllab.evaluation import behavior, cluster_interval

    records = []
    pred = []
    for split in ["dev", "test"]:
        for i in range(4):
            item = dict(
                id=f"{split}-{i}",
                group=split,
                split=split,
                domain="shift",
                answer="YES" if i in (0, 3) else "NO",
                strength=0,
                pad=["NEAR", "FAR"][i % 2],
                truth=dict(restitution=[0.15, 0.30][i // 2]),
            )
            records.append(item)
            for v in cfg["data"]["views"]:
                m = 1 if item["answer"] == "YES" else -1
                pred.append(dict(id=item["id"], view=v, margin=m, logits=[m, 0], text=item["answer"]))
    result = behavior(cfg, records, pred)
    assert result["domains"]["shift"]["all"]["raw"]["all_four"] == 1
    assert cluster_interval([1, 0, 1, 0], [1, 1, 2, 2], 100, 0) == [0.5, 0.5]


def test_readout_archive_and_frozen_replay(cfg, tmp_path):
    from walllab.config import file_sha, read
    from walllab.flow import flow_report

    cfg["analysis"].update(view="all", continuous=["height"], probe_layers=[0], bootstrap=100)
    records = []
    for g in ["train", "dev", "test"]:
        for i in range(2):
            records.append(
                dict(id=g + str(i), group=g, answer=cfg["answers"][i], split=g, truth=dict(height=1 + i))
            )
    run = dict(config=cfg, model={}, pixels={}, records=records)
    run["key"] = digest(run)
    write(tmp_path / "run.json", run)
    for j, g in enumerate(["train", "dev", "test"]):
        tasks = []
        for i in range(2):
            for v in ["all"] if g == "train" else ["all", "hidden"]:
                tasks.append(
                    dict(
                        id=g + str(i),
                        input_sha="q",
                        pixel_sha=f"{g}-{i}",
                        answer_ids=[7, 8],
                        view=v,
                        index=i,
                        logits=[1 - i, i],
                        margin=1 - 2 * i,
                        text=cfg["answers"][i],
                    )
                )
        path = tmp_path / f"{j}.npy"
        np.save(path, np.array([[[[0.0, 1.0]]], [[[1.0, 0.0]]]]))
        write(
            tmp_path / f"{j}.json",
            dict(group=g, key=run["key"], regions=["last"], tasks=tasks, sha256=file_sha(path)),
        )
    flow_report(tmp_path)
    report = read(tmp_path / "report.json")
    assert replay(tmp_path) == report["behavior"]
    assert compare(tmp_path, tmp_path)["all"]["raw"] == 0
    assert len(report["readouts"]) == 4 and report["readouts"][0]["accuracy"] == [[1]]
    flow_report(tmp_path, tmp_path / "readouts.npz")
    assert report == read(tmp_path / "report.json")
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="receipt"):
        flow_report(tmp_path)


def test_cluster_significance():
    from walllab.evaluation import holm, sign_probability

    assert sign_probability([2, 2, 2, 0]) == 0.125
    assert sign_probability([0, 0, 0]) == 1
    assert sign_probability([2, -2]) == 0.75
    assert np.allclose(holm([0.07, 0.01, 0.08]), [0.14, 0.03, 0.14])


def test_masked_partial_patch_and_cluster(tmp_path):
    c = yaml.safe_load((ROOT / "config" / "walllab.yaml").read_text())
    c["data"]["views"]["single"] = [[0, 15], [16, 24]]
    c["data"]["manifest"] = "data.jsonl"
    p = tmp_path / "sample.yaml"
    p.write_text(yaml.safe_dump(c))
    cfg = load(p)
    x = np.arange(32, dtype=np.uint8)[:, None, None, None]
    y = view(x, cfg["data"], "single")
    assert np.flatnonzero(y.flatten() != cfg["data"]["gray"]).tolist() == [15, *range(24, 32)]
    assert x.max() == 31
    rec = [
        dict(id=g, group=g, cluster="scene", split=g, video=f"{g}.npy", answer="YES")
        for g in ["train", "test"]
    ]
    (tmp_path / "data.jsonl").write_text("\n".join(map(json.dumps, rec)))
    with pytest.raises(ValueError, match="leakage"):
        rows(cfg)
    c["data"]["views"]["single"] = [[0, 15], [14, 24]]
    p.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="invalid views"):
        load(p)


def test_single_file_routing(monkeypatch, tmp_path):
    from walllab import config
    from walllab.__main__ import execute

    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    raw = yaml.safe_load((ROOT / "config/walllab.yaml").read_text())
    path = tmp_path / "experiment.yaml"
    raw["task"] = "resolve"
    path.write_text(yaml.safe_dump(raw))
    assert config.config_path("experiment") == config.config_path("config/experiment.yaml") == path
    original = load(path)
    assert execute(SimpleNamespace(config="experiment", command=None))["task"] == "resolve"
    raw["task"] = "compare"
    raw["replay"].update(compare=["a", "b"], frozen="weights.npz")
    path.write_text(yaml.safe_dump(raw))
    assert original == load(path)
    monkeypatch.setattr("walllab.__main__.compare", lambda a, b: (a, b))
    assert execute(SimpleNamespace(config="experiment", command=None)) == (tmp_path / "a", tmp_path / "b")
    monkeypatch.setattr("walllab.flow.flow_report", lambda folder, w: (folder, w))
    assert execute(SimpleNamespace(config="experiment", command="flow-report")) == (
        Path(original["output"]) / "flow",
        tmp_path / "weights.npz",
    )
    with pytest.raises(ValueError):
        config.config_path(ROOT / "config/walllab.yaml")
    raw["replay"]["compare"] = ["a"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load(path)
