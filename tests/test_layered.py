"""Offline checks of frozen migration, CLI routing, composition and negative cases."""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import walllab.config.core as core
from walllab import cli
from walllab.analysis.linear_probe import summarize
from walllab.config.config_tree import ROOT, expand, resolve, verify_migration

E = ROOT / "experiments"


def test_parity_and_entry_inventory():
    counts = verify_migration()
    assert counts["evaluation"] == 72 and counts["training"] == 4
    assert counts["analysis"] >= 2 and counts["utility"] >= 5
    assert sum(counts.values()) == len(list(E.glob("*.yaml")))


def test_overrides_lists_cycle_duplicates_and_escape(tmp_path):
    (tmp_path / "part.yaml").write_text("a: {b: 1, c: [2, 3]}")

    def ref(file):
        return expand({"$ref": file}, tmp_path, (), tmp_path)

    (tmp_path / "main.yaml").write_text("$ref: part.yaml\noverride: {a: {c: [4]}}")
    assert ref("main.yaml") == {"a": dict(b=1, c=[4])}
    assert ref("part.yaml")["a"]["c"] == [2, 3]
    (tmp_path / "bad.yaml").write_text("key: true\nkey: false")
    with pytest.raises(ValueError, match="duplicate"):
        ref("bad.yaml")
    (tmp_path / "part.yaml").write_text("$ref: main.yaml")
    with pytest.raises(ValueError, match="cyclic"):
        ref("main.yaml")
    with pytest.raises(ValueError, match="outside"):
        ref("../unknown.yaml")


@pytest.mark.parametrize("file", [p for p in E.glob("*.yaml") if "protocol: wall_layers_v6" in p.read_text()])
def test_frozen_protocol_cannot_change(file, tmp_path):
    kind, cfg = resolve(file)
    cfg["prompts"]["tampered"] = "bad"
    out = tmp_path / "tampered.yaml"
    out.write_text(yaml.safe_dump(dict(schema="walllab/v1", kind=kind, config=cfg)))
    with pytest.raises(ValueError, match="protocol"):
        resolve(out)


def test_analysis_config_rejects_bad_settings(tmp_path):
    _, cfg = resolve(E / "mechanism_smoke.yaml")
    path = tmp_path / "case.yaml"
    for key, changes in [
        ("dataset", {"fps": 30}),
        ("activation_patching", {"layers": [35]}),
        ("linear_probe", {"alpha": -1}),
        ("statistics", {"confidence": 1}),
        ("hidden_states", {"layers": [4, 4]}),
        ("attention_knockout", {"target": "typo"}),
    ]:
        raw = dict(cfg)
        raw[key] = dict(cfg[key], **changes)
        path.write_text(yaml.safe_dump(dict(schema="walllab/v1", kind="analysis", config=raw)))
        with pytest.raises(ValueError):
            resolve(path)


def test_cli_training_path_equivalence(tmp_path, monkeypatch):
    import walllab.training.train as train

    cfg = E / "wall_stage2_mid_v5_instruct_lora.yaml"
    seen = []

    def capture(c, out, **kwargs):
        seen.append((core.digest(c), out))
        return dict(run_id=c["run_id"], status="stub")

    monkeypatch.setattr(train, "train", capture)
    for f in (cfg, ROOT / "train" / cfg.name):
        cli.execute(SimpleNamespace(config=f, out=tmp_path, command="run"), None, None)
    assert seen[0] == seen[1]
    assert seen[0][1] == tmp_path / "wall_stage2_mid_v5_instruct_lora"


def test_replay_old_patch_records_without_random_control():
    entry = dict(
        family="s",
        layer=2,
        view="M_mid",
        pad="FAR",
        baseline=[1, 1],
        self_patch=[1, 1],
        fixed_early=[1, 1],
        signed_delta=1,
    )
    pairs = [dict(entry, donor_gold=i > 0, patched=[i, 0], donor_baseline=[i, 0]) for i in (-1, 1)]
    cell = summarize(pairs, bootstrap=10, confidence=0.9)[0]
    assert cell["interval_patch"] == [1.0, 1.0] and "minus_shuffled" not in cell


def test_nondefault_probe():
    from walllab.analysis.linear_probe import probe

    rows = [
        dict(
            family=sp,
            split=sp,
            view=v,
            strength=i,
            pad="NEAR",
            gold=i == 0,
            obs=dict(d=1, normal=2, vertical=3, height=4),
        )
        for sp in ("train", "dev", "test")
        for v in ("M_mid", "B3")
        for i in (0, 1)
    ]
    x = np.ones((len(rows), 1, 2, 1))
    out = probe(rows, x, [1], ["early", "last"], alpha=2.0, targets_to_report=["height"], cross_time=False)
    assert len(out) == 16 and all(v["accuracy"] == {} and list(v["mae"]) == ["height"] for v in out)


def test_knockout_matched_baseline():
    from walllab.analysis.linear_probe import knockout_summary

    cfg = dict(attention_knockout=dict(layers=[16]))
    record = dict(
        layer=16, target="video-to-last", identity=[2.0, 1.0], baseline=[2.0, 1.0], blocked=[1.0, 1.0]
    )
    row = dict(split="test", logits=[2.125, 1.0], view="M_mid", gold=True, knockout=[record])
    result = knockout_summary([row], cfg)[0]
    assert result["mean_gold_margin_drop"] == 1 and result["max_backend_shift"] == 0.125
    assert result["identity_exact"] and result["max_identity_drift"] == 0
    with pytest.raises(ValueError, match="missing knockout"):
        knockout_summary([dict(row, knockout=[])], cfg)


def test_analysis_replay_requires_matching_plan(tmp_path):
    core.write(tmp_path / "config.resolved.json", dict(models={"v5": {}}))
    core.write(tmp_path / "plan.json", {"changed": True})
    (tmp_path / "v5").mkdir()
    core.write(
        tmp_path / "v5/run.json",
        dict(model="v5", experiment=dict(models={"v5": {}}), plan_sha256=core.digest({"changed": False})),
    )
    with pytest.raises(ValueError, match="snapshot drift"):
        cli.replay_analysis(tmp_path)
