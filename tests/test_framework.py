"""Offline checks. No models, original videos or prior run directories required."""

import pytest

import walllab.config.core as core
import walllab.protocols.staged as staged
import walllab.tools.doctor as doctor


def test_transfer_pins_checked_at_sample_time(tmp_path, monkeypatch):
    monkeypatch.setattr(staged, "ROOT", tmp_path)
    cfg = core.config(doctor.CONFIGS / "wall_split81_transfer_base.yaml")
    for name in cfg["dataset"]["sources"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
    with pytest.raises(ValueError, match="metadata changed"):
        next(staged.samples(cfg, core.HOME))


def test_smoke_contract():
    cfg = core.config(doctor.CONFIGS / "wall_smoke.yaml")
    ds = cfg["dataset"]
    path = core.HOME / ds["cohort"]
    assert core.file_sha(path) == ds["sha256"]
    assert len(core.read(path)["pairs"]) == ds["expected_pairs"] == 1
    assert len(core.read(path)["pairs"][0]["clips"]) == 2
    assert cfg["groups"][0]["views"] == ["B0", "M_mid", "B3"]
    assert [cfg["answers"][a]["scoring"] for a in cfg["defaults"]["answers"]] == ["next_token", "generate"]


def test_step_audit():
    row = dict(global_step=1, total_steps=1, loss=1.0, loss_avg=1.0, grad_norm=1.0, lr=1e-4)
    doctor.check_steps([row], 1)
    for bad in [[], [dict(row, global_step=2)], [dict(row, grad_norm=float("nan"))]]:
        with pytest.raises(ValueError):
            doctor.check_steps(bad, 1)


def test_temporal_alignment():
    from types import SimpleNamespace

    from walllab.analysis.flow import align_video

    block = SimpleNamespace(temporal_slices=[(3, 7), (12, 16), (21, 25)])
    mapping = SimpleNamespace(blocks=[block], video_blocks=[block])
    frames = [0, 5, 19, 20, 41, 45]
    rows = align_video(mapping, frames, (2, 4), 2, (2, 4))
    assert rows[1] == dict(segment="middle", frames=[19, 20], hidden=True, tokens=[12, 16])
    with pytest.raises(ValueError, match="mixed temporal patch"):
        align_video(mapping, frames, (1, 4), 2)
    with pytest.raises(ValueError, match="slot count"):
        align_video(mapping, frames[:-1], (2, 4), 2)
