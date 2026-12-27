"""Native WallLab replay of the paired V5 checkpoint comparison."""

import numpy as np
from .core import HOME, digest, file_sha, need, read
from .plan import media_item, record
from .wall_e81 import STRUCT_RE, VIEWS

PREFIX = "wall_v5_transfer_"
DATA = "../outputs/wall_v5_transfer"
FROZEN = {
    "clips.json": "a38ba0bb768be88319df90dd5d7e4f56f4740ed9d99a21847539b410493f8094",
    "protocol.json": "7e55db537b656cd84d6f183dbfa727fc2e6c50f82b83cbee3b610b8d8ba2960e",
}


def specification(pool):
    need(pool in ("Wall45", "readout"), "invalid V5 cohort")
    d = HOME / DATA
    need(all(file_sha(d / name) == sha for name, sha in FROZEN.items()), "V5 transfer data changed")
    p = read(d / "protocol.json")
    model = dict(
        path="../models/Qwen3-VL-4B-Instruct", dtype="bfloat16", attention="sdpa", min_free_gib=24
    )
    models = dict(
        base=model,
        v4e1=dict(
            model,
            adapter="../outputs/training_v4/runs/wall_stage2_mid_v4_instruct_lora_20261226/checkpoints/epoch_1",
        ),
        v5=dict(
            model,
            adapter="../outputs/training_v5/runs/wall_stage2_mid_v5_instruct_lora/checkpoints/epoch_2",
        ),
    )
    gen = dict(
        scoring="generate",
        tokens=["YES", "NO"],
        maps_to=[True, False],
        greedy=True,
        batch=p["batch"],
        max_new_tokens=p["max_new_tokens"],
    )
    return dict(
        version=3,
        protocol="wall_layers_v6",
        run_id=PREFIX + pool,
        pool=pool,
        dataset=dict(root=DATA, sources=FROZEN, expected_pairs=45 if pool == "Wall45" else 96),
        models=models,
        hide_from=VIEWS,
        prompts=p["prompts"],
        assistance=dict(arms=["autonomous", "qualitative"], inputs="video only"),
        answers=dict(
            autonomous=dict(gen, parse=r"\A\s*(YES|NO)[.]?\s*\Z"), qualitative=dict(gen, parse=STRUCT_RE)
        ),
        statistics=dict(seed=p["seed"], draws=p["draws"], contrasts=[]),
    )


def compile_transfer(cfg, root):
    d = root / cfg["dataset"]["root"]
    cases = []
    images = {}
    audit = {}
    clips = [x for x in read(d / "clips.json") if x["pool"] == cfg["pool"]]
    for c in clips:
        rgb = np.load(d / "videos" / f"{c['clip']}.npy", allow_pickle=False)
        need(rgb.shape == (32, 256, 256, 3) and rgb.dtype == np.uint8, "invalid video")
        audit.setdefault(c["pair"], []).append(c)
        for arm, start in VIEWS.items():
            x = rgb.copy()
            if start is not None:
                x[start:24] = 127
            m = media_item(images, x, "video", c["indices"], 30, "native")
            need(m["sha"] == c["hashes"][arm], "changed video")
    for model in cfg["models"]:
        for task in ("autonomous", "qualitative"):
            for arm in VIEWS:
                cond = dict(model=model, task=task, template=task, view=arm, answer=task)
                for c in clips:
                    ix = c["indices"]
                    m = dict(sha=c["hashes"][arm], kind="video", indices=ix, local=ix, fps=30)
                    case = record(
                        cond,
                        c["pair"],
                        c["copy"],
                        "AB",
                        "gt",
                        c["contact"],
                        cfg["prompts"][task],
                        [m],
                        [""],
                        cfg["answers"][task],
                        "\n",
                    )
                    case["source_id"] = f"{c['clip']}/{task}/{arm}"
                    if task == "qualitative":
                        case["observation_truth"] = dict(
                            EARLY_REBOUND="OCCLUDED" if arm == "B3" else c["early"], LATE_PAD=c["pad"]
                        )
                    cases.append(case)
    n = cfg["dataset"]["expected_pairs"]
    need(
        len(audit) == n and len(cases) == len({c["id"] for c in cases}) == len(clips) * 18,
        "incomplete V5 plan",
    )
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=n,
        planned=len(cases),
        excluded=[],
        audit=audit,
        cases=cases,
        e81=True,
    ), images
