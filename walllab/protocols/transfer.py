"""Paired checkpoint comparison."""

import numpy as np

from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import PATHS, PROTOCOLS, frozen
from walllab.config.settings import PHYSICAL as P
from walllab.evaluation.plan import media_item, record

EARLY_END, LATE_START = P["cuts"]
PREFIX = PROTOCOLS["prefixes"]["transfer"]


def specification(pool):
    return frozen(PREFIX + pool)


def compile_transfer(cfg, root):
    d = root / cfg["dataset"]["root"]
    need(
        all(file_sha(d / name) == sha for name, sha in cfg["dataset"]["sources"].items()),
        "transfer data changed",
    )
    cases = []
    images = {}
    audit = {}
    clips = [x for x in read(d / PATHS["transfer_manifest"]) if x["pool"] == cfg["pool"]]
    for c in clips:
        rgb = np.load(d / PATHS["transfer_media"] / f"{c['clip']}.npy", allow_pickle=False)
        need(rgb.shape == tuple(P["clip_shape"]) and rgb.dtype == np.uint8, "invalid video")
        audit.setdefault(c["pair"], []).append(c)
        for arm, start in cfg["hide_from"].items():
            x = rgb.copy()
            if start is not None:
                x[start:LATE_START] = P["gray"]
            m = media_item(images, x, "video", c["indices"], P["fps"], "native")
            need(m["sha"] == c["hashes"][arm], "changed video")
    for model in cfg["models"]:
        for task in cfg["assistance"]["arms"]:
            for arm in cfg["hide_from"]:
                cond = dict(model=model, task=task, template=task, view=arm, answer=task)
                for c in clips:
                    ix = c["indices"]
                    m = dict(sha=c["hashes"][arm], kind="video", indices=ix, local=ix, fps=P["fps"])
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
        len(audit) == n
        and len(cases)
        == len({c["id"] for c in cases})
        == len(clips) * len(cfg["models"]) * len(cfg["assistance"]["arms"]) * len(cfg["hide_from"]),
        "incomplete plan",
    )
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=n,
        planned=len(cases),
        excluded=[],
        audit=audit,
        cases=cases,
        **{PROTOCOLS["receipt_fields"]["presentation"]: True},
    ), images
