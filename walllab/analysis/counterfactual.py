"""Strict single-factor video pairs for residual-stream experiments."""

from collections import defaultdict

import numpy as np

from walllab.analysis.flow import align_video
from walllab.analysis.mechanism import token_map_from_processor_inputs
from walllab.config.core import HOME, digest, file_sha, need, read
from walllab.config.settings import (
    ANALYSIS,
    PATHS,
    PHYSICAL,
    PROTOCOLS,
    SETTINGS,
    location,
)
from walllab.data.cohort import pixels
from walllab.inference.backend import prepare
from walllab.protocols.transfer import specification

ROOT = location("artifacts")
DATASET = ANALYSIS["dataset"]
need(digest(DATASET) == PROTOCOLS["physics_sha256"], "frozen counterfactual protocol changed")
SOURCES = {k: (v["groups"], v["sha256"]) for k, v in DATASET["sources"].items()}
PROMPT = DATASET["prompt"]
VIEWS = tuple(DATASET["views"])
FPS = DATASET["fps"]
EARLY_END, RESET = DATASET["cuts"]


def split_name(source, block):
    if source == PHYSICAL["source_roles"]["test"]:
        return "test"
    need(source == PHYSICAL["source_roles"]["fit"], "missing split role")
    return "train" if block < DATASET["splits"]["train"] else "dev"


def screen_transfer():
    ds = specification(SETTINGS["curriculum"]["pool"])["dataset"]
    d = HOME / ds["root"]
    need(all(file_sha(d / name) == sha for name, sha in ds["sources"].items()), "transfer source drift")
    groups = defaultdict(list)
    for c in read(d / PATHS["transfer_manifest"]):
        rgb = np.load(d / PATHS["transfer_media"] / f"{c['clip']}.npy", allow_pickle=False)
        need(pixels(rgb) == c["hashes"]["B0"], "transfer video changed")
        groups[c["pool"], c["pair"]].append((c, pixels(rgb[RESET:])))
    checks = {}
    singles = 0
    for (pool, pair), items in groups.items():
        if pool == "readout":
            need(len(items) == 1, "unexpected readout pair")
            singles += 1
            continue
        (a, x), (b, y) = items
        checks[pair] = dict(
            late=x == y,
            timing=a["indices"] == b["indices"],
            pad=a["pad"] == b["pad"],
            early_flip=a["early"] != b["early"],
            contact_flip=a["contact"] != b["contact"],
        )
    return dict(
        readout_unpaired=singles,
        eligible=sum(all(v.values()) for v in checks.values()),
        **{PROTOCOLS["receipt_fields"]["pairs"]: checks},
    )


def load_video(row, view):
    need(view in VIEWS, "unsupported view")
    path = ROOT / row["source"] / PATHS["scene_media"] / f"{row['i']}.npy"
    x = np.load(path, allow_pickle=False)
    need(
        x.shape == tuple(PHYSICAL["clip_shape"])
        and x.dtype == np.uint8
        and pixels(x) == row["sha"]
        and np.all(x[EARLY_END:RESET] == PHYSICAL["gray"]),
        f"invalid pixels {path}",
    )
    if view == "B3":
        x[:EARLY_END] = PHYSICAL["gray"]
    return x


def encode(proc, row, view):
    rgb = load_video(row, view)
    inp = dict(
        media=[dict(kind="video", rgb=rgb, local=row["indices"], fps=FPS)],
        prompt=PROMPT,
        labels=[""],
        separator="\n",
        tokens=["YES", "NO"],
    )
    feed, receipt = prepare(proc, inp)
    tm = token_map_from_processor_inputs(feed, proc)
    spans = align_video(
        tm,
        row["indices"],
        DATASET["cuts"],
        proc.video_processor.temporal_patch_size,
        (EARLY_END if view == "M_mid" else 0, RESET),
    )
    data = feed["pixel_values_videos"].numpy().reshape(len(spans), -1)
    a, b = (i // proc.video_processor.temporal_patch_size for i in DATASET["cuts"])
    signature = dict(
        raw=[pixels(rgb[:EARLY_END]), pixels(rgb[EARLY_END:RESET]), pixels(rgb[RESET:])],
        processed=[pixels(data[:a]), pixels(data[a:b]), pixels(data[b:])],
        receipt=digest(receipt),
        layout=digest(
            [
                receipt["input_ids_sha256"],
                receipt["tags"],
                receipt["grid"],
                receipt["answer_ids"],
                row["indices"],
                PROMPT,
            ]
        ),
    )
    return feed, receipt["answer_ids"], spans, signature


def verify_block(rows):
    grid = {(r["strength"], r["pad"]): r for r in rows}
    need(
        len(rows) == len(grid) == 4 and set(grid) == {(s, p) for s in (0, 1) for p in ("NEAR", "FAR")},
        "incomplete factorial",
    )
    need(len({r["family"] for r in rows}) == len({r["split"] for r in rows}) == 1, "mixed scene")
    need(len({r["inputs"][v]["layout"] for r in rows for v in VIEWS}) == 1, "prompt or timing mismatch")
    for r in rows:
        need(r["gold"] == (r["strength"] == int(r["pad"] == "FAR")), "contact label mismatch")
    for s in (0, 1):
        need(grid[s, "NEAR"]["e"] == grid[s, "FAR"]["e"], "elasticity mismatch")
    need(grid[0, "NEAR"]["e"] < grid[1, "NEAR"]["e"], "reversed intervention")
    for kind in ("raw", "processed"):
        for r in rows:
            visible, blank = [r["inputs"][v][kind] for v in VIEWS]
            need(visible[1:] == blank[1:] and visible[0] != blank[0], "B3 mismatch")
        need(len({r["inputs"]["B3"][kind][0] for r in rows}) == 1, "early leakage")
        for pad in ("NEAR", "FAR"):
            a, b = [grid[s, pad]["inputs"]["M_mid"][kind] for s in (0, 1)]
            need(a[0] != b[0] and a[1:] == b[1:], "late mismatch or no early change")
        for s in (0, 1):
            a, b = [grid[s, p]["inputs"]["M_mid"][kind] for p in ("NEAR", "FAR")]
            need(a[:2] == b[:2] and a[2] != b[2], "early mismatch or no pad change")


def audit(proc):
    transfer = screen_transfer()
    groups = defaultdict(list)
    owners = {}
    for source, (count, sha) in SOURCES.items():
        path = ROOT / source / PATHS["scene_manifest"]
        need(file_sha(path) == sha, f"changed source {source}")
        scenes = read(path)
        need(len(scenes["rows"]) == count * 4, "wrong scene count")
        for x in scenes["rows"]:
            block = x["block"]
            split = split_name(source, block)
            need(
                x["gold"] == x["check"]["gold"] and x["impact"] > PHYSICAL["first_launch_end"] / FPS,
                "physics mismatch",
            )
            row = dict(
                source=source,
                split=split,
                indices=scenes["indices"],
                family=digest(x["params"]),
                **{k: x[k] for k in ("i", "block", "strength", "pad", "gold", "sha", "e", "obs")},
            )
            row["inputs"] = {v: encode(proc, row, v)[-1] for v in VIEWS}
            group = f"{source}/{block}"
            for token in (
                row["family"],
                row["sha"],
                row["inputs"]["M_mid"]["raw"][0],
                row["inputs"]["M_mid"]["raw"][2],
            ):
                need(owners.setdefault(token, group) == group, "duplicate scene across groups")
            groups[group].append(row)
        print("checked", source, count, flush=True)
    for rows in groups.values():
        verify_block(rows)
    need(len(groups) == sum(n for n, _ in SOURCES.values()), "wrong block count")
    return dict(schema=1, transfer=transfer, prompt=PROMPT, fps=FPS, groups=groups)
