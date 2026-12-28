"""One manifest and one frame pipeline for every stage."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .config import need


def pixels(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def rows(c):
    path = Path(c["data"]["manifest"])
    records = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    need(records, "empty manifest")
    ids = set()
    splits = {}
    for r in records:
        need(
            {"id", "split", "video", "answer"}
            <= r.keys()
            <= set(
                "id split video answer frames group cluster strength pad prompt target domain truth".split()
            ),
            "invalid manifest fields",
        )
        need(r["split"] in ("train", "dev", "test") and r["answer"] in c["answers"], "invalid split or label")
        need(isinstance(r["id"], str) and r["id"] and r["id"] not in ids, "duplicate or missing ID")
        if "strength" in r:
            need(type(r["strength"]) is int and r["strength"] in [0, 1], "invalid strength")
        if "pad" in r:
            need(r["pad"] in ["NEAR", "FAR"], "invalid pad")
        if "cluster" in r:
            need(isinstance(r["cluster"], str) and r["cluster"], "invalid cluster")
        if "group" in r:
            need(isinstance(r["group"], (str, int)) and str(r["group"]), "invalid group")
        if "domain" in r:
            need(isinstance(r["domain"], str) and r["domain"], "invalid domain")
        if "truth" in r:
            need(
                isinstance(r["truth"], dict)
                and all(type(v) in (float, int) and np.isfinite(v) for v in r["truth"].values()),
                "invalid continuous targets",
            )
        ids.add(r["id"])
        r["video"] = str((path.parent / r["video"]).resolve())
        for key in ("group", "cluster", "video"):
            if key in r:
                need(splits.setdefault((key, r[key]), r["split"]) == r["split"], "cross-split leakage")
        r.setdefault("prompt", c["prompt"])
        r.setdefault("target", r["answer"])
        need(
            all(isinstance(r[k], str) and r[k].strip() for k in ["prompt", "target"]),
            "empty prompt or target",
        )
    return records


def video(r, d):
    path = Path(r["video"])
    indices = d["frames"]
    if path.suffix == ".npy":
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if "frames" in r:
            need(r["frames"] == indices and len(raw) == len(indices), "sampled timestamps differ")
            x = np.array(raw)
        else:
            need(len(raw) > indices[-1], "short video")
            x = raw[indices]
    else:
        import cv2

        need("frames" not in r, "frames metadata only for sampled npy")
        cap = cv2.VideoCapture(str(path))
        selected = []
        try:
            for j in range(indices[-1] + 1):
                need(cap.grab(), f"cannot read frame {j} of {path}")
                if j == indices[len(selected)]:
                    ok, bgr = cap.retrieve()
                    need(ok, "decode failed")
                    selected.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        x = np.stack(selected)
    need(x.ndim == 4 and x.shape[-1] == 3 and x.dtype == np.uint8, "expected THWC RGB uint8")
    return x


def view(x, d, name):
    span = d["views"][name]
    if span is None:
        return x
    y = x.copy()
    for start, end in span if isinstance(span[0], list) else [span]:
        y[start:end] = d["gray"]
    return y


def audit(c, records):
    seen = {}
    receipt = {}
    for r in records:
        x = video(r, c["data"])
        key = pixels(x)
        need(seen.setdefault(key, r["split"]) == r["split"], "identical pixels across splits")
        receipt[r["id"]] = key
    return receipt
