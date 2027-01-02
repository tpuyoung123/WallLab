"""Physion++ video evaluation, matched-pair ranking, and 3-line readout scoring."""

import math
import re
from collections import defaultdict
from statistics import mean

from .config import digest, need, read
from .model import prepare


def generated(text, labels):
    m = re.search(r"ANSWER\s*:\s*([^\n\r]+)", text, re.I)
    haystack = m.group(1) if m else text
    hits = [x for x in labels if re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", haystack, re.I)]
    return hits[0] if len(hits) == 1 else None


def parse_readout(text, labels):
    m_e = re.search(r"EARLY_REBOUND\s*:\s*(NEAR|FAR|OCCLUDED)\b", text, re.I)
    m_p = re.search(r"LATE_PAD\s*:\s*(NEAR|FAR)\b", text, re.I)
    ans = generated(text, labels)
    return (
        m_e.group(1).upper() if m_e else None,
        m_p.group(1).upper() if m_p else None,
        ans,
    )


def fit(dev, labels):
    need(
        dev and all(r["split"] == "dev" for r in dev) and {r["answer"] for r in dev} == set(labels),
        "need both labels on dev only",
    )
    xs = sorted({r["margin"] for r in dev})
    candidates = [0.0, xs[0], math.nextafter(xs[-1], math.inf)] + [(a + b) / 2 for a, b in zip(xs, xs[1:])]

    def key(t):
        return (sum(labels[int(r["margin"] < t)] == r["answer"] for r in dev), -abs(t))

    return max(candidates, key=key)


def metrics(rows, predictions, labels=None):
    correct = []
    groups = defaultdict(list)
    pads = defaultdict(list)
    for r, p in zip(rows, predictions, strict=True):
        ok = r["answer"] == p
        correct.append(ok)
        if "pad" in r:
            pads[r["pad"]].append(ok)
        if "group" in r:
            groups[r["group"]].append((r, ok))
    pair_both = []
    pair_ranks = []
    pair_margins = []
    for group in groups.values():
        if len(group) == 2 and len({r["answer"] for r, _ in group}) == 2:
            pair_both.append(all(ok for _, ok in group))
            if labels is not None and all("margin" in r for r, _ in group):
                pos = [r for r, _ in group if r["answer"] == labels[0]]
                neg = [r for r, _ in group if r["answer"] == labels[1]]
                if len(pos) == 1 and len(neg) == 1:
                    dm = pos[0]["margin"] - neg[0]["margin"]
                    pair_margins.append(dm)
                    pair_ranks.append(1.0 if dm > 0 else (0.5 if dm == 0 else 0.0))
    out = dict(
        n=len(rows),
        accuracy=mean(correct),
        invalid=predictions.count(None),
        by_pad={p: mean(v) for p, v in pads.items()},
    )
    if pair_both:
        out["pairs"] = len(pair_both)
        out["both_correct"] = mean(pair_both)
        if pair_ranks:
            out["pair_rank"] = mean(pair_ranks)
            out["aligned_margin"] = mean(pair_margins)
    if labels is not None and any(
        isinstance(r.get("text"), str) and "EARLY_REBOUND:" in r["text"] for r in rows
    ):
        parsed = [parse_readout(r.get("text", ""), labels) for r in rows]
        valid = [all(x is not None for x in item) for item in parsed]
        occ = [e == "OCCLUDED" for e, _, _ in parsed]
        pad_ok = [p == r["pad"] for (_, p, _), r in zip(parsed, rows) if "pad" in r]
        early_ok = [
            e == ("FAR" if r["truth"]["early_far"] else "NEAR")
            for (e, _, _), r in zip(parsed, rows)
            if "early_far" in r.get("truth", {})
        ]
        sc = [
            (e == p) == (a == labels[0])
            for e, p, a in parsed
            if e in ("NEAR", "FAR") and p in ("NEAR", "FAR") and a in labels
        ]
        out["readout"] = dict(
            format_rate=mean(valid),
            occluded_rate=mean(occ),
            pad_accuracy=mean(pad_ok) if pad_ok else None,
            early_accuracy=mean(early_ok) if early_ok else None,
            self_consistency=mean(sc) if sc else None,
        )
    return out


def evaluate(c, records, pred):
    labels = c["answers"]
    settings = c["inference"]
    expected = {
        (r["id"], v)
        for r in records
        if r["split"] == "test" or (settings["calibrate"] and r["split"] == "dev")
        for v in c["data"]["views"]
    }
    need(
        len(pred) == len(expected) and {(r["id"], r["view"]) for r in pred} == expected,
        "missing or duplicate prediction",
    )
    lookup = {r["id"]: r for r in records}
    rows = []
    for p in pred:
        need(math.isfinite(p["margin"]) and p["margin"] == p["logits"][0] - p["logits"][1], "invalid margin")
        rows.append({**p, **lookup[p["id"]]})
    result = {}
    if settings["calibrate"]:
        result["threshold"] = fit([r for r in rows if r["split"] == "dev"], labels)
    for v in c["data"]["views"]:
        test = [r for r in rows if r["view"] == v and r["split"] == "test"]
        need(test, "missing test split")
        methods = {"raw": [labels[int(r["margin"] < 0)] for r in test]}
        if settings["calibrate"]:
            methods["calibrated"] = [labels[int(r["margin"] < result["threshold"])] for r in test]
        if settings["generate"]:
            methods["generated"] = [generated(r["text"], labels) for r in test]
        result.setdefault("views", {})[v] = {
            k: metrics(test, x, labels=labels) for k, x in methods.items()
        }
    return result


def infer(engine, c, records):
    pred = []
    for r in records:
        if r["split"] == "train" or (r["split"] == "dev" and not c["inference"]["calibrate"]):
            continue
        for name in c["data"]["views"]:
            x, info = prepare(engine.proc, c, r, name)
            pred.append(dict(id=r["id"], view=name, **info, **engine.predict(x, info, c["inference"])))
    return pred


def replay(folder):
    run = read(folder / "run.json")
    pred = read(folder / "predictions.json")
    receipt = read(folder / "receipt.json")
    need(digest([run, pred]) == receipt["sha256"], "run or predictions changed")
    return evaluate(run["config"], run["records"], pred)


def compare(left, right):
    x, y = (read(p / "run.json") for p in (left, right))
    need(x["records"] == y["records"] and x["pixels"] == y["pixels"], "different test data")
    for k in ("data", "prompt", "answers", "inference"):
        need(x["config"][k] == y["config"][k], f"different {k}")

    def inputs(path):
        return {
            (p["id"], p["view"]): (p["input_sha"], p["pixel_sha"], p["answer_ids"])
            for p in read(path / "predictions.json")
        }

    need(inputs(left) == inputs(right), "different model inputs")
    a, b = (replay(p)["views"] for p in (left, right))
    return {
        v: {k: b[v][k]["accuracy"] - m["accuracy"] for k, m in methods.items()} for v, methods in a.items()
    }
