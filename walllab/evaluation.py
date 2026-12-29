"""Paired binary video evaluation. Only development rows fit the global cutoff."""

import math
import re
from collections import defaultdict
from statistics import mean

from .config import digest, file_sha, need, read
from .model import prepare


def generated(text, labels):
    hits = [x for x in labels if re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", text, re.I)]
    return hits[0] if len(hits) == 1 else None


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


def quartet_factor(c):
    g = c.get("mapping", {})
    return g["factor"] if g.get("enabled") else "restitution"


def metrics(rows, predictions, factor="restitution"):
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
    full = []
    for group in groups.values():
        cells = {(r.get("truth", {}).get(factor, r.get("strength")), r.get("pad")) for r, _ in group}
        levels = {s for s, _ in cells}
        if (
            len(group) == 4
            and len(levels) == 2
            and None not in levels
            and cells == {(s, p) for s in levels for p in ("NEAR", "FAR")}
        ):
            full.append(all(ok for _, ok in group))
    return dict(
        n=len(rows),
        accuracy=mean(correct),
        invalid=predictions.count(None),
        by_pad={p: mean(v) for p, v in pads.items()},
        quartets=len(full),
        all_four=mean(full) if full else None,
    )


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
            k: metrics(test, x, quartet_factor(c)) for k, x in methods.items()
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
    if "key" in run:
        need(
            all(file_sha(folder / name) == receipt[name] for name in ["run.json", "predictions.json"]),
            "run or predictions changed",
        )
        return behavior(run["config"], run["records"], pred)
    need(digest([run, pred]) == receipt["sha256"], "run or predictions changed")
    return evaluate(run["config"], run["records"], pred)


def compare(left, right):
    x, y = (read(p / "run.json") for p in (left, right))
    need(x["records"] == y["records"] and x["pixels"] == y["pixels"], "different test data")
    if "key" in x or "key" in y:
        need(
            "key" in x
            and "key" in y
            and x["config"]["analysis"]["batch_size"] == y["config"]["analysis"]["batch_size"],
            "different collection mode or batch size",
        )
    for k in ["data", "prompt", "answers", "inference"]:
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


def cluster_interval(values, groups, repeats, seed):
    """Equal weight for every independent group, paired bootstrap for differences."""
    import numpy as np

    buckets = defaultdict(list)
    for group, x in zip(groups, values, strict=True):
        buckets[group].append(x)
    means = np.asarray([np.mean(x, axis=0) for x in buckets.values()])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(means), (repeats, len(means)))
    return np.quantile(means[idx].mean(1), [0.025, 0.975], axis=0).tolist()


def behavior(c, records, pred):
    """Freeze one global cutoff on development rows before stratifying by domain."""
    selected = [p for p in pred]
    if not c["inference"]["calibrate"]:
        tests = {r["id"] for r in records if r["split"] == "test"}
        selected = [p for p in pred if p["id"] in tests]
    result = evaluate(c, records, selected)
    labels = c["answers"]
    by_id = {r["id"]: r for r in records}
    blocks = defaultdict(list)
    for p in selected:
        row = by_id[p["id"]]
        if row["split"] == "test":
            blocks[(row.get("domain", "test"), p["view"])].append({**p, **row})
    result["domains"] = {}
    for (domain, v), block in blocks.items():
        groups = [r.get("cluster", r.get("group", r["id"])) for r in block]
        out = {}
        methods = dict(raw=[labels[int(r["margin"] < 0)] for r in block])
        if "threshold" in result:
            methods["calibrated"] = [labels[int(r["margin"] < result["threshold"])] for r in block]
        if c["inference"]["generate"]:
            methods["generated"] = [generated(r["text"], labels) for r in block]
        for name, predictions in methods.items():
            correct = [r["answer"] == p for r, p in zip(block, predictions, strict=True)]
            out[name] = dict(
                **metrics(block, predictions, quartet_factor(c)),
                positive_rate=predictions.count(labels[0]) / len(block),
                ci=cluster_interval(correct, groups, c["analysis"]["bootstrap"], c["seed"]),
            )
        out["signed_margin"] = mean(r["margin"] * (1 if r["answer"] == labels[0] else -1) for r in block)
        out["tie_rate"] = mean(r["margin"] == 0 for r in block)
        result["domains"].setdefault(domain, {})[v] = out
    return result


def sign_probability(group_totals):
    """Exact upper tail for independent sign flips of integer group sums."""
    from collections import Counter

    need(len(group_totals) and all(int(v) == v for v in group_totals), "integer scene totals required")
    counts = {0: 1}
    for value in group_totals:
        nxt = Counter()
        for total, n in counts.items():
            nxt[total + int(value)] += n
            nxt[total - int(value)] += n
        counts = nxt
    observed = sum(group_totals)
    return sum(n for total, n in counts.items() if total >= observed) / 2 ** len(group_totals)


def holm(ps):
    """Step-down family-wise p-value adjustment, returned in input order."""
    need(all(0 <= p <= 1 for p in ps), "invalid p-value")
    adjusted = [0.0] * len(ps)
    previous = 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        previous = max(previous, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = previous
    return adjusted
