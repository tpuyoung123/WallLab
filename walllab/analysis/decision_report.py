"""Paired scene statistics for locked thresholds and unconstrained greedy decoding."""

from collections import Counter, defaultdict

import numpy as np

from walllab.analysis.calibration import parse_choice
from walllab.analysis.comparison import interval, margin
from walllab.config.core import digest, file_sha, need, read, write


def sign_pvalue(scene_scores):
    """One-sided exact test. Under the null swap contact labels for both pads per family."""
    # Four binary outcomes, with half credit for ties, give integer eighths.
    values = np.asarray(scene_scores) * 8 - 4
    need(np.allclose(values, np.rint(values)), "expected four cells with half ties")
    counts = Counter({0: 1})
    for x in values.astype(int):
        next_counts = Counter()
        for score, n in counts.items():
            next_counts[score + x] += n
            next_counts[score - x] += n
        counts = next_counts
    return sum(n for score, n in counts.items() if score >= round(values.sum())) / sum(counts.values())


def holm(tests):
    adjusted = 0.0
    for i, entry in enumerate(sorted(tests, key=lambda x: x["p_one_sided"])):
        adjusted = max(adjusted, min(1.0, (len(tests) - i) * entry["p_one_sided"]))
        entry["p_holm"] = adjusted


def score_block(rows, method, threshold):
    need(
        len(rows) == 4
        and len({r["family"] for r in rows}) == 1
        and {(s, p) for s in (0, 1) for p in ("NEAR", "FAR")} == {(r["strength"], r["pad"]) for r in rows},
        "invalid factorial",
    )
    correct = []
    predicted = []
    for r in rows:
        need(r["gold"] == (r["strength"] == int(r["pad"] == "FAR")), "wrong factorial label")
        if method == "generated":
            answer = parse_choice(r["text"])
            need(answer == r["answer"], "answer parsing drift")
            credit = float(answer == r["gold"])
        else:
            cut = threshold if method == "calibrated" else 0.0
            delta = margin(r["logits"]) - cut
            answer = None if delta == 0 else delta > 0
            credit = 0.5 if answer is None else float(answer == r["gold"])
        correct.append(credit)
        predicted.append(answer)
    cell = dict(
        accuracy=np.mean(correct),
        strict_group=float(min(correct) == 1),
        yes=predicted.count(True) / 4,
        no=predicted.count(False) / 4,
        undecided=predicted.count(None) / 4,
    )
    for pad in ("NEAR", "FAR"):
        ix = [i for i, r in enumerate(rows) if r["pad"] == pad]
        cell[pad] = np.mean([correct[i] for i in ix])
        cell[pad + "_both"] = float(all(correct[i] == 1 for i in ix))
        cell[pad + "_yes"] = sum(predicted[i] is True for i in ix) / len(ix)
    for gold, label in [(True, "positive"), (False, "negative")]:
        cell[label] = np.mean([v for v, r in zip(correct, rows) if r["gold"] == gold])
    if method != "generated":
        for decision in (True, False):
            cell["tie_to_" + str(decision)] = np.mean(
                [(decision if a is None else a) == r["gold"] for a, r in zip(predicted, rows)]
            )
    return cell


def compare(d):
    cfg = read(d / "config.resolved.json")
    plan = read(d / "plan.json")
    lock = read(d / "thresholds.json")
    need(lock["config"] == digest(cfg) and plan["thresholds"] == digest(lock), "changed threshold")
    spec = cfg["calibration"]
    need(len(plan["groups"]) == spec["groups"], "missing scenes")
    stats = cfg["statistics"]
    methods = ("raw", "calibrated", "generated")
    views = cfg["dataset"]["views"]
    (baseline,) = [k for k, v in cfg["models"].items() if "adapter" not in v]
    data = defaultdict(list)
    summaries = []
    tests = []
    sources = {}
    diagnostics = {}
    signatures = {}
    for name in cfg["models"]:
        folder = d / name
        meta = read(folder / "run.json")
        done = read(folder / "complete.json")
        need(
            meta["plan"] == digest(plan)
            and meta["model"] == name
            and done["completed"] == len(done["hashes"]) == len(plan["groups"]),
            "run metadata mismatch",
        )
        sources[name] = digest([meta, done])
        cutoff = lock["models"][name]["threshold"]
        records = defaultdict(list)
        for i, (key, group) in enumerate(plan["groups"].items()):
            f = folder / f"block_{i:04d}.json"
            need(file_sha(f) == done["hashes"][f.name], "changed samples")
            result = read(f)
            need(result["group"] == key, "scene mismatch")
            rows = result["samples"]
            expected = [(v, x) for v in views for x in group]
            for r, (v, x) in zip(rows, expected, strict=True):
                need(
                    r["input_sha256"] == digest(x["inputs"][v])
                    and r["view"] == v
                    and all(r[k] == x[k] for k in ("i", "split", "family", "pad", "gold", "strength")),
                    "unpaired inputs",
                )
                sig = (meta["code"], r["answer_ids"])
                need(signatures.setdefault(v, sig) == sig, "model code or candidate IDs changed")
                records[v].append(r)
            for v in views:
                block = [r for r in rows if r["view"] == v]
                if v == "B3":
                    for pad in ("NEAR", "FAR"):
                        a, b = [r for r in block if r["pad"] == pad]
                        need(
                            all(a[k] == b[k] for k in ("input_sha256", "logits", "token_ids")),
                            "B3 leakage or drift",
                        )
                for method in methods:
                    data[name, v, method].append(score_block(block, method, cutoff))
        diagnostics[name] = {
            v: dict(
                n=len(rows),
                outputs=Counter(r["text"] for r in rows),
                unfinished=sum(not r["finished"] for r in rows),
                first_tokens=Counter(r["first_token"] for r in rows),
                first_outside=sum(r["token_ids"][0] not in r["answer_ids"] for r in rows),
                max_step_drift=max(abs(margin(r["first_logits"]) - margin(r["logits"])) for r in rows),
            )
            for v, rows in records.items()
        }
    for (name, v, method), cells in data.items():
        row = dict(model=name, view=v, method=method)
        for metric in cells[0]:
            values = [float(x[metric]) for x in cells]
            row[metric] = interval(values, stats)
            if metric == "accuracy":
                if method != "generated" or not any(x["undecided"] for x in cells):
                    row["p_one_sided"] = sign_pvalue(values)
                else:
                    row["p_one_sided"] = 1.0
                if v == spec["fit_view"] and method in ("calibrated", "generated"):
                    tests.append(row)
            if metric in ("accuracy", "NEAR", "FAR", "strict_group"):
                for label, ref in [
                    ("minus_raw", data[name, v, "raw"]),
                    ("minus_base", data[baseline, v, method]),
                ]:
                    row[metric][label] = interval([value - y[metric] for value, y in zip(values, ref)], stats)
        summaries.append(row)
    holm(tests)
    write(
        d / "comparison.json",
        dict(plan=digest(plan), sources=sources, stats=stats, diagnostics=diagnostics, results=summaries),
    )
    print("Verified", len(summaries), "conditions", d / "comparison.json")
