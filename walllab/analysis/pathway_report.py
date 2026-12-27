"""Replay complete, paired scenes, keeping diagnostic and confirmation cohorts separate."""

from collections import defaultdict

import numpy as np

from walllab.analysis.comparison import interval, margin, measurements
from walllab.analysis.linear_probe import summarize
from walllab.config.core import digest, file_sha, need, read, write


def block_scores(rec, cfg):
    rows = rec["samples"]
    effects = rec["effects"]
    summarize(effects, **cfg["statistics"])
    layers = cfg["activation_patching"]["layers"]
    expected = {(r["view"], r["i"], layer) for r in rows for layer in layers}
    need({(e["view"], e["recipient"], e["layer"]) for e in effects} == expected, "missing intervention")
    result = {
        k: next(iter(v.values()))
        for k, v in measurements([dict(r, knockout=[]) for r in rows], effects).items()
    }
    grouped = defaultdict(list)

    def put(r, k, v, layer=None):
        for pad in ("all", r["pad"]):
            grouped[k, layer, r["view"], pad].append(v)

    for r in rows:
        sign = 1 if r["gold"] else -1
        native = margin(r["logits"])
        put(r, "native/margin", native)
        need(list(r["prefixes"]) == cfg["followup"]["prefixes"], "missing prefix")
        for name, score in r["prefixes"].items():
            shift = margin(score["logits"])
            put(r, name + "/margin", shift)
            put(r, name + "/yes", float(shift > 0))
            put(r, name + "/tie", float(shift == 0))
            put(r, name + "/accuracy", (1 + sign * np.sign(shift)) / 2)
            put(r, name + "/accuracy_change", sign * (np.sign(shift) - np.sign(native)) / 2)
        need(
            [(k["layer"], k["target"]) for k in r["paths"]]
            == [
                (layer, t)
                for layer in cfg["attention_knockout"]["layers"]
                for t in cfg["followup"]["targets"]
            ],
            "missing pathway",
        )
        for k in r["paths"]:
            need(k["identity"] == k["baseline"] and 0 <= k["overlap"] < k["edges"], "control failed")
            layer = k["layer"]
            target = k["target"]
            put(r, "drop/" + target, sign * (margin(k["identity"]) - margin(k["blocked"])), layer)
            put(r, "net/" + target, sign * (margin(k["random"]) - margin(k["blocked"])), layer)
            put(r, "overlap/" + target, k["overlap"] / k["edges"], layer)
        for e in [e for e in effects if e["view"] == r["view"] and e["recipient"] == r["i"]]:
            put(r, "donor_correct_after_patch", float(-sign * margin(e["patched"]) > 0), e["layer"])
            put(r, "changed_choice", float(np.sign(native) != np.sign(margin(e["patched"]))), e["layer"])
    for key, values in grouped.items():
        result[key] = float(np.mean(values))
        if key[0].endswith("/accuracy"):
            result[key[0] + "/strict_group", *key[1:]] = float(min(values) == 1)
    return result


def compare(d):
    cfg = read(d / "config.resolved.json")
    plan = read(d / "plan.json")
    need(plan["config"] == digest(cfg), "configuration drift")
    (baseline,) = [n for n, m in cfg["models"].items() if "adapter" not in m]
    data = defaultdict(lambda: defaultdict(dict))
    signatures = {}
    provenance = {}
    for model in cfg["models"]:
        path = d / model
        meta = read(path / "run.json")
        complete = read(path / "complete.json")
        need(
            meta["model"] == model
            and meta["plan"] == digest(plan)
            and complete["completed"] == len(plan["groups"]) == len(complete["hashes"]),
            "incomplete run",
        )
        provenance[model] = digest([meta, complete])
        for i, (key, items) in enumerate(plan["groups"].items()):
            filename = f"block_{i:04d}"
            file = path / (filename + ".json")
            need(file_sha(file) == complete["hashes"][file.name], "block drift")
            rec = read(file)
            need(
                rec["group"] == key and rec["features"] == file_sha(path / (filename + ".npy")),
                "feature drift",
            )
            expected = [(v, x) for v in cfg["dataset"]["views"] for x in items]
            controls = []
            for r, (v, x) in zip(rec["samples"], expected, strict=True):
                need(
                    r["view"] == v
                    and r["input_sha256"] == digest(x["inputs"][v])
                    and all(r[k] == x[k] for k in ("family", "pad", "i", "strength", "gold", "split", "obs")),
                    "input drift",
                )
                controls.append(
                    [
                        [s["ids"] for s in r["prefixes"].values()],
                        [
                            (s["layer"], s["target"], s["edges"], s["overlap"], s["control_seed"])
                            for s in r["paths"]
                        ],
                    ]
                )
            signature = digest([controls, meta["code"]])
            need(signatures.setdefault(key, signature) == signature, "unpaired masks or code")
            cohort = "confirmation" if items[0]["source"] == cfg["followup"]["source"] else "diagnostic"
            data[cohort][model][key] = block_scores(rec, cfg)
    out = []
    stats = cfg["statistics"]
    for cohort, models in data.items():
        ref = models[baseline]
        for model, blocks in models.items():
            need(blocks.keys() == ref.keys(), "scene mismatch")
            for metric in next(iter(ref.values())):
                x = [b[metric] for b in blocks.values()]
                delta = [b[metric] - ref[k][metric] for k, b in blocks.items()]
                name, layer, view, pad = metric
                cell = dict(
                    cohort=cohort,
                    model=model,
                    metric=name,
                    layer=layer,
                    view=view,
                    pad=pad,
                    **interval(x, stats),
                )
                if model != baseline:
                    cell["minus_base"] = interval(delta, stats)
                out.append(cell)
    write(d / "comparison.json", dict(plan_sha256=digest(plan), source=provenance, stats=stats, cells=out))
    print(len(out), "matched estimates", d / "comparison.json")
