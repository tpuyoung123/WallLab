"""Factorial checks, linear readouts and interventions using the same examples."""

from collections import defaultdict

import numpy as np

from .config import need
from .data import pixels, video, view
from .mechanism import knockout, positions, prefill, shuffled_delta
from .model import prepare


def groups(c, records):
    d, a = c["data"], c["analysis"]
    if not a["patch_layers"]:
        return [[r] for r in records]
    blocks = defaultdict(list)
    for r in records:
        need({"group", "strength", "pad"} <= r.keys(), "analysis requires group, strength and pad")
        blocks[r["group"]].append(r)
    cells = {(s, p) for s in [0, 1] for p in ["NEAR", "FAR"]}
    for block in blocks.values():
        need(
            len(block) == 4 and {(r["strength"], r["pad"]) for r in block} == cells,
            "incomplete factorial group",
        )
        need(
            len({r["prompt"] for r in block}) == 1 and len({r["split"] for r in block}) == 1, "group mismatch"
        )
        early, late = {}, {}
        middle = set()
        for r in block:
            x = view(video(r, d), d, a["view"])
            e, m, last = np.split(x, d["cuts"])
            for table, key, z in [(early, r["strength"], e), (late, r["pad"], last)]:
                h = pixels(z)
                need(table.setdefault(key, h) == h, "unrelated factor changes pixels")
            middle.add(pixels(m))
        need(len(middle) == 1, "uncontrolled middle pixels")
        for name, table in [("early", early), ("late", late)]:
            if a["patch_layers"] and name in a["patch_regions"]:
                need(len(set(table.values())) == 2, f"no visible change in {name}")
    return list(blocks.values())


def probes(features, records, c):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train, test = [np.array([r["split"] == s for r in records]) for s in ["train", "test"]]
    need(train.any() and test.any(), "probes need train and test")
    result = {}
    names = ["answer"]
    if all("pad" in r and "strength" in r for r in records):
        names.extend(["strength", "pad"])
    labels = {k: np.array([r[k] for r in records]) for k in names}
    for key, x in features.items():
        predictions = {}
        for name, y in labels.items():
            need(len(set(y[train])) == 2, "probe requires both classes")
            clf = make_pipeline(StandardScaler(), RidgeClassifier(alpha=c["analysis"]["ridge"]))
            predictions[name] = clf.fit(x[train], y[train]).predict(x[test])
        scores = {name: float(np.mean(p == labels[name][test])) for name, p in predictions.items()}
        if "strength" in labels:
            match = (predictions["strength"] == 1) == (predictions["pad"] == "FAR")
            scores["composed"] = float(np.mean(np.where(match, *c["answers"]) == labels["answer"][test]))
        result[key] = scores
    return result


def analyze(engine, c, blocks, out):
    a = c["analysis"]
    features = defaultdict(list)
    ordered = []
    effects = []
    for block in blocks:
        cases = []
        for r in block:
            feed, info = prepare(engine.proc, c, r, a["view"])
            regions = positions(engine.proc, feed, r["prompt"], c["data"]["cuts"])
            args = (engine.model, feed, info["answer_ids"], regions)
            layers = set(a["probe_layers"])
            if r["split"] == "test":
                layers.update(a["patch_layers"])
            logits, states, bank = prefill(
                *args,
                layers=sorted(layers),
                save_regions=a["patch_regions"] if r["split"] == "test" and a["patch_layers"] else (),
            )
            ordered.append(r)
            for layer in a["probe_layers"]:
                for region, h in zip(regions, states[layer], strict=True):
                    features[f"{layer}_{region}"].append(h.numpy())
            if r["split"] == "test":
                cases.append((r, args, bank, logits, info))
        for r, args, bank, base, info in cases:
            item = dict(id=r["id"], baseline=base, patches=[], knockouts=[])
            if a["knockout_layers"]:
                item["knockouts"] = knockout(args, a, c["seed"])
            for layer in a["patch_layers"]:
                for region in a["patch_regions"]:
                    fixed = "pad" if region == "early" else "strength"
                    [(donor, _, source, _, other)] = [
                        z for z in cases if z[0]["id"] != r["id"] and z[0][fixed] == r[fixed]
                    ]
                    need(
                        info["input_sha"] == other["input_sha"] and info["grid"] == other["grid"],
                        "unaligned donor",
                    )
                    original, change = bank[layer][region], source[layer][region]

                    def patch(value):
                        return prefill(*args, patch=(layer, region, value))[0]

                    need(patch(original) == base, "patch identity failed")
                    item["patches"].append(
                        dict(
                            layer=layer,
                            region=region,
                            donor=donor["id"],
                            identity=base,
                            changed=patch(change),
                            shuffled=patch(shuffled_delta(original, change, c["seed"])),
                        )
                    )
            effects.append(item)
    report = {}
    if features:
        features = {k: np.stack(v) for k, v in features.items()}
        report = probes(features, ordered, c)
        np.savez_compressed(out / "states.npz", ids=[r["id"] for r in ordered], **features)
    return dict(probes=report, effects=effects)
