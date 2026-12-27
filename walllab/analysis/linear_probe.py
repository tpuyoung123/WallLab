"""Fit frozen linear readouts on training families only and replay paired effects."""

from collections import defaultdict

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from walllab.config.core import file_sha, need, read, write
from walllab.config.settings import ANALYSIS

VIEWS = tuple(ANALYSIS["dataset"]["views"])
BINARY = tuple(ANALYSIS["binary"])
CONTINUOUS = tuple(ANALYSIS["continuous"])
STATS = ANALYSIS["statistics"]
PROBE = ANALYSIS["probe"]


def targets(rows):
    return np.asarray(
        [
            [r["strength"], int(r["pad"] == "FAR"), int(r["gold"]), *(r["obs"][k] for k in CONTINUOUS)]
            for r in rows
        ],
        dtype=float,
    )


def probe(
    rows,
    features,
    layers,
    regions,
    seed=STATS["seed"],
    alpha=PROBE["alpha"],
    threshold=PROBE["threshold"],
    targets_to_report=None,
    cross_time=PROBE["cross_time"],
    scene_scores=None,
):
    """M_mid-trained ridge classifiers/regressors. Fixed alpha; no test selection."""
    families = {}
    for r in rows:
        need(families.setdefault(r["family"], r["split"]) == r["split"], "family leakage")
    need(
        features.shape[:3] == (len(rows), len(layers), len(regions))
        and features.ndim == 4
        and np.isfinite(features).all(),
        "bad features",
    )
    y = targets(rows)

    def mask(split, view):
        ix = np.array([r["split"] == split and r["view"] == view for r in rows])
        need(ix.any(), "empty split")
        return ix

    train = mask("train", VIEWS[0])
    labels = y[train]
    # Shuffle whole scene labels, then shuffle cells within each
    # scene. Pure permutations of identically ordered factorials leave labels fixed.
    groups = defaultdict(list)
    for i, r in enumerate(r for r in rows if r["split"] == "train" and r["view"] == VIEWS[0]):
        groups[r["family"]].append(i)
    rng = np.random.default_rng(seed)
    shuffled = np.empty_like(labels)
    for dest, src in zip(groups.values(), rng.permutation(list(groups.values()))):
        shuffled[dest] = labels[rng.permutation(src)]
    outputs = []
    for il, layer in enumerate(layers):
        for ir, region in enumerate(regions):
            x = features[train, il, ir].astype(float)
            scale = StandardScaler().fit(x)
            fit = Ridge(alpha=alpha, solver=ANALYSIS["solver"]).fit(
                scale.transform(x), np.hstack([labels, shuffled])
            )
            for jr, dest in enumerate(regions):
                if ir != jr and (region != "early" or not cross_time):
                    continue
                for split in ("dev", "test"):
                    for view in VIEWS:
                        ix = mask(split, view)
                        pred = fit.predict(scale.transform(features[ix, il, jr].astype(float)))
                        for control, est in zip(("true", "shuffled"), np.hsplit(pred, 2)):
                            accuracy = (est[:, : len(BINARY)] >= threshold) == y[ix, : len(BINARY)]
                            mae = np.abs(est[:, len(BINARY) :] - y[ix, len(BINARY) :])
                            if scene_scores is not None and split == "test" and region == dest:
                                families = [rows[i]["family"] for i in np.flatnonzero(ix)]
                                for names, values in ((BINARY, accuracy), (CONTINUOUS, mae)):
                                    for target, column in zip(names, values.T):
                                        if targets_to_report and target not in targets_to_report:
                                            continue
                                        cells = defaultdict(list)
                                        for family, value in zip(families, column):
                                            cells[family].append(value)
                                        key = (f"probe/{region}/{control}/{target}", layer, view, "all")
                                        scene_scores[key] = {k: float(np.mean(v)) for k, v in cells.items()}
                            outputs.append(
                                dict(
                                    layer=layer,
                                    trained_on=region,
                                    read_at=dest,
                                    split=split,
                                    view=view,
                                    labels=control,
                                    n=int(ix.sum()),
                                    accuracy=dict(zip(BINARY, accuracy.mean(0).tolist())),
                                    mae=dict(zip(CONTINUOUS, mae.mean(0).tolist())),
                                )
                            )
    if targets_to_report:
        for record in outputs:
            for metric in ("accuracy", "mae"):
                record[metric] = {k: v for k, v in record[metric].items() if k in targets_to_report}
    return outputs


def summarize(effects, seed=STATS["seed"], bootstrap=STATS["bootstrap"], confidence=STATS["confidence"]):
    cells = defaultdict(lambda: defaultdict(list))
    for e in effects:

        def margin(pair):
            return pair[0] - pair[1]

        need(e["self_patch"] == e["fixed_early"] == e["baseline"], "identity control failed")
        sign = 1 if e["donor_gold"] else -1
        delta = sign * (margin(e["patched"]) - margin(e["baseline"]))
        need(delta == e["signed_delta"] and np.isfinite(delta), "effect drift")
        need(e["view"] != "B3" or delta == 0, "B3 drift")
        total = sign * (margin(e["donor_baseline"]) - margin(e["baseline"]))
        control = sign * (margin(e.get("shuffled", e["baseline"])) - margin(e["baseline"]))
        need(e["view"] != "B3" or control == 0, "B3 control drift")
        cells[e["layer"], e["view"], e["pad"]][e["family"]].append((delta, total, delta - control))
    out = []
    bounds = [0.025, 0.975] if confidence == 0.95 else [(1 - confidence) / 2, (1 + confidence) / 2]
    for (layer, view, pad), groups in cells.items():
        need(all(len(x) == 2 for x in groups.values()), "missing reverse direction")
        x = np.array(list(groups.values())).mean(1)
        rng = np.random.default_rng(seed)
        draws = x[rng.integers(len(x), size=(bootstrap, len(x)))].mean(1)
        out.append(
            dict(
                layer=layer,
                view=view,
                pad=pad,
                scenes=len(groups),
                signed_patch=float(x[:, 0].mean()),
                signed_input=float(x[:, 1].mean()),
                minus_shuffled=float(x[:, 2].mean()),
                ci95_minus_shuffled=np.quantile(draws[:, 2], bounds).tolist(),
                ci95_patch=np.quantile(draws[:, 0], bounds).tolist(),
                ci95_input=np.quantile(draws[:, 1], bounds).tolist(),
            )
        )
    for cell in out:
        if any("shuffled" not in e for e in effects):
            del cell["minus_shuffled"], cell["ci95_minus_shuffled"]
        if confidence != 0.95:
            for k in list(cell):
                if k.startswith("ci95_"):
                    cell["interval_" + k[5:]] = cell.pop(k)
    return out


def replay(d, scene_scores=None):
    hashes = read(d / "hashes.json")
    for name in ("run.json", "samples.json", "effects.json", "features.npy"):
        need(file_sha(d / name) == hashes[name], f"changed {name}")
    meta = read(d / "run.json")
    rows, effects = read(d / "samples.json"), read(d / "effects.json")
    x = np.load(d / "features.npy", allow_pickle=False)
    n = sum(r["split"] == "test" for r in rows)
    need(
        len(rows) == 4 * len(VIEWS) * len(meta["groups"]) and len(effects) == n * len(meta["patch_layers"]),
        "incomplete experiment",
    )
    experiment = meta.get("experiment", {})
    stats = experiment.get("statistics", STATS)
    p = experiment.get("linear_probe", PROBE)
    alpha = p["alpha"]
    scores = (
        probe(
            rows,
            x,
            meta["layers"],
            meta["regions"],
            stats["seed"],
            alpha,
            p["threshold"],
            p["targets"],
            p["cross_time"],
            scene_scores,
        )
        if p["enabled"]
        else []
    )
    summary = summarize(effects, **stats)
    report = dict(
        smoke=meta["smoke"], source=hashes, seed=stats["seed"], alpha=alpha, probes=scores, patching=summary
    )
    if experiment:
        report.update(statistics=stats, knockout=knockout_summary(rows, experiment))
    write(d / "report.json", report)
    print("samples", len(rows), "readouts", len(scores), "bidirectional patch calls", len(effects))


def knockout_summary(rows, experiment):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] != "test":
            continue
        entries = row.get("knockout", [])
        need([x["layer"] for x in entries] == experiment["attention_knockout"]["layers"], "missing knockout")
        for x in entries:

            def margin(v):
                return v[0] - v[1]

            drift = margin(x["identity"]) - margin(x.get("baseline", row["logits"]))
            shift = margin(x.get("baseline", row["logits"])) - margin(row["logits"])
            delta = (1 if row["gold"] else -1) * (margin(x["identity"]) - margin(x["blocked"]))
            groups[row["view"], x["layer"], x["target"]].append((abs(drift), delta, abs(shift)))
    return [
        dict(
            view=v,
            layer=i,
            target=t,
            n=len(a),
            max_identity_drift=max(x for x, _, _ in a),
            max_backend_shift=max(z for _, _, z in a),
            identity_exact=all(x == 0 for x, _, _ in a),
            mean_gold_margin_drop=float(np.mean([y for _, y, _ in a])),
        )
        for (v, i, t), a in groups.items()
    ]
