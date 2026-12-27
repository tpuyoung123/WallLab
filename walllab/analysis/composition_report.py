"""Frozen train-only factor readouts, factorial scoring, and paired intervention tests."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from walllab.analysis import trace
from walllab.analysis.comparison import margin
from walllab.analysis.composition import archive
from walllab.analysis.decision_report import holm, sign_pvalue
from walllab.config.core import HOME, digest, file_sha, need, read, write
from walllab.config.settings import ANALYSIS


def combine(strong, far):
    return np.equal(strong, far)


def labels(rows):
    y = np.asarray([[r["strength"], r["pad"] == "FAR", r["gold"]] for r in rows], dtype=int)
    need(np.array_equal(y[:, 2], combine(y[:, 0], y[:, 1])), "incorrect factorial")
    return y


def training(cfg, plan, name):
    folder, hashes, weights = archive(cfg, name)
    need(
        plan["archives"][name] == hashes and weights == plan["weights"][name],
        "archive drift",
    )
    rows = read(folder / "samples.json")
    x = np.load(folder / "features.npy", allow_pickle=False)
    original = read(HOME / cfg["composition"]["previous"])
    test = {g[0]["family"] for g in plan["groups"].values()}
    result = {}
    for v in trace.VIEWS:
        idx = [i for i, r in enumerate(rows) if r["split"] == "train" and r["view"] == v]
        expected = [r for g in original["groups"].values() for r in g if r["split"] == "train"]
        for i, r in zip(idx, expected, strict=True):
            need(
                r["family"] not in test
                and all(rows[i][k] == r[k] for k in ("family", "i", "gold", "pad", "strength"))
                and rows[i]["input_sha256"] == digest(r["inputs"][v]),
                "training mismatch",
            )
        result[v] = (x[idx], labels(expected))
    return result


def fit(x, y, cfg):
    rng = np.random.default_rng(cfg["statistics"]["seed"])
    shuffled = np.vstack([rng.permutation(group) for group in y.reshape(-1, 4, y.shape[-1])])
    scale = StandardScaler().fit(x.astype(float))
    model = Ridge(alpha=cfg["linear_probe"]["alpha"], solver=ANALYSIS["solver"]).fit(
        scale.transform(x.astype(float)), np.hstack([y, shuffled])
    )

    def predict(a):
        return model.predict(scale.transform(a.reshape(-1, x.shape[-1]).astype(float))).reshape(
            *a.shape[:-1], -1
        )

    return predict


def load_blocks(cfg, plan, folder):
    meta = read(folder / "run.json")
    done = read(folder / "complete.json")
    need(
        meta["model"] == folder.name
        and meta["plan"] == digest(plan)
        and len(plan["groups"]) == done["completed"] == len(done["hashes"]),
        "incomplete worker",
    )
    baseline, post, samples, patches = [], [], [], []
    layers = cfg["hidden_states"]["layers"]
    regions = cfg["composition"]["patch_regions"]
    for i, (key, group) in enumerate(plan["groups"].items()):
        f = folder / f"block_{i:04d}.json"
        need(file_sha(f) == done["hashes"][f.name], "block drift")
        rec = read(f)
        need(
            rec["group"] == key and file_sha(f.with_suffix(".npy")) == rec["features"],
            "feature drift",
        )
        a = np.load(f.with_suffix(".npy"), allow_pickle=False)
        n = len(group)
        need(
            n == 4
            and [(r["strength"], r["pad"]) for r in group]
            == [(strength, pad) for strength in (0, 1) for pad in ("NEAR", "FAR")],
            "grid order",
        )
        rows = rec["samples"]
        for r, (v, x) in zip(rows, [(v, x) for v in trace.VIEWS for x in group], strict=True):
            need(
                r["view"] == v
                and r["input_sha256"] == digest(x["inputs"][v])
                and all(r[k] == x[k] for k in ("family", "split", "i", "strength", "pad", "gold"))
                and r["split"] == "test",
                "pairing",
            )
        for j, r in enumerate(rows):
            need(
                r["prompts"]["early"] == rows[j ^ 1]["prompts"]["early"]
                and r["prompts"]["late"] == rows[j % 2]["prompts"]["late"],
                "factor leakage",
            )
            if j >= n:
                need(
                    r["logits"] == rows[j ^ 2]["logits"]
                    and r["prompts"]["early"] == rows[n]["prompts"]["early"],
                    "B3 leakage",
                )
        for effect, (j, region) in zip(
            rec["effects"], [(j, k) for j in range(n) for k in regions], strict=True
        ):
            donor = rows[j ^ (2 if region == "early" else 1)]
            need(
                effect["region"] == region
                and effect["recipient"] == rows[j]["i"]
                and effect["donor"] == donor["i"]
                and effect["baseline"] == rows[j]["logits"]
                and effect["donor_baseline"] == donor["logits"]
                and effect["layer"] == cfg["activation_patching"]["layers"][0],
                "patch pairing",
            )
        need(
            a.ndim == 3 and np.isfinite(a).all() and a.shape[1] == len(trace.REGIONS),
            "invalid features",
        )
        offset = len(rows) * len(layers)
        baseline.append(a[:offset].reshape(len(trace.VIEWS), n, len(layers), *a.shape[1:]))
        post.append(a[offset:].reshape(n, len(regions), 2, *a.shape[1:]))
        samples.extend(rows)
        patches.extend(rec["effects"])
    return (
        np.stack(baseline),
        np.stack(post),
        samples,
        patches,
        meta["code"],
        digest([meta, done]),
    )


def summarize(x, draw, confidence):
    need(np.isfinite(x).all(), "invalid score")
    tail = (1 - confidence) / 2
    return dict(
        mean=float(x.mean()),
        interval=np.quantile(x[draw].mean(1), [tail, 1 - tail]).tolist(),
    )


def analyze(cfg, plan, folder, draw, signs):
    tr = training(cfg, plan, folder.name)
    x, post, rows, effects, code, source = load_blocks(cfg, plan, folder)
    n = len(x)
    s = cfg["composition"]
    layers = cfg["hidden_states"]["layers"]
    threshold = cfg["linear_probe"]["threshold"]

    def ci(values):
        return summarize(values, draw, cfg["statistics"]["confidence"])

    y = labels(rows).reshape(n, 2, 4, 3)[:, 0]
    yes = y[:, :, 2]
    stats = {}
    predictions = {}
    scores = {}
    probe_rows = []
    tests = []
    causal = []

    def evaluate(name, pred, v, primary=False):
        correct = pred == yes
        record = {
            key: ci(z)
            for key, z in dict(
                accuracy=correct.mean(1),
                near=correct[:, ::2].mean(1),
                far=correct[:, 1::2].mean(1),
                strict=correct.all(1),
                yes=pred.mean(1),
            ).items()
        }
        if primary and v == "M_mid":
            record["p_one_sided"] = sign_pvalue(correct.mean(1))
            tests.append(record)
        key = v + "/" + name
        stats[key] = record
        scores[key] = correct.mean(1)
        predictions[key] = pred.astype(int).tolist()
        return record

    def rule(name, a, b, v):
        r = evaluate(name, combine(a, b), v, True)
        for label, val in dict(
            strength=a == y[:, :, 0],
            pad=b == y[:, :, 1],
            true_strength=combine(y[:, :, 0], b) == yes,
            true_pad=combine(a, y[:, :, 1]) == yes,
            both_wrong=(a != y[:, :, 0]) & (b != y[:, :, 1]),
            strong=a,
            far_pred=b,
        ).items():
            r[label] = ci(val.mean(1))
        predictions[v + "/" + name + "_factors"] = np.stack([a, b], axis=-1).astype(int).tolist()
        return r

    prompts = np.asarray(
        [
            [
                margin(r["prompts"][k]["logits"][0]) - margin(r["prompts"][k]["logits"][1])
                for k in s["patch_regions"]
            ]
            for r in rows
        ]
    ).reshape(n, 2, 4, 2)
    raw = np.array([margin(r["logits"]) for r in rows]).reshape(n, 2, 4)
    for i, v in enumerate(trace.VIEWS):
        out = rule("prompt", prompts[:, i, :, 0] > 0, prompts[:, i, :, 1] > 0, v)
        out["ties"] = (prompts[:, i] == 0).mean(axis=(0, 1)).tolist()
        evaluate("direct", raw[:, i] > 0, v)
    fl = layers.index(s["factor_layer"])
    late = trace.REGIONS.index("late")
    tx, ty = tr["B3"]
    pad = fit(tx[:, fl, late], ty, cfg)(x[:, 1, :, fl, late])[..., 1] >= threshold
    tx, ty = tr["M_mid"]
    for il, layer in enumerate(layers):
        for ir, region in enumerate(trace.REGIONS):
            predict = fit(tx[:, il, ir], ty, cfg)
            pred = predict(x[:, :, :, il, ir])
            for i, v in enumerate(trace.VIEWS):
                if il == fl and region == "early":
                    rule("probe_rule", pred[:, i, :, 0] >= threshold, pad, v)
                if layer == s["downstream_layer"] and region == "last":
                    evaluate("contact", pred[:, i, :, 2] >= threshold, v, True)
                    if v == "M_mid":
                        final = pred[:, i, :, :3]
                        patched = predict(post[:, :, :, :, ir])[..., :3]
                acc = ((pred[:, i] >= threshold) == np.tile(y, (1, 1, 2))).mean(1)
                probe_rows.append(
                    dict(
                        layer=layer,
                        region=region,
                        view=v,
                        metrics=[ci(col) for col in acc.T],
                    )
                )
    out = np.asarray([[margin(e[k]) for k in ("patched", "shuffled")] for e in effects]).reshape(n, 4, 2, 2)
    for i, region in enumerate(s["patch_regions"]):
        donor = y[:, np.arange(4) ^ (2 if region == "early" else 1)]
        for key, base, intervention, target, cut in [
            (
                "factor",
                final[:, :, i],
                patched[:, :, i, :, i],
                donor[:, :, i],
                threshold,
            ),
            (
                "contact",
                final[:, :, 2],
                patched[:, :, i, :, 2],
                donor[:, :, 2],
                threshold,
            ),
            ("output", raw[:, 0], out[:, :, i], donor[:, :, 2], 0),
        ]:
            signed = (2 * target - 1)[:, :, None] * (intervention - base[:, :, None])
            net = signed[:, :, 0] - signed[:, :, 1]
            scene = net.mean(1)
            pred = (intervention > cut) if key == "output" else (intervention >= cut)
            before = (base > cut) if key == "output" else (base >= cut)
            toward = (pred == target[:, :, None]) & (before != target)[:, :, None]
            rec = dict(
                region=region,
                readout=key,
                patched=ci(signed[:, :, 0].mean(1)),
                shuffled=ci(signed[:, :, 1].mean(1)),
                net=ci(scene),
                near=ci(net[:, ::2].mean(1)),
                far=ci(net[:, 1::2].mean(1)),
                donor_before=ci((before == target).mean(1)),
                donor_after=ci((pred[:, :, 0] == target).mean(1)),
                donor_control=ci((pred[:, :, 1] == target).mean(1)),
                toward=int(toward[:, :, 0].sum()),
                control_toward=int(toward[:, :, 1].sum()),
                away=int(((pred[:, :, 0] != target) & (before == target)).sum()),
                p_one_sided=float(
                    (1 + np.count_nonzero(signs @ scene >= scene.sum() - 1e-10)) / (1 + len(signs))
                ),
            )
            causal.append(rec)
            scores["patch/" + region + "/" + key] = scene
    return (
        dict(
            source=source,
            code=code,
            results=stats,
            probes=probe_rows,
            causal=causal,
            predictions=predictions,
        ),
        tests,
        scores,
    )


def compare(d):
    cfg = read(d / "config.resolved.json")
    plan = read(d / "plan.json")
    n = cfg["composition"]["groups"]
    need(
        plan["config"] == digest(cfg) and len(plan["groups"]) == n,
        "configuration mismatch",
    )
    spec = cfg["statistics"]
    rng = np.random.default_rng(spec["seed"])
    draw = rng.integers(n, size=(spec["bootstrap"], n))
    signs = rng.choice([-1.0, 1.0], size=draw.shape)
    reports, tests, causal, scores = {}, [], [], {}
    for name in cfg["models"]:
        report, main, values = analyze(cfg, plan, d / name, draw, signs)
        reports[name] = report
        scores[name] = values
        tests.extend(main)
        causal.extend(report["causal"])
    need(len({x["code"] for x in reports.values()}) == 1, "different inference code")
    holm(tests)
    holm(causal)
    (baseline,) = [k for k, m in cfg["models"].items() if "adapter" not in m]
    for name, values in scores.items():
        reports[name]["minus_base"] = {
            k: summarize(x - scores[baseline][k], draw, spec["confidence"]) for k, x in values.items()
        }
    write(
        d / "comparison.json",
        dict(
            plan=digest(plan),
            models=reports,
            statistics=spec,
            accuracy_tests=len(tests),
            causal_tests=len(causal),
        ),
    )
    print(
        "verified",
        n,
        "families",
        len(tests),
        "accuracy tests",
        len(causal),
        "intervention tests",
    )
