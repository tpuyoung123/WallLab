"""Paired scene-level inference for fully controlled intervention runs."""

from collections import defaultdict

import numpy as np

from walllab.analysis.linear_probe import replay
from walllab.config.core import digest, need, read, write


def interval(values, stats):
    """Draw families, keeping direction, view and model pairings intact."""
    x = np.asarray(values, dtype=float)
    need(len(x) > 0 and np.isfinite(x).all(), "invalid scene values")
    rng = np.random.default_rng(stats["seed"])
    sample = rng.integers(len(x), size=(stats["bootstrap"], len(x)))
    tail = (1 - stats["confidence"]) / 2
    return dict(
        n=len(x), mean=float(x.mean()), interval=np.quantile(x[sample].mean(1), [tail, 1 - tail]).tolist()
    )


def margin(pair):
    return pair[0] - pair[1]


def measurements(rows, effects):
    groups = defaultdict(lambda: defaultdict(list))

    def put(r, layer, metric, value):
        for pad in ("all", r["pad"]):
            groups[metric, layer, r["view"], pad][r["family"]].append(value)

    samples = {}
    for r in rows:
        if r["split"] != "test":
            continue
        key = (r["family"], r["view"], r["i"])
        need(key not in samples, "duplicate sample")
        samples[key] = r
        sign = 1 if r["gold"] else -1
        put(r, None, "gold_margin", sign * margin(r["logits"]))
        put(r, None, "logit_yes_rate", float(margin(r["logits"]) > 0))
        put(r, None, "logit_tie_rate", float(margin(r["logits"]) == 0))
        put(r, None, "logit_accuracy_half_ties", float((1 + np.sign(sign * margin(r["logits"]))) / 2))
        for k in r["knockout"]:
            need(
                k["baseline"] == k["identity"] and 0 <= k["overlap"] <= k["edges"] and k["edges"] > 0,
                "invalid knockout control",
            )
            layer = k["layer"]
            drop = sign * (margin(k["identity"]) - margin(k["blocked"]))
            put(r, layer, "knockout", drop)
            put(r, layer, "knockout_minus_random", sign * (margin(k["random"]) - margin(k["blocked"])))
            put(r, layer, "overlap_fraction", k["overlap"] / k["edges"])
    seen = set()
    for e in effects:
        key = (e["family"], e["view"])
        a, b = [samples[(*key, e[t])] for t in ("recipient", "donor")]
        i = (*key, e["layer"], e["recipient"])
        need(
            i not in seen
            and a["pad"] == b["pad"] == e["pad"]
            and a["gold"] != b["gold"] == e["donor_gold"]
            and a["logits"] == e["baseline"]
            and b["logits"] == e["donor_baseline"],
            "mismatched patch pair",
        )
        seen.add(i)
        sign = 1 if e["donor_gold"] else -1
        put(e, e["layer"], "patch", e["signed_delta"])
        put(e, e["layer"], "patch_minus_shuffled", sign * (margin(e["patched"]) - margin(e["shuffled"])))
        put(e, e["layer"], "input", sign * (margin(e["donor_baseline"]) - margin(e["baseline"])))
    for key, families in groups.items():
        need(all(len(x) == (4 if key[-1] == "all" else 2) for x in families.values()), "unbalanced scene")
    summary = {k: {f: float(np.mean(x)) for f, x in g.items()} for k, g in groups.items()}
    for (metric, layer, view, pad), families in groups.items():
        if metric == "gold_margin":
            summary["all_correct_strict", layer, view, pad] = {
                f: float(min(margins) > 0) for f, margins in families.items()
            }
    return summary


def compare(d):
    cfg = read(d / "config.resolved.json")
    plan = read(d / "plan.json")
    models = cfg["models"]
    baselines = [name for name, m in models.items() if "adapter" not in m]
    need(len(baselines) == 1, "expected one unadapted baseline")
    baseline = baselines[0]
    checked = read(d / "preflight.json") if (d / "preflight.json").is_file() else None
    adapters = set()
    need(
        len(models) > 1
        and "control_seed" in cfg["attention_knockout"]
        and cfg["attention_knockout"]["layers"]
        and cfg["activation_patching"]["layers"],
        "controlled multi-model analysis required",
    )
    stats = cfg["statistics"]
    results, probes, hashes = {}, {}, {}
    common = None
    for name in models:
        path = d / name
        meta = read(path / "run.json")
        need(
            meta["model"] == name and meta["experiment"] == cfg and meta["plan_sha256"] == digest(plan),
            "configuration or plan drift",
        )
        if checked:
            need(
                checked["plan_sha256"] == meta["plan_sha256"] and checked["weights"][name] == meta["weights"],
                "weights or plan differ from preflight",
            )
        if name != baseline:
            adapter = digest(meta["weights"]["adapter_file_sha256"])
            need(adapter not in adapters, "duplicate adapter")
            adapters.add(adapter)
        need(
            meta["layers"] == cfg["hidden_states"]["layers"]
            and meta["regions"] == cfg["hidden_states"]["regions"]
            and meta["patch_layers"] == cfg["activation_patching"]["layers"],
            "readout drift",
        )
        scores = {}
        replay(path, scores)
        rows = read(path / "samples.json")
        expected = [
            (row, view)
            for group in meta["groups"]
            for view in cfg["dataset"]["views"]
            for row in plan["groups"][group]
        ]
        need(
            len(expected) == len(rows) and (cfg["smoke"] or set(meta["groups"]) == set(plan["groups"])),
            "incomplete plan",
        )
        for r, (src, v) in zip(rows, expected):
            need(
                r["view"] == v
                and r["input_sha256"] == digest(src["inputs"][v])
                and all(r[k] == src[k] for k in ("family", "i", "gold", "strength", "pad", "split", "obs")),
                "input drift",
            )
            ko = cfg["attention_knockout"]
            for k in r.get("knockout", []):
                need(
                    k["target"] == ko["target"]
                    and k["control_seed"] == ko["control_seed"] + src["block"]
                    and k["backend"] == "math",
                    "knockout protocol drift",
                )
        controls = [
            [
                (k["layer"], k["target"], k["control_seed"], k["edges"], k["overlap"])
                for k in r.get("knockout", [])
            ]
            for r in rows
        ]
        signature = digest([meta["code_sha256"], meta["groups"], controls, meta["weights"]["file_sha256"]])
        if common is None:
            common = signature
        need(common == signature, "unpaired models, weights or masks")
        results[name] = measurements(rows, read(path / "effects.json"))
        results[name].update(scores)
        hashes[name] = read(path / "hashes.json")
        probes[name] = [p for p in read(path / "report.json")["probes"] if p["split"] == "test"]
    cells = []
    ref = results[baseline]
    for name, result in results.items():
        need(result.keys() == ref.keys(), "unpaired conditions")
        for key, scenes in result.items():
            need(scenes.keys() == ref[key].keys(), "unpaired families")
            metric, layer, view, pad = key
            cell = dict(
                model=name,
                metric=metric,
                layer=layer,
                view=view,
                pad=pad,
                **interval(list(scenes.values()), stats),
            )
            if name != baseline:
                cell["minus_baseline"] = interval([v - ref[key][f] for f, v in scenes.items()], stats)
            cells.append(cell)
    write(
        d / "comparison.json",
        dict(
            source=hashes,
            paired_sha256=common,
            statistics=stats,
            baseline=baseline,
            effects=cells,
            probes=probes,
        ),
    )
    print("Paired conditions", len(cells), d / "comparison.json")
