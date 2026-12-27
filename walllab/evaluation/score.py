"""Offline result verification and pairing. Never pool copies as independent draws."""

import math
import re
from collections import Counter, defaultdict

import numpy as np

from walllab.config.core import need
from walllab.config.settings import PROTOCOLS, SETTINGS

EPS = SETTINGS["legacy"]["eps"]
QUANTILES = SETTINGS["legacy"]["quantiles"]


def choice(m):
    return "YES" if m > EPS else "NO" if m < -EPS else "tie"


def win(m):
    return 1.0 if m > EPS else 0.0 if m < -EPS else 0.5


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_rows(plan, rows, partial=False):
    expected = {x["id"]: x for x in plan["cases"]}
    need(len(expected) == plan["planned"] == len(plan["cases"]), "invalid plan case count")
    seen = set()
    for r in rows:
        need(set(r) == {"id", "logp_yes", "logp_no", "margin", "choice"}, "unexpected prediction fields")
        k = r["id"]
        need(k in expected and k not in seen, f"unknown/duplicate prediction: {k}")
        seen.add(k)
        need(all(numeric(r[f]) for f in ("logp_yes", "logp_no", "margin")), "invalid logprobs")
        need(
            max(r["logp_yes"], r["logp_no"]) <= 0
            and math.isclose(r["margin"], r["logp_yes"] - r["logp_no"], abs_tol=1e-8)
            and r["choice"] == choice(r["margin"]),
            "inconsistent scores",
        )
    if not partial:
        need(len(seen) == len(expected), f"incomplete predictions: {len(seen)}/{len(expected)}")
    return expected


def summarize(cfg, plan, rows):
    byid = check_rows(plan, rows)
    st = cfg["statistics"]

    def stats(v):
        v = np.array(v, dtype=float)
        rng = np.random.default_rng(st["seed"])
        ci = np.quantile(
            v[rng.integers(0, len(v), size=(st["draws"], len(v)))].mean(axis=1), QUANTILES
        ).tolist()
        return dict(mean=float(v.mean()), ci95=ci)

    def across_pairs(d):
        by = defaultdict(list)
        for key, v in sorted(d.items()):
            by[key[0]].append(v)
        return stats([sum(v) / len(v) for v in by.values()])

    merged = defaultdict(dict)
    for r in rows:
        x = byid[r["id"]]
        k = (x["arm"], x["threshold"], x["pair_id"], x["copy"])
        need(x["polarity"] not in merged[k], "duplicate stimulus polarity")
        merged[k][x["polarity"]] = (x["truth"], r)
    raw = defaultdict(Counter)
    both = Counter()
    scores = defaultdict(dict)
    signed = defaultdict(dict)
    for (arm, t, pid, cp), v in merged.items():
        need(set(v) == {"positive", "negative"}, "missing polarity")
        tp, p = v["positive"]
        tn, n = v["negative"]
        k = (arm, t)
        raw[k][p["choice"] + "/" + n["choice"]] += 1
        if tp is None:
            need(tn is None, "inconsistent unlabeled arm")
            continue
        need(type(tp) is bool and tn is not tp and type(tn) is bool, "inconsistent truth")
        margin = (p["margin"] - n["margin"]) / 2 * (1 if tp else -1)
        scores[k][pid, cp] = win(margin)
        signed[k][pid, cp] = margin
        both[k] += p["choice"] == ("YES" if tp else "NO") and n["choice"] == ("YES" if tn else "NO")
    out = []
    for (arm, t), v in raw.items():
        k = (arm, t)
        item = dict(arm=arm, threshold=t, stimuli=sum(v.values()), patterns=dict(v))
        if k in scores:
            item.update(
                both_wordings_correct=both[k],
                polarity_balanced_accuracy=across_pairs(scores[k]),
                direction_aligned_margin=across_pairs(signed[k]),
                pairs=len({p for p, _ in scores[k]}),
            )
        out.append(item)
    diffs = []
    for base, test in st.get("compare", []):
        for t in cfg["arms"][base].get("thresholds", [None]):
            a, b = scores[base, t], scores[test, t]
            need(a.keys() == b.keys() and bool(a), "comparison uses unequal stimuli")
            diffs.append(
                dict(
                    base=base,
                    test=test,
                    threshold=t,
                    pairs=len({p for p, _ in a}),
                    delta=across_pairs({k: b[k] - a[k] for k in a}),
                    signed_margin_delta=across_pairs({k: signed[test, t][k] - signed[base, t][k] for k in a}),
                )
            )
    return dict(
        predictions=len(rows), eligible_pairs=plan["eligible_pairs"], arms=out, paired_comparisons=diffs
    )


def group_key(condition):
    import json

    return json.dumps(condition, sort_keys=True, separators=(",", ":"))


def report(cfg, plan, rows):
    """Aggregate trials within scenes before any paired resampling."""
    lookup = {r["id"]: r for r in rows}
    need(len(rows) == len(lookup) == plan["planned"], "incomplete/duplicate scores")
    groups = defaultdict(lambda: defaultdict(list))
    conditions = {}
    gen_rows = defaultdict(list)
    for c in plan["cases"]:
        r = lookup.pop(c["id"])
        key = group_key(c["condition"])
        conditions[key] = c["condition"]
        spec = (
            cfg.get("answers", {}).get(c["condition"].get("answer", ""))
            if isinstance(c.get("condition"), dict)
            else None
        )
        if spec and spec.get("scoring") in ("generate", "observation"):
            need("text" in r and "answer" in r, "missing generated fields")
            if spec["scoring"] == "observation":
                m = re.search(spec["parse"], r["text"], re.I)
                if not m:
                    semantic = None
                    answer = "unparsed"
                    signed = 0.0
                else:
                    try:
                        vals = [float(g) for g in m.groups()]
                        need(
                            len(vals) in (2, 4) and all(math.isfinite(v) for v in vals),
                            "bad observation line",
                        )
                    except (TypeError, ValueError, ValueError):
                        semantic = None
                        answer = "unparsed"
                        signed = 0.0
                    else:
                        if len(vals) == 2:
                            semantic = None
                            answer = "OBS"
                            signed = 0.0
                        else:
                            a_obj, a_wall, b_obj, b_wall = vals
                            da = abs(a_obj - a_wall)
                            db = abs(b_obj - b_wall)
                            if abs(da - db) <= 1e-9:
                                semantic = None
                                answer = "tie"
                                signed = 0.0
                            else:
                                holds = (db > da) if c["relation"] == "gt" else (db < da)
                                semantic = holds
                                answer = spec["tokens"][spec["maps_to"].index(holds)]
                                signed = (
                                    1.0
                                    if c["truth"] is not None and semantic == c["truth"]
                                    else -1.0
                                    if c["truth"] is not None
                                    else 0.0
                                )
            else:
                token = r["answer"]
                if token is None:
                    semantic = None
                    answer = "unparsed"
                    signed = 0.0
                else:
                    idx = [i for i, t in enumerate(spec["tokens"]) if t.upper() == str(token).upper()]
                    need(len(idx) == 1, "unknown generated token")
                    semantic = spec["maps_to"][idx[0]]
                    answer = spec["tokens"][idx[0]]
                    signed = (
                        1.0
                        if c["truth"] is not None and semantic == c["truth"]
                        else -1.0
                        if c["truth"] is not None
                        else 0.0
                    )
            gen_rows[key].append((c, r))
        else:
            margin = r["margin"]
            need(numeric(margin), "invalid margin")
            ix = None if abs(margin) <= c["epsilon"] else int(margin < 0)
            semantic = None if ix is None else c["maps_to"][ix]
            answer = "tie" if ix is None else c["input"]["tokens"][ix]
            signed = margin if c["maps_to"][0] == c["truth"] else -margin
        groups[key][c["pair_id"]].append((c, answer, semantic, signed))
    st = cfg["statistics"]
    rng = np.random.default_rng(st["seed"])
    n = plan["eligible_pairs"]
    idx = rng.integers(0, n, (st["draws"], n))

    def stat(values):
        v = np.array(values, dtype=float)
        need(len(v) == n, "unequal cohorts")
        return dict(mean=float(v.mean()), ci95=np.quantile(v[idx].mean(1), QUANTILES).tolist())

    results = {}
    values = {}
    for key, g in groups.items():
        choices = Counter()
        per = {}
        both = tests = correct = 0
        for pid, seq in sorted(g.items()):
            choices.update(answer for _, answer, _, _ in seq)
            if all(c["truth"] is None for c, *_ in seq):
                continue
            need(all(c["truth"] is not None for c, *_ in seq), "mixed labels")
            hits = []
            ordered = defaultdict(dict)
            for c, _, sem, s in seq:
                hit = c["truth"] == sem
                hits.append(hit)
                ordered[c["copy"], c["relation"]][c["order"]] = hit
            flips = [all(v.values()) for v in ordered.values() if set(v) == {"AB", "BA"}]
            both += sum(flips)
            tests += len(flips)
            correct += sum(hits)
            per[pid] = dict(
                accuracy=sum(hits) / len(hits),
                all_correct=int(all(hits)),
                aligned_margin=sum(r[-1] for r in seq) / len(seq),
            )
            if flips:
                per[pid]["flip_rate"] = sum(flips) / len(flips)
        item = dict(condition=conditions[key], calls=sum(choices.values()), choices=dict(choices))
        if per:
            by_copy = defaultdict(list)
            for pid, seq in g.items():
                for case, _, semantic, signed in seq:
                    by_copy[pid, case["copy"]].append((semantic == case["truth"], signed))
            item["stimuli"] = len(by_copy)
            item["all_trials_correct"] = sum(all(h for h, _ in seq) for seq in by_copy.values())
            item["balanced_margin_accuracy"] = float(
                np.mean([win(np.mean([z for _, z in seq])) for seq in by_copy.values()])
            )
        if per:
            item.update(
                correct=correct,
                both_correct=both,
                order_tests=tests,
                **{k: stat([v[k] for v in per.values()]) for k in next(iter(per.values()))},
            )
        if gen_rows.get(key):
            spec = cfg["answers"][cond_answer] if (cond_answer := conditions[key].get("answer")) else None
            details = [r for _, r in gen_rows[key]]
            if "observation_truth" in gen_rows[key][0][0]:
                fields = defaultdict(list)
                for case, row in gen_rows[key]:
                    for field, gold in case["observation_truth"].items():
                        matches = re.findall(r"(?im)^\s*" + field + r"\s*[:：]\s*\**([A-Z_]+)\b", row["text"])
                        fields[field].append(len(matches) == 1 and matches[0].upper() == gold)
                item["field_accuracy"] = {f: sum(h) / len(h) for f, h in fields.items()}
                item["protocol"] = "diagnostic" if "OCCLUDED" in spec["maps_to"] else "forced_choice"
                if item["protocol"] == "diagnostic":
                    item["occluded_answer_rate"] = choices["OCCLUDED"] / len(details)
                else:
                    item["invalid_occluded_answers"] = sum(
                        bool(re.search(r"(?im)^\s*ANSWER\s*[:：]\s*\**OCCLUDED\b", r["text"]))
                        for r in details
                    )
            toks = [int(r.get("new_tokens", 0)) for r in details]
            item["generation"] = dict(
                answered=sum(r.get("answer") is not None for r in details),
                unparsed=sum(r.get("answer") is None for r in details),
                capped=(sum(t >= spec["max_new_tokens"] for t in toks) if spec else None),
                new_tokens_mean=float(np.mean(toks)) if toks else 0.0,
                new_tokens_median=float(np.median(toks)) if toks else 0.0,
                status={
                    k: sum(r.get("status") == k for r in details)
                    for k in sorted({str(r.get("status")) for r in details})
                },
            )
        results[key] = item
        values[key] = per
    comparisons = []
    for base, test in st.get("compare", []):
        for key, c in conditions.items():
            if c["task"] != base:
                continue
            other = group_key(dict(c, task=test, view=test))
            a, b = values[key], values[other]
            need(a and a.keys() == b.keys(), "legacy condition mismatch")
            comparisons.append(
                dict(
                    base=c,
                    test=conditions[other],
                    delta={k: stat([b[p][k] - a[p][k] for p in a]) for k in next(iter(a.values()))},
                )
            )
    for contrast in st.get("contrasts", []):
        axis = contrast["axis"]
        for level in contrast["levels"]:
            count = 0
            for key, c in conditions.items():
                if c["task"] != contrast["within"] or c[axis] != contrast["reference"]:
                    continue
                other = group_key({**c, axis: level})
                if other not in conditions:
                    continue
                a, b = values[key], values[other]
                need(
                    all(results[k].get("protocol") != "diagnostic" for k in (key, other)),
                    "contact contrasts require forced-choice responses",
                )
                need(a and a.keys() == b.keys(), "contrast needs paired labels")
                delta = {k: stat([b[p][k] - a[p][k] for p in a]) for k in next(iter(a.values()))}
                comparison = dict(base=c, test=conditions[other], delta=delta)
                if results[key].get("protocol") == "forced_choice":
                    # Missing answers can mimic an occlusion effect. Retain full-cohort
                    # scores and separately show matched, fully answered scenes.
                    complete = [
                        p
                        for p in sorted(a)
                        if all(row[2] is not None for k in (key, other) for row in groups[k][p])
                    ]
                    comparison["complete_pairs"] = len(complete)
                    comparison["reference_minus_level_complete"] = None
                    if complete:
                        diff = np.array([a[p]["accuracy"] - b[p]["accuracy"] for p in complete])
                        draws = np.random.default_rng(st["seed"]).choice(diff, (st["draws"], len(diff)))
                        comparison["reference_minus_level_complete"] = dict(
                            mean=float(diff.mean()), ci95=np.quantile(draws.mean(1), QUANTILES).tolist()
                        )
                comparisons.append(comparison)
                count += 1
            need(count, "contrast has no matched groups")
    template_groups = defaultdict(list)
    for key, c in conditions.items():
        if values[key]:
            template_groups[group_key({k: v for k, v in c.items() if k != "template"})].append(key)
    templates = []
    for keys in template_groups.values():
        if len(keys) < 2:
            continue
        by_case = defaultdict(list)
        for k in keys:
            for pid, seq in groups[k].items():
                for c, _, sem, _ in seq:
                    by_case[pid, c["copy"], c["order"], c["relation"]].append(sem)
        need(all(len(v) == len(keys) for v in by_case.values()), "templates need identical design")
        ensemble = stat([np.mean([values[k][p]["aligned_margin"] for k in keys]) for p in values[keys[0]]])
        templates.append(
            dict(
                groups=keys,
                aligned_margin=ensemble,
                consistency=sum(len(set(v)) == 1 for v in by_case.values()) / len(by_case),
                worst_accuracy=min(results[k]["accuracy"]["mean"] for k in keys),
            )
        )
    out = dict(
        scenes=n,
        results=list(results.values()),
        paired_contrasts=comparisons,
        templates=templates,
        scene_scores=values,
    )
    if cfg.get("protocol") == PROTOCOLS["prefixes"]["layers"] and not plan.get(
        PROTOCOLS["receipt_fields"]["presentation"]
    ):
        from walllab.protocols.hierarchy import layer_metrics

        out["layers"] = layer_metrics(plan, rows, stat)
    if "layouts" in cfg.get("dataset", {}):
        out["relative"] = relative_summary(cfg, plan, rows, stat)
    return out


def legacy_report(cfg, plan, d, rows):
    """Read-only v2 adapter. Verify old statistics against normalized scene scores."""
    from walllab.config.core import digest, file_sha, read

    baseline = read(d / "baseline.json")
    proof = read(d / "parity.json")
    pre = read(d / "processor_preflight.json")
    need(
        digest(baseline) == proof["baseline_sha256"]
        and digest(pre) == proof["processor_sha256"]
        and file_sha(d / "parity.json") == read(d / "run.json")["parity_sha256"],
        "legacy receipt drift",
    )
    for row in rows:
        need(
            row["input"] == pre[row["id"]] and row["logits"][0] - row["logits"][1] == row["margin"],
            "score mismatch",
        )
    archive = read(d / "metrics.json")
    need(file_sha(d / "predictions.jsonl") == archive["predictions_sha256"], "legacy scores changed")
    native = next(k for k, v in cfg["variants"].items() if v == dict(crop=None, side=256))
    cases = []
    for c in plan["cases"]:
        name = c["task"] if c["variant"] == native else c["variant"]
        cases.append(
            dict(
                id=c["id"],
                condition=dict(task=name, template="original"),
                pair_id=c["scene"],
                copy=None,
                order="AB" if c["order"] == 1 else "BA",
                relation=c["distance"],
                truth=c["truth"] == "YES",
                epsilon=EPS,
                maps_to=[True, False],
                input=dict(tokens=["YES", "NO"]),
            )
        )
    result = report(cfg, dict(plan, cases=cases), baseline + rows)
    for group in result["results"]:
        name = group["condition"]["task"]
        for k, v in archive["results"][name].items():
            need(group[k] == v, "historical statistic drift")
    return archive


def relative_summary(cfg, plan, rows, stat):
    """Group mirror, order, wording and answer-map repeats within the frozen layout."""
    scene = next(iter(cfg["scenes"].values()))
    margins = {r["id"]: r["margin"] for r in rows}
    by = defaultdict(dict)
    for case in plan["cases"]:
        cond = case["condition"]
        name = cond["variant"]
        pid = case["pair_id"]
        side = cond["side"]
        key = (pid, side, cond["view"], cond["template"], case["relation"], case["order"])
        signed = margins[case["id"]] * (1 if case["maps_to"][0] == case["truth"] else -1)
        sign = 1 if case["order"] == "AB" else -1
        base = plan["audit"][pid][side][name]["object_rule"] * sign
        # Baseline uses the wall side only, never its location. Always first on equal x.
        predicted = (base > 0) == (case["relation"] == "gt") if base else False
        bucket = by[cond["model"], name]
        need(key not in bucket, "duplicate intervention cell")
        bucket[key] = (
            int(signed > case["epsilon"]) - int(signed < -case["epsilon"]),
            int(predicted == case["truth"]),
        )
    names = list(dict.fromkeys(m for m, _ in by))
    layouts = sorted(plan["audit"])
    groups = {k: [k] for k in scene["roles"]}
    fixed = [k for k, v in scene["roles"].items() if v == "fixed_object"]
    if len(fixed) > 1:
        groups["wall_only"] = fixed

    def estimates(entries):
        # Row fields: layout, then counts on paired binary outcomes.
        a = np.array([[r[1:] for r in entries if r[0] == pid] for pid in layouts], float)
        return a.mean(axis=1), a.sum(axis=(0, 1)).astype(int).tolist()

    def summary(tables, fields):
        values = {}
        result = {}
        for m, entries in tables.items():
            means, counts = estimates(entries)
            values[m] = means
            result[m] = dict(
                n=len(entries), **{k: dict(stat(means[:, i]), count=counts[i]) for i, k in enumerate(fields)}
            )
        for i, m in enumerate(names):
            for b in names[:i]:
                result[m + "-" + b] = {
                    k: stat(values[m][:, j] - values[b][:, j]) for j, k in enumerate(fields)
                }
        return result

    out = dict(layouts=len(layouts), groups={}, counterfactuals={})
    for group, variants in groups.items():
        raw, order = {}, {}
        for m in names:
            raw[m] = []
            order[m] = []
            for v in variants:
                cells = by[m, v]
                for key, (s, base) in cells.items():
                    raw[m].append((key[0], s == 1, s == 0, base))
                    if key[-1] == "AB":
                        rev = cells[(*key[:-1], "BA")][0]
                        order[m].append((key[0], s == rev == 1))
        out["groups"][group] = dict(
            trials=summary(raw, ["accuracy", "ties", "object_rule"]), swapped=summary(order, ["both_correct"])
        )
    for u, v in scene["counterfactuals"]:
        tables = {}
        for m in names:
            first, second = by[m, u], by[m, v]
            need(first.keys() == second.keys(), "unpaired counterfactual")
            tables[m] = []
            for key, (a, base) in first.items():
                b, base2 = second[key]
                need(base != base2, "object-only baseline should fail on one version")
                # Ground truth is opposite, so switching includes both-right and both-wrong.
                tables[m].append(
                    (key[0], a == b == 1, a == b and a != 0, a == b == -1, a == 0 or b == 0, base and base2)
                )
        out["counterfactuals"][u + "__" + v] = summary(
            tables, ["both_correct", "switch", "wrong_switch", "any_tie", "object_rule_both"]
        )
    return out
