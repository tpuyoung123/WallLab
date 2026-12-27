"""paired cohort distance measurements at three fixed horizons and external rule readout."""

import numpy as np

import walllab.data.cohort as data
from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import PHYSICAL as P
from walllab.config.settings import PROTOCOLS, frozen
from walllab.evaluation.plan import media_item, record

EARLY_END, LATE_START = P["cuts"]
PREFIX = PROTOCOLS["prefixes"]["distance"]
WINDOWS = tuple(P["windows"])


def specification(model):
    return frozen(PREFIX + model)


WINDOW_VIEWS = dict(zip(WINDOWS, specification("base")["sampling"], strict=True))
DISTANCES = specification("base")["answers"]["distance"]["tokens"]


def compile_distance(cfg, root):
    from walllab.protocols.hierarchy import EARLY, ZONES

    ds = cfg["dataset"]
    path = root / ds["cohort"]
    need(file_sha(path) == ds["sha256"], "window cohort changed")
    cases, images, audit = [], {}, {}

    def add(task, view, spec, truth, arr, indices, kind):
        ans = cfg["answers"][spec]
        need(truth in ans["tokens"], "answer out of range")
        cond = dict(model=next(iter(cfg["models"])), task=task, view=view, template=task, answer=spec)
        item = media_item(
            images,
            np.ascontiguousarray(arr),
            kind,
            indices,
            cfg["sampling"][view if view in cfg["sampling"] else next(iter(cfg["sampling"]))]["fps"],
            "native",
        )
        cases.append(record(cond, pid, j, "AB", "gt", truth, cfg["prompts"][task], [item], [""], ans, "\n"))

    for pair in read(path)["pairs"]:
        pid = pair["pair_id"]
        entries = audit[pid] = []
        for j, c in enumerate(pair["clips"]):
            s = data.native((root / ds["root"]).resolve(), c)
            i, w = s["target"], s["wall"]
            k = s["anchors"]["cutoff"]
            z = list(s["static"]["object_ids"]).index(s["static"]["zone_id"])

            def dist(t, obj):
                x = s["frames"][f"{t:04d}"]["objects"]["center"][:, 0].astype(float)
                return abs(float(x[obj] - x[w]))

            zone = dist(k, z)
            half = float(s["static"]["scale"][z, 0]) / 2
            pad = "NEAR" if zone < P["threshold_m"] else "FAR"
            need(np.allclose([zone - half, zone + half], ZONES[pad], atol=P["geometry_tolerance"]), "bad pad")
            entry = dict(pad=pad, contact=bool(data.measure(s, dict(measure="contact"), k)), windows={})
            entries.append(entry)
            for n in WINDOWS:
                v = WINDOW_VIEWS[n]
                rgb, meta = data.scheduled(
                    s, v, dict(crop=None, size=P["size"], hide_slots=P["cuts"]), P["interpolation"]
                )
                ix = meta["indices"]
                need(
                    len(ix) == P["clip_shape"][0]
                    and ix[EARLY_END - 1] == n
                    and ix[-1] == k
                    and ix[: P["shared_prefix"]] == EARLY[: P["shared_prefix"]]
                    and np.all(rgb[EARLY_END:LATE_START] == P["gray"]),
                    "invalid window",
                )
                if n == WINDOWS[0]:
                    ref = rgb
                    tail = ix[EARLY_END:]
                    add("L2_pad", "final", "pad", pad, rgb[-1:], [k], "image")
                need(
                    ix[EARLY_END:] == tail
                    and np.array_equal(rgb[EARLY_END:], ref[EARLY_END:])
                    and np.array_equal(rgb[: P["shared_prefix"]], ref[: P["shared_prefix"]]),
                    "window controls differ",
                )
                actual = dist(n, i)
                area = sum(data.area(m) for m in s["masks"][f"{n:04d}"] if m["idx"] == i)
                entry["windows"][str(n)] = dict(distance=actual, area=area)
                add("L4", v, "distance", f"{actual:.1f}", rgb[:EARLY_END], ix[:EARLY_END], "video")
                add("L5", v, "recall", f"{actual:.1f}", rgb, ix, "video")
        need(
            len(entries) == 2
            and entries[0]["pad"] == entries[1]["pad"]
            and entries[0]["contact"] != entries[1]["contact"],
            "bad pair",
        )
    need(
        len(audit) == ds["expected_pairs"]
        and len(cases)
        == len({c["id"] for c in cases})
        == sum(map(len, audit.values())) * (1 + 2 * len(WINDOWS)),
        "bad design",
    )
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=len(audit),
        planned=len(cases),
        excluded=[],
        audit=audit,
        cases=cases,
        window_distance=True,
    ), images


def rule(distance, pad):
    if distance not in DISTANCES or pad not in ("NEAR", "FAR"):
        return None
    return (float(distance) >= P["threshold_m"]) == (pad == "FAR")


def metrics(plan, rows, stat):
    from walllab.protocols.hierarchy import ARMS

    answers = {r["id"]: r["answer"] for r in rows}
    pred = {
        (c["pair_id"], c["copy"], c["condition"]["task"], c["condition"]["view"]): answers[c["id"]]
        for c in plan["cases"]
    }
    trials = []
    for pid, clips in sorted(plan["audit"].items()):
        for j, a in enumerate(clips):
            pad = pred[pid, j, "L2_pad", "final"]
            for n in WINDOWS:
                obs = a["windows"][str(n)]
                d = obs["distance"]
                for task in ("L4", "L5"):
                    val = pred[pid, j, task, WINDOW_VIEWS[n]]
                    err = abs(float(val) - d) if val in DISTANCES else None
                    row = dict(
                        pair=pid,
                        copy=j,
                        task=task,
                        window=n,
                        d=d,
                        pred=val,
                        pad=a["pad"],
                        pred_pad=pad,
                        contact=a["contact"],
                        area=obs["area"],
                        error=err,
                        within=err is not None and err <= P["distance_error"],
                        visible_all=all(x["area"] >= P["area"] for x in a["windows"].values()),
                    )
                    for arm, (x, y) in ARMS.items():
                        answer = rule(val if x == "model" else f"{d:.1f}", pad if y == "model" else a["pad"])
                        row[arm] = answer
                        row[arm + "_ok"] = answer == a["contact"]
                    trials.append(row)
    results = {}
    for task in ("L4", "L5"):
        for n in WINDOWS:
            r = [a for a in trials if a["task"] == task and a["window"] == n]
            results[f"{task}/{n}"] = {
                k: stat(np.array([a[k] for a in r], float).reshape(45, 2).mean(1))
                for k in ["within"] + [arm + "_ok" for arm in ARMS]
            }
    return dict(trials=trials, results=results)
