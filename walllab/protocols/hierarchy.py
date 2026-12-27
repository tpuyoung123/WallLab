"""paired cohort layered probes. Compile the finite decision table before any model readings."""

from collections import Counter, defaultdict

import cv2
import numpy as np

import walllab.data.cohort as data
from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import PHYSICAL as P
from walllab.config.settings import PROTOCOLS, frozen
from walllab.evaluation.plan import media_item, record

S = P["controls"]
NAME = PROTOCOLS["prefixes"]["layers"]
PHYSICAL_RUN = PROTOCOLS["layers"]


def specification(*, legacy=False):
    return frozen(NAME if legacy else PHYSICAL_RUN)


def validate(cfg):
    need(digest(cfg) == digest(frozen(cfg["run_id"])), "frozen protocol changed")
    return cfg


_DEFAULT = specification()
ZONES = {k: tuple(v) for k, v in _DEFAULT["assistance"]["pad_ranges_m"].items()}
ARMS = _DEFAULT["assistance"]["arms"]
DIST = _DEFAULT["assistance"]["distance_m"]
EARLY = _DEFAULT["sampling"]["early"]
END = EARLY[-1]


def dot(x, y=S["center"], wall=False):
    frame = np.full((*P["size"], 3), S["white"], np.uint8)
    if wall:
        frame[:, slice(*S["wall"])] = S["wall_gray"]
    cv2.circle(frame, (int(x), y), S["radius"], (0, 0, 0), -1)
    return frame


def controls(i, add, media):
    # Coordinates depend on scene index only, never on the physical outcome.
    a, b = S["left"] + i, S["right"] - i
    for v, x, y, g in [
        ("AB", a, b, "RIGHT"),
        ("BA", b, a, "LEFT"),
        ("same", a, a, "SAME"),
        ("mirror", (P["size"][1] - 1) - a, (P["size"][1] - 1) - b, "LEFT"),
        ("mirror_BA", (P["size"][1] - 1) - b, (P["size"][1] - 1) - a, "RIGHT"),
        ("same_mirror", (P["size"][1] - 1) - a, (P["size"][1] - 1) - a, "SAME"),
        ("gray", a, b, "HIDDEN"),
    ]:
        im = [
            np.full((*P["size"], 3), P["gray"], np.uint8) if v == "gray" else dot(j, S["y"] + i)
            for j in (x, y)
        ]
        add("L0", v, "dot", g, [media(f[None], [0], "image") for f in im], None)
    end = S["end"] + i
    movies = [
        media(
            np.stack(
                [dot(x, S["y"] + i, True) for x in np.rint(np.linspace(start, end, P["motion_frames"]))]
            ),
            list(range(P["motion_frames"])),
        )
        for start in S["starts"]
    ]
    need(np.array_equal(movies[0]["indices"], movies[1]["indices"]), "speed timing mismatch")
    add("L4_speed", "AB", "faster", "A", movies, None)
    add("L4_speed", "BA", "faster", "B", movies[::-1], None)


def compile_layers(cfg, root):
    ds = cfg["dataset"]
    path = root / ds["cohort"]
    need(file_sha(path) == ds["sha256"], "cohort mismatch")
    pairs = read(path)["pairs"]
    need(len(pairs) == len({p["pair_id"] for p in pairs}) == ds["expected_pairs"], "expected paired cohort")
    cases, images, audit, links = [], {}, {}, []

    def media(rgb, ix, kind="video"):
        return media_item(images, np.ascontiguousarray(rgb), kind, ix, cfg["sampling"]["fps"], "native")

    def add(task, view, spec, gold, items, copy, order="AB", prompt=None):
        cond = dict(model=next(iter(cfg["models"])), task=task, view=view, template=task, answer=spec)
        labels = ["A: ", " B: "] if len(items) == 2 else [""] * len(items)
        ans = cfg["answers"][spec]
        need(gold is None or gold in ans["maps_to"], "unknown target")
        case = record(
            cond,
            pid,
            copy,
            view if view in ("AB", "BA") else order,
            "gt",
            gold,
            prompt or cfg["prompts"][task],
            items,
            labels,
            ans,
            "\n",
        )
        cases.append(case)
        return case["id"]

    for i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        controls(i, add, media)
        records = audit[pid] = []
        for j, c in enumerate(pair["clips"]):
            s = data.native((root / ds["root"]).resolve(), c)
            t = c["impact"]
            r, k = s["anchors"]["reset"], s["anchors"]["cutoff"]
            need(
                t in P["impact_frames"] and k - r == P["reset_gap"] and r > P["min_reset"],
                "unexpected anchors",
            )
            ix = (
                EARLY
                + np.rint(np.linspace(END + 1, r - 1, cfg["sampling"]["middle_count"])).astype(int).tolist()
                + [r, r + P["late_offset"], *range(k + 1 - P["cutoff_tail"], k + 1)]
            )
            need(
                sorted(set(ix)) == ix
                and ix[-P["late_count"] :]
                == c["schedules"][P["reference_schedule"]]["indices"][-P["late_count"] :],
                "schedule mismatch",
            )
            s["receipt"] = dict(c, schedules={"hierarchy": dict(indices=ix)})
            rgb, _ = data.scheduled(s, "hierarchy", dict(crop=None, size=P["size"]), P["interpolation"])
            target, w = s["target"], s["wall"]
            z = list(s["static"]["object_ids"]).index(s["static"]["zone_id"])

            def center(n):
                return s["frames"][f"{n:04d}"]["objects"]["center"][:, 0].astype(float)

            def distance(n):
                return abs(float(center(n)[target] - center(n)[w]))

            def visible(n, obj):
                return sum(data.area(o) for o in s["masks"][f"{n:04d}"] if o["idx"] == obj)

            d = distance(END)
            zone = abs(float(center(k)[z] - center(k)[w]))
            half = float(s["static"]["scale"][z, 0]) / 2
            pad = "NEAR" if zone < P["threshold_m"] else "FAR"
            need(
                np.allclose([zone - half, zone + half], ZONES[pad], atol=P["geometry_tolerance"]),
                "unexpected pad bounds",
            )
            need(
                all(
                    abs(float(s["frames"][f"{n:04d}"]["objects"]["top"][w, 1]) - P["wall_height"])
                    < P["height_tolerance"]
                    for n in (END, k)
                ),
                "unexpected wall height",
            )
            need(
                visible(END, target) >= P["area"]
                and visible(k, z) >= P["area"]
                and visible(END, w) >= P["area"],
                "unreadable geometry",
            )
            contact = bool(data.measure(s, dict(measure="contact"), k))
            early = f"{d:.1f}"
            records.append(
                dict(
                    source=c["video"],
                    indices=ix,
                    impact=t,
                    distance_m=d,
                    pad=pad,
                    pad_m=[zone - half, zone + half],
                    contact=contact,
                    **{PROTOCOLS["receipt_fields"]["area"]: visible(END, target)},
                )
            )
            views = {"B0": media(rgb, ix)}
            for v, slots in cfg["sampling"]["gray_slots"].items():
                if not slots:
                    continue
                start, stop = slots
                arr = rgb.copy()
                arr[start:stop] = P["gray"]
                views[v] = media(arr, ix)
            for v, m in views.items():
                add("L1", v, "mask", dict(B0="NONE", M_mid="MIDDLE", B3="PREFIX")[v], [m], j)
                add("L7", v, "binary", contact, [m], j)
            add(
                "L2_object",
                "static",
                "distance",
                early,
                [media(rgb[len(EARLY) - 1 : len(EARLY)], [END], "image")],
                j,
            )
            p_id = add("L2_pad", "final", "pad", pad, [media(rgb[-1:], [k], "image")], j)
            add("L4", "early", "distance", early, [media(rgb[: len(EARLY)], EARLY)], j)
            for n in cfg["sampling"]["gap_counts"]:
                if n == cfg["sampling"]["middle_count"]:
                    continue
                indices = (
                    EARLY
                    + np.rint(np.linspace(END + 1, r - 1, n)).astype(int).tolist()
                    + ix[-P["late_count"] :]
                )
                arr = np.concatenate(
                    [
                        rgb[: len(EARLY)],
                        np.full((n, *P["size"], 3), P["gray"], np.uint8),
                        rgb[-P["late_count"] :],
                    ]
                )
                views[f"gap{n}"] = media(arr, indices)
            for v, m in views.items():
                key = add("L5", v, "recall", "OCCLUDED" if v == "B3" else early, [m], j)
                if v == "M_mid":
                    e_id = key
            links.append(
                dict(pair_id=pid, copy=j, early_id=e_id, pad_id=p_id, early=early, pad=pad, contact=contact)
            )
            # Direction depends on the physical wall gap, not camera left/right.
            pre = list(range(t - P["motion_frames"], t))
            turn = list(range(t - P["turn_lead"], t)) + [t + i for i in P["turn_offsets"]] + [END]
            post = np.rint(np.linspace(t, END, P["motion_frames"])).astype(int).tolist()
            frames = data.decode(s["path"], set(pre + turn + post), cfg["sampling"]["fps"])
            need(
                distance(pre[0]) - distance(pre[-1]) > P["pre_distance"]
                and distance(t - P["turn_lead"]) - distance(t) > P["turn_distance"]
                and d - distance(t) > P["turn_distance"],
                "ambiguous wall motion",
            )
            for v, seq, gold in [
                ("pre", pre, "APPROACH"),
                ("reverse", pre[::-1], "AWAY"),
                ("post", post, "AWAY"),
                ("turn", turn, "TURN"),
            ]:
                need(
                    all(visible(n, target) >= P["area"] for n in (seq[0], seq[-1], t)),
                    "motion endpoints invisible",
                )
                a = np.stack([frames[n] for n in seq])
                records[-1][v] = seq
                for name, arr in [(v, a), (v + "_mirror", a[:, :, ::-1])]:
                    add("L3", name, "motion", gold, [media(arr, list(range(len(seq))))], j)
        need(
            len(records) == 2
            and records[0]["contact"] != records[1]["contact"]
            and records[0]["pad"] == records[1]["pad"],
            "invalid matched pair",
        )
    table = {}
    # Only 82 distinct prompts. With deterministic decoding each possible reading
    # combination can be evaluated once. No scene id or expected contact in this pass.
    pid = "decision_table"
    for a in DIST:
        for p, (lo, hi) in ZONES.items():
            prompt = cfg["prompts"]["L6"].format(distance=a, lo=lo, hi=hi)
            table[a + "/" + p] = add("L6", "decision", "binary", None, [], a + "/" + p, prompt=prompt)
    need(len(cases) == len({c["id"] for c in cases}), "duplicate trial")
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=len(pairs),
        planned=len(cases),
        excluded=[],
        audit=audit,
        cases=cases,
        links=links,
        table=table,
    ), images


def reference(links, audit=None):
    """Diagnostic bounds on continuous and rounded simulator readings."""
    groups = defaultdict(Counter)
    baseline = 0
    for r in links:
        groups[r["early"], r["pad"]][r["contact"]] += 1
        baseline += ((float(r["early"]) >= P["threshold_m"]) == (r["pad"] == "FAR")) == r["contact"]
    out = dict(
        total=len(links),
        occupied_cells=len(groups),
        mixed_cells=sum(len(c) > 1 for c in groups.values()),
        empirical_lookup_upper_correct=sum(max(c.values()) for c in groups.values()),
        midpoint_rule_correct=baseline,
        layout_by_band=dict(
            Counter(
                r["pad"] + "/" + ("long" if float(r["early"]) >= P["threshold_m"] else "short") for r in links
            )
        ),
    )
    if audit:
        rows = [
            (pid, rec["distance_m"], rec["pad"], rec["pad_m"], rec["contact"])
            for pid, recs in sorted(audit.items())
            for rec in recs
        ]
        ds = sorted({d for _, d, _, _, _ in rows})
        mids = [0.5 * (a + b) for a, b in zip(ds, ds[1:])]
        best_acc, best_th = max(
            (sum(((d >= th) == (pad == "FAR")) == ct for _, d, pad, _, ct in rows), th) for th in mids
        )
        near_ok = max(sum((d < th) == ct for _, d, pad, _, ct in rows if pad == "NEAR") for th in mids)
        far_ok = max(sum((d >= th) == ct for _, d, pad, _, ct in rows if pad == "FAR") for th in mids)
        in_pad = sum((lo <= d <= hi) == ct for _, d, _, (lo, hi), ct in rows)
        by_pair = defaultdict(list)
        for pid, d, pad, _, ct in rows:
            by_pair[pid].append((d, pad, ct))
        pair_rank = sum(
            ((a[0] > b[0]) if a[1] == "FAR" else (a[0] < b[0]))
            for rs in by_pair.values()
            for a in rs
            if a[2]
            for b in rs
            if not b[2]
        )
        out["continuous"] = dict(
            pair_rank_correct=pair_rank,
            pair_rank_total=len(by_pair),
            best_single_threshold_m=float(best_th),
            best_single_threshold_correct=int(best_acc),
            per_pad_threshold_correct=int(near_ok + far_ok),
            pad_interval_match_correct=int(in_pad),
        )
    return out


def assist(plan, answers, stat):
    """Route only the two requested readings. Invalid upstream readings never use fallback truth."""
    trials = []
    hits = {a: defaultdict(list) for a in ARMS}
    for link in plan["links"]:
        early = answers[link["early_id"]]
        pad = answers[link["pad_id"]]
        record = dict(pair_id=link["pair_id"], copy=link["copy"], contact=link["contact"], arms={})
        for arm, (a, b) in ARMS.items():
            e = link["early"] if a == "sim" else early
            z = link["pad"] if b == "sim" else pad
            key = plan["table"].get(f"{e}/{z}")
            answer = answers[key] if key is not None else None
            ok = answer == ("YES" if link["contact"] else "NO")
            record["arms"][arm] = dict(early=e, pad=z, decision_id=key, answer=answer, correct=ok)
            hits[arm][link["pair_id"]].append(int(ok))
        trials.append(record)
    arms, acc = {}, {}
    for arm, groups in hits.items():
        vals = [v for _, v in sorted(groups.items())]
        need(all(len(v) == 2 for v in vals), "missing assistance copy")
        acc[arm] = np.mean(vals, axis=1)
        parts = [x["arms"][arm] for x in trials]
        arms[arm] = dict(
            accuracy=stat(acc[arm]),
            correct=sum(map(sum, vals)),
            both=sum(all(v) for v in vals),
            covered=sum(x["answer"] is not None for x in parts),
            missing_inputs=sum(x["decision_id"] is None for x in parts),
            yes=sum(x["answer"] == "YES" for x in parts),
        )
    effects = {
        x + "-" + y: stat(acc[x] - acc[y])
        for x, y in [("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")]
    }
    effects["D-B-C+A"] = stat(acc["D"] - acc["B"] - acc["C"] + acc["A"])
    return dict(
        arms=arms, contrasts=effects, reference=reference(plan["links"], plan.get("audit")), trials=trials
    )


def layer_metrics(plan, rows, stat):
    if plan.get("window_distance"):
        from walllab.protocols.distance import metrics

        return metrics(plan, rows, stat)
    answers = {r["id"]: r["answer"] for r in rows}
    by_id = {r["id"]: r for r in rows}
    lookup = {(x["pair_id"], x["copy"]): x for x in plan["links"]}
    errors = defaultdict(list)
    within20_by_pair = defaultdict(lambda: defaultdict(list))
    for c in plan["cases"]:
        t, v = c["condition"]["task"], c["condition"]["view"]
        r = by_id[c["id"]]
        if t not in ("L2_object", "L4", "L5") or v == "B3":
            continue
        actual = plan["audit"][c["pair_id"]][c["copy"]]["distance_m"]
        need(c["truth"] == lookup[c["pair_id"], c["copy"]]["early"], "distance target mismatch")
        err = abs(float(r["answer"]) - actual) if r["answer"] in DIST else None
        key = t + "/" + v
        errors[key].append(err)
        within20_by_pair[key][c["pair_id"]].append(int(err is not None and err <= P["distance_error"]))
    precision = {}
    within20_vec = {}
    for key, seq in errors.items():
        valid = [x for x in seq if x is not None]
        vec = [float(np.mean(vs)) for _, vs in sorted(within20_by_pair[key].items())]
        within20_vec[key] = np.array(vec, dtype=float)
        precision[key] = dict(
            parsed_numeric=len(valid),
            mae_m=float(np.mean(valid)) if valid else None,
            within_20cm_all=sum(x <= P["distance_error"] for x in valid) / len(seq),
            within_20cm_ci=stat(vec),
        )
    dist_contrasts = {}
    for a, b in [
        ("L4/early", "L2_object/static"),
        ("L5/gap0", "L4/early"),
        ("L5/M_mid", "L5/gap0"),
        ("L5/gap24", "L5/gap0"),
        ("L5/gap24", "L5/M_mid"),
        ("L5/B0", "L5/M_mid"),
    ]:
        if a in within20_vec and b in within20_vec:
            dist_contrasts[f"{a}-{b}"] = stat(within20_vec[a] - within20_vec[b])
    motion = defaultdict(list)
    motion_by_view = defaultdict(list)
    for c in plan["cases"]:
        if c["condition"]["task"] == "L3":
            hit = answers[c["id"]] == c["truth"]
            motion[c["condition"]["view"].split("_")[0]].append(hit)
            motion_by_view[c["condition"]["view"]].append(hit)
    return dict(
        distance=precision,
        distance_within_20cm_contrasts=dist_contrasts,
        assistance=assist(plan, answers, stat),
        real_motion_macro=float(np.mean([np.mean(motion[v]) for v in ("pre", "post", "turn")])),
        reverse_motion_accuracy=float(np.mean(motion["reverse"])),
        motion_by_view={k: float(np.mean(v)) for k, v in sorted(motion_by_view.items())},
    )
