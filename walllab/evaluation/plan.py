"""Compile YAML into immutable observations and independent scoring targets."""

from itertools import product
from pathlib import Path

import numpy as np

import walllab.data.cohort as data
from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import PHYSICAL, PROTOCOLS, SETTINGS
from walllab.data.cohort import audit, decode, pixels

LEGACY = SETTINGS["legacy"]
ID, END, REV, INFO = (LEGACY[k] for k in ("id", "end", "rev", "info"))


def question(kind, t, pol, ratio, impact):
    comp = LEGACY[pol]
    if kind == "reversal":
        return ID + " " + REV[pol] + END, impact if pol == "positive" else not impact
    if kind == "number_oracle":
        value = f"{ratio:.6f}"
        need((float(value) >= t) == (ratio >= t), "oracle formatting changes the answer")
        q = INFO + LEGACY["oracle"].format(value=value, comp=comp, threshold=t)
    else:
        q = ID + LEGACY["ratio"].format(
            comp=comp if pol == "positive" else LEGACY["negative_ratio"], threshold=t
        )
    return q + END, None if kind == "ratio_unlabeled" else ratio >= t if pol == "positive" else ratio < t


def legacy_plan(cfg, root):
    root = Path(root)
    p = root / cfg["dataset"]["cohort"]
    source = (root / cfg["dataset"]["video_root"]).resolve()
    cohort = read(p)
    need(cohort["version"] == 1, "unsupported cohort")
    pair_ids = set()
    cases = []
    excluded = []
    audit_log = []
    observations = {}
    need(bool(cohort["pairs"]), "empty cohort")
    for pair in cohort["pairs"]:
        pid = pair["pair_id"]
        clips = pair["clips"]
        need(
            pid not in pair_ids and [x["copy"] for x in clips] == [0, 1],
            f"duplicate or incomplete pair: {pid}",
        )
        pair_ids.add(pid)
        fps = pair["fps"]
        need(
            fps == PHYSICAL["fps"]
            and all(type(x["ratio"]) in (float, int) and 0 <= x["ratio"] < 2 for x in clips),
            f"invalid rate or ratio: {pid}",
        )
        results = [audit(source, pair, cp, cfg["windows"]) for cp in clips]
        audit_log.append(dict(pair_id=pid, windows=[res for _, res in results]))
        failures = [
            dict(copy=i, window=k, reasons=v["reasons"])
            for i, (_, res) in enumerate(results)
            for k, v in res.items()
            if v["reasons"]
        ]
        if failures:
            excluded.append(dict(pair_id=pid, failures=failures))
            continue
        use_tail = any(x.get("archive_tail", False) for x in cfg["windows"].values())
        shared = {}
        if use_tail:
            tail = pair["tail_indices"]
            late = pair["late_indices"]
            need(
                len(tail) == 20
                and tail[10:] == late
                and all(n < pair["reset"] for n in tail[:10])
                and min(late) >= pair["reset"],
                "invalid anchored tail",
            )
            x = np.load(root / pair["late_source"], allow_pickle=False)
            need(
                x.dtype == np.uint8 and x.shape == (32, 256, 256, 3) and pixels(x) == pair["archive_rgb_sha"],
                "bad archived RGB",
            )
            need(pixels(x[-10:]) == pair["late_rgb_sha"], "late RGB drift")
            shared = decode(results[pair["recipient"]][0], set(tail[:10]), fps)
            shared.update(zip(late, x[-10:]))
            need(
                pixels(np.stack([shared[n] for n in tail])) == pair["shared_rgb_sha"], "shared tail RGB drift"
            )
        for i, (path, windows) in enumerate(results):
            get = {
                n
                for k, v in windows.items()
                for n in (
                    v["indices"][:-20] if cfg["windows"][k].get("archive_tail", False) else v["indices"]
                )
            }
            rgb = decode(path, get, fps)
            vids = {}
            for k, v in windows.items():
                ix = v["indices"]
                tail = pair["tail_indices"] if cfg["windows"][k].get("archive_tail", False) else []
                early = ix[: len(ix) - len(tail)]
                image = np.stack([rgb[n] for n in early] + [shared[n] for n in tail])
                local = [n - ix[0] for n in ix]
                tags = [f"{(a / fps + b / fps) / 2:.1f}" for a, b in zip(local[::2], local[1::2])]
                sha = pixels(image)
                observations.setdefault(sha, image)
                vids[k] = dict(
                    rgb_sha256=sha, source_indices=ix, local_indices=local, time_tags=tags, fps=fps
                )
            for arm, spec in cfg["arms"].items():
                kind = spec["question"]
                observation = vids.get(spec.get("window"))
                for t in spec.get("thresholds", [None]):
                    for pol in ("positive", "negative"):
                        q, truth = question(
                            kind,
                            t,
                            pol,
                            clips[i]["ratio"],
                            bool(observation and pair["impact"] in observation["source_indices"]),
                        )
                        case = dict(
                            pair_id=pid,
                            copy=i,
                            arm=arm,
                            kind=kind,
                            threshold=t,
                            polarity=pol,
                            prompt=q,
                            observation=observation,
                            truth=truth,
                        )
                        case["id"] = digest([pid, i, arm, t, pol])
                        cases.append(case)
    need(cases, "no eligible paired clips")
    return dict(
        version=1,
        config_sha256=digest(cfg),
        cohort_sha256=file_sha(p),
        cohort_name=cohort["name"],
        planned=len(cases),
        eligible_pairs=len(pair_ids) - len(excluded),
        excluded=excluded,
        audit=audit_log,
        cases=cases,
    ), observations


def record(condition, pid, copy, order, relation, truth, prompt, media, labels, answer, separator):
    key = dict(condition=condition, pair_id=pid, copy=copy, order=order, relation=relation)
    need(len(labels) == len(media), "wrong number of labels")
    return dict(
        key,
        id=digest(key),
        truth=truth,
        input=dict(prompt=prompt, media=media, labels=labels, tokens=answer["tokens"], separator=separator),
        maps_to=answer["maps_to"],
        epsilon=answer.get("tie_epsilon", 0),
    )


def build_input(case, images):
    # The processor receives no scene id, target, future coordinate or truth.
    args = case["input"]
    return dict(args, media=[dict(m, rgb=images[m["sha"]]) for m in args["media"]])


def media_item(images, array, kind, indices, fps, time):
    h = pixels(array)
    images.setdefault(h, array)
    local = [i - indices[0] for i in indices] if time == "local" else indices
    return dict(sha=h, kind=kind, indices=indices, local=local, fps=fps)


def ocp_fields(case, sources, members, evidence, view, early_slots):
    """Attach scoring references only. No simulator labels enter the processor input."""
    hidden = view.get("hide_slots", [None])[0] == 0
    distances, pads = [], []
    for m in members:
        src = sources[m]
        impact = src["anchors"]["first_wall_collision"]
        ix = evidence[m]["indices"]
        need(len(ix) == (2 if early_slots == 1 else 32), "unexpected OCP schedule")
        if early_slots == 1:
            need(ix[0] == impact + 66, "expected keyframe at impact+66")

        def pos(k):
            return src["frames"][f"{k:04d}"]["objects"]["positions"]

        w = src["wall"]
        visible = [
            k
            for k in ix[:early_slots]
            if k >= impact
            and sum(data.area(r) for r in src["masks"][f"{k:04d}"] if r["idx"] == src["target"]) >= 20
        ]
        need(visible, "no visible post-impact object in early source")
        distances.append(max(abs(float(pos(k)[src["target"]][0]) - float(pos(k)[w][0])) for k in visible))
        st = src["static"]
        zone = list(st["object_ids"]).index(st["zone_id"])
        p = pos(ix[-1])
        pads.append("NEAR" if abs(float(p[zone][0]) - float(p[w][0])) < 1.45 else "FAR")
    need(len(set(pads)) == 1, "inconsistent pad locations")
    if case["order"] == "BA":
        distances.reverse()
    if case["copy"] is None:
        label = "A_FARTHER" if distances[0] > distances[1] else "B_FARTHER"
        field = "EARLY_COMPARE"
    else:
        label = "FAR" if distances[0] >= 1.45 else "NEAR"
        field = "EARLY_REBOUND"
    case["observation_truth"] = {field: "OCCLUDED" if hidden else label, "LATE_PAD": pads[0]}
    case["contact_truth"] = case["truth"]
    if hidden and "OCCLUDED" in case["maps_to"]:
        case["truth"] = "OCCLUDED"


def scene_cases(cfg, pair, root, images):
    pid = pair["pair_id"]
    sources = [data.native(root, c) for c in pair["clips"]]
    need(len(sources) == 2, "expected a matched pair")
    for s in sources:
        s["pair_id"] = pid
    cache = {}
    rendered = {}
    evidence = {}
    cases = []
    for g in cfg["groups"]:
        task = cfg["tasks"][g["task"]]
        axes = ("views", "models", "templates", "answers", "orders", "relations")
        for name, model, template, answer, order, rel in product(*(g[k] for k in axes)):
            view = cfg["views"][name]
            window = cfg["sampling"][view["window"]]
            layout = view["layout"]
            source = view.get("source", "pair")
            if name not in cache:
                if "scene" in view:
                    key = (view["scene"], view["window"])
                    if key not in rendered:
                        scene = cfg["scenes"][view["scene"]]
                        rendered[key] = [
                            data.render(s, window, view, cfg["defaults"]["interpolation"], scene)
                            for s in sources
                        ]
                    raw = rendered[key]
                else:
                    raw = [data.render(s, window, view, cfg["defaults"]["interpolation"]) for s in sources]
                frames = [r[0] for r in raw]
                evidence[name] = [r[1] for r in raw]
                if "shared_tail" in view:
                    count = view["shared_tail"]
                    need(type(count) is int and 0 < count < len(frames[0]), "invalid shared suffix")
                    need(
                        evidence[name][0]["indices"][-count:] == evidence[name][1]["indices"][-count:],
                        "tail timing differs",
                    )
                    frames[1][-count:] = frames[0][-count:]
                cache[name] = frames
            condition = dict(task=g["task"], model=model, view=name, template=template, answer=answer)
            member_axis = (
                [view["member"]]
                if "member" in view
                else ([0, 1] if source in ("within_clip", "each", "identical") else [None])
            )
            for member in member_axis:
                members = [0, 1] if member is None else [member] * (1 if source == "each" else 2)
                slots = []
                vals = []
                for j, m in enumerate(members):
                    rgb = cache[name][m]
                    ix = evidence[name][m]["indices"]
                    if source == "within_clip":
                        need(
                            len(ix) == 2 and layout in ("dual_image", "side_by_side"),
                            "two observed instants required",
                        )
                        rgb, ix = rgb[j : j + 1], ix[j : j + 1]
                    if layout in ("dual_image", "image", "side_by_side", "stacked"):
                        rgb, ix = rgb[-1], ix[-1:]
                    at = task["at"]
                    k = ix[-1] if at == "last_visible" else sources[m]["anchors"][at["anchor"]] + at["ticks"]
                    if task["mode"] in ("forecast", "matched_counterfactual"):
                        need(
                            k > ix[-1] and source == "pair" and k < sources[m]["anchors"]["reset"],
                            "forecast target must be hidden",
                        )
                    if task["mode"] == "matched_counterfactual":
                        need(pair.get("verified_pair") is True, "unverified donor")
                    if task["measure"] == "view_occluded":
                        val = 1.0 if view.get("hide_slots") else 0.0
                    elif "scene" in view and task["measure"] == "screen_x":
                        val = evidence[name][m]["renders"][str(k)]["centroid_px"][0]
                    else:
                        val = data.measure(sources[m], task, k)
                    if view.get("flip") == "horizontal":
                        if task["measure"] in ("screen_x_delta", "screen_x_past_delta"):
                            val = -val
                        elif task["measure"] == "screen_x":
                            val = 255.0 - val
                    if view.get("reverse") and task["measure"] in (
                        "screen_x_delta",
                        "screen_x_past_delta",
                        "screen_span_delta",
                        "screen_step_delta",
                    ):
                        val = -val
                    vals.append(val)
                    if "marker_radius" in view:
                        rgb = data.horizontal_marker(vals[-1], view["marker_radius"])
                    slots.append((rgb, ix))
                if order == "BA":
                    slots.reverse()
                    vals.reverse()
                if task["compare"] == "threshold":
                    need(
                        (len(vals) == 1 or (source == "within_clip" and task["measure"] == "contact"))
                        and order == "AB",
                        "single-member threshold needs AB only",
                    )
                    delta = vals[-1] - task["threshold"]
                else:
                    need(len(vals) == 2, "expected two observations")
                    delta = (vals[1] - vals[0]) * (1 if task["compare"] == "second_vs_first" else -1)
                need(np.isfinite(delta), "invalid target")
                if task["mode"] == "unlabeled":
                    truth = None
                else:
                    need(delta != 0 or task["compare"] == "threshold", "undefined distance order")
                    truth = bool((delta >= 0) == (rel == "gt"))
                kind = "video" if layout.endswith("video") else "image"
                if "marker_radius" in view:
                    centers = []
                    for image, _ in slots:
                        weights = (255 - image[:, :, 0]).sum(0)
                        centers.append(float(np.average(np.arange(image.shape[1]), weights=weights)))
                    need((centers[1] - centers[0]) * (vals[1] - vals[0]) > 0, "marker order lost")
                if layout in ("side_by_side", "stacked"):
                    slots = [
                        (
                            np.concatenate([r for r, _ in slots], axis=int(layout == "side_by_side")),
                            sum([ix for _, ix in slots], []),
                        )
                    ]
                if layout == "text":
                    slots = []
                need(
                    len(slots) == (2 if layout.startswith("dual") else 0 if layout == "text" else 1),
                    "incompatible layout",
                )
                media = [
                    media_item(images, rgb, kind, ix, window["fps"], window["time"]) for rgb, ix in slots
                ]
                tpl = cfg["prompts"]["templates"][template]
                fields = dict(
                    relation=task.get("relations", cfg["prompts"]["relations"])[rel],
                    threshold=task.get("threshold"),
                )
                if task["mode"] == "oracle":
                    fields["value"] = vals[0]
                q = tpl.format(**fields)
                labels = view.get("labels", cfg["prompts"]["labels"][: len(media)])
                cases.append(
                    record(
                        condition,
                        pid,
                        member,
                        order,
                        rel,
                        truth,
                        q,
                        media,
                        labels,
                        cfg["answers"][answer],
                        view.get("separator", " "),
                    )
                )
                if "early_slots" in task:
                    ocp_fields(
                        cases[-1],
                        sources,
                        [member] if member is not None else members,
                        evidence[name],
                        view,
                        task["early_slots"],
                    )
    return cases, evidence


def compile_plan(cfg, root):
    """Both old and new sources produce the same runtime records."""
    if cfg.get("protocol") == PROTOCOLS["prefixes"]["layers"]:
        from walllab.protocols.registry import compile_protocol

        return compile_protocol(cfg, root)
    if cfg["version"] == 1:
        old, images = legacy_plan(cfg, root)
        cases = []
        for c in old["cases"]:
            o = c["observation"]
            media = (
                []
                if o is None
                else [
                    dict(
                        kind="video",
                        sha=o["rgb_sha256"],
                        indices=o["source_indices"],
                        local=o["local_indices"],
                        fps=o["fps"],
                    )
                ]
            )
            condition = dict(
                model="default", task=c["arm"], view=c["arm"], template=c["threshold"], answer="binary"
            )
            ans = dict(tokens=["YES", "NO"], maps_to=[True, False], tie_epsilon=1e-6)
            cases.append(
                record(
                    condition,
                    c["pair_id"],
                    c["copy"],
                    "AB",
                    c["polarity"],
                    c["truth"],
                    c["prompt"],
                    media,
                    [""] * len(media),
                    ans,
                    "",
                )
            )
        return dict(old, cases=cases, format=3), images
    if "layouts" in cfg["dataset"]:
        return static_plan(cfg)
    ds = cfg["dataset"]
    path = root / ds["cohort"]
    need(file_sha(path) == ds["sha256"], "changed cohort")
    pairs = read(path)["pairs"]
    need(len(set(p["pair_id"] for p in pairs)) == len(pairs) == ds["expected_pairs"], "incomplete cohort")
    for view in cfg["views"].values():
        if "crop_schedule" in view:
            need(
                {p["pair_id"] for p in pairs} <= set(data.crop_schedule(view["crop_schedule"])),
                "crop schedule missing pairs",
            )
    cases, images, excluded, audits = [], {}, [], {}
    for pair in pairs:
        try:
            seq, evidence = scene_cases(cfg, pair, (root / ds["root"]).resolve(), images)
        except data.Ineligible as error:
            if ds["on_invalid"] == "fail":
                raise
            excluded.append(dict(pair_id=pair["pair_id"], reason=str(error)))
            continue
        cases.extend(seq)
        audits[pair["pair_id"]] = evidence
    need(cases and len({c["id"] for c in cases}) == len(cases), "empty or duplicate cases")
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=len(audits),
        excluded=excluded,
        planned=len(cases),
        audit=audits,
        cases=cases,
    ), images


def static_plan(cfg):
    """Compile static coordinates without any simulator, temporal inputs or prior scores."""
    from collections import Counter

    scene = next(iter(cfg["scenes"].values()))
    cases, images, audit = [], {}, {}
    sizes = set()
    for layout in cfg["dataset"]["layouts"]:
        pid = layout["pair_id"]
        need(pid not in audit, "duplicate layout id")
        pairs = data.layout_pairs(scene, layout, images)
        audit[pid] = pairs
        for side, variants in pairs.items():
            for variant, pair in variants.items():
                sizes.update((c["target_pixels"], c["wall_pixels"]) for c in pair["clips"])
                for g in cfg["groups"]:
                    spec = cfg["tasks"][g["task"]]
                    rels = spec.get("relations", cfg["prompts"]["relations"])
                    for view, model, tpl, ans, order, rel in product(
                        *(g[k] for k in ("views", "models", "templates", "answers", "orders", "relations"))
                    ):
                        labels = cfg["views"][view]["labels"]
                        answer = cfg["answers"][ans]
                        prompt = cfg["prompts"]["templates"][tpl].format(relation=rels[rel])
                        need(set(rels) == {"gt", "lt"} and rels["gt"] != rels["lt"], "missing polarity")
                        for j, label in enumerate(labels):
                            token = answer["tokens"][answer["maps_to"].index(bool(j))]
                            need(
                                label.strip() == f"Image {token}:", "label mapping disagrees with image order"
                            )
                        cond = dict(
                            model=model,
                            view=view,
                            task=g["task"],
                            template=tpl,
                            answer=ans,
                            side=side,
                            variant=variant,
                        )
                        a, b = pair["clips"][:: 1 if order == "AB" else -1]
                        truth = (b["gap"] > a["gap"]) == (rel == "gt")
                        need(truth == ((b["pixel_gap"] > a["pixel_gap"]) == (rel == "gt")), "pixel truth")
                        media = [dict(sha=c["sha"], kind="image") for c in (a, b)]
                        cases.append(
                            record(cond, pid, None, order, rel, truth, prompt, media, labels, answer, " ")
                        )
    need(len(sizes) == 1 and len(audit) == cfg["dataset"]["expected_pairs"], "changing size or layout count")
    need(len({c["id"] for c in cases}) == len(cases) > 0, "duplicate cases")
    groups = {}
    balance = Counter()
    for c in cases:
        a = c["condition"]
        key = (
            c["pair_id"],
            a["model"],
            a["side"],
            a["view"],
            a["task"],
            a["template"],
            c["order"],
            c["relation"],
        )
        group = groups.setdefault(key, {})
        need(a["variant"] not in group, "duplicate static observation")
        group[a["variant"]] = c
        balance[key[:-2] + (a["variant"], c["truth"])] += 1
    for k, by_variant in groups.items():
        for name in scene["roles"]:
            need(all(balance[k[:-2] + (name, y)] == 2 for y in (True, False)), "unbalanced labels")
        for u, v in scene["counterfactuals"]:
            a, b = by_variant[u], by_variant[v]
            need(
                a["truth"] != b["truth"]
                and a["maps_to"] == b["maps_to"]
                and all(a["input"][f] == b["input"][f] for f in ("labels", "prompt", "tokens", "separator")),
                "inconsistent intervention",
            )
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=len(audit),
        planned=len(cases),
        excluded=[],
        cases=cases,
        audit=audit,
    ), images


def audit_equivalence(cfg, plan, receipts):
    """Verify the same grids, pixels and text tokenization under every model."""
    matched = {}
    signatures = {}
    scene = next(iter(cfg["scenes"].values()))
    for c in plan["cases"]:
        a = c["condition"]
        r = receipts[c["id"]]
        key = (c["pair_id"], a["side"], a["variant"], a["view"], c["order"], c["relation"], a["template"])
        sig = digest([c["input"], c["truth"], c["maps_to"], {k: v for k, v in r.items() if k != "input_id"}])
        need(matched.setdefault(key, sig) == sig, "different model inputs")
        textual = (a["view"], a["template"], c["relation"])
        need(signatures.setdefault(textual, r["input_ids_sha256"]) == r["input_ids_sha256"], "text leakage")
        need(
            r["grid"] == [[1, scene["resolution"][1] // 16, scene["resolution"][0] // 16]] * 2
            and not r["tags"],
            "wrong grid",
        )
    need(len(matched) * len(cfg["models"]) == len(plan["cases"]), "missing model cases")
    return dict(
        equal_cases=len(matched),
        models=list(cfg["models"]),
        unique_token_prompts=len(signatures),
        layouts=len(plan["audit"]),
        checked_cases=len(receipts),
        cases_sha256=digest(sorted(matched.values())),
    )
