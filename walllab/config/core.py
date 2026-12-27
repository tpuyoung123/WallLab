"""Shared serialization and strict configuration for the independent Wall runner."""

import hashlib
import json
import math
import re
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    q = path.with_name(path.name + ".tmp")
    q.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    q.replace(path)


def inside(root, name):
    p = (root / name).resolve()
    need(p.is_relative_to(root.resolve()), f"path escapes dataset root: {name}")
    return p


def config(path):
    from walllab.config.config_tree import resolve

    kind, cfg = resolve(path)
    need(kind == "evaluation", "expected evaluation config")
    return cfg


def validate_config(c):
    from walllab.config.settings import PROTOCOLS

    def keys(obj, required, optional=()):
        need(
            isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(optional),
            f"expected keys {required}; optional {optional}: {obj}",
        )

    if isinstance(c, dict) and c.get("version") == 3:
        if c.get("protocol") == PROTOCOLS["prefixes"]["layers"]:
            from walllab.protocols.hierarchy import validate

            return validate(c)
        return normalize(c)
    keys(c, ("version", "run_id", "dataset", "model", "windows", "arms", "statistics"))
    need(c["version"] == 1 and type(c["version"]) is int, "unsupported version")
    need(
        isinstance(c["run_id"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", c["run_id"]),
        "unsafe run_id",
    )
    keys(c["dataset"], ("video_root", "cohort"))
    need(all(isinstance(x, str) and x for x in c["dataset"].values()), "invalid dataset paths")
    keys(c["model"], ("path", "dtype", "attention", "min_free_gib"))
    m = c["model"]
    need(
        isinstance(m["path"], str)
        and m["path"]
        and m["dtype"] == "bfloat16"
        and m["attention"] == "sdpa"
        and type(m["min_free_gib"]) in (int, float)
        and math.isfinite(m["min_free_gib"])
        and 8 <= m["min_free_gib"] <= 80,
        "invalid model contract",
    )
    need(isinstance(c["windows"], dict) and c["windows"], "windows must be a non-empty mapping")
    for name, w in c["windows"].items():
        keys(w, ("offsets",), ("archive_tail", "single_impact", "min_target_pixels"))
        lohi = w["offsets"]
        need(
            isinstance(lohi, list) and len(lohi) == 2 and all(type(x) is int for x in lohi),
            f"{name}: invalid offsets",
        )
        lo, hi = lohi
        need(
            lo < 0 and lo <= hi < 120 and hi - lo + 1 in range(2, 65, 2),
            f"{name}: expected 2–64 even consecutive frames",
        )
        need(
            all(type(w.get(k, False)) is bool for k in ("archive_tail", "single_impact")),
            f"{name}: gates must be boolean",
        )
        need(
            type(w.get("min_target_pixels", 20)) is int and 0 <= w.get("min_target_pixels", 20) <= 65536,
            f"{name}: bad visibility threshold",
        )
    need(isinstance(c["arms"], dict) and c["arms"], "arms must be a non-empty mapping")
    used = set()
    for k, a in c["arms"].items():
        keys(a, ("question",), ("window", "thresholds"))
        q = a["question"]
        need(q in ("reversal", "ratio", "ratio_unlabeled", "number_oracle"), f"{k}: unknown question")
        if q != "number_oracle":
            need(a.get("window") in c["windows"], f"{k}: unknown window")
            used.add(a["window"])
            lo, hi = c["windows"][a["window"]]["offsets"]
            if q.startswith("ratio"):
                need(
                    (hi < 0) == (q == "ratio_unlabeled"),
                    f"{k}: use unlabeled ratio before impact; labeled ratio requires impact and rebound",
                )
            if q == "ratio_unlabeled":
                need(
                    not c["windows"][a["window"]].get("archive_tail", False),
                    f"{k}: preimpact arm cannot append tail",
                )
        else:
            need("window" not in a, f"{k}: oracle is text only")
        if q == "reversal":
            need(
                "thresholds" not in a and not c["windows"][a["window"]].get("archive_tail", False),
                f"{k}: reversal is a contiguous early-window task",
            )
        else:
            ts = a.get("thresholds")
            need(
                isinstance(ts, list)
                and ts
                and all(
                    type(t) in (int, float) and 0 < t < 2 and abs(t * 1000 - round(t * 1000)) < 1e-8
                    for t in ts
                )
                and len(ts) == len(set(ts)),
                f"{k}: thresholds need unique values at 3 decimal precision",
            )
    need(used == set(c["windows"]), "unused window definitions")
    keys(c["statistics"], ("draws", "seed"), ("compare",))
    st = c["statistics"]
    need(
        type(st["draws"]) is int
        and 100 <= st["draws"] <= 50000
        and type(st["seed"]) is int
        and 0 <= st["seed"] < 2**32,
        "invalid bootstrap",
    )
    comparisons = st.get("compare", [])
    need(isinstance(comparisons, list), "compare must be a list")
    seen = set()
    for k in comparisons:
        need(
            isinstance(k, list)
            and len(k) == 2
            and all(isinstance(x, str) and x in c["arms"] for x in k)
            and k[0] != k[1]
            and tuple(k) not in seen,
            "bad comparison",
        )
        seen.add(tuple(k))
        a, b = [c["arms"][x] for x in k]
        need(
            a["question"] == b["question"]
            and a["question"] in ("reversal", "ratio")
            and a.get("thresholds") == b.get("thresholds"),
            "compare only corresponding labeled questions and thresholds",
        )
    return c


HOME = Path(__file__).resolve().parents[2]


def fields(obj, required, optional=""):
    req = set(required.split())
    need(
        isinstance(obj, dict) and req <= obj.keys() <= req | set(optional.split()),
        f"required {required}, optional {optional}, got {obj}",
    )


def normalize(raw):
    """Only named axes expand. Reject misspellings before decoding pixels."""
    import copy
    import itertools
    from string import Formatter

    from walllab.config.settings import PATHS

    c = copy.deepcopy(raw)
    fields(
        c,
        "version run_id dataset models sampling views tasks prompts answers defaults groups statistics",
        "reuse scenes",
    )
    need(
        c["version"] == 3 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", c["run_id"]),
        "invalid spec or run id",
    )
    d = c["dataset"]
    if "layouts" in d:
        validate_static(c)
    else:
        fields(d, "root cohort sha256 pair_key expected_pairs on_invalid")
    need(
        d["pair_key"] == "pair_id"
        and d["on_invalid"] in ("fail", "intersection")
        and type(d["expected_pairs"]) is int
        and d["expected_pairs"] > 0
        and ("layouts" in d or re.fullmatch("[0-9a-f]{64}", d["sha256"])),
        "dataset contract",
    )
    for m in c["models"].values():
        fields(m, "path dtype attention min_free_gib", "adapter")
        need(
            m["dtype"] == "bfloat16" and m["attention"] == "sdpa" and 8 <= m["min_free_gib"] <= 80,
            "model contract",
        )
        if "adapter" in m:
            need(
                isinstance(m["adapter"], str) and m["adapter"] and not Path(m["adapter"]).is_absolute(),
                "adapter must be a non-empty path relative to WallLab/",
            )
    for w in c["sampling"].values():
        if "schedule" in w:
            fields(w, "schedule fps time")
            need(
                w["fps"] == 30 and w["time"] in ("local", "native") and isinstance(w["schedule"], str),
                "schedule",
            )
            continue
        fields(w, "anchor offsets stride fps time")
        lo, hi = w["offsets"]
        need(
            w["anchor"] in ("first_wall_collision", "reset", "cutoff")
            and w["time"] in ("local", "native")
            and w["fps"] == 30
            and all(type(n) is int for n in (lo, hi, w["stride"]))
            and lo <= hi
            and w["stride"] > 0
            and (hi - lo) % w["stride"] == 0,
            "sampling contract",
        )
    fields(c["defaults"], "models orders relations answers interpolation")
    need(c["defaults"]["interpolation"] in ("bicubic", "linear", "nearest"), "interpolation")
    for scene in c.get("scenes", {}).values():
        if "layouts" in d:
            continue
        fields(scene, "source camera resolution background target_color wall_color light ambient")
        need(scene["source"] == "physion_mesh", "unsupported renderer")
        cam = scene["camera"]
        fields(cam, "projection center yaw_deg elevation_deg pixels_per_meter")
        need(
            cam["projection"] == "orthographic"
            and len(cam["center"]) == 3
            and all(
                type(x) in (int, float) and math.isfinite(x)
                for x in [*cam["center"], cam["yaw_deg"], cam["elevation_deg"], cam["pixels_per_meter"]]
            )
            and -90 < cam["elevation_deg"] < 90
            and cam["pixels_per_meter"] > 0,
            "invalid camera",
        )
        for field in ("background", "target_color", "wall_color"):
            need(
                len(scene[field]) == 3 and all(type(x) is int and 0 <= x <= 255 for x in scene[field]),
                "RGB triplet required",
            )
        need(
            len(scene["light"]) == 3
            and all(math.isfinite(x) for x in scene["light"])
            and any(scene["light"])
            and 0 <= scene["ambient"] <= 1,
            "invalid lighting",
        )
        need(
            len(scene["resolution"]) == 2
            and all(type(x) is int and 32 <= x <= 1024 and x % 32 == 0 for x in scene["resolution"]),
            "render size must align to 32",
        )
    for view in c["views"].values():
        if "layouts" in d:
            continue
        fields(
            view,
            "layout window crop size",
            "source labels separator freeze_after mask shared_tail hide_slots tile_mask marker_radius scene crop_schedule member flip reverse",
        )
        need(view.get("source", "pair") in ("pair", "within_clip", "each", "identical"), "source")
        if "scene" in view:
            need(view["scene"] in c.get("scenes", {}), "unknown scene")
            need(
                view["crop"] is None
                and view["size"] == c["scenes"][view["scene"]]["resolution"]
                and view["layout"]
                in ("dual_image", "dual_video", "image", "video", "stacked", "side_by_side")
                and not {
                    "mask",
                    "shared_tail",
                    "hide_slots",
                    "tile_mask",
                    "marker_radius",
                    "freeze_after",
                }.intersection(view)
                and "schedule" not in c["sampling"].get(view["window"], {}),
                "incompatible rendered input",
            )
        if "marker_radius" in view:
            radius = view["marker_radius"]
            need(
                type(radius) is int
                and 1 <= radius <= 64
                and view["layout"] in ("dual_image", "stacked")
                and not set(view).intersection(
                    ("mask", "tile_mask", "freeze_after", "hide_slots", "shared_tail")
                )
                and view["crop"] is None
                and view["size"] == [256, 256],
                "invalid horizontal marker view",
            )
        if "member" in view:
            member_ok = (view.get("source") == "each" and view["layout"] in ("video", "image")) or (
                view.get("source") == "within_clip" and view["layout"] in ("dual_image", "side_by_side")
            )
            need(
                member_ok and type(view["member"]) is int and view["member"] in (0, 1),
                "invalid member selection",
            )
        if "flip" in view:
            need(
                view["flip"] == "horizontal"
                and view["layout"] in ("video", "image", "dual_video", "dual_image")
                and "scene" not in view,
                "invalid horizontal flip",
            )
        if "reverse" in view:
            need(
                view["reverse"] is True
                and view["layout"] in ("video", "image", "dual_video", "dual_image")
                and "scene" not in view,
                "invalid reverse playback",
            )
        if "crop_schedule" in view:
            need(
                view["crop"] is None
                and view["layout"]
                in ("dual_image", "dual_video", "image", "video", "side_by_side", "stacked")
                and not set(view).intersection(
                    (
                        "scene",
                        "mask",
                        "tile_mask",
                        "freeze_after",
                        "hide_slots",
                        "shared_tail",
                        "marker_radius",
                    )
                )
                and isinstance(view["crop_schedule"], str)
                and view["crop_schedule"].startswith(PATHS["crop_dir"])
                and view["crop_schedule"].endswith(".json"),
                "invalid crop schedule",
            )
        if "labels" in view:
            need(
                isinstance(view["labels"], list) and all(isinstance(x, str) for x in view["labels"]),
                "media labels",
            )
        need(
            view["window"] in c["sampling"]
            and view["layout"]
            in ("video", "image", "dual_video", "dual_image", "side_by_side", "stacked", "text"),
            "view layout",
        )
        if ("flip" in view or "reverse" in view) and "schedule" in c["sampling"][view["window"]]:
            need(False, "flip/reverse require ordinary offset sampling")
        need(
            len(view["size"]) == 2
            and all(type(n) is int and 32 <= n <= 1024 and n % 32 == 0 for n in view["size"]),
            "size must align to 32",
        )
        for box in (view["crop"], view.get("mask")):
            if box is not None:
                x, y, u, v = box
                need(
                    all(type(n) is int for n in box) and 0 <= x < u <= 256 and 0 <= y < v <= 256,
                    "invalid rectangle",
                )
        if "hide_slots" in view:
            i, j = view["hide_slots"]
            need(0 <= i < j, "invalid hidden slots")
        if "freeze_after" in view:
            need(type(view["freeze_after"]) is int, "freeze_after must be a frame offset")
    for task in c["tasks"].values():
        fields(task, "measure at compare mode", "require threshold relations early_slots")
        if "early_slots" in task:
            need(
                task["measure"] == "contact"
                and task["mode"] == "observed"
                and type(task["early_slots"]) is int
                and task["early_slots"] in (1, 16),
                "early_slots requires a Wall OCP keyframe or video protocol",
            )
        if "relations" in task:
            fields(task["relations"], "gt lt")
            need(all(isinstance(v, str) and v for v in task["relations"].values()), "relation text required")
        need(
            task["measure"]
            in (
                "wall_normal_distance",
                "screen_x",
                "screen_x_delta",
                "screen_x_past_delta",
                "screen_step_delta",
                "screen_span_delta",
                "rebound_ratio",
                "material",
                "normal_speed",
                "reversal",
                "contact",
                "view_occluded",
                "distance_delta",
                "distance_step_delta",
            ),
            "measure",
        )
        need(task["compare"] in ("second_vs_first", "first_vs_second", "threshold"), "comparison")
        if task["measure"] == "contact":
            need(
                task["at"] == "last_visible"
                and task["compare"] in ("threshold", "second_vs_first", "first_vs_second"),
                "contact after visible segment",
            )
        if task["measure"] == "view_occluded":
            need(
                task["at"] == "last_visible"
                and task["compare"] == "threshold"
                and task["mode"] == "observed",
                "view occlusion requires observed threshold",
            )
        if task["measure"] == "distance_delta":
            need(
                task["at"] == "last_visible"
                and task["compare"] == "threshold"
                and task["mode"] == "observed",
                "distance delta requires observed threshold",
            )
        if task["measure"] == "distance_step_delta":
            need(
                task["at"] == "last_visible"
                and task["compare"] == "threshold"
                and task["mode"] == "observed",
                "distance step delta requires observed threshold",
            )
        if task["measure"] == "screen_x_delta":
            need(
                task["at"] == "last_visible"
                and task["compare"] == "threshold"
                and task["mode"] == "observed",
                "screen x delta requires observed threshold",
            )
        if task["measure"] in ("screen_x_past_delta", "screen_step_delta", "screen_span_delta"):
            need(
                task["at"] == "last_visible"
                and task["compare"] == "threshold"
                and task["mode"] == "observed",
                "screen motion measures require observed threshold",
            )
        need(
            task["mode"] in ("observed", "forecast", "matched_counterfactual", "unlabeled", "oracle"), "mode"
        )
        if task["mode"] == "matched_counterfactual":
            need(task.get("require") == "verified_pair", "require verified pair")
        if task["compare"] == "threshold":
            need(type(task.get("threshold")) in (float, int), "missing threshold")
        if task["at"] != "last_visible":
            fields(task["at"], "anchor ticks")
            need(
                task["at"]["anchor"] in ("first_wall_collision", "reset", "cutoff")
                and type(task["at"]["ticks"]) is int,
                "target time",
            )
    prompts = c["prompts"]
    fields(prompts, "labels relations templates")
    need(set(prompts["relations"]) <= set(("gt", "lt")), "relation")
    for a in c["answers"].values():
        need(
            isinstance(a, dict) and a.get("scoring") in ("next_token", "generate", "observation"),
            "unknown answer scoring",
        )
        if a["scoring"] == "next_token":
            fields(a, "scoring tokens maps_to tie_epsilon")
            need(
                len(a["tokens"]) == len(set(a["tokens"])) == 2
                and all(isinstance(t, str) and t and t != "tie" for t in a["tokens"])
                and all(type(x) is bool for x in a["maps_to"])
                and sorted(a["maps_to"]) == [False, True]
                and 0 <= a["tie_epsilon"] < 1,
                "invalid binary answer mapping",
            )
        else:
            fields(
                a,
                "scoring tokens maps_to max_new_tokens greedy parse",
                "batch repetition_penalty no_repeat_ngram_size temperature top_p top_k stop_strings seed record_yesno_logits",
            )
            if "record_yesno_logits" in a:
                need(
                    a["record_yesno_logits"] is True
                    and a["scoring"] == "generate"
                    and a["tokens"] == ["YES", "NO"]
                    and a["greedy"] is True
                    and not c.get("reuse", {}).get("sources"),
                    "answer logits require fresh greedy YES/NO generation",
                )
            diagnostic = (
                a["scoring"] == "generate"
                and a["tokens"] == ["YES", "NO", "OCCLUDED"]
                and len(a["maps_to"]) == 3
                and a["maps_to"][0] is True
                and a["maps_to"][1] is False
                and a["maps_to"][2] == "OCCLUDED"
            )
            need(
                diagnostic
                or (
                    len(a["tokens"]) == len(set(a["tokens"])) == 2
                    and all(isinstance(t, str) and t and t != "tie" for t in a["tokens"])
                    and all(type(x) is bool for x in a["maps_to"])
                    and sorted(a["maps_to"]) == [False, True]
                ),
                "invalid generation answer mapping",
            )
            need(type(a["max_new_tokens"]) is int and 1 <= a["max_new_tokens"] <= 16384, "max_new_tokens")
            need(type(a["greedy"]) is bool, "greedy")
            need(isinstance(a["parse"], str) and a["parse"], "parse regex")
            try:
                rx = re.compile(a["parse"])
            except re.error:
                need(False, "invalid parse regex")
            need(
                rx.groups == 1 if a["scoring"] == "generate" else rx.groups in (2, 4),
                "parse needs one capture group for generate or two/four for observation",
            )
            if diagnostic:
                for token in a["tokens"]:
                    match = re.search(a["parse"], "ANSWER: " + token, re.I)
                    need(match and match.group(1) == token, "diagnostic parser misses " + token)
            if "batch" in a:
                need(type(a["batch"]) is int and 1 <= a["batch"] <= 32, "batch")
            if "repetition_penalty" in a:
                need(
                    type(a["repetition_penalty"]) in (int, float) and 0.0 < a["repetition_penalty"] <= 3.0,
                    "repetition_penalty",
                )
            if "no_repeat_ngram_size" in a:
                need(
                    type(a["no_repeat_ngram_size"]) is int and 0 <= a["no_repeat_ngram_size"] <= 64,
                    "no_repeat_ngram_size",
                )
            if "temperature" in a:
                need(type(a["temperature"]) in (int, float) and 0.0 < a["temperature"] <= 2.0, "temperature")
            if "top_p" in a:
                need(type(a["top_p"]) in (int, float) and 0.0 < a["top_p"] <= 1.0, "top_p")
            if "top_k" in a:
                need(type(a["top_k"]) is int and 0 <= a["top_k"] <= 200, "top_k")
            if "stop_strings" in a:
                need(
                    isinstance(a["stop_strings"], list)
                    and a["stop_strings"]
                    and all(isinstance(x, str) and x for x in a["stop_strings"]),
                    "stop_strings",
                )
            if "seed" in a:
                need(type(a["seed"]) is int and 0 <= a["seed"] < 2**32, "seed")
    axes = dict(
        models=c["models"],
        views=c["views"],
        templates=prompts["templates"],
        orders=["AB", "BA"],
        relations=prompts["relations"],
        answers=c["answers"],
    )
    seen = set()
    need(c["groups"], "empty groups")
    for g in c["groups"]:
        fields(g, "task templates views", "models orders relations answers")
        need(g["task"] in c["tasks"], "unknown task")
        task = c["tasks"][g["task"]]
        for key, choices in axes.items():
            vals = g.setdefault(key, c["defaults"].get(key))
            need(
                isinstance(vals, list) and vals and len(vals) == len(set(vals)) and set(vals) <= set(choices),
                f"invalid {key}: {vals}",
            )
        for v in g["views"]:
            view = c["views"][v]
            source = view.get("source", "pair")
            if any(len(c["answers"][a]["tokens"]) == 3 for a in g["answers"]):
                need(
                    "early_slots" in task
                    and task["compare"] == "threshold"
                    and source in ("each", "within_clip")
                    and g["relations"] == ["gt"],
                    "ternary diagnosis requires a single-clip contact task with early_slots",
                )
            if "early_slots" in task:
                need(
                    (task["early_slots"] == 1 and source == "within_clip" and view["layout"] == "dual_image")
                    or (
                        task["early_slots"] == 16
                        and (source, view["layout"]) in (("each", "video"), ("pair", "dual_video"))
                    ),
                    "incompatible early segment",
                )
                i, j = view.get("hide_slots", [0, 0])
                need(
                    i >= task["early_slots"] or (i == 0 and j >= task["early_slots"]) or j == 0,
                    "partial early occlusion is undefined",
                )
            if "marker_radius" in view:
                need(
                    task["measure"] == "screen_x" and task["at"] == "last_visible" and source == "pair",
                    "markers only support observed horizontal position",
                )
            if "scene" in view and task["measure"] == "screen_x":
                need(task["at"] == "last_visible", "screen position must be measured from a visible render")
            if source == "identical":
                need(task["mode"] == "unlabeled", "identical videos have no strict order")
            if view["layout"] == "text":
                need(task["mode"] in ("unlabeled", "oracle"), "text only needs explicit supervision policy")
        for tpl in g["templates"]:
            if len(g["relations"]) > 1:
                need("{relation}" in prompts["templates"][tpl], "polarity must change the question")
            for _, name, fmt, conv in Formatter().parse(prompts["templates"][tpl]):
                need(
                    name in (None, "relation", "threshold", "value") and not conv and not fmt,
                    "unsafe placeholder",
                )
                if name == "value":
                    need(task["mode"] == "oracle", "unsupervised input cannot contain value")
                if name == "threshold":
                    need("threshold" in task, "missing threshold")
        for values in itertools.product(*(g[k] for k in axes)):
            key = (g["task"], *values)
            need(key not in seen, "duplicate condition")
            seen.add(key)
    stats = c["statistics"]
    fields(stats, "unit draws seed contrasts")
    need(
        stats["unit"] == "pair_id" and 100 <= stats["draws"] <= 50000 and 0 <= stats["seed"] < 2**32,
        "paired bootstrap",
    )
    for x in stats["contrasts"]:
        fields(x, "within axis reference levels")
        need(
            x["within"] in c["tasks"]
            and x["axis"] in ("view", "model", "template", "answer")
            and x["levels"],
            "invalid contrast",
        )
    reuse = c.setdefault("reuse", dict(sources=[], on_miss="infer"))
    fields(reuse, "sources on_miss")
    need(isinstance(reuse["sources"], list) and reuse["on_miss"] in ("infer", "fail"), "invalid reuse policy")
    return c


load_config = config


def validate_static(cfg):
    """Explicit matched layouts. Coordinates are in orthographic pixel units."""
    d = cfg["dataset"]
    fields(d, "layouts pair_key expected_pairs on_invalid")
    need(
        d["on_invalid"] == "fail" and not cfg["sampling"] and len(cfg["scenes"]) == 1,
        "fixed static layouts required",
    )
    scene = next(iter(cfg["scenes"].values()))
    fields(
        scene,
        "source resolution background target_color wall_color radius wall_half_width wall_half_height min_gap min_difference min_border sides roles counterfactuals",
    )
    need(
        scene["source"] == "orthographic_pair" and sorted(scene["sides"]) == ["left", "right"],
        "need both sides",
    )
    need(
        len(scene["resolution"]) == 2
        and all(type(i) is int and 32 <= i <= 1024 and i % 32 == 0 for i in scene["resolution"]),
        "invalid size",
    )
    need(
        all(
            type(scene[k]) is int and scene[k] > 0
            for k in (
                "radius",
                "wall_half_width",
                "wall_half_height",
                "min_gap",
                "min_difference",
                "min_border",
            )
        ),
        "positive integer geometry required",
    )
    colors = [scene[k] for k in ("background", "target_color", "wall_color")]
    need(
        all(len(v) == 3 and all(type(n) is int and 0 <= n <= 255 for n in v) for v in colors)
        and len({tuple(v) for v in colors}) == 3,
        "invalid palette",
    )
    need(
        set(scene["roles"].values()) <= {"fixed_object", "fixed_wall", "congruent", "conflict"},
        "unknown role",
    )
    need(
        all(a != b and a in scene["roles"] and b in scene["roles"] for a, b in scene["counterfactuals"]),
        "counterfactual names",
    )
    need(len({digest(x["conditions"]) for x in d["layouts"]}) == d["expected_pairs"], "duplicate geometry")
    for layout in d["layouts"]:
        fields(layout, "pair_id object_y conditions")
        need(
            type(layout["object_y"]) is int and set(layout["conditions"]) == set(scene["roles"]),
            "layout incomplete",
        )
        for item in layout["conditions"].values():
            fields(item, "object_x wall_x")
            need(
                all(len(a) == 2 and all(type(x) is int for x in a) for a in item.values()), "pair coordinates"
            )
    for v in cfg["views"].values():
        fields(v, "scene layout labels")
        need(
            v["scene"] in cfg["scenes"] and v["layout"] == "dual_image" and len(v["labels"]) == 2,
            "expected two images",
        )
    for t in cfg["tasks"].values():
        need(
            t["measure"] == "wall_normal_distance"
            and t["compare"] == "second_vs_first"
            and t["mode"] == "observed"
            and t["at"] == "last_visible",
            "only static distance comparisons",
        )
