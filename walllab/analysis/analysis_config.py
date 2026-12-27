"""Validation and orchestration of a frozen physical cohort with configurable readouts."""

import re
from types import SimpleNamespace

from walllab.config.core import HOME, digest, fields, need, read, write


def unique(items, allowed, empty=False):
    need(
        isinstance(items, list)
        and (items or empty)
        and len(items) == len(set(items))
        and set(items) <= set(allowed),
        f"invalid selection {items}",
    )


def validate(c):
    from walllab.analysis.counterfactual import DATASET
    from walllab.analysis.linear_probe import BINARY, CONTINUOUS
    from walllab.analysis.trace import REGIONS
    from walllab.config.settings import ANALYSIS

    fields(
        c,
        "run_id models dataset smoke hidden_states linear_probe activation_patching attention_knockout statistics",
        "followup calibration composition",
    )
    need(re.fullmatch(r"[\w-]+", c["run_id"]) and type(c["smoke"]) is bool, "invalid run settings")
    dataset = DATASET
    need(digest(c["dataset"]) == digest(dataset), "frozen counterfactual dataset changed")
    need(isinstance(c["models"], dict) and c["models"], "models missing")
    for name, m in c["models"].items():
        fields(m, "path dtype attention min_free_gib", "adapter")
        need(
            re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            and m["attention"] == "sdpa"
            and m["dtype"] == "bfloat16"
            and 8 <= m["min_free_gib"] <= 80
            and m["path"] == ANALYSIS["models"]["base"]["path"],
            "invalid analysis model",
        )
        if "adapter" in m:
            need(isinstance(m["adapter"], str) and m["adapter"], "invalid adapter")
    h, p, a, k, s = [
        c[x]
        for x in ("hidden_states", "linear_probe", "activation_patching", "attention_knockout", "statistics")
    ]
    fields(h, "layers regions")
    fields(a, "layers region bidirectional controls")
    fields(k, "layers target", "control_seed")
    if "control_seed" in k:
        need(type(k["control_seed"]) is int and 0 <= k["control_seed"] < 2**32, "invalid control seed")
    for section in (h, a, k):
        unique(section["layers"], range(ANALYSIS["layers"]), empty=section is not h)
        need(all(type(i) is int for i in section["layers"]), "invalid layer")
    unique(h["regions"], REGIONS)
    need(
        set(a["layers"]) <= set(h["layers"])
        and all(a[k] == ANALYSIS["patch"][k] for k in ("region", "bidirectional", "controls")),
        "invalid patch contract",
    )
    if "composition" in c:
        from walllab.analysis import composition

        composition.validate(c)
    if "calibration" in c:
        from walllab.analysis import calibration

        calibration.validate(c)
    if "followup" in c:
        spec = c["followup"]
        fields(
            spec,
            "previous previous_sha256 source sha256 groups gravity tolerance_m targets distance_bin prefixes",
        )
        unique(spec["targets"], ["late", "question", "last"])
        need(
            not c["smoke"]
            and not p["enabled"]
            and k["target"] == "early-to-regions"
            and k["layers"]
            and a["layers"]
            and "control_seed" in k
            and type(spec["distance_bin"]) is int
            and spec["distance_bin"] > 0
            and re.fullmatch(r"[\w-]+", spec["source"])
            and spec["groups"] > 0
            and spec["prefixes"]
            and all(isinstance(x, str) and x for x in spec["prefixes"]),
            "invalid followup",
        )
    need(
        "followup" in c
        or k["target"] in ("video-to-last", "video-to-question", "question-to-last", "cross-frame"),
        "unsupported knockout",
    )
    fields(p, "enabled method alpha threshold targets cross_time")
    unique(p["targets"], BINARY + CONTINUOUS)
    need(
        p["method"] == "ridge"
        and type(p["enabled"]) is bool
        and type(p["cross_time"]) is bool
        and type(p["alpha"]) in (float, int)
        and 0 < p["alpha"] < float("inf")
        and 0 < p["threshold"] < 1,
        "invalid linear probe",
    )
    fields(s, "seed bootstrap confidence")
    need(
        type(s["bootstrap"]) is int
        and 1 <= s["bootstrap"] <= 1000000
        and 0 < s["confidence"] < 1
        and type(s["seed"]) is int
        and 0 <= s["seed"] < 2**32,
        "invalid statistics",
    )


def execute(c, command, d, supplied, only_model=None):
    from transformers import AutoProcessor

    import walllab.analysis.linear_probe as linear_probe
    import walllab.analysis.trace as trace
    from walllab.analysis.counterfactual import audit

    if "composition" in c:
        from walllab.analysis import composition, confirmation

        need(not supplied, "use frozen composition inputs")
        if command in ("plan", "preflight"):
            return composition.preflight(c, d)
        return confirmation.run(c, d, only_model)
    if "calibration" in c:
        from walllab.analysis import calibration

        need(not supplied, "use the frozen calibration plan")
        if command in ("plan", "preflight"):
            return calibration.prepare(c, d, command)
        return calibration.run(c, d, only_model)
    if "followup" in c:
        from walllab.analysis import confirmation

        need(not supplied, "followup plan comes from configuration")
        if command in ("plan", "preflight"):
            return confirmation.preflight(c, d)
        return confirmation.run(c, d, only_model)
    plan_path = d / "plan.json"
    cached = supplied or plan_path.exists()
    if supplied:
        plan = read(supplied)
    elif plan_path.exists():
        plan = read(plan_path)
    else:
        proc = AutoProcessor.from_pretrained(
            HOME / next(iter(c["models"].values()))["path"], local_files_only=True
        )
        plan = audit(proc)
    groups = trace.select(plan, c["smoke"])
    need(not plan_path.exists() or digest(read(plan_path)) == digest(plan), "changed plan")
    if not plan_path.exists():
        write(plan_path, plan)
    print("selected scenes", len(groups), "models", list(c["models"]))
    if command == "plan":
        return
    if command == "preflight":
        from walllab.analysis.counterfactual import VIEWS, encode
        from walllab.inference.backend import model_receipt

        proc = AutoProcessor.from_pretrained(
            HOME / next(iter(c["models"].values()))["path"], local_files_only=True
        )
        if cached:
            for block in groups.values():
                for row in block:
                    for view in VIEWS:
                        need(encode(proc, row, view)[-1] == row["inputs"][view], "processor drift")
        receipts = {
            key: model_receipt(HOME / m["path"], HOME / m["adapter"] if "adapter" in m else None)
            for key, m in c["models"].items()
        }
        write(d / "preflight.json", dict(plan_sha256=digest(plan), weights=receipts))
        return
    models = [only_model] if only_model else list(c["models"])
    need(all(name in c["models"] for name in models), "model absent from analysis configuration")
    need(all(not (d / name).exists() for name in models), "use new output directory")
    for name in models:
        args = SimpleNamespace(
            plan=plan_path,
            out=d / name,
            model=name,
            smoke=c["smoke"],
            layers=c["hidden_states"]["layers"],
            patch_layers=c["activation_patching"]["layers"],
        )
        trace.run(args, c)
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
        linear_probe.replay(d / name)
