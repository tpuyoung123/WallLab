"""Independent factorial replication and held-out pathway diagnostics."""

from collections import defaultdict
from math import sqrt

from walllab.analysis import trace
from walllab.config.core import HOME, digest, file_sha, need, read, write
from walllab.config.settings import PATHS, PHYSICAL
from walllab.inference.backend import model_receipt
from walllab.protocols.hierarchy import EARLY


def build_plan(cfg, proc):
    spec = cfg["followup"]
    previous = HOME / spec["previous"]
    need(file_sha(previous) == spec["previous_sha256"], "prior plan changed")
    old = trace.select(read(previous), False)
    source = spec["source"]
    path = trace.ROOT / source / PATHS["scene_manifest"]
    need(file_sha(path) == spec["sha256"], "confirmation scene drift")
    data = read(path)
    groups = defaultdict(list)
    owners = {}

    def audit(key, row):
        for v in [
            row["family"],
            row["sha"],
            *row["inputs"]["M_mid"]["raw"][::2],
            *row["inputs"]["M_mid"]["processed"][::2],
        ]:
            need(owners.setdefault(v, key) == key, "family or segment shared between scenes")

    for key, rows in old.items():
        for r in rows:
            audit(key, r)
        if rows[0]["split"] == "test":
            groups[key] = rows
    errors = []
    for i, x in enumerate(data["rows"]):
        v = x["obs"]
        g = spec["gravity"]
        z = v["height"] - x["params"]["radius"]
        u = v["vertical"]
        landing = v["d"] + v["normal"] * (u + sqrt(u * u + 2 * g * z)) / g
        lo, hi = PHYSICAL["zones"][x["pad"]]
        need(
            i == x["i"]
            and x["gold"] == x["check"]["gold"] == (lo <= landing <= hi)
            and x["impact"] > PHYSICAL["first_launch_end"] / trace.FPS
            and x["impact"] < EARLY[-1] / trace.FPS < x["time"],
            "incorrect physics",
        )
        errors.append(max(abs(x["x"] - landing), abs(x["x"] - x["check"]["x"])))
        key = f"{source}/{x['block']}"
        row = dict(
            source=source,
            split="test",
            indices=data["indices"],
            family=digest(x["params"]),
            **{k: x[k] for k in ("i", "block", "strength", "pad", "gold", "sha", "e", "obs")},
        )
        row["inputs"] = {v: trace.encode(proc, row, v)[-1] for v in trace.VIEWS}
        audit(key, row)
        groups[key].append(row)
    need(
        max(errors) < spec["tolerance_m"] and len(errors) == 4 * spec["groups"],
        "confirmation physics or count",
    )
    ref = next(iter(groups.values()))[0]
    for rows in groups.values():
        trace.verify_block(rows)
        for r in rows:
            need(
                r["indices"] == ref["indices"]
                and r["inputs"]["M_mid"]["layout"] == ref["inputs"]["M_mid"]["layout"],
                "input layout drift",
            )
    return dict(groups=groups, max_error_m=max(errors), config=digest(cfg))


def preflight(cfg, d):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        HOME / next(iter(cfg["models"].values()))["path"], local_files_only=True
    )
    plan = build_plan(cfg, proc)
    for rows in plan["groups"].values():
        for r in rows:
            if r["source"] != cfg["followup"]["source"]:
                for v in trace.VIEWS:
                    need(trace.encode(proc, r, v)[-1] == r["inputs"][v], "prior input drift")
    for name, m in cfg["models"].items():
        w = model_receipt(HOME / m["path"], HOME / m["adapter"] if "adapter" in m else None)
        previous = (HOME / cfg["followup"]["previous"]).parent / name / "run.json"
        need(w == read(previous)["weights"], "model differs from previous run")
        plan.setdefault("weights", {})[name] = w
    if (d / "plan.json").exists():
        need(read(d / "plan.json") == plan, "changed plan")
    else:
        write(d / "plan.json", plan)
    print("Verified", len(plan["groups"]), "scenes. Max landing discrepancy", plan["max_error_m"])


def path_masks(length, regions, target, width, seed):
    """Match causal key counts in each query-by-token-distance bin."""
    import torch

    causal = torch.ones(length, length, dtype=torch.bool).tril()
    allowed = causal.clone()
    control = causal.clone()
    generator = torch.Generator().manual_seed(seed)
    early = torch.tensor(regions["early"])
    need(early.max() < min(regions[target]), "non-causal pathway")
    for q in regions[target]:
        allowed[q, early] = False
        bins = (q - early - 1) // width
        for bucket, n in zip(*torch.unique(bins, return_counts=True)):
            hi = q - int(bucket) * width
            lo = max(0, hi - width)
            keys = lo + torch.randperm(hi - lo, generator=generator)[: int(n)]
            control[q, keys] = False
    need(
        torch.equal(control.sum(1), allowed.sum(1))
        and control.diagonal().all()
        and not torch.equal(control, allowed),
        "degenerate distance control",
    )
    return causal, allowed, control


def diagnostics(inputs, proc, cfg, block):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from walllab.analysis.mechanism import AttentionKnockout
    from walllab.analysis.residual import prefill

    model, feed, ids, regions = inputs
    spec = cfg["followup"]
    ko = cfg["attention_knockout"]
    prefixes = {}
    tok = proc.tokenizer
    for prefix in spec["prefixes"]:

        def tokens(text):
            return tok.encode(text, add_special_tokens=False)

        extra = tokens(prefix)
        answers = [tokens(prefix + " " + label) for label in ("YES", "NO")]
        need(all(a[:-1] == extra for a in answers), "non-atomic prefixed answer")
        updated = dict(feed)
        updated["input_ids"] = torch.cat([feed.input_ids, feed.input_ids.new_tensor([extra])], dim=1)
        updated["attention_mask"] = torch.ones_like(updated["input_ids"])
        new_ids = [a[-1] for a in answers]
        prefixes[prefix] = dict(ids=new_ids, logits=prefill(model, updated, new_ids, regions)[0])
    results = []
    seed = ko["control_seed"] + block
    with sdpa_kernel(SDPBackend.MATH):
        baseline = prefill(*inputs)[0]
        for layer in ko["layers"]:

            def score(mask):
                with AttentionKnockout(model, mask, [layer]):
                    return prefill(*inputs)[0]

            for index, target in enumerate(spec["targets"]):
                causal, allowed, control = path_masks(
                    feed.input_ids.shape[1], regions, target, spec["distance_bin"], seed
                )
                if index == 0:
                    identity = score(causal)
                    need(identity == baseline, "backend identity drift")
                results.append(
                    dict(
                        layer=layer,
                        target=target,
                        baseline=baseline,
                        identity=identity,
                        blocked=score(allowed),
                        random=score(control),
                        edges=int((causal != allowed).sum()),
                        overlap=int(((causal != allowed) & (causal != control)).sum()),
                        control_seed=seed,
                    )
                )
    return dict(prefixes=prefixes, paths=results)


def run(cfg, d, only_model):
    import fcntl
    import os

    import numpy as np

    from walllab.evaluation.runner import code_sha
    from walllab.inference.backend import Qwen

    plan = read(d / "plan.json")
    need(plan["config"] == digest(cfg), "preflight configuration mismatch")
    need(only_model in cfg["models"], "use one --only-model worker per device")
    need(len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 1, "select a GPU")
    m = cfg["models"][only_model]
    path = HOME / m["path"]
    adapter = HOME / m["adapter"] if "adapter" in m else None
    dest = d / only_model
    dest.mkdir(exist_ok=True)
    lock = (dest / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    need(plan["weights"][only_model] == model_receipt(path, adapter), "changed weights")
    engine = Qwen(m, path, adapter)
    meta = dict(plan=digest(plan), model=only_model, code=code_sha(), environment=engine.environment)
    if (dest / "run.json").exists():
        need(read(dest / "run.json") == meta, "changed worker")
    else:
        write(dest / "run.json", meta)
    hashes = {}
    for i, (key, rows) in enumerate(plan["groups"].items()):
        name = f"block_{i:04d}"
        result = dest / (name + ".json")
        features = dest / (name + ".npy")
        if not result.exists():
            if "composition" in cfg:
                from walllab.analysis.composition import run_block
            else:
                run_block = trace.run_block
            samples, x, effects = run_block(
                engine, rows, cfg["hidden_states"]["layers"], cfg["activation_patching"]["layers"], cfg
            )
            np.save(features, x, allow_pickle=False)
            write(result, dict(group=key, features=file_sha(features), samples=samples, effects=effects))
        rec = read(result)
        need(rec["group"] == key and rec["features"] == file_sha(features), "bad block")
        hashes[result.name] = file_sha(result)
        progress = dict(completed=i + 1, total=len(plan["groups"]), last=key, hashes=hashes)
        write(dest / "progress.json", progress)
        print(i + 1, key, flush=True)
    write(dest / "complete.json", progress)
