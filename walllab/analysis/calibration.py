"""Lock one cutoff per model on development families before independent scoring."""

import re

import numpy as np

from walllab.analysis import trace
from walllab.analysis.confirmation import build_plan
from walllab.config.core import HOME, digest, fields, file_sha, need, read, write
from walllab.config.settings import PATHS
from walllab.inference.backend import model_receipt


def validate(c):
    s = c["calibration"]
    fields(
        s,
        "previous previous_sha256 exclusions fit_view objective cutoff tie_break tie_credit generation source simulator_seed simulator_sha256 groups gravity tolerance_m",
    )
    g = s["generation"]
    fields(g, "greedy max_new_tokens record_yesno_logits")
    need(
        not c["smoke"]
        and "followup" not in c
        and not c["linear_probe"]["enabled"]
        and not c["activation_patching"]["layers"]
        and not c["attention_knockout"]["layers"],
        "unexpected interventions",
    )
    need(
        s["fit_view"] in trace.VIEWS
        and s["objective"] == "accuracy"
        and s["cutoff"] == "midpoint"
        and s["tie_break"] == "closest_to_zero_then_lower"
        and s["tie_credit"] == 0.5
        and type(s["groups"]) is int
        and s["groups"] > 0
        and re.fullmatch(r"[\w-]+", s["source"]),
        "calibration protocol",
    )
    need(
        g["greedy"] is True
        and g["record_yesno_logits"] is True
        and type(g["max_new_tokens"]) is int
        and g["max_new_tokens"] > 0,
        "generation protocol",
    )


def fit(dev, view):
    need(dev and all(r["split"] == "dev" and r["view"] == view for r in dev), "development rows only")
    x = np.array([r["logits"][0] - r["logits"][1] for r in dev])
    y = np.array([r["gold"] for r in dev])
    need(np.isfinite(x).all() and y.mean() == 0.5, "invalid development sample")
    u = np.unique(x)
    candidates = sorted(
        {
            0.0,
            float(np.nextafter(u[0], -np.inf)),
            float(np.nextafter(u[-1], np.inf)),
            *((u[1:] + u[:-1]) / 2).tolist(),
        }
    )

    def accuracy(t):
        return float(np.where(x == t, 0.5, (x > t) == y).mean())

    threshold = min(candidates, key=lambda t: (-accuracy(t), abs(t), t))
    return dict(
        threshold=threshold,
        dev_accuracy=accuracy(threshold),
        raw_accuracy=accuracy(0),
        n=len(dev),
        families=len(set(r["family"] for r in dev)),
        digest=digest(dev),
    )


def freeze(cfg):
    s = cfg["calibration"]
    prior = HOME / s["previous"]
    need(file_sha(prior) == s["previous_sha256"], "original plan drift")
    original = read(prior)
    groups = trace.select(original, False)
    expected = [r for rows in groups.values() for r in rows if r["split"] == "dev"]
    frozen = {}
    for name, m in cfg["models"].items():
        root = prior.parent / name
        hashes = read(root / "hashes.json")
        for f in ("run.json", "samples.json"):
            need(file_sha(root / f) == hashes[f], "original archive changed")
        meta = read(root / "run.json")
        need(
            meta["plan_sha256"] == digest(original)
            and meta["model"] == name
            and meta["experiment"]["models"][name] == m,
            "calibration model mismatch",
        )
        view = s["fit_view"]
        dev = [r for r in read(root / "samples.json") if r["split"] == "dev" and r["view"] == view]
        for r, x in zip(dev, expected, strict=True):
            need(
                all(r[k] == x[k] for k in ("family", "i", "gold", "pad", "strength"))
                and r["input_sha256"] == digest(x["inputs"][view]),
                "development input mismatch",
            )
        frozen[name] = dict(**fit(dev, view), weights=meta["weights"])
    return dict(config=digest(cfg), models=frozen)


def pin(path, obj):
    if path.exists():
        need(digest(read(path)) == digest(obj), "frozen artifact mismatch")
    else:
        write(path, obj)


def prepare(cfg, d, command):
    lock = freeze(cfg)
    pin(d / "thresholds.json", lock)
    print(
        {n: (r["threshold"], r["raw_accuracy"], r["dev_accuracy"]) for n, r in lock["models"].items()},
        flush=True,
    )
    if command == "plan":
        return
    from transformers import AutoProcessor

    s = cfg["calibration"]
    source = trace.ROOT / s["source"] / PATHS["scene_manifest"]
    need(read(source)["program"] == s["simulator_sha256"], "unregistered simulator")
    proc = AutoProcessor.from_pretrained(
        HOME / next(iter(cfg["models"].values()))["path"], local_files_only=True
    )
    plan = build_plan(dict(followup=dict(s, sha256=file_sha(source))), proc)
    groups = {k: g for k, g in plan["groups"].items() if g[0]["source"] == s["source"]}
    need(len(groups) == s["groups"], "scene count")

    def fingerprints(rows):
        for x in rows:
            yield x["family"]
            yield x["sha"]
            for stage in ("raw", "processed"):
                yield from x["inputs"][s["fit_view"]][stage][::2]

    fresh = {v for rows in groups.values() for v in fingerprints(rows)}
    for path, sha in s["exclusions"].items():
        need(file_sha(HOME / path) == sha, "exclusion drift")
        for rows in read(HOME / path)["groups"].values():
            need(fresh.isdisjoint(fingerprints(rows)), "repeated test scenes")
    pin(
        d / "plan.json",
        dict(
            groups=groups,
            thresholds=digest(lock),
            source_sha256=file_sha(source),
            max_error_m=plan["max_error_m"],
        ),
    )
    print("verified", len(groups), "new scenes", plan["max_error_m"], flush=True)


def parse_choice(text):
    return {"YES": True, "NO": False}.get(text.strip().upper())


def observe(engine, row, view, generation):
    feed, ids, _, signature = trace.encode(engine.proc, row, view)
    need(signature == row["inputs"][view], "processor drift")
    length = feed.input_ids.shape[-1]
    raw = engine.score(feed, ids)
    seq, logits = engine.generate([feed], generation)
    output = seq[0, length:].tolist()
    need(output and len(logits) == len(output), "empty or truncated generation log")
    tok = engine.proc.tokenizer
    first = logits[0][0, ids].float().tolist()
    text = tok.decode(output, skip_special_tokens=True)
    return dict(
        i=row["i"],
        family=row["family"],
        view=view,
        split=row["split"],
        gold=row["gold"],
        pad=row["pad"],
        strength=row["strength"],
        input_sha256=digest(signature),
        answer_ids=ids,
        logits=raw,
        first_logits=first,
        token_ids=output,
        first_token=tok.decode(output[:1]),
        text=text,
        answer=parse_choice(text),
        finished=output[-1] in tok.all_special_ids,
    )


def run(cfg, d, only_model):
    import fcntl

    from walllab.evaluation.runner import code_sha
    from walllab.inference.backend import Qwen

    need(only_model in cfg["models"], "use --only-model per worker")
    plan = read(d / "plan.json")
    lock = read(d / "thresholds.json")
    need(plan["thresholds"] == digest(lock) and lock["config"] == digest(cfg), "threshold drift")
    model = cfg["models"][only_model]
    path = HOME / model["path"]
    adapter = HOME / model["adapter"] if "adapter" in model else None
    dest = d / only_model
    dest.mkdir(exist_ok=True)
    with (dest / "lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(model_receipt(path, adapter) == lock["models"][only_model]["weights"], "model changed")
        engine = Qwen(model, path, adapter)
        pin(
            dest / "run.json",
            dict(plan=digest(plan), model=only_model, code=code_sha(), environment=engine.environment),
        )
        hashes = {}
        progress = {}
        previous = read(dest / "progress.json")["hashes"] if (dest / "progress.json").exists() else {}
        for i, (key, rows) in enumerate(plan["groups"].items()):
            f = dest / f"block_{i:04d}.json"
            if f.name in previous:
                need(file_sha(f) == previous[f.name], "changed block")
            else:
                samples = [
                    observe(engine, r, v, cfg["calibration"]["generation"]) for v in trace.VIEWS for r in rows
                ]
                write(f, dict(group=key, samples=samples))
            hashes[f.name] = file_sha(f)
            progress = dict(completed=i + 1, total=len(plan["groups"]), hashes=hashes)
            write(dest / "progress.json", progress)
            print(i + 1, key, flush=True)
        write(dest / "complete.json", progress)
