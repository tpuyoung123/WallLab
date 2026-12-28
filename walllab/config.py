"""One strict configuration and shared JSON receipts."""

import hashlib
import json
import math
from pathlib import Path

import yaml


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


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        need(len(result) == len(node.value), f"duplicate key near {node.start_mark}")
        return result


def load(path):
    path = Path(path).resolve()
    c = yaml.load(path.read_text(), Loader=Loader)
    fields = {
        "": "output seed model data prompt answers inference training analysis",
        "model": "path adapter min_free_gib reserve_gib",
        "data": "manifest fps frames cuts gray views",
        "inference": "generate max_new_tokens calibrate",
        "training": "view epochs accumulation learning_rate weight_decay clip_norm rank alpha dropout modules",
        "analysis": "view batch_size bootstrap continuous probe_layers ridge patch_layers patch_regions knockout_layers target",
    }
    for k, keys in fields.items():
        section = c[k] if k else c
        need(
            isinstance(section, dict) and set(section) == set(keys.split()),
            f"expected fields in {k or 'root'}: {keys}",
        )
    m, d, t, a, i = (c[k] for k in ("model", "data", "training", "analysis", "inference"))

    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0

    def indices(xs):
        return isinstance(xs, list) and all(type(x) is int and x >= 0 for x in xs) and xs == sorted(set(xs))

    need(type(c["seed"]) is int and 0 <= c["seed"] < 2**32, "invalid seed")
    need(isinstance(c["prompt"], str) and c["prompt"].strip(), "empty prompt")
    labels = c["answers"]
    need(
        isinstance(labels, list)
        and len(labels) == 2
        and all(isinstance(x, str) and x.strip() for x in labels)
        and labels[0].lower() != labels[1].lower(),
        "quote both distinct answers",
    )
    need(positive(m["min_free_gib"]) and 0 <= m["reserve_gib"] < m["min_free_gib"], "invalid memory limits")
    need(positive(d["fps"]) and type(d["gray"]) is int and 0 <= d["gray"] <= 255, "invalid video settings")
    frames = d["frames"]
    need(indices(frames) and len(frames) % 2 == 0, "expected increasing frame pairs")

    def interval(v):
        return indices(v) and len(v) == 2 and v[-1] <= len(frames) and not any(x % 2 for x in v)

    need(interval(d["cuts"]) and 0 < d["cuts"][0] and d["cuts"][1] < len(frames), "invalid cuts")

    def valid_mask(v):
        if v is None or interval(v):
            return True
        if not isinstance(v, list) or not v:
            return False
        end = 0
        for pair in v:
            if not (indices(pair) and len(pair) == 2 and end <= pair[0] and pair[1] <= len(frames)):
                return False
            end = pair[1]
        return True

    need(
        isinstance(d["views"], dict)
        and all(isinstance(k, str) and valid_mask(v) for k, v in d["views"].items()),
        "invalid views",
    )
    need(t["view"] in d["views"] and a["view"] in d["views"], "unknown view")
    need(type(i["generate"]) is bool and type(i["calibrate"]) is bool, "invalid inference options")
    for n in [
        a["batch_size"],
        a["bootstrap"],
        i["max_new_tokens"],
        t["epochs"],
        t["rank"],
        t["accumulation"],
        t["alpha"],
    ]:
        need(type(n) is int and n > 0, "expected positive integer")
    need(
        all(positive(x) for x in [t["learning_rate"], t["clip_norm"], a["ridge"]])
        and 0 <= t["dropout"] < 1
        and 0 <= t["weight_decay"] < math.inf,
        "invalid optimizer or ridge",
    )
    need(
        isinstance(t["modules"], list)
        and t["modules"]
        and all(isinstance(k, str) and k.isidentifier() for k in t["modules"]),
        "invalid LoRA targets",
    )
    need(
        isinstance(a["continuous"], list)
        and all(isinstance(k, str) and k.isidentifier() for k in a["continuous"])
        and len(set(a["continuous"])) == len(a["continuous"]),
        "invalid continuous targets",
    )
    for key in ["probe_layers", "patch_layers", "knockout_layers"]:
        need(indices(a[key]), "invalid layer selection")
    need(
        isinstance(a["patch_regions"], list)
        and set(a["patch_regions"]) <= {"early", "late"}
        and (a["patch_regions"] or not a["patch_layers"]),
        "invalid patch regions",
    )
    need(len(set(a["patch_regions"])) == len(a["patch_regions"]), "duplicate patch regions")
    source, sep, dest = a["target"].partition("-to-")
    regions = {"early", "middle", "late", "question", "last", "video"}
    need(sep and source in regions and dest in regions and source != dest, "invalid attention target")
    for section, key in [(c, "output"), (m, "path"), (d, "manifest"), (m, "adapter")]:
        if key == "adapter" and section[key] is None:
            continue
        need(isinstance(section[key], str) and section[key].strip(), f"invalid path {key}")
        section[key] = str((path.parent / section[key]).resolve())
    return c
