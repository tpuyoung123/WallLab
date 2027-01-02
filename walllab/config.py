"""Strict Physion++ configuration and shared JSON receipts."""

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


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
TASKS = {
    "plan": "show the shared question, views, splits and input counts",
    "check": "verify Physion++ inputs, frame schedules and processor on CPU",
    "dry-run": "check one backward pass without updating weights",
    "train": "fit or align LoRA adapters on Physion++ videos",
    "run": "predict and score on Physion++ splits",
    "evaluate": "recompute metrics offline from verified receipts",
    "compare": "compare two runs on identical Physion++ inputs",
    "resolve": "show effective settings and absolute paths",
}


def config_path(name):
    path = Path(name)
    if path.suffix == "":
        path = path.with_suffix(".yaml")
    need(path.suffix in (".yaml", ".yml"), "expected a YAML file")
    if not path.is_absolute():
        if path.parts[0] == "config":
            path = Path(*path.parts[1:])
        path = CONFIG_DIR / path
    path = path.resolve()
    need(
        path.is_relative_to(CONFIG_DIR.resolve()) and path.is_file(),
        f"select a YAML file under {CONFIG_DIR}",
    )
    return path


def options(c, name, **defaults):
    """Fill optional settings without silently accepting misspelled keys."""
    values = c.get(name, {})
    need(isinstance(values, dict) and values.keys() <= defaults.keys(), f"invalid {name} settings")
    return defaults | values


def load_task(path):
    """Read one file once. Task routing is excluded from the scientific run key."""
    path = Path(path).resolve()
    c = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)
    need(isinstance(c, dict), "expected one configuration mapping")
    task = c.pop("task", None)
    need(isinstance(task, str) and task in TASKS, "invalid task")
    r = options(c, "replay", compare=[])
    c.pop("replay", None)
    pair = r["compare"]
    need(
        isinstance(pair, list)
        and len(pair) in (0, 2)
        and all(isinstance(x, str) and x.strip() for x in pair),
        "invalid comparison directories",
    )
    r["compare"] = [str((path.parent / x).resolve()) for x in pair]
    return task, r, experiment(c, path)


def load(path):
    return load_task(path)[2]


def experiment(c, path):
    d_raw = c.get("data")
    default_views = list(d_raw["views"]) if isinstance(d_raw, dict) and isinstance(d_raw.get("views"), dict) else []
    c["training"] = options(
        c,
        "training",
        views=default_views,
        init_adapter=None,
        save_merger=True,
        mask_late_only_answer=True,
        warmup_ratio=0.05,
        epochs=2,
        accumulation=16,
        learning_rate=0.00005,
        weight_decay=0.01,
        clip_norm=1.0,
        rank=16,
        alpha=32,
        dropout=0.05,
        modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    fields = {
        "": "output seed model data prompt answers inference training",
        "model": "path adapter min_free_gib reserve_gib",
        "data": "manifest fps frames cuts gray views",
        "inference": "generate max_new_tokens calibrate",
    }
    for k, keys in fields.items():
        section = c[k] if k else c
        need(
            isinstance(section, dict) and set(section) == set(keys.split()),
            f"expected fields in {k or 'root'}: {keys}",
        )
    m, d, t, i = (c[k] for k in ("model", "data", "training", "inference"))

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

    n_frames = d["frames"]
    need(type(n_frames) is int and n_frames >= 6 and n_frames % 2 == 0, "expected even per-record frame count >= 6")

    def interval(v):
        return indices(v) and len(v) == 2 and v[-1] <= n_frames and not any(x % 2 for x in v)

    need(interval(d["cuts"]) and 0 < d["cuts"][0] and d["cuts"][1] < n_frames, "invalid cuts")

    def valid_mask(v):
        if v is None or interval(v):
            return True
        if not isinstance(v, list) or not v:
            return False
        end = 0
        for pair in v:
            if not (indices(pair) and len(pair) == 2 and end <= pair[0] and pair[1] <= n_frames):
                return False
            end = pair[1]
        return True

    need(
        isinstance(d["views"], dict)
        and d["views"]
        and all(isinstance(k, str) and k and valid_mask(v) for k, v in d["views"].items()),
        "invalid views",
    )
    need(
        isinstance(t["views"], list)
        and t["views"]
        and all(isinstance(k, str) and k in d["views"] for k in t["views"])
        and len(set(t["views"])) == len(t["views"]),
        "invalid training views",
    )
    need(type(i["generate"]) is bool and type(i["calibrate"]) is bool, "invalid inference options")
    for n in (i["max_new_tokens"], t["epochs"], t["rank"], t["accumulation"], t["alpha"]):
        need(type(n) is int and n > 0, "expected positive integer")
    need(
        all(positive(x) for x in (t["learning_rate"], t["clip_norm"]))
        and 0 <= t["dropout"] < 1
        and 0 <= t["weight_decay"] < math.inf
        and type(t["save_merger"]) is bool
        and type(t["mask_late_only_answer"]) is bool
        and type(t["warmup_ratio"]) in (int, float)
        and math.isfinite(t["warmup_ratio"])
        and 0 <= t["warmup_ratio"] < 1,
        "invalid training options",
    )
    need(
        isinstance(t["modules"], list)
        and t["modules"]
        and all(isinstance(k, str) and k.isidentifier() for k in t["modules"]),
        "invalid LoRA targets",
    )
    for section, key in [(c, "output"), (m, "path"), (d, "manifest"), (m, "adapter"), (t, "init_adapter")]:
        if key in ("adapter", "init_adapter") and section[key] is None:
            continue
        need(isinstance(section[key], str) and section[key].strip(), f"invalid path {key}")
        section[key] = str((path.parent / section[key]).resolve())
    return c
