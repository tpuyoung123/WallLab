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


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
TASKS = {
    "pathway-fit": "collect matched states and fit training-only readouts",
    "pathways": "test residual swaps, edge retention and object paths",
    "resolve": "show the selected task and absolute paths",
    "plan": "count examples and inference calls",
    "check": "verify inputs and processor on CPU",
    "run": "predict and score",
    "evaluate": "recompute metrics offline",
    "compare": "right minus left accuracy on identical inputs",
    "train": "fit and save adapters",
    "dry-run": "check one backward pass without updating weights",
    "analyze": "probe and intervene",
    "flow": "collect matched decisions and hidden states",
    "flow-report": "fit or reuse frozen linear readouts",
    "scan": "scan matched attention windows",
    "scan-confirm": "confirm a development window on test",
    "scan-report": "replay scan statistics",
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
        path.is_relative_to(CONFIG_DIR.resolve()) and path.is_file(), f"select a YAML file under {CONFIG_DIR}"
    )
    return path


def load_task(path):
    """Read one file once. Task routing is excluded from the scientific run key."""
    path = Path(path).resolve()
    c = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)
    need(isinstance(c, dict), "expected one configuration mapping")
    task = c.pop("task", None)
    need(isinstance(task, str) and task in TASKS, "invalid task")
    r = c.pop("replay", None)
    need(
        isinstance(r, dict) and set(r) == {"evaluate", "compare", "frozen", "scan"}, "invalid replay settings"
    )
    need(r["evaluate"] in ("run", "flow") and r["scan"] in ("scan", "confirmation"), "invalid replay stage")
    pair = r["compare"]
    need(
        isinstance(pair, list)
        and len(pair) in (0, 2)
        and all(isinstance(x, str) and x.strip() for x in pair),
        "invalid comparison directories",
    )
    r["compare"] = [str((path.parent / x).resolve()) for x in pair]
    frozen = r["frozen"]
    need(isinstance(frozen, bool) or isinstance(frozen, str) and frozen.strip(), "invalid frozen readout")
    if isinstance(frozen, str):
        r["frozen"] = str((path.parent / frozen).resolve())
    return task, r, experiment(c, path)


def load(path):
    return load_task(path)[2]


def experiment(c, path):
    fields = {
        "": "output seed model data prompt answers inference training analysis",
        "model": "path adapter min_free_gib reserve_gib",
        "data": "manifest fps frames cuts gray views",
        "inference": "generate max_new_tokens calibrate",
        "training": "view epochs accumulation learning_rate weight_decay clip_norm rank alpha dropout modules",
        "analysis": "view batch_size bootstrap continuous probe_layers ridge patch_layers patch_regions knockout_layers target",
    }
    if isinstance(c, dict) and "mapping" in c:
        fields[""] += " mapping"
        fields["mapping"] = (
            "enabled factor segments keywords transfers paths split domains window stride distance_bin tolerance precision"
        )
    if isinstance(c, dict) and "pathway" in c:
        fields[""] += " pathway"
        fields["pathway"] = (
            "window pool_layer last_layer source destination other alternate roi_dir objects routes reference"
        )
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
    if "pathway" in c:
        p = c["pathway"]
        need(
            "mapping" in c
            and indices(p["window"])
            and len(p["window"]) == 2
            and all(type(p[k]) is int and p[k] >= p["window"][1] - 1 for k in ("pool_layer", "last_layer")),
            "invalid pathway window",
        )
        for k in ("roi_dir", "reference"):
            need(isinstance(p[k], str) and p[k].strip(), "invalid pathway input")
            p[k] = str((path.parent / p[k]).resolve())
    if "mapping" in c:
        g = c["mapping"]
        need(type(g["enabled"]) is bool, "invalid mapping flag")
        need(isinstance(g["factor"], str) and g["factor"].isidentifier(), "invalid factor")
        need(
            g["split"] in ("dev", "test")
            and isinstance(g["domains"], list)
            and all(isinstance(v, str) and v for v in g["domains"]),
            "invalid scan sample",
        )
        need(g["precision"] in ("float32", "bfloat16") and positive(g["tolerance"]), "invalid scan precision")
        need(
            all(type(g[k]) is int and g[k] > 0 for k in ("window", "stride", "distance_bin"))
            and g["stride"] <= g["window"],
            "invalid window",
        )
        for key in ["segments", "keywords"]:
            need(isinstance(g[key], dict), "invalid mapping regions")
            for name, values in g[key].items():
                need(
                    isinstance(name, str) and name.isidentifier() and name not in regions,
                    "invalid region name",
                )
                regions.add(name)
                if key == "segments":
                    need(
                        (interval(values) if g["enabled"] else indices(values) and len(values) == 2),
                        "invalid segment",
                    )
                else:
                    need(
                        isinstance(values, list)
                        and values
                        and all(isinstance(x, str) and x.strip() for x in values),
                        "invalid keywords",
                    )
        need(
            isinstance(g["paths"], list)
            and g["paths"]
            and all(isinstance(v, str) and len(v.split("-to-")) == 2 for v in g["paths"])
            and len(set(g["paths"])) == len(g["paths"]),
            "invalid scan paths",
        )
        need(
            isinstance(g["transfers"], list)
            and all(isinstance(v, list) and len(v) == 2 for v in g["transfers"]),
            "invalid transfers",
        )
        for src, dst in [v.split("-to-") for v in g["paths"]] + g["transfers"]:
            need(src in regions and dst in regions and src != dst, "unknown region pair")
        need(all("video" not in v for v in g["transfers"]), "video is a mask alias")
        if "pathway" in c:
            need(
                g["enabled"]
                and len(g["domains"]) == 1
                and isinstance(p["alternate"], str)
                and p["alternate"]
                and p["alternate"] not in g["domains"],
                "invalid pathway domains",
            )
            seg = g["segments"]
            src, dst, other = [p[k] for k in ("source", "destination", "other")]
            need(
                all(v in seg for v in (src, dst, other))
                and seg[other][1] <= seg[src][0]
                and seg[src][1] <= seg[dst][0],
                "unordered pathway segments",
            )
            objects = p["objects"]
            need(
                isinstance(objects, dict)
                and objects
                and all(
                    isinstance(k, str) and k.isidentifier() and type(v) is int and v > 0
                    for k, v in objects.items()
                )
                and len(set(objects.values())) == len(objects),
                "invalid object labels",
            )
            routes = p["routes"]
            need(
                isinstance(routes, list)
                and routes
                and all(isinstance(x, str) and x.count(">") == 1 for x in routes)
                and len(routes) == len(set(routes)),
                "invalid object routes",
            )
            for route in routes:
                for j, spec in enumerate(route.split(">")):
                    region, dot, obj = spec.partition(".")
                    need(
                        region in regions - {"video"}
                        and (
                            (not dot and j == 1)
                            or (obj in objects and region in set(seg) | {"early", "middle", "late"})
                        ),
                        "invalid object endpoint",
                    )
    for section, key in [(c, "output"), (m, "path"), (d, "manifest"), (m, "adapter")]:
        if key == "adapter" and section[key] is None:
            continue
        need(isinstance(section[key], str) and section[key].strip(), f"invalid path {key}")
        section[key] = str((path.parent / section[key]).resolve())
    return c
