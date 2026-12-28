"""Declarative WallLab config composition. No imports or shell expansion in YAML."""

import copy
import os
from pathlib import Path

import yaml

import walllab.config.core as core
from walllab.config.core import HOME, digest, fields, need, read

ROOT = HOME / "configs"
SCHEMA = "walllab/v1"


class Unique(yaml.SafeLoader):
    pass


def mapping(loader, node):
    result = {}
    for key, value in node.value:
        name = loader.construct_object(key)
        need(isinstance(name, str) and name not in result, f"invalid/duplicate YAML key: {name}")
        result[name] = loader.construct_object(value)
    return result


Unique.add_constructor("tag:yaml.org,2002:map", mapping)


def load_yaml(path):
    try:
        return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=Unique)
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from e


def merge(base, changes):
    need(isinstance(base, dict) and isinstance(changes, dict), "overrides require mappings")
    out = copy.deepcopy(base)
    for k, v in changes.items():
        out[k] = merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def expand(value, parent, stack, root):
    if isinstance(value, list):
        return [expand(x, parent, stack, root) for x in value]
    if not isinstance(value, dict):
        return value
    if "$ref" not in value:
        return {k: expand(v, parent, stack, root) for k, v in value.items()}
    fields(value, "$ref", "override")
    ref = value["$ref"]
    need(isinstance(ref, str) and not Path(ref).is_absolute(), "expected relative YAML reference")
    path = (parent / ref).resolve()
    need(path.is_relative_to(root) and path.suffix == ".yaml", f"outside config tree: {ref}")
    need(path not in stack and len(stack) < 20, f"cyclic or deep reference: {ref}")
    data = expand(load_yaml(path), path.parent, (*stack, path), root)
    if isinstance(data, dict) and data.get("schema") == SCHEMA:
        fields(data, "schema kind config")
        need(data["kind"] == "training", "only training experiments can be embedded")
        data = data["config"]
    if "override" in value:
        data = merge(data, expand(value["override"], parent, stack, root))
    return data


PROJECT_FILE = Path(os.environ.get("WALLLAB_CONFIG", HOME / "walllab.yaml")).resolve()
PROJECT = load_yaml(PROJECT_FILE)
fields(PROJECT, "schema default models experiments runtime protocols frozen aliases")
need(PROJECT["schema"] == "walllab/project", "invalid project schema")
ENTRIES = {
    **PROJECT["experiments"],
    **{k: dict(kind="evaluation", config=v) for k, v in PROJECT["frozen"].items()},
}
need(
    len(ENTRIES) == len(PROJECT["experiments"]) + len(PROJECT["frozen"]) and PROJECT["default"] in ENTRIES,
    "duplicate or missing project entry",
)
MANIFEST = read(ROOT / PROJECT["runtime"]["paths"]["migration"])
ALIASES = {Path(k).name: Path(v["entry"]).stem for k, v in MANIFEST.items()}
ALIASES.update({k: Path(v).stem for k, v in PROJECT["aliases"].items()})


def model_key(models, name):
    if name is None or name in models:
        return name
    config = PROJECT["models"].get(name)
    keys = [k for k, v in models.items() if v == config]
    need(len(keys) == 1, f"model missing or ambiguous in this experiment: {name}")
    return keys[0]


def project_entry(name=None):
    name = PROJECT["default"] if name is None else name
    need(name in ENTRIES, f"unknown experiment {name!r}, use walllab list")
    entry = ENTRIES[name]
    fields(entry, "kind config")
    return validate_entry(entry["kind"], copy.deepcopy(entry["config"]))


def resolve(path):
    path = Path(path).resolve()
    if path == PROJECT_FILE:
        return project_entry()
    if (
        not path.exists()
        and path.parent in (ROOT, ROOT / "train", ROOT / "experiments")
        and path.suffix == ".yaml"
    ):
        name = ALIASES.get(path.name, path.stem)
        if name in ENTRIES:
            return project_entry(name)
        if path.parent == ROOT / "experiments" and name != path.stem:
            path = path.with_name(name + ".yaml")
    raw = load_yaml(path)
    need(isinstance(raw, dict), "expected YAML mapping")
    if raw.get("schema") == SCHEMA:
        fields(raw, "schema kind config")
        root = ROOT.resolve() if path.is_relative_to(ROOT.resolve()) else path.parent
        return validate_entry(raw["kind"], expand(raw["config"], path.parent, (path,), root))
    return validate_entry("training" if raw.get("schema") == "wall_lora_train_v1" else "evaluation", raw)


def validate_entry(kind, cfg):
    need(isinstance(cfg, dict), "expected config object")
    if kind == "evaluation":
        cfg = core.validate_config(cfg)
    elif kind == "training":
        from walllab.training.train import normalize

        cfg = normalize(cfg)
    elif kind == "analysis":
        from walllab.analysis.analysis_config import validate

        validate(cfg)
    elif kind == "utility":
        from walllab.tools.utilities import validate

        validate(cfg)
    else:
        raise ValueError(f"unknown experiment kind {kind!r}")
    return kind, cfg


def verify_migration():
    """Check the compact distribution and any locally restored historical configurations."""
    counts = {}
    for name in ENTRIES:
        kind, _ = project_entry(name)
        counts[kind] = counts.get(kind, 0) + 1
    archived = {str(p.relative_to(ROOT)) for p in [*ROOT.glob("*.yaml"), *(ROOT / "train").glob("*.yaml")]}
    if archived:
        need(archived == set(MANIFEST), "incomplete historical configuration archive")
    for legacy, item in MANIFEST.items():
        name = Path(item["entry"]).stem
        previous, current = ROOT / legacy, ROOT / item["entry"]
        if not previous.exists() and not current.exists():
            continue
        need(previous.is_file() and current.is_file(), f"incomplete archive: {legacy}")
        kind, new = resolve(current)
        old_kind, old = resolve(previous)
        need(
            old_kind == kind == item["kind"]
            and digest(old) == digest(new) == item["sha256"]
            and list(old) == list(new),
            f"migration drift: {legacy}",
        )
        if name not in ENTRIES:
            counts[kind] = counts.get(kind, 0) + 1
    return counts
