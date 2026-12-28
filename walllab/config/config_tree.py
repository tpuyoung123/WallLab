"""Declarative WallLab config composition. No imports or shell expansion in YAML."""

import copy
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


def experiment_path(path):
    """Resolve old CLI paths only inside the packaged experiment directory."""
    path = Path(path).resolve()
    entries = (ROOT / "experiments").resolve()
    if path.parent != entries or path.exists():
        return path
    aliases = load_yaml(ROOT / "runtime/entry_aliases.yaml")
    manifest = read(ROOT / "migration.json")
    matches = [ROOT / item["entry"] for old, item in manifest.items() if Path(old).name == path.name]
    if path.name in aliases:
        matches.append(entries / aliases[path.name])
    if not matches:
        return path
    need(len(matches) == 1, "ambiguous legacy entry")
    target = matches[0].resolve()
    need(target.parent == entries and target.suffix == ".yaml", "invalid legacy entry")
    return target


def model_key(models, name):
    """Allow model file stems on the CLI while retaining archived result keys."""
    if name is None or name in models:
        return name
    files = [p for p in (ROOT / "models").glob("*.yaml") if p.stem == name]
    need(len(files) == 1, f"unknown model: {name}")
    path = files[0].resolve()
    need(path.is_relative_to(ROOT.resolve()), "outside config tree")
    config = expand(load_yaml(path), path.parent, (path,), ROOT.resolve())
    keys = [key for key, value in models.items() if value == config]
    need(len(keys) == 1, f"model missing or ambiguous in this experiment: {name}")
    return keys[0]


def resolve(path):
    path = experiment_path(path)
    raw = load_yaml(path)
    need(isinstance(raw, dict), "expected YAML mapping")
    if raw.get("schema") == SCHEMA:
        fields(raw, "schema kind config")
        kind = raw["kind"]
        root = ROOT.resolve() if path.is_relative_to(ROOT.resolve()) else path.parent
        cfg = expand(raw["config"], path.parent, (path,), root)
    else:
        kind = "training" if raw.get("schema") == "wall_lora_train_v1" else "evaluation"
        cfg = raw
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
    import walllab.training.train as train

    manifest = read(ROOT / "migration.json")
    counts = dict(evaluation=0, training=0)
    legacy_paths = {
        str(p.relative_to(ROOT)) for p in [*ROOT.glob("*.yaml"), *(ROOT / "train").glob("*.yaml")]
    }
    need(legacy_paths == set(manifest), "legacy migration inventory mismatch")
    for legacy, item in manifest.items():
        kind, new = resolve(ROOT / item["entry"])
        old = (train.config if legacy.startswith("train/") else core.config)(ROOT / legacy)
        need(
            kind == item["kind"] and digest(old) == digest(new) == item["sha256"] and list(old) == list(new),
            f"migration drift: {legacy}",
        )
        counts[kind] += 1
    migrated = {v["entry"] for v in manifest.values()}
    need(len(migrated) == len(manifest), "duplicate migration entry")
    for path in sorted((ROOT / "experiments").glob("*.yaml")):
        if str(path.relative_to(ROOT)) not in migrated:
            kind, _ = resolve(path)
            counts[kind] = counts.get(kind, 0) + 1
    return counts
