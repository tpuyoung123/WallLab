"""YAML adapters for existing cohort tools, synthetic probes and curriculum recipes."""

import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from itertools import product

from walllab.config.core import HOME, digest, file_sha, need, read
from walllab.config.settings import SETTINGS, frozen, location

RECIPE = SETTINGS["curriculum"]


def build(opts, d):
    """Run the frozen builder in an isolated layout. Never overwrite pinned inputs."""
    source = (HOME / opts["source"]).resolve()
    work = d / RECIPE["work"]
    work.mkdir(parents=True)
    manifest = d / RECIPE["source_manifest"]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.symlink_to((HOME / opts["manifest"]).resolve())
    media = RECIPE["media"]
    shutil.copytree(source / media, work / media)
    for name in RECIPE["materials"]:
        need((source / name).exists(), f"missing {name}")
        (work / name).symlink_to(source / name)
    for name in ("review.py", "build.py", "audit.py"):
        shutil.copy(location("recipes") / name, work / name)
    for name in ("build.py", "audit.py"):
        with (d / (name + ".log")).open("w") as log:
            subprocess.run(
                [sys.executable, str(work / name)],
                check=True,
                stdout=log,
                env=dict(os.environ, PYTHONPATH=str(HOME), PYTHONOPTIMIZE=""),
            )
    from walllab.config.config_tree import ROOT, load_yaml
    from walllab.training.train import normalize

    cfg = load_yaml(ROOT / SETTINGS["paths"]["legacy_train"] / RECIPE["generated"])
    for key in ("pilot", "audit", "manifest"):
        path = work / RECIPE[key]
        cfg["dataset"][key] = os.path.relpath(path, HOME)
        cfg["dataset"][key + "_sha256"] = file_sha(path)
    import yaml

    (d / "training.yaml").write_text(yaml.safe_dump(normalize(cfg), sort_keys=False))
    from walllab.training.train import preflight

    preflight(cfg, check_tokens=False, check_model_hashes=False)
    return read(work / RECIPE["audit"])


def select(opts):
    from walllab.training.train import preflight, resolve

    cfg = opts["training"]
    preflight(cfg, check_tokens=False, check_model_hashes=False)
    ds = cfg["dataset"]
    run = (HOME / opts["run"]).resolve()
    summary = read(run / "train_summary.json")
    need(summary["status"] == "complete" and summary["config_sha256"] == digest(cfg), "training drift")
    dev = {
        x["id"]: x
        for x in map(json.loads, resolve(ds["pilot"]).read_text().splitlines())
        if x["split"] == ds["eval_split"]
    }
    meta = {r["trial_id"]: r for r in read(resolve(ds["manifest"]))["trials"]}
    cells = list(product(*(RECIPE[k] for k in ("tasks", "views", "pads", "labels"))))
    regex = frozen(RECIPE["answers_protocol"])["answers"]
    scores, hashes = {}, []
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        path = run / f"eval_epoch{epoch}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        need(len(rows) == len(dev) == ds["expect_eval"] and {x["id"] for x in rows} == set(dev), "dev IDs")
        hashes.append(file_sha(path))
        counts = {cell: [] for cell in cells}
        for x in rows:
            q = dev[x["id"]]
            (tid,) = q["trial_ids"]
            truth = meta[tid]
            gold = "YES" if truth["contact"] else "NO"
            need(x["gold"] == q["answer_token"] == gold, "dev truth mismatch")
            text = x["text"].strip().upper()
            match = re.fullmatch(regex[q["task"]]["parse"], text)
            ok = bool(match and match[1] == gold and "OCCLUDED" not in text)
            counts[q["task"], q["arm"], truth["pad"], gold].append(ok)
        need(all(counts.values()), "missing dev cell")
        scores[epoch] = (
            sum(Fraction(sum(v), len(v)) for v in counts.values()) / len(cells)
            if opts["metric"] == "macro_cell"
            else Fraction(sum(map(sum, counts.values())), len(rows))
        )
    best = max(scores, key=lambda e: (scores[e], e if opts["tie"] == "later" else -e))
    adapter = run / f"checkpoints/epoch_{best}"
    return dict(
        epoch=best,
        adapter=str(adapter),
        sha256=file_sha(adapter / "adapter_model.safetensors"),
        dev_digests=hashes,
        epochs=[dict(epoch=e, primary=float(v)) for e, v in scores.items()],
        metric=opts["metric"],
        tie=opts["tie"],
    )
