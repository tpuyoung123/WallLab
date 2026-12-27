"""Read-only config audit and optional historical evidence replay. Never schedules a job."""

import argparse
import json
import math
from pathlib import Path

import walllab.config.core as core
import walllab.training.train as train
from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import ROOT as CONFIGS
from walllab.config.settings import SETTINGS, location

OUTPUTS = location("artifacts")
CHECK = SETTINGS["doctor"]


def configs():
    counts = {}
    for name, folder, loader in [
        ("evaluation", CONFIGS, core.config),
        ("training", CONFIGS / "train", train.config),
    ]:
        paths = sorted(folder.glob("*.yaml"))
        need(paths, f"no {name} configs under {folder}")
        for path in paths:
            try:
                loader(path)
            except Exception as exc:
                raise ValueError(f"{path}: {exc}") from exc
        counts[name] = len(paths)
    return counts


def check_steps(log, steps):
    need(len(log) == steps, "incomplete training log")
    for i, row in enumerate(log, 1):
        need(row["global_step"] == i and row["total_steps"] == steps, f"step mismatch at {i}")
        need(
            all(math.isfinite(row[k]) for k in ("loss", "loss_avg", "grad_norm", "lr")),
            f"nonfinite training value at {i}",
        )


def training():
    from walllab.config.config_tree import resolve

    _, cfg = resolve(CONFIGS / CHECK["training"])
    train.preflight(cfg, check_tokens=False, check_model_hashes=False)
    run = OUTPUTS / CHECK["runs"] / cfg["run_id"]
    summary = read(run / "train_summary.json")
    need(
        summary["status"] == "complete" and summary["config_sha256"] == digest(cfg),
        "training status or config mismatch",
    )
    tr = summary["training"]
    ds = cfg["dataset"]
    epochs = cfg["training"]["epochs"]
    batch = cfg["training"]["per_device_train_batch_size"] * cfg["training"]["gradient_accumulation_steps"]
    steps = epochs * math.ceil(ds["expect_train"] / batch)
    need(
        tr["global_step"] == tr["total_steps"] == steps and tr["epochs"] == epochs,
        "unexpected training length",
    )
    check_steps([json.loads(s) for s in (run / "train_log.jsonl").read_text().splitlines()], steps)
    sel = read(OUTPUTS / CHECK["selection"])
    dev = {
        r["id"]: r["answer_token"]
        for r in map(json.loads, train.resolve(ds["pilot"]).read_text().splitlines())
        if r["split"] == ds["eval_split"]
    }
    need(len(dev) == ds["expect_eval"], "dev set mismatch")
    need([r["epoch"] for r in sel["epochs"]] == list(range(1, epochs + 1)), "epoch list mismatch")
    for e in range(1, epochs + 1):
        path = run / f"eval_epoch{e}.jsonl"
        need(file_sha(path) == sel["dev_digests"][e - 1], f"epoch {e} predictions changed")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        need(len(rows) == len(dev) and {r["id"]: r["gold"] for r in rows} == dev, "dev labels mismatch")
        need(
            (run / f"checkpoints/epoch_{e}/adapter_model.safetensors").stat().st_size > 0,
            f"empty adapter {e}",
        )
    best = max(sel["epochs"], key=lambda r: r["primary"])["epoch"]
    need(
        best == sel["epoch"]
        and file_sha(run / f"checkpoints/epoch_{best}/adapter_model.safetensors") == sel["sha256"],
        "selected adapter mismatch",
    )
    return dict(steps=steps, dev_per_epoch=len(dev), selected_epoch=best)


def check_run(path, expected):
    from walllab.evaluation.runner import replay

    result = replay(path)
    need(result["new"] + result["reused"] == expected, f"{path}: unexpected call count")
    need(digest(result) == digest(read(path / "metrics.json")), f"{path}: metrics drift")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alignment", action="store_true", help="map the original smoke videos to temporal tokens"
    )
    parser.add_argument("--archives", action="store_true", help="replay stored behavior archives")
    parser.add_argument("--workspace", action="store_true", help="require training and evaluation artifacts")
    parser.add_argument("--smoke", type=Path, help="completed smoke run directory")
    check(parser.parse_args())


def check(args):
    from walllab.config.config_tree import verify_migration

    report = dict(configs=configs(), layered=verify_migration())
    if args.archives:
        from walllab.evaluation.runner import replay

        root = location("archives")
        archives = sorted(f.parent for f in root.glob("*/config.resolved.json"))
        need(archives, "no behavior archives")
        for path in archives:
            need(digest(replay(path)) == digest(read(path / "metrics.json")), f"{path}: archive drift")
        report["archives"] = len(archives)
    if args.alignment:
        from walllab.analysis.flow import smoke_alignment

        report["alignment"] = smoke_alignment()
    if args.workspace:
        report["training"] = training()
        report["replay"] = {
            name: check_run(OUTPUTS / e["directory"], e["calls"]) for name, e in CHECK["replay"].items()
        }
    if args.smoke:
        need(
            read(args.smoke / "config.resolved.json")
            == core.config(CONFIGS / SETTINGS["paths"]["legacy_smoke"]),
            "smoke config mismatch",
        )
        report["smoke"] = check_run(args.smoke, CHECK["smoke_calls"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
