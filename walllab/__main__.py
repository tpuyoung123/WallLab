"""WallLab command line."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .config import TASKS, config_path, digest, load_task, need, write
from .data import audit, rows
from .evaluation import compare, evaluate, infer, replay
from .model import Qwen, model_receipt, prepare


def execute(args):
    task, options, c = load_task(config_path(args.config))
    cmd = args.command or task
    output = Path(c["output"])
    if cmd == "resolve":
        return dict(task=task, replay=options, **c)
    if cmd == "scan-report":
        from .scan import scan_report

        return scan_report(output / options["scan"])
    frozen = options["frozen"]
    weights = Path(frozen) if isinstance(frozen, str) else output / "flow" / "readouts.npz"
    if cmd == "flow-report":
        from .flow import flow_report

        folder = output / "flow"
        return flow_report(folder, weights if frozen else None)
    if cmd == "compare":
        need(len(options["compare"]) == 2, "set replay.compare to two result directories")
        return compare(*map(Path, options["compare"]))
    if cmd == "evaluate":
        return replay(output / options["evaluate"])
    records = rows(c)
    counts = dict(Counter(r["split"] for r in records))
    if cmd == "plan":
        return dict(
            splits=counts,
            inference_calls=len(c["data"]["views"])
            * (counts.get("test", 0) + counts.get("dev", 0) * c["inference"]["calibrate"]),
        )
    hashes = audit(c, records)
    if cmd in ("pathway-fit", "pathways"):
        import fcntl

        from .pathways import run

        folder = output / "pathways"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return run(c, records, hashes, folder, cmd == "pathway-fit")
    if cmd in ("scan", "scan-confirm"):
        import fcntl

        from .scan import scan

        folder = Path(c["output"]) / ("confirmation" if cmd == "scan-confirm" else "scan")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return scan(c, records, hashes, confirm=cmd == "scan-confirm", readouts=weights)
    if cmd == "flow":
        from .flow import collect

        return collect(c, records, hashes)
    m = c["model"]
    if cmd in ("run", "analyze"):
        need("test" in counts, "missing test split")
    if cmd == "run" and c["inference"]["calibrate"]:
        need(
            {r["answer"] for r in records if r["split"] == "dev"} == set(c["answers"]),
            "calibration needs both dev labels",
        )
    if cmd == "analyze":
        from .analysis import analyze, groups

        blocks = groups(c, records)
    if cmd in ("train", "dry-run"):
        need(
            "train" in counts and "dev" in counts and m["adapter"] is None,
            "training needs train/dev and base without adapter",
        )
    if cmd == "check":
        from transformers import AutoConfig, AutoProcessor

        from .mechanism import mapped_regions
        from .training import supervised

        a = c["analysis"]
        depth = AutoConfig.from_pretrained(m["path"], local_files_only=True).text_config.num_hidden_layers
        need(
            all(
                layer < depth
                for key in ("probe_layers", "patch_layers", "knockout_layers")
                for layer in a[key]
            ),
            "decoder layer out of range",
        )
        if a["patch_layers"] and any("group" in r for r in records):
            from .analysis import groups

            groups(c, records)
        proc = AutoProcessor.from_pretrained(m["path"], local_files_only=True)
        for r in records:
            feed, _ = prepare(proc, c, r, c["analysis"]["view"])
            mapped_regions(proc, feed, r["prompt"], c)
            if r["split"] != "test":
                supervised(proc, c, r)
        return dict(
            splits=counts, pixels=digest(hashes), model=digest(model_receipt(m["path"], m["adapter"]))
        )
    import torch

    torch.manual_seed(c["seed"])
    out = Path(c["output"]) / cmd
    need(cmd == "dry-run" or not out.exists(), f"already exists: {out}")
    engine = Qwen(m)
    if cmd in ("dry-run", "train"):
        from .training import train

        if cmd == "dry-run":
            return train(engine, c, records, None, True)
    run = dict(
        config=c,
        records=records,
        pixels=hashes,
        environment=engine.environment,
        model=model_receipt(m["path"], m["adapter"]),
    )
    out.mkdir(parents=True)
    write(out / "run.json", run)
    if cmd == "run":
        pred = infer(engine, c, records)
        report = evaluate(c, records, pred)
        write(out / "predictions.json", pred)
        write(out / "receipt.json", dict(sha256=digest([run, pred])))
    elif cmd == "train":
        report = train(engine, c, records, out, False)
    else:
        report = analyze(engine, c, blocks, out)
    write(out / "report.json", report)
    return dict(report=str(out / "report.json"))


def main():
    parser = argparse.ArgumentParser(prog="python -m walllab")
    parser.add_argument("command", nargs="?", choices=TASKS, help="optional override for YAML task")
    parser.add_argument("--config", default="walllab.yaml", help="single file under config/ (name or path)")
    parser.epilog = "\n".join(f"{name}: {help_text}" for name, help_text in TASKS.items())
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    print(json.dumps(execute(parser.parse_args()), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
