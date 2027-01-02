"""WallLab command line for Physion++ experiments."""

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
    if cmd == "compare":
        need(len(options["compare"]) == 2, "set replay.compare to two result directories")
        return compare(*map(Path, options["compare"]))
    if cmd == "evaluate":
        return replay(output / "run")
    records = rows(c)
    counts = dict(Counter(r["split"] for r in records))
    if cmd == "plan":
        return dict(
            splits=counts,
            prompt=c["prompt"],
            views=c["data"]["views"],
            training_views=c["training"]["views"],
            inference_calls=len(c["data"]["views"])
            * (counts.get("test", 0) + counts.get("dev", 0) * c["inference"]["calibrate"]),
        )
    hashes = audit(c, records)
    m = c["model"]
    if cmd == "run":
        need("test" in counts, "missing test split")
        if c["inference"]["calibrate"]:
            need(
                {r["answer"] for r in records if r["split"] == "dev"} == set(c["answers"]),
                "calibration needs both dev labels",
            )
    if cmd in ("train", "dry-run"):
        need(
            "train" in counts and "dev" in counts and m["adapter"] is None,
            "training needs train/dev and base without adapter",
        )
    if cmd == "check":
        from transformers import AutoProcessor

        from .training import supervised

        proc = AutoProcessor.from_pretrained(m["path"], local_files_only=True)
        first_view = next(iter(c["data"]["views"]))
        for r in records:
            prepare(proc, c, r, first_view)
            if r["split"] != "test":
                for v in c["training"]["views"]:
                    supervised(proc, c, r, v)
        adapter_ref = m["adapter"] if m["adapter"] is not None else c["training"]["init_adapter"]
        return dict(
            splits=counts,
            pixels=digest(hashes),
            model=digest(model_receipt(m["path"], adapter_ref)),
        )
    import torch

    torch.manual_seed(c["seed"])
    out = output / cmd
    need(cmd == "dry-run" or not out.exists(), f"already exists: {out}")
    engine = Qwen(m)
    if cmd == "dry-run":
        from .training import train

        return train(engine, c, records, None, True)
    adapter_ref = c["training"]["init_adapter"] if cmd == "train" else m["adapter"]
    run = dict(
        config=c,
        records=records,
        pixels=hashes,
        environment=engine.environment,
        model=model_receipt(m["path"], adapter_ref),
    )
    out.mkdir(parents=True)
    write(out / "run.json", run)
    if cmd == "run":
        pred = infer(engine, c, records)
        report = evaluate(c, records, pred)
        write(out / "predictions.json", pred)
        write(out / "receipt.json", dict(sha256=digest([run, pred])))
    else:
        from .training import train

        report = train(engine, c, records, out, False)
    write(out / "report.json", report)
    return dict(report=str(out / "report.json"))


def main():
    parser = argparse.ArgumentParser(
        prog="python -m walllab", description="Physion++ WallLab: plan → check → dry-run → train → run → evaluate → compare"
    )
    parser.add_argument(
        "command", nargs="?", metavar="command", choices=TASKS, help="optional override for YAML task"
    )
    parser.add_argument("--config", default="walllab.yaml", help="single file under config/ (name or path)")
    parser.epilog = "\n".join(f"  {name:10} {help_text}" for name, help_text in TASKS.items())
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    print(json.dumps(execute(parser.parse_args()), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
