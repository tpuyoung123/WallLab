"""WallLab command line."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .config import digest, load, need, write
from .data import audit, rows
from .evaluation import compare, evaluate, infer, replay
from .model import Qwen, model_receipt, prepare


def execute(args):
    cmd = args.command
    if cmd == "flow-report":
        from .flow import flow_report

        return flow_report(args.run, args.frozen)
    if cmd == "compare":
        return compare(args.left, args.right)
    if cmd == "evaluate":
        return replay(args.run)
    c = load(args.config)
    if cmd == "resolve":
        return c
    records = rows(c)
    counts = dict(Counter(r["split"] for r in records))
    if cmd == "plan":
        return dict(
            splits=counts,
            inference_calls=len(c["data"]["views"])
            * (counts.get("test", 0) + counts.get("dev", 0) * c["inference"]["calibrate"]),
        )
    hashes = audit(c, records)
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

        from .mechanism import positions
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
            positions(proc, feed, r["prompt"], c["data"]["cuts"])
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
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in dict(
        resolve="show resolved configuration",
        plan="count examples and inference calls",
        check="verify inputs and processor on CPU",
        run="predict and score",
        analyze="probe and intervene",
        flow="collect matched first-token decisions and hidden states",
        train="fit and save adapters",
        **{"dry-run": "check one backward pass without updating weights"},
    ).items():
        sub.add_parser(name, help=help_text).add_argument("--config", type=Path, default=Path("walllab.yaml"))
    sub.add_parser("evaluate", help="recompute metrics offline").add_argument("run", type=Path)
    report = sub.add_parser("flow-report", help="fit or reuse frozen linear readouts from a flow archive")
    report.add_argument("run", type=Path)
    report.add_argument("--frozen", type=Path)
    pair = sub.add_parser("compare", help="right minus left accuracy on identical inputs")
    for name in ["left", "right"]:
        pair.add_argument(name, type=Path)
    print(json.dumps(execute(parser.parse_args()), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
