"""Single command dispatcher. Legacy experiment files remain valid."""

import argparse
import json
import tempfile
from pathlib import Path

import yaml

from walllab.config.config_tree import model_key, resolve, verify_migration
from walllab.config.core import digest, need, read, write
from walllab.config.settings import SETTINGS, location, record_runtime


def parse():
    parser = argparse.ArgumentParser(prog="python -m walllab")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("resolve", "plan", "preflight", "dry-run", "train", "run"):
        p = commands.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--out", type=Path, help="parent of run_id, or JSON file for resolve")
        if name in ("plan", "preflight", "run"):
            p.add_argument("--plan", type=Path, help="existing audited analysis plan")
        if name == "run":
            p.add_argument("--only-model", help="model config filename without .yaml, or archived model key")
            p.add_argument("--resume", action="store_true", help="evaluation only")
        if name == "preflight":
            p.add_argument("--skip-tokens", action="store_true")
            p.add_argument("--skip-model-hashes", action="store_true")
        if name in ("dry-run", "train"):
            p.add_argument("--num-workers", type=int)
        if name == "dry-run":
            p.add_argument("--max-samples", type=int, default=SETTINGS["training"]["max_samples"])
            p.add_argument("--batch-size", type=int)
            p.add_argument("--smoke-model", action="store_true")
        if name == "train":
            p.add_argument("--max-steps", type=int)
            p.add_argument("--eval-max-samples", type=int)
    p = commands.add_parser("compare")
    p.add_argument("--run", type=Path, required=True)
    p = commands.add_parser("replay")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--archive", action="store_true")
    commands.add_parser("verify-migration")
    p = commands.add_parser("doctor")
    p.add_argument("--alignment", action="store_true")
    p.add_argument("--archives", action="store_true")
    p.add_argument("--workspace", action="store_true")
    p.add_argument("--smoke", type=Path)

    return parser.parse_args()


def training(args, cfg, d):
    import walllab.training.train as train

    if args.command == "plan":
        print("training", d, digest(cfg))
        return
    if args.command in ("preflight", "dry-run"):
        # Leave the pinned trainer and its original YAML byte-for-byte intact.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resolved.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            need(digest(train.config(path)) == digest(cfg), "trainer round-trip drift")
            if args.command == "preflight":
                return train.preflight_cli(path, d.parent, not args.skip_tokens, not args.skip_model_hashes)
            return train.dry_run_cli(
                path, d.parent, args.max_samples, args.num_workers, args.batch_size, args.smoke_model
            )
    need(not (d / "train_summary.json").exists(), "training already completed, choose another --out")
    result = train.train(
        cfg,
        out=d,
        max_steps=getattr(args, "max_steps", None),
        eval_max_samples=getattr(args, "eval_max_samples", None),
        num_workers=getattr(args, "num_workers", None),
    )
    print(result["run_id"], result["status"])


def replay_analysis(d):
    from walllab.analysis.linear_probe import replay

    if (d / "hashes.json").exists():
        replay(d)
        return
    cfg = read(d / "config.resolved.json")
    if "composition" in cfg:
        from walllab.analysis.composition_report import compare

        return compare(d)
    if "calibration" in cfg:
        from walllab.analysis.decision_report import compare

        return compare(d)
    if "followup" in cfg:
        from walllab.analysis.pathway_report import compare

        return compare(d)
    plan_hash = digest(read(d / "plan.json"))
    for name in cfg["models"]:
        meta = read(d / name / "run.json")
        need(
            meta["model"] == name
            and digest(meta["experiment"]) == digest(cfg)
            and meta["plan_sha256"] == plan_hash,
            "analysis snapshot drift",
        )
        replay(d / name)


def execute(args, evaluator, replay_eval):
    cmd = args.command
    if cmd == "compare":
        cfg = read(args.run / "config.resolved.json")
        if "composition" in cfg:
            from walllab.analysis.composition_report import compare
        elif "calibration" in cfg:
            from walllab.analysis.decision_report import compare
        elif "followup" in cfg:
            from walllab.analysis.pathway_report import compare
        else:
            from walllab.analysis.comparison import compare

        return compare(args.run.resolve())
    if cmd == "doctor":
        import walllab.tools.doctor as doctor

        return doctor.check(args)
    if cmd == "verify-migration":
        print(json.dumps(verify_migration()))
        return
    if cmd == "replay":
        d = args.run.resolve()
        snapshot = d / "config.resolved.json"
        if (d / "features.npy").exists() or (snapshot.exists() and "hidden_states" in read(snapshot)):
            need(not args.archive, "archive is for behavior runs")
            return replay_analysis(d)
        return replay_eval(args)
    kind, cfg = resolve(args.config)
    if cmd == "resolve":
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            write(args.out, cfg)
        else:
            print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return
    need(kind == "analysis" or not getattr(args, "only_model", None), "--only-model requires analysis")
    need(kind == "analysis" or not getattr(args, "plan", None), "--plan requires analysis")
    need(kind == "evaluation" or not getattr(args, "resume", False), "--resume requires evaluation")
    need(
        kind == "training"
        or not (
            cmd in ("train", "dry-run")
            or getattr(args, "skip_tokens", False)
            or getattr(args, "skip_model_hashes", False)
        ),
        "training option on non-training config",
    )
    if kind == "evaluation":
        return evaluator(args, cfg)
    root = (args.out or location("outputs")).resolve()
    d = root / cfg["run_id"]
    if kind == "utility":
        from walllab.tools.utilities import execute as utility

        return utility(cfg, cmd, d)
    d.mkdir(parents=True, exist_ok=True)
    record_runtime(d)
    snapshot = d / "config.resolved.json"
    if getattr(args, "only_model", None):
        need(snapshot.exists() and (d / "plan.json").exists(), "run plan before parallel workers")
    if snapshot.exists():
        need(digest(read(snapshot)) == digest(cfg), "resolved config mismatch, choose new --out")
    else:
        write(snapshot, cfg)
    if kind == "training":
        return training(args, cfg, d)
    from walllab.analysis.analysis_config import execute as analysis

    return analysis(cfg, cmd, d, args.plan, model_key(cfg["models"], getattr(args, "only_model", None)))
