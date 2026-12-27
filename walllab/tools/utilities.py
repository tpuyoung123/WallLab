"""YAML adapters for existing cohort tools, synthetic probes and curriculum recipes."""

import os
import re

from walllab.config.core import HOME, digest, fields, need, read, write
from walllab.config.settings import SETTINGS, location, record_runtime
from walllab.training.curriculum import RECIPE, build, select


def input_path(value, d):
    if value.startswith("runs/"):
        return (d.parent / value[5:]).resolve()
    return (HOME / value).resolve()


def arguments(c, d):
    import walllab.data.cohorts as cohorts
    import walllab.data.probes as probes

    module = {"cohort": cohorts, "synthetic": probes}[c["tool"]]
    command = c["action"]
    option = "--out-dir" if command == "c1-crops" else "--out"
    dest = d
    if module is cohorts and command != "c1-crops":
        dest = d / "cohort.json"
    if command in ("bipolar", "rule-bipolar"):
        dest = d / "manifest.json"
    argv = [command, option, str(dest)]
    for k, v in c["options"].items():
        need(re.fullmatch("[a-z][a-z0-9_]*", k) and k not in ("out", "out_dir"), "invalid option")
        if k in ("src", "all", "exclude", "audit", "clips", "root", "manifest", "cohort", "model"):
            v = str(input_path(v, d))
        if k == "prefix":
            need(re.fullmatch("[a-zA-Z0-9_-]+", v), "invalid crop prefix")
        if type(v) is bool:
            need(
                k
                in (
                    "include_key2",
                    "require_horizontal",
                    "greedy",
                    "resume",
                    "stop_on_answer",
                    "prefill_closed_think",
                ),
                "unexpected boolean option",
            )
        if v is not False:
            argv.append("--" + k.replace("_", "-"))
            if v is not True:
                argv.append(str(v))
    module.parser().parse_args(argv)
    return module, argv


def validate(c):
    fields(c, "run_id tool action options")
    need(
        re.fullmatch(r"[A-Za-z0-9_-]+", c["run_id"]) and isinstance(c["options"], dict),
        "invalid utility settings",
    )
    opts = c["options"]
    if c["tool"] in ("cohort", "synthetic"):
        arguments(c, location("outputs") / c["run_id"])
    elif c["tool"] == "dataset" and c["action"] in ("manifest", "pilot"):
        fields(opts, "subset_root" if c["action"] == "manifest" else "subset_root manifest total seed")
        if c["action"] == "pilot":
            need(
                opts["total"] == SETTINGS["pilot"]["total"] and type(opts["seed"]) is int, "pilot v1 contract"
            )
    elif c["tool"] == "curriculum" and c["action"] == "select":
        fields(opts, "training run metric tie")
        from walllab.training.train import normalize

        normalize(opts["training"])
        need(
            opts["metric"] in ("macro_cell", "strict_accuracy") and opts["tie"] in ("earlier", "later"),
            "invalid checkpoint rule",
        )
    elif c["tool"] == "curriculum" and c["action"] == "build":
        fields(opts, "source manifest recipe")
        need(opts["recipe"] == RECIPE["recipe"], "unknown curriculum")
    else:
        raise ValueError("unknown tool/action")


def execute(cfg, cmd, d):
    if cmd in ("plan", "preflight"):
        for key, value in cfg["options"].items():
            if cmd == "preflight" and key in (
                "src",
                "all",
                "exclude",
                "audit",
                "clips",
                "root",
                "manifest",
                "cohort",
                "model",
                "run",
                "source",
                "subset_root",
            ):
                need(input_path(value, d).exists(), f"missing {key}: {value}")
        print(cfg["tool"], cfg["action"], d, digest(cfg))
        return
    d.mkdir(parents=True, exist_ok=False)
    record_runtime(d)
    write(d / "config.resolved.json", cfg)
    if cfg["tool"] == "dataset":
        import walllab.data.dataset as dataset

        opts = cfg["options"]
        root = (HOME / opts["subset_root"]).resolve()
        if cfg["action"] == "manifest":
            dataset.build_manifest(root, d / "manifest.json")
        else:
            dataset.generate_pilot(root, HOME / opts["manifest"], d, opts["total"], opts["seed"])
        return
    if cfg["tool"] != "curriculum":
        module, argv = arguments(cfg, d)
        module.main(argv)
        if cfg["action"] in ("bipolar", "rule-bipolar"):
            source = input_path(cfg["options"]["src"], d).parent
            dest = d / "manifest.json"
            doc = read(dest)
            for case in doc["cases"]:
                for name in ("image_a", "image_b"):
                    case[name] = os.path.relpath(source / case[name], d)
            write(dest, doc)
        return
    if cfg["action"] == "select":
        result = select(cfg["options"])
        write(d / "selection.json", result)
        print(result["epoch"], result["epochs"])
    else:
        result = build(cfg["options"], d)
        need(result["passed"], "curriculum audit failed")
        print("curriculum audit passed", d / "training.yaml")
