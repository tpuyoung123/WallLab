"""One command path for all visual and text conditions."""

import fcntl
import json
import os
import shutil
from datetime import datetime, timezone

import walllab.evaluation.score as score
from walllab.config.core import (
    HOME,
    Path,
    config,
    digest,
    file_sha,
    inside,
    need,
    read,
    write,
)
from walllab.config.settings import PROTOCOLS, SETTINGS, location, record_runtime
from walllab.evaluation.plan import build_input, compile_plan
from walllab.inference.backend import (
    Qwen,
    model_receipt,
    parse_generated,
    parse_observation,
    prepare,
    prepare_generate,
)

FILES = (
    "config.resolved.json",
    "plan.json",
    "plan_receipt.json",
    "processor_preflight.json",
    "reuse.json",
    "run.json",
    "predictions.jsonl",
    "metrics.json",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def code_sha():
    return digest(
        dict(
            code={str(p.relative_to(HOME)): file_sha(p) for p in sorted((HOME / "walllab").rglob("*.py"))},
            runtime=SETTINGS,
            protocols=PROTOCOLS,
        )
    )


def predictions(d):
    path = d / "predictions.jsonl"
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def settings(cfg):
    return cfg["models"] if "models" in cfg else {"default": cfg["model"]}


def signature(model, receipt):
    return digest([model, receipt])


def cache_index(sources):
    index = {}
    for source in sources:
        d = (HOME / source).resolve()
        verified = read(d / "verified.json")["sha256"]
        for name in verified:
            need(file_sha(inside(d, name)) == verified[name], f"archive changed: {name}")
        run = read(d / "run.json")
        pre = read(d / "processor_preflight.json")
        rows = predictions(d)
        if "models" in run:
            need(set(FILES) <= verified.keys(), "incomplete archive manifest")
            validated(d, read(d / "plan.json"))
            rows += read(d / "reuse.json")
            entries = {}
            for r in rows:
                if "text" in r:
                    entries[r["id"]] = (
                        r["input_id"],
                        dict(
                            text=r["text"], answer=r["answer"], status=r["status"], new_tokens=r["new_tokens"]
                        ),
                    )
                else:
                    need(score.numeric(r["margin"]), "invalid margin")
                    entries[r["id"]] = (r["input_id"], dict(margin=r["margin"]))
        else:
            need(
                {"baseline.json", "predictions.jsonl", "processor_preflight.json", "run.json", "plan.json"}
                <= verified.keys(),
                "legacy run lacks exact processor receipts",
            )
            env = run["environment"]
            model = dict(
                files=run["model"]["file_sha256"],
                torch=env["torch"],
                transformers=env["transformers"],
                dtype="bfloat16",
                attention="sdpa",
            )
            rows += read(d / "baseline.json")
            entries = {r["id"]: (signature(model, pre[r["id"]]), dict(margin=r["margin"])) for r in rows}
        need(
            len(entries) == len(rows) == len(pre) == read(d / "plan.json")["planned"], "bad archive coverage"
        )
        for key, (token, payload) in entries.items():
            if token in index:
                old = {
                    k: index[token][k]
                    for k in ("margin", "text", "answer", "status", "new_tokens")
                    if k in index[token]
                }
                need(old == payload, "conflicting cache entries")
            index[token] = dict(source=source, source_id=key, **payload)
    return index


def fingerprints(cfg):
    import torch
    import transformers

    out = {}
    for name, m in settings(cfg).items():
        adapter = (HOME / m["adapter"]) if "adapter" in m else None
        receipt = model_receipt(HOME / m["path"], adapter)
        files = dict(receipt["file_sha256"])
        if "adapter_file_sha256" in receipt:
            files.update({f"adapter/{k}": v for k, v in receipt["adapter_file_sha256"].items()})
        entry = dict(
            files=files,
            torch=torch.__version__,
            transformers=transformers.__version__,
            dtype=m["dtype"],
            attention=m["attention"],
        )
        if "adapter" in m:
            entry["adapter"] = receipt["adapter_path"]
        out[name] = entry
    return out


def preflight(cfg, plan, images, d):
    from transformers import AutoProcessor

    models = fingerprints(cfg)
    reuse = cfg.get("reuse", dict(sources=[], on_miss="infer"))
    cache = cache_index(reuse["sources"])
    receipts = {}
    hits = []
    for name, m in settings(cfg).items():
        proc = AutoProcessor.from_pretrained(HOME / m["path"], local_files_only=True)
        for case in plan["cases"]:
            if case["condition"]["model"] != name:
                continue
            spec = cfg["answers"][case["condition"]["answer"]]
            if spec["scoring"] == "next_token":
                _, receipt = prepare(proc, build_input(case, images))
            else:
                _, receipt = prepare_generate(proc, build_input(case, images))
            key = case["id"]
            input_id = signature(models[name], receipt)
            receipts[key] = dict(input_id=input_id, **receipt)
            if input_id in cache:
                hits.append(dict(id=key, input_id=input_id, **cache[input_id]))
            if len(receipts) % 72 == 0:
                print(now(), "checked", len(receipts), "matched", len(hits), flush=True)
    need(len(receipts) == plan["planned"], "missing inputs")
    if "layouts" in cfg["dataset"]:
        from walllab.evaluation.plan import audit_equivalence

        proof = audit_equivalence(cfg, plan, receipts)
        write(d / "equivalence.json", proof)
        print("CPU input equality", proof, flush=True)
    need(reuse["on_miss"] == "infer" or len(hits) == len(receipts), "unmatched historical input")
    run = dict(
        backend="Qwen3-VL",
        models=models,
        code_sha256=code_sha(),
        plan_sha256=digest(plan),
        processor_sha256=digest(receipts),
        reuse_sha256=digest(hits),
    )
    if (d / "run.json").exists():
        previous = read(d / "run.json")
        if previous != run:
            need(
                not predictions(d) and dict(previous, code_sha256=run["code_sha256"]) == run,
                "inputs, model, or completed run changed: use a fresh run ID",
            )
            write(d / "run.json", run)
        validated(d, plan, partial=True)
        return
    write(d / "processor_preflight.json", receipts)
    write(d / "reuse.json", hits)
    write(d / "run.json", run)
    (d / "predictions.jsonl").touch(exist_ok=False)
    print("matched", len(hits), "new", len(receipts) - len(hits), flush=True)


def validated(d, plan, partial=False):
    run = read(d / "run.json")
    receipts = read(d / "processor_preflight.json")
    hits = read(d / "reuse.json")
    need(
        digest(plan) == run["plan_sha256"]
        and digest(receipts) == run["processor_sha256"]
        and digest(hits) == run["reuse_sha256"],
        "changed receipts",
    )
    new = predictions(d)
    expected = {c["id"] for c in plan["cases"]}
    need(len(expected) == plan["planned"] and expected == receipts.keys(), "incomplete plan")
    for row in hits + new:
        key = row["id"]
        need(
            key in expected and receipts[key]["input_id"] == row["input_id"],
            "unknown, duplicate or stale score",
        )
        if "text" in row:
            need(
                isinstance(row.get("text"), str)
                and (row.get("answer") is None or isinstance(row.get("answer"), str))
                and isinstance(row.get("status"), str)
                and type(row.get("new_tokens")) is int
                and row["new_tokens"] >= 0,
                "invalid generation row",
            )
        else:
            need(score.numeric(row.get("margin")), "invalid margin")
        expected.remove(key)
    for r in new:
        if "text" in r:
            continue
        a, b = r["logits"]
        need(score.numeric(a) and score.numeric(b) and a - b == r["margin"], "inconsistent logits")
    need(partial or not expected, "missing scores")
    return receipts, hits, new, expected


def replay(d, save=False):
    cfg = read(d / "config.resolved.json")
    plan = read(d / "plan.json")
    run = read(d / "run.json")
    need(digest(cfg) == plan["config_sha256"] and digest(plan) == run["plan_sha256"], "plan mismatch")
    if plan.get("format") == 3:
        _, hits, new, _ = validated(d, plan)
        out = score.report(cfg, plan, hits + new)
        out.update(reused=len(hits), new=len(new))
    elif cfg["version"] == 1:
        out = score.summarize(cfg, plan, predictions(d))
    else:
        out = score.legacy_report(cfg, plan, d, predictions(d))
    out.update(
        backend=run["backend"], predictions_sha256=file_sha(d / "predictions.jsonl"), plan_sha256=digest(plan)
    )
    if save:
        write(d / "metrics.json", out)
    return out


def execute(cfg, plan, images, d, resume):
    receipts, _, new, missing = validated(d, plan, partial=True)
    if not missing:
        return
    import subprocess

    run = read(d / "run.json")
    need(not new or resume, "partial run, specify --resume")
    need(code_sha() == run["code_sha256"] and fingerprints(cfg) == run["models"], "changed model or code")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    need(gpu and "," not in gpu, "select exactly one idle GPU")
    for name, m in settings(cfg).items():
        pending = [c for c in plan["cases"] if c["id"] in missing and c["condition"]["model"] == name]
        if not pending:
            continue

        def gpu_status(query):
            return subprocess.check_output(
                ["nvidia-smi", "-i", gpu, query, "--format=csv,noheader,nounits"], text=True
            ).strip()

        gpu_info = gpu_status("--query-gpu=index,uuid,name,memory.free,utilization.gpu")
        busy = gpu_status("--query-compute-apps=pid,used_memory")
        print(now(), "GPU check", name, gpu_info, repr(busy), flush=True)
        shared = os.environ.get("WALLLAB_ALLOW_SHARED") == "1"
        if not shared:
            need(not any(int(line.split(",")[0]) != os.getpid() for line in busy.splitlines()), "GPU busy")
            need(
                int(gpu_info.split(",")[-1]) < SETTINGS["training"]["idle_utilization"],
                "GPU utilization too high",
            )
        else:
            print(
                now(),
                "WALLLAB_ALLOW_SHARED=1: co-locating on GPU; free memory gate still enforced",
                flush=True,
            )
        need(int(gpu_info.split(",")[-2]) >= 1024 * m["min_free_gib"], "insufficient idle memory")
        static = "layouts" in cfg["dataset"]
        if static:
            from walllab.evaluation.plan import audit_equivalence

            need(
                read(d / "equivalence.json") == audit_equivalence(cfg, plan, receipts),
                "failed paired input equality",
            )
        marker = dict(started=now(), pid=os.getpid(), model=name, gpu=gpu_info, expected=len(pending))
        write(d / "progress.json", dict(marker, status="loading"))
        engine = Qwen(m, HOME / m["path"], (HOME / m["adapter"]) if "adapter" in m else None)
        torch = engine.torch
        need(next(engine.model.parameters()).dtype == torch.bfloat16, "unexpected inference dtype")
        torch.cuda.reset_peak_memory_stats()
        marker.update(
            environment=engine.environment,
            loaded=gpu_status("--query-compute-apps=pid,used_memory"),
            batch_size=4 if static else 1,
            dtype=str(next(engine.model.parameters()).dtype),
        )
        print(now(), "loaded", marker, flush=True)
        from collections import defaultdict

        from walllab.inference.backend import score_image_batch

        next_cases = [
            c for c in pending if cfg["answers"][c["condition"]["answer"]]["scoring"] == "next_token"
        ]
        gen_cases = [
            c
            for c in pending
            if cfg["answers"][c["condition"]["answer"]]["scoring"] in ("generate", "observation")
        ]
        n = 0
        feeds = []
        with (d / "predictions.jsonl").open("a") as out:
            if next_cases:
                batches = defaultdict(list)
                for case in next_cases:
                    rec = receipts[case["id"]]
                    batches[rec["tokens"], tuple(rec["answer_ids"])].append(case)
                for (_, tokens), items in batches.items():
                    for start in range(0, len(items), marker["batch_size"]):
                        chunk = items[start : start + marker["batch_size"]]
                        feeds = []
                        for case in chunk:
                            feed, receipt = prepare(engine.proc, build_input(case, images))
                            token = signature(run["models"][name], receipt)
                            need(receipts[case["id"]] == dict(input_id=token, **receipt), "processor drift")
                            feeds.append(feed)
                        logits = (
                            score_image_batch(engine, feeds, list(tokens))
                            if static
                            else [engine.score(feed, list(tokens))]
                        )
                        for case, pair in zip(chunk, logits, strict=True):
                            key = case["id"]
                            row = dict(
                                id=key,
                                input_id=receipts[key]["input_id"],
                                logits=pair,
                                margin=pair[0] - pair[1],
                            )
                            out.write(json.dumps(row, allow_nan=False) + "\n")
                            n += 1
                        out.flush()
                        if n == len(chunk) or n % 32 == 0 or n == len(pending):
                            marker.update(
                                scored=n, updated=now(), peak_mib=torch.cuda.max_memory_allocated() // 2**20
                            )
                            print(now(), name, n, len(pending), "peak MiB", marker["peak_mib"], flush=True)
                            write(d / "progress.json", dict(marker, status="scoring"))
            if gen_cases:
                groups = defaultdict(list)
                for case in gen_cases:
                    rec = receipts[case["id"]]
                    kinds = tuple(m["kind"] for m in case["input"]["media"])
                    groups[
                        (
                            case["condition"]["answer"],
                            rec["tokens"],
                            tuple(map(tuple, rec["grid"])),
                            len(rec["tags"]),
                            kinds,
                            len(kinds),
                        )
                    ].append(case)
                for (answer_name, _, _, _, _, _), items in groups.items():
                    spec = cfg["answers"][answer_name]
                    if spec.get("seed") is not None:
                        torch.manual_seed(int(spec["seed"]))
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(int(spec["seed"]))
                    bs = spec.get("batch", 1)
                    for start in range(0, len(items), bs):
                        chunk = items[start : start + bs]
                        feeds = []
                        for case in chunk:
                            feed, receipt = prepare_generate(engine.proc, build_input(case, images))
                            token = signature(run["models"][name], receipt)
                            need(receipts[case["id"]] == dict(input_id=token, **receipt), "processor drift")
                            feeds.append(feed)
                        out_ids = engine.generate(feeds, spec)
                        if spec.get("record_yesno_logits"):
                            out_ids, step_logits = out_ids
                        nlen = feeds[0]["input_ids"].shape[1]
                        tok = engine.proc.tokenizer
                        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                        for batch_index, (case, ids) in enumerate(zip(chunk, out_ids, strict=True)):
                            gen = ids[nlen:]
                            nz = (gen != pad_id).nonzero(as_tuple=False)
                            actual = int(nz[-1].item()) + 1 if len(nz) else 0
                            text = (
                                tok.decode(gen[:actual], skip_special_tokens=False)
                                .split("<|im_end|>")[0]
                                .strip()
                            )
                            if spec["scoring"] == "observation":
                                answer, status = parse_observation(spec, text)
                            else:
                                answer, status = parse_generated(spec, text)
                            key = case["id"]
                            row = dict(
                                id=key,
                                input_id=receipts[key]["input_id"],
                                text=text,
                                answer=answer,
                                status=status,
                                new_tokens=actual,
                            )
                            if spec.get("record_yesno_logits"):
                                from walllab.inference.backend import yesno_readout

                                row["choice_readout"] = yesno_readout(
                                    tok, gen[:actual], answer, step_logits, batch_index
                                )
                            out.write(json.dumps(row, allow_nan=False) + "\n")
                            n += 1
                        if spec.get("record_yesno_logits"):
                            del step_logits
                        out.flush()
                        if n % 32 == 0 or n == len(pending):
                            marker.update(
                                scored=n, updated=now(), peak_mib=torch.cuda.max_memory_allocated() // 2**20
                            )
                            print(now(), name, n, len(pending), "peak MiB", marker["peak_mib"], flush=True)
                            write(d / "progress.json", dict(marker, status="scoring"))
        if static:
            partial = [c for c in plan["cases"] if c["condition"]["model"] == name]
            ids = {c["id"] for c in partial}
            subset = [r for r in read(d / "reuse.json") + predictions(d) if r["id"] in ids]
            need(len(subset) == len(ids), "missing per-model predictions")
            result = score.report(
                dict(cfg, statistics=dict(cfg["statistics"], contrasts=[])),
                dict(plan, cases=partial, planned=len(ids)),
                subset,
            )
            tag = list(settings(cfg)).index(name) + 1
            write(
                d / f"model_{tag}.json",
                dict(marker, status="complete", results=result["results"], predictions=subset),
            )
        write(d / "progress.json", dict(marker, status="model_complete"))
        del feeds
        import gc

        torch = engine.torch
        del engine, feed
        gc.collect()
        torch.cuda.empty_cache()


def run_cli(args, cfg=None):
    if cfg is None:
        cfg = config(Path(args.config))
    d = (Path(args.out).resolve() if args.out else location("outputs")) / cfg["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    with (d / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_runtime(d)
        plan, images = compile_plan(cfg, HOME)
        if (d / "plan.json").exists():
            need(
                read(d / "plan.json") == plan and read(d / "config.resolved.json") == cfg,
                "use a fresh run id or --out",
            )
        else:
            need(not (d / "predictions.jsonl").exists(), "missing plan")
            write(d / "config.resolved.json", cfg)
            write(d / "plan.json", plan)
            write(
                d / "plan_receipt.json",
                dict(created_utc=now(), code_sha256=code_sha(), plan_sha256=digest(plan)),
            )
        print(now(), d, "pairs", plan["eligible_pairs"], "calls", plan["planned"], flush=True)
        if args.command == "plan":
            return
        if (
            args.command == "preflight"
            or not (d / "run.json").exists()
            or (not predictions(d) and read(d / "run.json")["code_sha256"] != code_sha())
        ):
            preflight(cfg, plan, images, d)
        if args.command == "run":
            execute(cfg, plan, images, d, args.resume)
            result = replay(d, save=True)
            if "layouts" in cfg["dataset"]:
                write(
                    d / "progress.json",
                    dict(status="complete", updated=now(), scored=result["new"], reused=result["reused"]),
                )
            print(now(), "reused", result["reused"], "new", result["new"])


def replay_cli(a):
    d = a.run.resolve()
    out = replay(d)
    if a.archive:
        need(read(d / "plan.json").get("format") == 3, "legacy archives are read only")
        dst = inside(location("archives"), read(d / "config.resolved.json")["run_id"])
        dst.mkdir(parents=True, exist_ok=False)
        names = list(FILES) + [p.name for p in d.glob("*.log")]
        if "layouts" in read(d / "config.resolved.json")["dataset"]:
            names.extend(["equivalence.json", "progress.json"])
            names.extend(f.name for f in d.glob("model_*.json"))
        for f in names:
            if f != "metrics.json":
                shutil.copy2(d / f, dst / f)
        write(dst / "metrics.json", out)
        write(dst / "verified.json", dict(utc=now(), sha256={f: file_sha(dst / f) for f in names}))
        out["archive"] = str(dst)
    print(json.dumps(out, ensure_ascii=False))
