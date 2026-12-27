"""Training config contract, preflight, data dry-run and LoRA trainer for WallLab.

Reads the frozen training YAML, verifies dataset/model digests, checks the SFT data
pipeline, runs PEFT LoRA training/evaluation, writes logs/checkpoints and summaries.
Dataset construction and SFT dataset loading live in ``walllab.dataset``.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.utils as nn_utils
from torch.utils.data import DataLoader

from walllab.config.core import HOME, digest, file_sha, need, read, write
from walllab.config.settings import PHYSICAL, SETTINGS, location
from walllab.data.sft import (
    DEFAULT_INTERPOLATION,
    VIDEO_FPS,
    SFTCollator,
    SFTDataset,
    build_dataloaders,
    make_sft_dataset,
    processor_media_kwargs,
    render_media,
)

SCHEMA = "wall_lora_train_v1"
VERSION = 1
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
OPTIMIZERS = ("adamw_torch", "adamw_torch_fused")
SCHEDULERS = ("cosine", "linear")
METRICS = ("parse_rate", "accuracy", "balanced_accuracy", "loop_rate", "mean_new_tokens")
DEFAULT_OUT_ROOT = location("training_runs")


def _keys(obj, required, where):
    need(isinstance(obj, dict), f"{where}: expected mapping")
    extra = set(obj) - set(required)
    missing = set(required) - set(obj)
    need(not extra, f"{where}: unexpected keys {sorted(extra)}")
    need(not missing, f"{where}: missing keys {sorted(missing)}")


def _int(x, where, lo=None, hi=None):
    need(type(x) is int, f"{where}: expected integer")
    if lo is not None:
        need(x >= lo, f"{where}: must be >= {lo}")
    if hi is not None:
        need(x <= hi, f"{where}: must be <= {hi}")
    return x


def _num(x, where, lo=None, hi=None):
    need(type(x) in (int, float) and math.isfinite(x), f"{where}: expected finite number")
    if lo is not None:
        need(x >= lo, f"{where}: must be >= {lo}")
    if hi is not None:
        need(x <= hi, f"{where}: must be <= {hi}")
    return float(x)


def _bool(x, where, required=None):
    need(type(x) is bool, f"{where}: expected boolean")
    if required is not None:
        need(x is required, f"{where}: must be {str(required).lower()}")
    return x


def _str(x, where, nonempty=True):
    need(isinstance(x, str), f"{where}: expected string")
    if nonempty:
        need(bool(x), f"{where}: must be non-empty")
    return x


def _sha(x, where):
    need(
        isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None,
        f"{where}: expected lowercase 64-hex sha256",
    )
    return x


def _rel(path, where):
    need(isinstance(path, str) and path, f"{where}: expected relative path string")
    need(not Path(path).is_absolute(), f"{where}: must be relative to WallLab/")
    return path


def normalize(raw):
    _keys(
        raw, ("schema", "version", "run_id", "dataset", "model", "lora", "training", "evaluation"), "config"
    )
    need(raw["schema"] == SCHEMA, f"config.schema: expected {SCHEMA}")
    need(type(raw["version"]) is int and raw["version"] == VERSION, f"config.version: expected {VERSION}")
    _str(raw["run_id"], "run_id")
    need(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", raw["run_id"]) is not None,
        "run_id: unsafe identifier",
    )

    ds = raw["dataset"]
    _keys(
        ds,
        (
            "pilot",
            "pilot_sha256",
            "manifest",
            "manifest_sha256",
            "audit",
            "audit_sha256",
            "train_split",
            "eval_split",
            "expect_train",
            "expect_eval",
        ),
        "dataset",
    )
    for key in ("pilot", "manifest", "audit"):
        _rel(ds[key], f"dataset.{key}")
    for key in ("pilot_sha256", "manifest_sha256", "audit_sha256"):
        _sha(ds[key], f"dataset.{key}")
    _str(ds["train_split"], "dataset.train_split")
    _str(ds["eval_split"], "dataset.eval_split")
    need(ds["train_split"] != ds["eval_split"], "dataset.train_split and eval_split must differ")
    _int(ds["expect_train"], "dataset.expect_train", 1, 10_000_000)
    _int(ds["expect_eval"], "dataset.expect_eval", 1, 10_000_000)

    model = raw["model"]
    _keys(model, ("path", "dtype", "attention", "min_free_gib", "local_files_only", "chat_template"), "model")
    _rel(model["path"], "model.path")
    need(model["dtype"] == "bfloat16", "model.dtype: expected bfloat16")
    need(model["attention"] == "sdpa", "model.attention: expected sdpa")
    _num(model["min_free_gib"], "model.min_free_gib", 8, 80)
    _bool(model["local_files_only"], "model.local_files_only")
    need(
        model["chat_template"] in ("qwen3_vl_thinking", "qwen3_vl_instruct"),
        "model.chat_template: expected qwen3_vl_thinking or qwen3_vl_instruct",
    )

    lora = raw["lora"]
    _keys(lora, ("rank", "alpha", "dropout", "bias", "target_modules", "freeze"), "lora")
    r = _int(lora["rank"], "lora.rank", 4, 128)
    a = _int(lora["alpha"], "lora.alpha", 1, 256)
    need(a >= r, "lora.alpha: must be >= lora.rank")
    _num(lora["dropout"], "lora.dropout", 0.0, 0.2)
    need(lora["bias"] == "none", "lora.bias: only 'none' is supported")
    tm = lora["target_modules"]
    need(
        isinstance(tm, list) and tm and len(tm) == len(set(tm)) and all(isinstance(x, str) for x in tm),
        "lora.target_modules: non-empty unique list of strings required",
    )
    bad = [x for x in tm if x not in TARGET_MODULES]
    need(not bad, f"lora.target_modules: unsupported modules {bad}")
    freeze = lora["freeze"]
    _keys(freeze, ("vision", "merger", "lm_head"), "lora.freeze")
    for k in ("vision", "merger", "lm_head"):
        _bool(freeze[k], f"lora.freeze.{k}")

    tr = raw["training"]
    _keys(
        tr,
        (
            "objective",
            "train_on",
            "loss_on_reasoning",
            "mask_prompt_tokens",
            "mask_vision_tokens",
            "max_seq_length",
            "epochs",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "optimizer",
            "adam_betas",
            "adam_epsilon",
            "lr_scheduler_type",
            "warmup_ratio",
            "weight_decay",
            "max_grad_norm",
            "gradient_checkpointing",
            "shuffle",
            "packing",
            "dataloader_num_workers",
            "seed",
            "log_every_steps",
            "save_every_epochs",
            "save_total_limit",
        ),
        "training",
    )
    need(tr["objective"] == "sft", "training.objective: expected sft")
    need(tr["train_on"] == "assistant_only", "training.train_on: expected assistant_only")
    for key in ("mask_prompt_tokens", "mask_vision_tokens", "gradient_checkpointing", "shuffle"):
        _bool(tr[key], f"training.{key}", required=True)
    _bool(
        tr["loss_on_reasoning"],
        "training.loss_on_reasoning",
        required=(True if model["chat_template"] == "qwen3_vl_thinking" else None),
    )
    _bool(tr["packing"], "training.packing", required=False)
    msl = _int(tr["max_seq_length"], "training.max_seq_length", 512, 8192)
    need(msl % 128 == 0, "training.max_seq_length: must be a multiple of 128")
    epochs = _int(tr["epochs"], "training.epochs", 1, 4)
    bsz = _int(tr["per_device_train_batch_size"], "training.per_device_train_batch_size", 1, 16)
    ga = _int(tr["gradient_accumulation_steps"], "training.gradient_accumulation_steps", 1, 64)
    need(16 <= bsz * ga <= 128, "training: effective batch size (batch * grad_accum) must be in [16, 128]")
    _num(tr["learning_rate"], "training.learning_rate", 1e-6, 5e-4)
    need(tr["optimizer"] in OPTIMIZERS, f"training.optimizer: expected one of {OPTIMIZERS}")
    ab = tr["adam_betas"]
    need(
        isinstance(ab, list) and len(ab) == 2 and all(type(x) in (int, float) and 0 < x < 1 for x in ab),
        "training.adam_betas: expected [beta1, beta2] in (0, 1)",
    )
    _num(tr["adam_epsilon"], "training.adam_epsilon", 1e-10, 1e-4)
    need(tr["lr_scheduler_type"] in SCHEDULERS, f"training.lr_scheduler_type: expected one of {SCHEDULERS}")
    _num(tr["warmup_ratio"], "training.warmup_ratio", 0.0, 0.2)
    _num(tr["weight_decay"], "training.weight_decay", 0.0, 0.2)
    _num(tr["max_grad_norm"], "training.max_grad_norm", 1e-6, 10.0)
    _int(tr["dataloader_num_workers"], "training.dataloader_num_workers", 0, 16)
    _int(tr["seed"], "training.seed", 0, 2**32 - 1)
    _int(tr["log_every_steps"], "training.log_every_steps", 1, 1000)
    _int(tr["save_every_epochs"], "training.save_every_epochs", 1, epochs)
    _int(tr["save_total_limit"], "training.save_total_limit", 1, 10)

    ev = raw["evaluation"]
    _keys(
        ev,
        (
            "every_epochs",
            "max_new_tokens",
            "greedy",
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "no_repeat_ngram_size",
            "seed",
            "parse",
            "metrics",
        ),
        "evaluation",
    )
    _int(ev["every_epochs"], "evaluation.every_epochs", 1, epochs)
    _int(ev["max_new_tokens"], "evaluation.max_new_tokens", 1, 4096)
    _bool(ev["greedy"], "evaluation.greedy")
    _num(ev["temperature"], "evaluation.temperature", 0.01, 2.0)
    _num(ev["top_p"], "evaluation.top_p", 0.01, 1.0)
    _int(ev["top_k"], "evaluation.top_k", 1, 200)
    _num(ev["repetition_penalty"], "evaluation.repetition_penalty", 0.5, 2.0)
    _int(ev["no_repeat_ngram_size"], "evaluation.no_repeat_ngram_size", 0, 64)
    _int(ev["seed"], "evaluation.seed", 0, 2**32 - 1)
    _str(ev["parse"], "evaluation.parse")
    try:
        rx = re.compile(ev["parse"])
    except re.error as exc:
        raise ValueError(f"evaluation.parse: invalid regex ({exc})")
    need(rx.groups == 1, "evaluation.parse: needs exactly one capture group")
    metrics = ev["metrics"]
    need(
        isinstance(metrics, list)
        and metrics
        and len(metrics) == len(set(metrics))
        and all(isinstance(x, str) for x in metrics)
        and set(metrics) <= set(METRICS),
        f"evaluation.metrics: subset of {METRICS} required",
    )
    return raw


def config(path):
    import yaml

    class Unique(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        out = {}
        for key, val in node.value:
            name = loader.construct_object(key)
            need(isinstance(name, str) and name not in out, f"invalid/duplicate YAML key: {name}")
            out[name] = loader.construct_object(val)
        return out

    Unique.add_constructor("tag:yaml.org,2002:map", mapping)
    path = Path(path)
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=Unique)
    if raw.get("schema") == "walllab/v1":
        from walllab.config.config_tree import resolve

        kind, cfg = resolve(path)
        need(kind == "training", "expected training config")
        return cfg
    return normalize(raw)


def resolve(path):
    return (HOME / path).resolve()


def visual_tokens(media, patch_size, merge_size, temporal_patch_size):
    w, h = media["size"]
    need(type(w) is int and type(h) is int and w > 0 and h > 0, "invalid media size")
    need(w % patch_size == 0 and h % patch_size == 0, "media size is not patch aligned")
    gw, gh = w // patch_size, h // patch_size
    need(gw % merge_size == 0 and gh % merge_size == 0, "media grid is not merge aligned")
    if media["kind"] == "image":
        gt = 1
    else:
        n = len(media["indices"])
        need(n > 0 and n % temporal_patch_size == 0, "video frame count is not temporal-patch aligned")
        gt = n // temporal_patch_size
    return int(gt * (gh // merge_size) * (gw // merge_size))


def estimate_record_tokens(record, tokenizer, patch_size, merge_size, temporal_patch_size):
    content = []
    for label, media in zip(record["labels"], record["media"]):
        if label:
            content.append({"type": "text", "text": label})
        content.append({"type": media["kind"]})
    content.append({"type": "text", "text": record["separator"] + record["prompt"]})
    msgs = [
        {"role": "user", "content": content},
        {
            "role": "assistant",
            "reasoning_content": record["messages"][1]["reasoning_content"],
            "content": record["messages"][1]["content"],
        },
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    extra = sum(visual_tokens(m, patch_size, merge_size, temporal_patch_size) - 1 for m in record["media"])
    return len(ids) + extra


def _verify_dataset(cfg):
    ds = cfg["dataset"]
    paths = {}
    for key in ("pilot", "manifest", "audit"):
        p = resolve(ds[key])
        need(p.is_file(), f"dataset.{key}: missing file {ds[key]}")
        paths[key] = p
    for key, pin_key in (
        ("pilot", "pilot_sha256"),
        ("manifest", "manifest_sha256"),
        ("audit", "audit_sha256"),
    ):
        got = file_sha(paths[key])
        need(got == ds[pin_key], f"dataset.{key}_sha256: frozen digest mismatch (got {got})")
    audit = read(paths["audit"])
    need(
        audit.get("passed") is True and not audit.get("failures"), "dataset.audit: audit report did not pass"
    )
    need(audit.get("pilot_sha256") == ds["pilot_sha256"], "dataset.audit: pilot digest mismatch")
    need(audit.get("manifest_sha256") == ds["manifest_sha256"], "dataset.audit: manifest digest mismatch")
    manifest = read(paths["manifest"])
    subset_root = Path(manifest["subset_root"]).resolve()
    need(subset_root.is_dir(), f"manifest.subset_root missing: {subset_root}")
    by_trial = {e["trial_id"]: e for e in manifest["trials"]}
    records = [
        json.loads(line) for line in paths["pilot"].read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    need(len(records) == ds["expect_train"] + ds["expect_eval"], "dataset: record count mismatch")
    split_counts = {"train": 0, "dev": 0}
    groups = {}
    token_records = []
    ids = set()
    for r in records:
        need(isinstance(r, dict) and r.get("id") not in ids, "dataset: duplicate/invalid record id")
        ids.add(r["id"])
        split = r["split"]
        need(split in (ds["train_split"], ds["eval_split"]), f"dataset: unexpected split {split}")
        split_counts["train" if split == ds["train_split"] else "dev"] += 1
        groups[r["group"]] = groups.get(r["group"], 0) + 1
        need(len(r["media"]) == len(r["labels"]), "dataset: labels/media mismatch")
        for m in r["media"]:
            if m.get("source") == PHYSICAL["simulation_source"]:
                e = by_trial.get(m["trial_id"])
                base = paths["manifest"].parent.resolve()
                path = (base / m["video_rel"]).resolve()
                need(
                    r.get("schema") == PHYSICAL["direct_schema"]
                    and r["group"] == PHYSICAL["simulation_group"]
                    and split == ds["train_split"]
                    and e
                    and e["split"] == split
                    and e["pool"] == PHYSICAL["simulation_source"]
                    and e["video_rel"] == m["video_rel"]
                    and path.parent == base / SETTINGS["curriculum"]["media"]
                    and path == Path(m["video_abs"]).resolve()
                    and path.is_file()
                    and e["sha"] == m["rgb_sha256"]
                    and e["schedule"] == m["indices"],
                    "invalid simulated training clip",
                )
                continue
            need(
                m["video_rel"].startswith(SETTINGS["training"]["media_root"]),
                f"dataset: media outside train pool: {m['video_rel']}",
            )
            need(
                SETTINGS["training"]["excluded_root"] not in str(m.get("video_abs", "")),
                "dataset: testdata reference in pilot",
            )
            p = (subset_root / m["video_rel"]).resolve()
            need(p.is_file(), f"dataset: missing media {m['video_rel']}")
            need(Path(m["video_abs"]).resolve() == p, "dataset: video_abs/video_rel mismatch")
            e = by_trial.get(m["trial_id"])
            need(
                e is not None and e["pool"] == "train" and e["eligible"],
                "dataset: media trial not eligible train",
            )
            need(e["split"] == split, "dataset: media trial split mismatch")
            inds = m["indices"]
            need(
                inds and inds == sorted(set(inds)) and min(inds) >= 0 and max(inds) < e["nframes"],
                "dataset: invalid media frame indices",
            )
        token_records.append(r)
    need(
        split_counts["train"] == ds["expect_train"],
        f"dataset: train count {split_counts['train']} != {ds['expect_train']}",
    )
    need(
        split_counts["dev"] == ds["expect_eval"],
        f"dataset: eval count {split_counts['dev']} != {ds['expect_eval']}",
    )
    return dict(
        paths=paths,
        manifest=manifest,
        audit=audit,
        subset_root=subset_root,
        records=token_records,
        split_counts=split_counts,
        groups=groups,
    )


def preflight(cfg, check_tokens=True, check_model_hashes=True):
    cfg = normalize(cfg) if "schema" in cfg else cfg
    ds_info = _verify_dataset(cfg)
    model_path = resolve(cfg["model"]["path"])
    need(model_path.is_dir(), f"model.path: missing directory {cfg['model']['path']}")
    need((model_path / "config.json").is_file(), "model.path: missing config.json")
    need(
        (model_path / "chat_template.json").is_file() or (model_path / "tokenizer_config.json").is_file(),
        "model.path: missing chat template files",
    )
    model_receipt = None
    if check_model_hashes:
        from walllab.inference.backend import model_receipt as build_receipt

        model_receipt = build_receipt(model_path)
    token_report = dict(checked=False)
    processor_info = None
    if check_tokens:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=cfg["model"]["local_files_only"]
        )
        tok = proc.tokenizer
        need(bool(getattr(tok, "chat_template", None)), "tokenizer: missing chat_template")
        ip = proc.image_processor
        patch, merge, temp = int(ip.patch_size), int(ip.merge_size), int(ip.temporal_patch_size)
        ests = [estimate_record_tokens(r, tok, patch, merge, temp) for r in ds_info["records"]]
        import numpy as np

        arr = np.asarray(ests, dtype=float)
        msl = cfg["training"]["max_seq_length"]
        need(int(arr.max()) <= msl, f"training.max_seq_length {msl} below estimated max {int(arr.max())}")
        token_report = dict(
            checked=True,
            method="tokenizer chat template + Qwen3-VL visual tokens (temporal_patch_size=%d, patch_size=%d, merge_size=%d)"
            % (temp, patch, merge),
            estimated_min=int(arr.min()),
            estimated_median=float(np.median(arr)),
            estimated_p95=float(np.percentile(arr, 95)),
            estimated_max=int(arr.max()),
            max_seq_length=msl,
            headroom=int(msl - arr.max()),
            records=len(ests),
        )
        processor_info = dict(patch_size=patch, merge_size=merge, temporal_patch_size=temp)
    tr = cfg["training"]
    receipt = dict(
        schema="wall_lora_train_preflight_v1",
        generated_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        run_id=cfg["run_id"],
        config_sha256=digest(cfg),
        dataset=dict(
            pilot=str(ds_info["paths"]["pilot"]),
            pilot_sha256=cfg["dataset"]["pilot_sha256"],
            manifest=str(ds_info["paths"]["manifest"]),
            manifest_sha256=cfg["dataset"]["manifest_sha256"],
            audit=str(ds_info["paths"]["audit"]),
            audit_sha256=cfg["dataset"]["audit_sha256"],
            subset_root=str(ds_info["subset_root"]),
            split_counts=ds_info["split_counts"],
            groups=dict(sorted(ds_info["groups"].items())),
            records=len(ds_info["records"]),
        ),
        model=dict(
            path=str(model_path),
            chat_template=cfg["model"]["chat_template"],
            receipt_digest=digest(model_receipt) if model_receipt is not None else None,
            file_sha256=model_receipt["file_sha256"] if model_receipt is not None else None,
            model_hashes_checked=bool(check_model_hashes),
        ),
        lora=dict(
            rank=cfg["lora"]["rank"],
            alpha=cfg["lora"]["alpha"],
            target_modules=cfg["lora"]["target_modules"],
            trainable_llm_modules=len(cfg["lora"]["target_modules"]),
            target_mlp=any(x in cfg["lora"]["target_modules"] for x in ("gate_proj", "up_proj", "down_proj")),
            freeze=cfg["lora"]["freeze"],
        ),
        training=dict(
            epochs=tr["epochs"],
            per_device_train_batch_size=tr["per_device_train_batch_size"],
            gradient_accumulation_steps=tr["gradient_accumulation_steps"],
            effective_batch_size=tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"],
            learning_rate=tr["learning_rate"],
            optimizer=tr["optimizer"],
            max_seq_length=tr["max_seq_length"],
            packing=tr["packing"],
            seed=tr["seed"],
        ),
        evaluation=dict(
            split=cfg["dataset"]["eval_split"],
            every_epochs=cfg["evaluation"]["every_epochs"],
            max_new_tokens=cfg["evaluation"]["max_new_tokens"],
            parse=cfg["evaluation"]["parse"],
            metrics=cfg["evaluation"]["metrics"],
        ),
        token_budget=token_report,
        processor=processor_info,
    )
    return receipt


def preflight_cli(config_path, out=None, check_tokens=True, check_model_hashes=True):
    cfg = config(config_path)
    receipt = preflight(cfg, check_tokens=check_tokens, check_model_hashes=check_model_hashes)
    run_dir = (Path(out).resolve() if out else DEFAULT_OUT_ROOT) / cfg["run_id"]
    resolved_path = run_dir / "config.resolved.json"
    if resolved_path.exists():
        need(read(resolved_path) == cfg, "use a fresh run id or --out: resolved config differs")
    run_dir.mkdir(parents=True, exist_ok=True)
    write(resolved_path, cfg)
    write(run_dir / "train_preflight.json", receipt)
    summary = dict(
        run_id=cfg["run_id"],
        run_dir=str(run_dir),
        config_sha256=receipt["config_sha256"],
        dataset=receipt["dataset"]["split_counts"],
        groups=receipt["dataset"]["groups"],
        token_budget=receipt["token_budget"],
        lora=receipt["lora"],
        effective_batch_size=receipt["training"]["effective_batch_size"],
        preflight=str(run_dir / "train_preflight.json"),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


WORD = re.compile(r"[a-z0-9]+")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def loop_flag(text):
    words = WORD.findall((text or "").lower())

    def ng(n):
        if len(words) < n:
            return 0
        grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        return collections.Counter(grams).most_common(1)[0][1]

    lines = [ln.strip().lower() for ln in (text or "").splitlines() if ln.strip()]
    max_line = collections.Counter(lines).most_common(1)[0][1] if lines else 0
    return bool(ng(12) >= 3 or ng(8) >= 5 or max_line >= 4)


def parse_eval_answer(text, pattern, allowed):
    tail = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    matches = re.findall(pattern, tail)
    if not matches:
        matches = re.findall(pattern, text)
    if not matches:
        return None
    token = str(matches[-1]).strip().upper()
    return token if token in {a.upper() for a in allowed} else None


def compute_metrics(rows, metric_names):
    total = len(rows)
    need(total > 0, "no evaluation rows")
    parsed = [r for r in rows if r["answer"] is not None]
    correct = sum(r["answer"] == r["gold"] for r in parsed)
    groups = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        g = groups[(r["task"], r["gold"])]
        g[0] += 1
        g[1] += int(r["answer"] == r["gold"])
    values = dict(
        parse_rate=len(parsed) / total,
        accuracy=correct / total,
        balanced_accuracy=float(np.mean([c / n for n, c in groups.values()])),
        loop_rate=sum(bool(r["loop_flag"]) for r in rows) / total,
        mean_new_tokens=float(np.mean([r["new_tokens"] for r in rows])),
    )
    return {k: values[k] for k in metric_names}


def lr_factor(step, total_steps, warmup_steps):
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(total_steps - warmup_steps)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _move_inputs(inputs, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def _enable_grad_checkpointing(model, cfg):
    if cfg["training"]["gradient_checkpointing"]:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


@torch.inference_mode()
def evaluate(model, processor, records, cfg, run_dir, epoch, max_samples=None):
    ev = cfg["evaluation"]
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else pad_id
    device = torch.device("cuda:0")
    was_use_cache = getattr(model.config, "use_cache", False)
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    subset = records[:max_samples] if max_samples else records
    out_rows = []
    t0 = time.time()
    for i, rec in enumerate(subset):
        rgb_items = [render_media(m) for m in rec["media"]]
        mm_kw = processor_media_kwargs(rec["media"], rgb_items)
        prompt = processor.apply_chat_template(
            [rec["messages"][0]], tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt], do_resize=False, return_tensors="pt", **mm_kw)
        inputs = _move_inputs(inputs, device)
        prompt_len = int(inputs["input_ids"].shape[1])
        torch.manual_seed(int(ev["seed"]))
        kwargs = dict(
            max_new_tokens=int(ev["max_new_tokens"]),
            do_sample=not bool(ev["greedy"]),
            repetition_penalty=float(ev["repetition_penalty"]),
            no_repeat_ngram_size=int(ev["no_repeat_ngram_size"]),
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        if not ev["greedy"]:
            kwargs.update(
                temperature=float(ev["temperature"]), top_p=float(ev["top_p"]), top_k=int(ev["top_k"])
            )
        generated = model.generate(**inputs, **kwargs)
        new_ids = generated[0, prompt_len:]
        nz = (new_ids != pad_id).nonzero(as_tuple=False)
        actual = int(nz[-1].item()) + 1 if len(nz) else 0
        text = tok.decode(new_ids[:actual], skip_special_tokens=False).split("<|im_end|>")[0].strip()
        answer = parse_eval_answer(text, ev["parse"], rec["allowed_tokens"])
        row = dict(
            id=rec["id"],
            split=rec["split"],
            task=rec["task"],
            group=rec["group"],
            allowed_tokens=rec["allowed_tokens"],
            gold=rec["answer_token"],
            answer=answer,
            status=("parsed" if answer is not None else "unparsed"),
            new_tokens=actual,
            loop_flag=loop_flag(text),
            text=text,
        )
        out_rows.append(row)
        if (i + 1) % 20 == 0 or i + 1 == len(subset):
            print(now(), f"eval epoch {epoch}: {i + 1}/{len(subset)}", flush=True)
    metrics = compute_metrics(out_rows, ev["metrics"])
    pred_path = run_dir / f"eval_epoch{epoch}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_task = {}
    for task in sorted({r["task"] for r in out_rows}):
        sub = [r for r in out_rows if r["task"] == task]
        parsed = [r for r in sub if r["answer"] is not None]
        per_task[task] = dict(
            n=len(sub), parsed=len(parsed), accuracy=sum(r["answer"] == r["gold"] for r in parsed) / len(sub)
        )
    summary = dict(
        epoch=epoch,
        split=cfg["dataset"]["eval_split"],
        records=len(out_rows),
        metrics=metrics,
        per_task=per_task,
        elapsed_sec=round(time.time() - t0, 2),
        predictions=str(pred_path),
        generated_utc=now(),
    )
    write(run_dir / f"eval_epoch{epoch}.json", summary)
    model.config.use_cache = was_use_cache
    _enable_grad_checkpointing(model, cfg)
    model.train()
    print(now(), "eval done", json.dumps(metrics), flush=True)
    return summary


def _save_adapter(model, run_dir, epoch, global_step, cfg, limit):
    root = run_dir / "checkpoints"
    ckpt = root / f"epoch_{epoch}"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt), safe_serialization=True)
    write(
        ckpt / "training_state.json",
        dict(epoch=epoch, global_step=global_step, config_sha256=digest(cfg), saved_utc=now()),
    )
    dirs = sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name.startswith("epoch_")],
        key=lambda p: int(p.name.split("_")[1]),
    )
    for p in dirs[: -int(limit)]:
        import shutil

        shutil.rmtree(p)
    return str(ckpt)


def train(cfg, out=None, max_steps=None, eval_max_samples=None, num_workers=None, smoke=False):
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    need(torch.cuda.is_available(), "CUDA is not available")
    need(torch.cuda.device_count() == 1, "CUDA_VISIBLE_DEVICES must expose exactly one GPU")
    free, total = torch.cuda.mem_get_info()
    need(
        free > cfg["model"]["min_free_gib"] * 1024**3,
        f"free GPU memory below min_free_gib={cfg['model']['min_free_gib']}",
    )
    run_dir = Path(out).resolve() if out else Path(DEFAULT_OUT_ROOT) / cfg["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = digest(cfg)
    if (run_dir / "config.resolved.json").exists():
        need(
            read(run_dir / "config.resolved.json") == cfg,
            "use a fresh run id or --out: resolved config differs",
        )
    else:
        write(run_dir / "config.resolved.json", cfg)
    pre_path = run_dir / "train_preflight.json"
    if pre_path.exists():
        pre = read(pre_path)
        need(pre.get("config_sha256") == cfg_hash, "preflight config_sha256 mismatch")
    else:
        pre = preflight(cfg, check_tokens=False, check_model_hashes=False)
        write(pre_path, pre)
    dry_path = run_dir / "dataloader_dry_run.json"
    if dry_path.exists():
        dry = read(dry_path)
        need(
            dry.get("passed") is True and dry.get("config_sha256") == cfg_hash,
            "dataloader dry-run receipt mismatch",
        )
    need(
        not (run_dir / "train_summary.json").exists() or smoke or max_steps,
        "training already completed in this run directory",
    )

    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    model_path = str(resolve(cfg["model"]["path"]))
    write(
        run_dir / "train_progress.json",
        dict(
            status="loading_model",
            started_utc=now(),
            run_id=cfg["run_id"],
            device=torch.cuda.get_device_name(0),
            gpu_free_mib=round(free / 2**20),
        ),
    )
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=cfg["model"]["local_files_only"])
    base = AutoModelForImageTextToText.from_pretrained(
        model_path,
        local_files_only=cfg["model"]["local_files_only"],
        dtype=torch.bfloat16,
        attn_implementation=cfg["model"]["attention"],
        device_map={"": "cuda:0"},
    )
    lc = cfg["lora"]
    m2s = ["merger"] if not lc["freeze"]["merger"] else None
    lcfg = LoraConfig(
        r=int(lc["rank"]),
        lora_alpha=int(lc["alpha"]),
        lora_dropout=float(lc["dropout"]),
        bias=lc["bias"],
        target_modules=list(lc["target_modules"]),
        modules_to_save=m2s,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    for name, p in model.named_parameters():
        is_merger = "merger" in name
        if (
            (lc["freeze"]["vision"] and "visual" in name and not is_merger)
            or (lc["freeze"]["merger"] and is_merger)
            or (lc["freeze"]["lm_head"] and "lm_head" in name)
        ):
            p.requires_grad_(False)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    need(
        trainable
        and all(
            ("lora_" in n and "language_model" in n) or (not lc["freeze"]["merger"] and "merger" in n)
            for n, _ in trainable
        ),
        f"unexpected trainable parameters: {[n for n, _ in trainable][:5]}",
    )
    trainable_params = sum(p.numel() for _, p in trainable)
    _enable_grad_checkpointing(model, cfg)
    model.config.use_cache = False
    workers = int(cfg["training"]["dataloader_num_workers"] if num_workers is None else num_workers)
    train_loader, _ = build_dataloaders(
        cfg,
        proc,
        batch_size=int(cfg["training"]["per_device_train_batch_size"]),
        num_workers=workers,
        keep_meta=False,
    )
    eval_records = make_sft_dataset(cfg, proc, role="eval").records
    tr = cfg["training"]
    ga = int(tr["gradient_accumulation_steps"])
    steps_per_epoch = int(math.ceil(len(train_loader) / ga))
    total_steps = steps_per_epoch * int(tr["epochs"])
    opt = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=float(tr["learning_rate"]),
        betas=tuple(float(x) for x in tr["adam_betas"]),
        eps=float(tr["adam_epsilon"]),
        weight_decay=float(tr["weight_decay"]),
    )
    warmup_steps = int(math.ceil(total_steps * float(tr["warmup_ratio"])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: lr_factor(s, total_steps, warmup_steps)
    )
    write(
        run_dir / "train_progress.json",
        dict(
            status="training",
            started_utc=now(),
            run_id=cfg["run_id"],
            device=torch.cuda.get_device_name(0),
            trainable_params=trainable_params,
            total_steps=total_steps,
            epochs=tr["epochs"],
            epoch=0,
            global_step=0,
        ),
    )
    log_path = run_dir / ("smoke_train_log.jsonl" if (smoke or max_steps) else "train_log.jsonl")
    log_path.write_text("", encoding="utf-8")
    epoch_summaries, eval_summaries, checkpoints = [], [], []
    t_start = time.time()
    global_step = 0
    reached_limit = False
    for epoch in range(1, int(tr["epochs"]) + 1):
        model.train()
        opt.zero_grad()
        pending = 0
        ep_loss, ep_n, ep_t0 = 0.0, 0, time.time()
        for b_idx, batch in enumerate(train_loader):
            batch = _move_inputs(batch, device)
            out = model(**batch, use_cache=False)
            loss = out.loss
            need(
                bool(torch.isfinite(loss).detach().item()), f"non-finite loss at epoch {epoch} batch {b_idx}"
            )
            (loss / ga).backward()
            pending += 1
            ep_loss += float(loss.detach().float().item())
            ep_n += 1
            last = b_idx + 1 == len(train_loader)
            if pending == ga or last:
                grad_norm = float(
                    nn_utils.clip_grad_norm_([p for _, p in trainable], float(tr["max_grad_norm"]))
                    .detach()
                    .item()
                )
                opt.step()
                scheduler.step()
                opt.zero_grad()
                global_step += 1
                lr_now = float(scheduler.get_last_lr()[0])
                row = dict(
                    utc=now(),
                    epoch=epoch,
                    epoch_batch=b_idx + 1,
                    epoch_batches=len(train_loader),
                    global_step=global_step,
                    total_steps=total_steps,
                    loss=round(loss.detach().float().item(), 6),
                    loss_avg=round(ep_loss / max(1, ep_n), 6),
                    grad_norm=round(grad_norm, 6),
                    lr=lr_now,
                    elapsed_sec=round(time.time() - t_start, 2),
                    epoch_elapsed_sec=round(time.time() - ep_t0, 2),
                    pending_batches=pending,
                )
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if global_step % int(tr["log_every_steps"]) == 0 or global_step == 1 or last:
                    print(
                        now(),
                        "step",
                        global_step,
                        "/",
                        total_steps,
                        "epoch",
                        epoch,
                        "loss",
                        row["loss_avg"],
                        "lr",
                        round(lr_now, 8),
                        "grad_norm",
                        row["grad_norm"],
                        flush=True,
                    )
                write(
                    run_dir / "train_progress.json",
                    dict(
                        status="training",
                        started_utc=now(),
                        run_id=cfg["run_id"],
                        device=torch.cuda.get_device_name(0),
                        trainable_params=trainable_params,
                        total_steps=total_steps,
                        epochs=tr["epochs"],
                        epoch=epoch,
                        global_step=global_step,
                        last_loss=row["loss_avg"],
                        lr=lr_now,
                        elapsed_sec=row["elapsed_sec"],
                        peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        log=str(log_path),
                    ),
                )
                pending = 0
                if max_steps and global_step >= int(max_steps):
                    reached_limit = True
                    break
        epoch_summaries.append(
            dict(
                epoch=epoch,
                global_step=global_step,
                batches=ep_n,
                loss_avg=round(ep_loss / max(1, ep_n), 6),
                elapsed_sec=round(time.time() - ep_t0, 2),
            )
        )
        if epoch % int(tr["save_every_epochs"]) == 0 and not smoke and not reached_limit:
            ckpt = _save_adapter(model, run_dir, epoch, global_step, cfg, tr["save_total_limit"])
            checkpoints.append(ckpt)
            print(now(), "saved adapter", ckpt, flush=True)
        if epoch % int(cfg["evaluation"]["every_epochs"]) == 0:
            ev = evaluate(model, proc, eval_records, cfg, run_dir, epoch, max_samples=eval_max_samples)
            eval_summaries.append(ev)
        if reached_limit:
            break
    elapsed = round(time.time() - t_start, 2)
    summary = dict(
        schema="wall_lora_train_summary_v1",
        run_id=cfg["run_id"],
        status=("smoke" if (smoke or max_steps) else "complete"),
        generated_utc=now(),
        config_sha256=cfg_hash,
        dataset=dict(
            pilot_sha256=cfg["dataset"]["pilot_sha256"],
            manifest_sha256=cfg["dataset"]["manifest_sha256"],
            audit_sha256=cfg["dataset"]["audit_sha256"],
            train=cfg["dataset"]["expect_train"],
            eval=cfg["dataset"]["expect_eval"],
        ),
        model=dict(
            path=cfg["model"]["path"],
            chat_template=cfg["model"]["chat_template"],
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
        ),
        lora=dict(
            rank=lc["rank"],
            alpha=lc["alpha"],
            target_modules=lc["target_modules"],
            freeze=lc["freeze"],
            trainable_params=trainable_params,
        ),
        training=dict(
            epochs=tr["epochs"],
            global_step=global_step,
            total_steps=total_steps,
            effective_batch_size=int(tr["per_device_train_batch_size"]) * ga,
            learning_rate=tr["learning_rate"],
            max_seq_length=tr["max_seq_length"],
            elapsed_sec=elapsed,
            epoch_summaries=epoch_summaries,
            peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            device=torch.cuda.get_device_name(0),
            log=str(log_path),
        ),
        evaluations=eval_summaries,
        checkpoints=checkpoints,
    )
    write(run_dir / ("smoke_train_summary.json" if (smoke or max_steps) else "train_summary.json"), summary)
    write(
        run_dir / "train_progress.json",
        dict(
            status=summary["status"],
            updated_utc=now(),
            run_id=cfg["run_id"],
            global_step=global_step,
            total_steps=total_steps,
            elapsed_sec=elapsed,
            peak_gpu_mib=summary["training"]["peak_gpu_mib"],
        ),
    )
    print(now(), "training finished", summary["status"], "steps", global_step, "elapsed", elapsed, flush=True)
    del model, base
    torch.cuda.empty_cache()
    return summary


def _stratified_indices(records, n):
    if not n or n >= len(records):
        return list(range(len(records)))
    step = len(records) / n
    return sorted({int((i + 0.5) * step) for i in range(n)})[:n]


def _scan_loader(loader, max_seq_length, image_token_id, video_token_id):
    t0 = time.time()
    seq_lens, target_lens = [], []
    n_records, n_batches, padded_slots, vision_tokens = 0, 0, 0, 0
    task_counts, group_counts, kinds = {}, {}, {}
    ids_seen = set()
    first_batch_ids = None
    for batch in loader:
        meta = batch.pop("_meta")
        ids, lab, att = batch["input_ids"], batch["labels"], batch["attention_mask"]
        need(
            ids.shape == lab.shape == att.shape and ids.dtype == lab.dtype == torch.long,
            "collated input_ids/labels/attention_mask shapes or dtypes differ",
        )
        need(int(lab[att == 0].ne(-100).sum().item()) == 0, "non -100 labels at padded positions")
        need(int((lab >= 0).sum().item()) > 0, "batch has no supervised tokens")
        if first_batch_ids is None:
            first_batch_ids = [m["id"] for m in meta]
        n_records += ids.shape[0]
        n_batches += 1
        seq_lens.extend(int(x) for x in att.sum(dim=1).tolist())
        target_lens.extend(int(x) for x in (lab != -100).sum(dim=1).tolist())
        padded_slots += int((att == 0).sum().item())
        vision_tokens += int(((ids == image_token_id) | (ids == video_token_id)).sum().item())
        for m in meta:
            ids_seen.add(m["id"])
            task_counts[m["task"]] = task_counts.get(m["task"], 0) + 1
            group_counts[m["group"]] = group_counts.get(m["group"], 0) + 1
            kinds[m["media_kind"]] = kinds.get(m["media_kind"], 0) + 1
    elapsed = time.time() - t0
    arr = np.asarray(seq_lens, dtype=float)
    tarr = np.asarray(target_lens, dtype=float)
    total_tokens = int(arr.sum())
    return dict(
        records=n_records,
        batches=n_batches,
        unique_ids=len(ids_seen),
        elapsed_sec=round(elapsed, 3),
        records_per_sec=round(n_records / max(elapsed, 1e-9), 2),
        seq_tokens=dict(
            min=int(arr.min()),
            median=float(np.median(arr)),
            p95=float(np.percentile(arr, 95)),
            max=int(arr.max()),
            mean=round(float(arr.mean()), 1),
        ),
        target_tokens=dict(min=int(tarr.min()), median=float(np.median(tarr)), max=int(tarr.max())),
        max_seq_length=max_seq_length,
        headroom=int(max_seq_length - int(arr.max())),
        padded_token_fraction=round(padded_slots / max(total_tokens + padded_slots, 1), 4),
        vision_tokens_total=int(vision_tokens),
        task_counts=dict(sorted(task_counts.items())),
        group_counts=dict(sorted(group_counts.items())),
        records_by_media_kind=kinds,
        max_seq_length_ok=bool(int(arr.max()) <= max_seq_length),
        first_batch_ids=first_batch_ids,
    )


def _make_preview(records, out_path):
    preview = SETTINGS["training"]["preview"]

    def matches(row, criteria):
        for key, value in criteria.items():
            source = row["media"][0] if key == "reverse" and row["media"] else row
            if source.get(key) != value:
                return False
        return True

    specs = [
        (label, lambda row, criteria=criteria: matches(row, criteria))
        for label, criteria in preview["samples"].items()
    ]
    if not any(pred(r) for _, pred in specs for r in records):
        specs = [
            (task, lambda r, task=task: r["task"] == task) for task in sorted({r["task"] for r in records})
        ]
    rows = []
    for label, pred in specs:
        r = next((r for r in records if pred(r)), None)
        if r is None:
            continue
        rgbs = [render_media(m) for m in r["media"]]
        if not rgbs:
            continue
        if len(rgbs) == 1:
            g = rgbs[0]
            tiles = [g[0], g[len(g) // 2], g[-1]]
        else:
            g0, g1 = rgbs[0], rgbs[1]
            end = PHYSICAL["cuts"][0] - 1
            tiles = (
                [g0[end], g1[end], g1[-1]]
                if r["task"].startswith(tuple(preview["compare_prefixes"]))
                else [g0[0], g0[-1], g1[-1]]
            )
        h, w = PHYSICAL["size"]
        top = preview["header"]
        canvas = np.full((h + top + preview["footer"], len(tiles) * w, 3), preview["gray"], np.uint8)
        for j, t in enumerate(tiles):
            bgr = cv2.cvtColor(np.ascontiguousarray(t), cv2.COLOR_RGB2BGR)
            canvas[top : top + h, j * w : (j + 1) * w] = cv2.resize(bgr, (w, h))
        header = f"{label} -> {r['answer_token']} ({r['split']}, id={r['id'].split('/')[-1]})"
        cv2.putText(canvas, header, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        rows.append(canvas)
    need(rows, "preview found no matching records")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), np.vstack(rows))
    need(ok, f"failed to write preview image {out_path}")
    return str(out_path)


def run_model_smoke(cfg, train_loader):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    need(
        torch.cuda.device_count() == 1, "smoke model requires CUDA_VISIBLE_DEVICES with exactly one idle GPU"
    )
    need(torch.cuda.is_available(), "CUDA is not available")
    free, _ = torch.cuda.mem_get_info()
    min_free = cfg["model"]["min_free_gib"]
    need(free > min_free * 1024**3, f"free GPU memory below min_free_gib={min_free}")
    model_path = str(resolve(cfg["model"]["path"]))
    base = AutoModelForImageTextToText.from_pretrained(
        model_path,
        local_files_only=cfg["model"]["local_files_only"],
        dtype=torch.bfloat16,
        attn_implementation=cfg["model"]["attention"],
        device_map={"": "cuda:0"},
    )
    lc = cfg["lora"]
    m2s = ["merger"] if not lc["freeze"]["merger"] else None
    lcfg = LoraConfig(
        r=lc["rank"],
        lora_alpha=lc["alpha"],
        lora_dropout=lc["dropout"],
        bias=lc["bias"],
        target_modules=list(lc["target_modules"]),
        modules_to_save=m2s,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    for n, p in model.named_parameters():
        is_merger = "merger" in n
        if (
            (lc["freeze"]["vision"] and "visual" in n and not is_merger)
            or (lc["freeze"]["merger"] and is_merger)
            or (lc["freeze"]["lm_head"] and "lm_head" in n)
        ):
            p.requires_grad_(False)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    need(
        trainable
        and all(
            ("lora_" in n and "language_model" in n) or (not lc["freeze"]["merger"] and "merger" in n)
            for n, _ in trainable
        ),
        f"unexpected trainable parameters: {[n for n, _ in trainable][:5]}",
    )
    if cfg["training"]["gradient_checkpointing"]:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    batch = next(iter(train_loader))
    batch.pop("_meta", None)
    batch = {k: v.to("cuda:0") for k, v in batch.items()}
    seq_shape = list(batch["input_ids"].shape)
    out = model(**batch, use_cache=False)
    loss = out.loss
    loss.backward()
    lora_grads = [p.grad for _, p in trainable if p.grad is not None]
    grad_finite = all(bool(torch.isfinite(g).all().item()) for g in lora_grads)
    grad_nonzero = sum(int(bool((g != 0).any().item())) for g in lora_grads)
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    step_s = time.time() - t0
    result = dict(
        performed=True,
        loss=round(float(loss.detach().float().item()), 6),
        loss_finite=bool(torch.isfinite(loss).item()),
        trainable_params=sum(p.numel() for _, p in trainable),
        trainable_tensors=len(trainable),
        lora_grad_tensors_nonzero=grad_nonzero,
        lora_grads_finite=grad_finite,
        microbatch_input_shape=seq_shape,
        peak_gpu_mib=round(peak_mib, 1),
        step_sec=round(step_s, 3),
        device=torch.cuda.get_device_name(0),
        saved_checkpoint=False,
    )
    need(result["loss_finite"] and grad_finite and grad_nonzero > 0, f"model smoke failed checks: {result}")
    del model, base
    torch.cuda.empty_cache()
    return result


def dry_run(
    config_path,
    out=None,
    max_samples=SETTINGS["training"]["max_samples"],
    num_workers=None,
    batch_size=None,
    smoke_model=False,
):
    from transformers import AutoProcessor

    cfg = config(config_path)
    preflight_receipt = preflight(cfg, check_tokens=False, check_model_hashes=False)
    model_path = resolve(cfg["model"]["path"])
    proc = AutoProcessor.from_pretrained(str(model_path), local_files_only=cfg["model"]["local_files_only"])
    tr = cfg["training"]
    bsz = int(batch_size or tr["per_device_train_batch_size"])
    workers = int(tr["dataloader_num_workers"] if num_workers is None else num_workers)
    run_dir = (Path(out).resolve() if out else DEFAULT_OUT_ROOT) / cfg["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)

    pad_id = (
        proc.tokenizer.pad_token_id
        if proc.tokenizer.pad_token_id is not None
        else proc.tokenizer.eos_token_id
    )
    coll = SFTCollator(pad_id, keep_meta=True)
    common = dict(
        batch_size=bsz,
        num_workers=workers,
        collate_fn=coll,
        pin_memory=bool(torch.cuda.is_available()),
        persistent_workers=False,
    )
    if max_samples:
        src = make_sft_dataset(cfg, proc, role="train")
        idxs = _stratified_indices(src.records, max_samples)
        sub = SFTDataset(
            [src.records[i] for i in idxs],
            proc,
            max_seq_length=tr["max_seq_length"],
            chat_template=src.chat_template,
        )
        tgen = torch.Generator().manual_seed(tr["seed"])
        train_loader = DataLoader(sub, shuffle=True, generator=tgen, **common)
        train_summary = _scan_loader(
            train_loader, tr["max_seq_length"], proc.image_token_id, proc.video_token_id
        )
        eval_summary = dict(skipped="--max-samples set; dev not separately scanned")
        next_ids = [m["id"] for m in next(iter(train_loader))["_meta"]]
        shuffle_ok = next_ids != train_summary["first_batch_ids"]
        preview = _make_preview(sub.records, run_dir / "dataloader_preview.jpg")
        smoke_loader = train_loader
    else:
        train_loader, eval_loader = build_dataloaders(
            cfg, proc, batch_size=bsz, num_workers=workers, keep_meta=True
        )
        train_summary = _scan_loader(
            train_loader, tr["max_seq_length"], proc.image_token_id, proc.video_token_id
        )
        eval_summary = _scan_loader(
            eval_loader, tr["max_seq_length"], proc.image_token_id, proc.video_token_id
        )
        next_ids = [m["id"] for m in next(iter(train_loader))["_meta"]]
        shuffle_ok = next_ids != train_summary["first_batch_ids"]
        preview = _make_preview(train_loader.dataset.records, run_dir / "dataloader_preview.jpg")
        smoke_loader = train_loader
        need(
            train_summary["unique_ids"] == cfg["dataset"]["expect_train"],
            "train loader did not visit every train record exactly once",
        )
        need(
            eval_summary["unique_ids"] == cfg["dataset"]["expect_eval"],
            "eval loader did not visit every eval record exactly once",
        )
    for s in (train_summary, eval_summary):
        if isinstance(s, dict):
            s.pop("first_batch_ids", None)
    need(
        train_summary["max_seq_length_ok"]
        and (max_samples or eval_summary["max_seq_length_ok"])
        and shuffle_ok,
        "dry-run sequence length or shuffle check failed",
    )

    model_smoke = run_model_smoke(cfg, smoke_loader) if smoke_model else dict(performed=False)
    receipt = dict(
        schema="wall_sft_dataloader_dry_run_v1",
        generated_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        run_id=cfg["run_id"],
        config_sha256=digest(cfg),
        pilot_sha256=cfg["dataset"]["pilot_sha256"],
        dataset_preflight_split_counts=preflight_receipt["dataset"]["split_counts"],
        batch_size=bsz,
        num_workers=workers,
        rendering=dict(
            interpolation=DEFAULT_INTERPOLATION,
            size=[256, 256],
            video_fps=VIDEO_FPS,
            order="decode -> optional highlight -> hide_slots(127) -> crop/bicubic resize -> horizontal flip -> reverse",
            video_time="local (frames_indices - indices[0]) at native fps=30, do_sample_frames=False",
        ),
        train=train_summary,
        eval=eval_summary,
        shuffle_order_changes=shuffle_ok,
        preview_path=preview,
        model_smoke=model_smoke,
        passed=True,
    )
    if any(
        m.get("source") == PHYSICAL["simulation_source"]
        for r in train_loader.dataset.records
        for m in r["media"]
    ):
        receipt["rendering"].update(
            video_fps={"physion": VIDEO_FPS, PHYSICAL["simulation_source"]: PHYSICAL["simulation_fps"]},
            video_time="local frame indices at source fps, do_sample_frames=False",
            simulated="pre-rendered 32-frame RGB arrays with pixel digest verification",
        )
    write(run_dir / "dataloader_dry_run.json", receipt)
    summary = dict(receipt)
    summary["receipt"] = str(run_dir / "dataloader_dry_run.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def dry_run_cli(
    config_path,
    out=None,
    max_samples=SETTINGS["training"]["max_samples"],
    num_workers=None,
    batch_size=None,
    smoke_model=False,
):
    return dry_run(
        config_path,
        out=out,
        max_samples=max_samples,
        num_workers=num_workers,
        batch_size=batch_size,
        smoke_model=smoke_model,
    )


def main():
    argv = sys.argv[1:]
    cmd = "train"
    if argv and argv[0] in ("train", "preflight", "dry-run"):
        cmd = argv.pop(0)
    if cmd == "preflight":
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", required=True)
        ap.add_argument("--out", default=None)
        ap.add_argument("--skip-tokens", action="store_true")
        ap.add_argument("--skip-model-hashes", action="store_true")
        a = ap.parse_args(argv)
        preflight_cli(
            a.config, out=a.out, check_tokens=not a.skip_tokens, check_model_hashes=not a.skip_model_hashes
        )
    elif cmd == "dry-run":
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", required=True)
        ap.add_argument("--out", default=None)
        ap.add_argument("--max-samples", type=int, default=SETTINGS["training"]["max_samples"])
        ap.add_argument("--num-workers", type=int, default=None)
        ap.add_argument("--batch-size", type=int, default=None)
        ap.add_argument("--smoke-model", action="store_true")
        a = ap.parse_args(argv)
        dry_run_cli(
            a.config,
            out=a.out,
            max_samples=a.max_samples,
            num_workers=a.num_workers,
            batch_size=a.batch_size,
            smoke_model=a.smoke_model,
        )
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", required=True)
        ap.add_argument("--out", default=None)
        ap.add_argument("--max-steps", type=int, default=None)
        ap.add_argument("--eval-max-samples", type=int, default=None)
        ap.add_argument("--num-workers", type=int, default=None)
        ap.add_argument("--smoke", action="store_true")
        a = ap.parse_args(argv)
        cfg = config(a.config)
        result = train(
            cfg,
            out=a.out,
            max_steps=a.max_steps,
            eval_max_samples=a.eval_max_samples,
            num_workers=a.num_workers,
            smoke=a.smoke,
        )
        print(json.dumps({k: result[k] for k in ("run_id", "status", "generated_utc")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
