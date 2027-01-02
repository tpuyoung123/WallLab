"""Assistant-only multi-view Physion++ LoRA training and alignment."""

import math
import random
import re
from statistics import mean

import torch

from .config import need, write
from .model import prepare


def _prepare_target(target, view_name, mask_late_only):
    if mask_late_only and view_name == "late_only" and "EARLY_REBOUND:" in target and "ANSWER:" in target:
        text = re.sub(r"(EARLY_REBOUND:\s*)(NEAR|FAR)\b", r"\1OCCLUDED", target)
        return text, True
    return target, False


def supervised(proc, c, r, view_name):
    x, _ = prepare(proc, c, r, view_name)
    tok = proc.tokenizer
    text, mask_after_answer = _prepare_target(r["target"], view_name, c["training"]["mask_late_only_answer"])
    ids = tok.encode(text, add_special_tokens=False)
    need(ids and not set(ids).intersection(tok.all_special_ids), "invalid assistant target")
    target = torch.tensor([ids + [tok.eos_token_id]])
    if mask_after_answer:
        prefix, sep, _ = text.partition("ANSWER:")
        keep = tok.encode(prefix + sep, add_special_tokens=False)
        need(keep and ids[: len(keep)] == keep, "ANSWER prefix tokenization mismatch")
        lbl = torch.tensor([keep + [-100] * (len(ids) - len(keep) + 1)])
    else:
        lbl = target
    x["labels"] = torch.cat([torch.full_like(x.input_ids, -100), lbl], 1)
    x["input_ids"] = torch.cat([x.input_ids, target], 1)
    x["attention_mask"] = torch.ones_like(x.input_ids)
    return x


def train(engine, c, records, out, dry):
    from peft import LoraConfig, PeftModel, get_peft_model

    t = c["training"]
    train_rows, dev = ([r for r in records if r["split"] == s] for s in ("train", "dev"))
    need(train_rows and dev and not c["model"]["adapter"], "need train/dev and base without adapter")
    if t["init_adapter"]:
        model = PeftModel.from_pretrained(engine.model, t["init_adapter"], is_trainable=True)
    else:
        names = [
            k
            for k, _ in engine.model.named_modules()
            if "language_model.layers." in k and k.split(".")[-1] in t["modules"]
        ]
        need({k.split(".")[-1] for k in names} == set(t["modules"]), "missing text LoRA targets")
        lora_kw = dict(
            task_type="CAUSAL_LM",
            r=t["rank"],
            lora_alpha=t["alpha"],
            lora_dropout=t["dropout"],
            target_modules=names,
        )
        if t["save_merger"]:
            lora_kw["modules_to_save"] = ["merger"]
        model = get_peft_model(engine.model, LoraConfig(**lora_kw))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    need(params, "no trainable parameters")
    opt = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    rng = random.Random(c["seed"])

    views = t["views"]
    train_items = [(row, v) for row in train_rows for v in views]
    dev_items = [(row, v) for row in dev for v in views]

    n = t["accumulation"]
    steps_per_epoch = math.ceil(len(train_items) / n)
    total_steps = max(1, steps_per_epoch * t["epochs"])
    warmup_ratio = float(t["warmup_ratio"])
    warmup_steps = int(round(total_steps * warmup_ratio))

    def lr_lambda(step):
        if warmup_ratio <= 0.0:
            return 1.0
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda) if warmup_ratio > 0.0 else None

    def loss(row, view_name):
        x = supervised(engine.proc, c, row, view_name).to(model.device)
        value = model(**x, use_cache=False).loss
        need(torch.isfinite(value), "nonfinite loss")
        return value

    trainable_params = sum(p.numel() for p in params)
    history = []
    global_step = 0
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        rng.shuffle(train_items)
        losses = []
        for start in range(0, len(train_items), n):
            batch = train_items[start : start + (1 if dry else n)]
            opt.zero_grad(set_to_none=True)
            for row, v in batch:
                value = loss(row, v)
                losses.append(value.item())
                (value / len(batch)).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, t["clip_norm"], error_if_nonfinite=True)
            if dry:
                need(norm > 0, "zero gradient")
                return dict(
                    loss=losses[0],
                    grad_norm=float(norm),
                    optimizer_steps=0,
                    trainable_params=trainable_params,
                    train_items=len(train_items),
                    dev_items=len(dev_items),
                )
            opt.step()
            if sched is not None:
                sched.step()
            global_step += 1
            if global_step % 20 == 0 or global_step == total_steps:
                lr_now = opt.param_groups[0]["lr"]
                print(
                    f"[walllab.train] epoch={epoch}/{t['epochs']} step={global_step}/{total_steps} "
                    f"loss={mean(losses[-min(len(losses), n * 10):]):.4f} grad={float(norm):.3f} lr={lr_now:.2e}",
                    flush=True,
                )
        model.eval()
        dev_by_view = {}
        with torch.no_grad():
            all_dev = []
            for row, v in dev_items:
                val = loss(row, v).item()
                all_dev.append(val)
                dev_by_view.setdefault(v, []).append(val)
            dev_loss = mean(all_dev)
        model.save_pretrained(out / f"epoch-{epoch}")
        entry = dict(
            epoch=epoch,
            train_loss=mean(losses),
            dev_loss=dev_loss,
            dev_loss_by_view={k: mean(vals) for k, vals in dev_by_view.items()},
        )
        history.append(entry)
        write(out / "history.json", history)
        print(
            f"[walllab.train] epoch={epoch} done: train_loss={entry['train_loss']:.4f} dev_loss={dev_loss:.4f}",
            flush=True,
        )
    return dict(
        history=history,
        best_epoch=min(history, key=lambda r: r["dev_loss"])["epoch"],
        trainable_params=trainable_params,
    )
