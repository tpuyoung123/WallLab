"""Assistant-only loss. One video per forward, accumulated in shuffled groups."""

import random
from statistics import mean

import torch

from .config import need, write
from .model import prepare


def supervised(proc, c, r):
    x, _ = prepare(proc, c, r, c["training"]["view"])
    tok = proc.tokenizer
    ids = tok.encode(r["target"], add_special_tokens=False)
    need(ids and not set(ids).intersection(tok.all_special_ids), "invalid assistant target")
    target = torch.tensor([ids + [tok.eos_token_id]])
    x["labels"] = torch.cat([torch.full_like(x.input_ids, -100), target], 1)
    x["input_ids"] = torch.cat([x.input_ids, target], 1)
    x["attention_mask"] = torch.ones_like(x.input_ids)
    return x


def train(engine, c, records, out, dry):
    from peft import LoraConfig, get_peft_model

    t = c["training"]
    train_rows, dev = ([r for r in records if r["split"] == s] for s in ("train", "dev"))
    need(train_rows and dev and not c["model"]["adapter"], "need train/dev and base without adapter")
    names = [
        k
        for k, _ in engine.model.named_modules()
        if "language_model.layers." in k and k.split(".")[-1] in t["modules"]
    ]
    need({k.split(".")[-1] for k in names} == set(t["modules"]), "missing text LoRA targets")
    model = get_peft_model(
        engine.model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=t["rank"],
            lora_alpha=t["alpha"],
            lora_dropout=t["dropout"],
            target_modules=names,
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    rng = random.Random(c["seed"])

    def loss(row):
        x = supervised(engine.proc, c, row).to(model.device)
        value = model(**x, use_cache=False).loss
        need(torch.isfinite(value), "nonfinite loss")
        return value

    history = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        rng.shuffle(train_rows)
        n = t["accumulation"]
        losses = []
        for start in range(0, len(train_rows), n):
            batch = train_rows[start : start + (1 if dry else n)]
            opt.zero_grad(set_to_none=True)
            for row in batch:
                value = loss(row)
                losses.append(value.item())
                (value / len(batch)).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, t["clip_norm"], error_if_nonfinite=True)
            if dry:
                need(norm > 0, "zero gradient")
                return dict(loss=losses[0], grad_norm=float(norm), optimizer_steps=0)
            opt.step()
        model.eval()
        with torch.no_grad():
            dev_loss = mean(loss(row).item() for row in dev)
        model.save_pretrained(out / f"epoch-{epoch}")
        history.append(dict(epoch=epoch, train_loss=mean(losses), dev_loss=dev_loss))
        write(out / "history.json", history)
    return dict(history=history, best_epoch=min(history, key=lambda r: r["dev_loss"])["epoch"])
