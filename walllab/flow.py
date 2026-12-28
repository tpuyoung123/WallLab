"""Matched video sweeps with layer-wise region means and one-step decisions."""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .config import digest, file_sha, need, read, write
from .data import pixels, video, view
from .mechanism import find_attention_layers, positions
from .model import Qwen, encode, model_receipt


def pooled_forward(model, feed, regions, layers):
    """Pool block outputs in FP32 before subsequent DeepStack injections."""
    modules = find_attention_layers(model)
    n, s = feed["input_ids"].shape
    weights = torch.zeros(len(regions), s, device=feed["input_ids"].device)
    for j, ix in enumerate(regions.values()):
        weights[j, ix] = 1 / len(ix)
    captured = {}

    def capture(layer):
        def hook(_, args, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[layer] = weights @ h.float()

        return hook

    with ExitStack() as stack:
        for i in layers:
            stack.callback(modules[i].register_forward_hook(capture(i)).remove)
        logits = model(**feed, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return logits, torch.stack([captured[i] for i in layers], dim=1)


@torch.inference_mode()
def sweep(engine, c, block, verify=False, *, all_train_views=False):
    """Reuse identical Qwen3-VL temporal patches within a matched group only."""
    a, d = c["analysis"], c["data"]
    proc, model = engine.proc, engine.model
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    visual = base.model.visual
    need(
        len({(r["prompt"], r["split"], r.get("domain")) for r in block}) == 1,
        "group prompt/split/domain mismatch",
    )
    prompt = block[0]["prompt"]
    cache = {}
    examples = {}
    tasks = []
    raw = {}
    for r in block:
        clip = video(r, d)
        if not raw:
            shape = clip.shape
            gray = np.full_like(clip, d["gray"])
            feed, info = encode(proc, c, prompt, gray)
            regions = positions(proc, feed, prompt, d["cuts"])
            t = info["grid"][0][0]
            need(t * 2 == len(clip), "unexpected temporal patch size")
            grid = feed.video_grid_thw.to(base.device)
            ids = feed.input_ids.to(base.device)
            mask = feed.attention_mask.to(base.device)

            def embed(x, keys):
                values, deep = visual(x.pixel_values_videos.to(base.device, visual.dtype), grid_thw=grid)
                table = torch.stack([values, *deep]).reshape(1 + len(deep), t, -1, values.shape[-1])
                for j, key in enumerate(keys):
                    cache[key] = table[:, j]

            blank = pixels(gray[:2])
            embed(feed, [blank] * t)
        need(clip.shape == shape, "group video shape mismatch")
        raw[r["id"]] = clip
        keys = [pixels(clip[i : i + 2]) for i in range(0, len(clip), 2)]
        if any(k not in cache for k in keys):
            x, meta = encode(proc, c, prompt, clip)
            need(
                meta["input_sha"] == info["input_sha"] and meta["grid"] == info["grid"],
                "inconsistent encoding",
            )
            embed(x, keys)
        for name, span in d["views"].items():
            if r["split"] == "train" and not all_train_views and name != a["view"]:
                continue
            sequence = keys.copy()
            if span and isinstance(span[0], list):
                # A visibility boundary may cross a temporal patch. Re-encode the
                # affected pair, never substitute a token from unmasked frames.
                masked = view(clip, d, name)
                sequence = [pixels(masked[i : i + 2]) for i in range(0, len(masked), 2)]
                if any(k not in cache for k in sequence):
                    x, meta = encode(proc, c, prompt, masked)
                    need(
                        meta["input_sha"] == info["input_sha"] and meta["grid"] == info["grid"],
                        "different masked input grid",
                    )
                    embed(x, sequence)
            elif span:
                start, end = [v // 2 for v in span]
                sequence[start:end] = [blank] * (end - start)
            key = tuple(sequence)
            index = examples.setdefault(key, len(examples))
            tasks.append(
                dict(
                    id=r["id"],
                    view=name,
                    index=index,
                    input_sha=info["input_sha"],
                    pixel_sha=digest(sequence),
                    answer_ids=info["answer_ids"],
                )
            )
    scores = []
    features = []
    errors = []
    batch = a["batch_size"]
    for start in range(0, len(examples), batch):
        seqs = list(examples)[start : start + batch]
        values = torch.cat([cache[k] for seq in seqs for k in seq], dim=1)
        n = len(seqs)
        inputs = dict(
            input_ids=ids.expand(n, -1),
            attention_mask=mask.expand(n, -1),
            video_grid_thw=grid.expand(n, -1),
            pixel_values_videos=values[0],
        )
        # Qwen vision attention is confined to one temporal patch. Replay all
        # merger and DeepStack outputs together, retaining native mRoPE.
        with patch.object(visual, "forward", new=lambda *args, **kwargs: (values[0], list(values[1:]))):
            logits, states = pooled_forward(model, inputs, regions, a["probe_layers"])
        pair = logits[:, info["answer_ids"]].cpu().tolist()
        scores.extend(zip(pair, logits.argmax(-1).cpu().tolist()))
        features.append(states.half().cpu().numpy())
        if verify:
            task = next(x for x in tasks if x["index"] == start)
            x, _ = encode(proc, c, prompt, view(raw[task["id"]], d, task["view"]))
            original = visual(x.pixel_values_videos.to(base.device, visual.dtype), grid_thw=grid)
            exact = torch.equal(torch.stack([original[0], *original[1]]), values[:, : values.shape[1] // n])
            need(exact, "cached visual features differ from direct encoding")
            direct, h = pooled_forward(model, x.to(base.device), regions, a["probe_layers"])
            errors.append(
                dict(
                    visual_exact=exact,
                    view=task["view"],
                    logit=float((direct[0, info["answer_ids"]] - logits[0, info["answer_ids"]]).abs().max()),
                    relative=float((states[0] - h[0]).norm() / h[0].norm()),
                    greedy=bool(logits[0].argmax() == direct[0].argmax()),
                )
            )
    for task in tasks:
        pair, token = scores[task["index"]]
        task.update(logits=pair, margin=pair[0] - pair[1], token=token, text=proc.tokenizer.decode([token]))
    h = np.concatenate(features)
    need(np.isfinite(h).all() and np.isfinite([p["margin"] for p in tasks]).all(), "nonfinite sweep")
    return tasks, h, errors, list(regions)


def collect(c, records, hashes):
    """Checkpoint each matched group. Resume only on identical inputs and weights."""
    a = c["analysis"]
    need(
        a["probe_layers"] and c["inference"]["max_new_tokens"] == 1 and c["inference"]["generate"],
        "flow requires layers and one-token greedy generation",
    )
    need(all(set(a["continuous"]) <= r.get("truth", {}).keys() for r in records), "missing physical target")
    blocks = defaultdict(list)
    for r in records:
        blocks[r.get("group", r["id"])].append(r)
    out = Path(c["output"]) / "flow"
    out.mkdir(exist_ok=True, parents=True)
    m = c["model"]
    receipt = dict(config=c, records=records, pixels=hashes, model=model_receipt(m["path"], m["adapter"]))
    key = digest(receipt)
    if (out / "run.json").exists():
        need(read(out / "run.json")["key"] == key, "incompatible run")
    torch.manual_seed(c["seed"])
    engine = Qwen(m)
    need(max(a["probe_layers"]) < len(find_attention_layers(engine.model)), "layer outside decoder")
    write(out / "run.json", dict(**receipt, key=key, environment=engine.environment))
    seen = set()
    for i, (group, block) in enumerate(blocks.items()):
        tag = (block[0]["split"], block[0].get("domain"))
        meta = out / f"{i}.json"
        path = out / f"{i}.npy"
        if meta.exists():
            saved = read(meta)
            need(saved["key"] == key and saved["sha256"] == file_sha(path), "invalid checkpoint")
        else:
            tasks, h, errors, regions = sweep(engine, c, block, verify=tag not in seen)
            np.save(path, h)
            write(
                meta,
                dict(
                    key=key, group=group, tasks=tasks, regions=regions, checks=errors, sha256=file_sha(path)
                ),
            )
        seen.add(tag)
        print(f"{i + 1}/{len(blocks)} {group}", flush=True)
    return dict(directory=str(out), groups=len(blocks))


def ridge_fit(x, y, alpha):
    """Independent standardized ridge regressions per layer/region, train rows only.

    x is [examples, layers, regions, channels]; targets are [examples, outcomes].
    Solve in the smaller sample space. Fold the standardization into coefficients.
    """
    need(x.ndim == 4 and y.ndim == 2 and len(x) == len(y) > 1 and alpha > 0, "invalid ridge data")
    y = np.asarray(y, dtype=np.float64)
    avg = y.mean(0)
    weights = np.empty((*x.shape[1:], y.shape[-1]), dtype=np.float32)
    intercept = np.empty((*x.shape[1:3], y.shape[-1]), dtype=np.float32)
    for ij in np.ndindex(x.shape[1:3]):
        data = x[(slice(None), *ij)].astype(np.float64)
        mu = data.mean(0)
        scale = data.std(0)
        scale[scale == 0] = 1
        z = (data - mu) / scale
        gram = z @ z.T
        gram.flat[:: len(z) + 1] += alpha
        w = z.T @ np.linalg.solve(gram, y - avg) / scale[:, None]
        weights[ij] = w
        intercept[ij] = avg - mu @ w
    return weights, intercept


def ridge_apply(x, weights, intercept):
    need(x.ndim == 4 and x.shape[1:] == weights.shape[:3], "readout feature shape mismatch")
    return np.moveaxis(np.moveaxis(x.astype(np.float32), 0, 2) @ weights, 2, 0) + intercept


def targets(rows, c):
    outcomes = {"answer": [int(r["answer"] == c["answers"][0]) for r in rows]}
    for k, pos in [("strength", 1), ("pad", "FAR")]:
        if all(k in r for r in rows):
            outcomes[k] = [int(r[k] == pos) for r in rows]
    binary = list(outcomes)
    for k in c["analysis"]["continuous"]:
        need(k not in outcomes, "target name conflict")
        outcomes[k] = [r["truth"][k] for r in rows]
    return list(outcomes), binary, np.asarray(list(outcomes.values()), dtype=float).T


def load_blocks(folder, run):
    """Verify membership and checksums before fitting or replaying a sweep."""
    c = run["config"]
    need(run["key"] == digest({k: run[k] for k in ["config", "records", "pixels", "model"]}), "modified run")
    blocks = defaultdict(list)
    for r in run["records"]:
        blocks[r.get("group", r["id"])].append(r)
    cache = []
    for i, (g, block) in enumerate(blocks.items()):
        m = read(folder / f"{i}.json")
        path = folder / f"{i}.npy"
        need(
            m["key"] == run["key"] and m["group"] == g and m["sha256"] == file_sha(path),
            "invalid feature receipt",
        )
        expected = [
            (r["id"], view)
            for r in block
            for view in c["data"]["views"]
            if r["split"] != "train" or view == c["analysis"]["view"]
        ]
        need([(p["id"], p["view"]) for p in m["tasks"]] == expected, "partial or reordered block")
        x = np.load(path, mmap_mode="r")
        need(set(p["index"] for p in m["tasks"]) == set(range(len(x))), "invalid feature index")
        need(x.shape[1:3] == (len(c["analysis"]["probe_layers"]), len(m["regions"])), "incomplete coverage")
        cache.append((m, path))
    return cache


def flow_report(folder, frozen=None):
    """Fit on train in the chosen view, then apply the very same weights to every view."""
    from .evaluation import behavior

    folder = Path(folder)
    run = read(folder / "run.json")
    c = run["config"]
    a = c["analysis"]
    records = run["records"]
    ids = {r["id"]: i for i, r in enumerate(records)}
    names, binary, y = targets(records, c)
    blocks = load_blocks(folder, run)
    regions = blocks[0][0]["regions"]
    schema = digest([run["model"], a["probe_layers"], regions, names, c["answers"], a["view"]])
    if frozen is None:
        train = []
        labels = []
        for m, path in blocks:
            if records[ids[m["tasks"][0]["id"]]]["split"] != "train":
                continue
            h = np.load(path)
            for p in m["tasks"]:
                train.append(h[p["index"]])
                labels.append(y[ids[p["id"]]])
        need(
            train and np.all(np.ptp(np.stack(labels)[:, : len(binary)], axis=0) > 0),
            "need train and both classes for each binary target",
        )
        weights, intercept = ridge_fit(np.stack(train), np.stack(labels), a["ridge"])
        del train
        np.savez(
            folder / "readouts.npz",
            weights=weights,
            intercept=intercept,
            schema=schema,
            source=run["key"],
            targets=names,
        )
    else:
        with np.load(frozen, allow_pickle=False) as params:
            need(str(params["schema"]) == schema, "incompatible readouts")
            weights, intercept = params["weights"], params["intercept"]
    pred = []
    outputs = []
    for m, path in blocks:
        need(m["regions"] == regions, "inconsistent token regions")
        ps = m["tasks"]
        if records[ids[ps[0]["id"]]]["split"] == "train":
            continue
        scores = ridge_apply(np.load(path), weights, intercept)
        need(np.isfinite(scores).all(), "nonfinite readouts")
        outputs.append(scores[[p["index"] for p in ps]])
        pred.extend(ps)
    scores = np.concatenate(outputs)
    np.savez(
        folder / "scores.npz",
        scores=scores,
        targets=names,
        layers=a["probe_layers"],
        regions=regions,
        ids=[p["id"] for p in pred],
        views=[p["view"] for p in pred],
    )
    report = behavior(c, records, pred)
    slices = defaultdict(list)
    for j, p in enumerate(pred):
        r = records[ids[p["id"]]]
        if r["split"] == "test":
            slices[(r.get("domain", "test"), p["view"])].append(j)
    results = []
    for (domain, v), ix in slices.items():
        truth = y[[ids[pred[i]["id"]] for i in ix]]
        for k, name in enumerate(names):
            target = truth[:, k, None, None]
            estimate = scores[ix, :, :, k]
            if name in binary:
                result = dict(accuracy=((estimate >= 0.5) == target).mean(0).tolist())
            else:
                error = estimate - target
                result = dict(
                    mae=np.abs(error).mean(0).tolist(),
                    r2=(1 - (error**2).mean(0) / target.var()).tolist() if target.var() > 0 else None,
                )
            results.append(dict(domain=domain, view=v, target=name, n=len(ix), **result))
    write(folder / "predictions.json", pred)
    write(
        folder / "report.json",
        dict(behavior=report, layers=a["probe_layers"], regions=regions, readouts=results),
    )
    receipt = {p: file_sha(folder / p) for p in ["run.json", "predictions.json", "report.json", "scores.npz"]}
    receipt["readouts.npz"] = file_sha(Path(frozen) if frozen else folder / "readouts.npz")
    write(folder / "receipt.json", receipt)
    return dict(report=str(folder / "report.json"), groups=len(blocks), targets=names)
