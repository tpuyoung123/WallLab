"""Windowed attention interventions on matched Qwen3-VL prefills."""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import digest, file_sha, need, read, write
from .evaluation import holm
from .flow import quartet_indices
from .mechanism import control_edges, mapped_regions, masks
from .model import Qwen, model_receipt, prepare


def windows(depth, width, stride):
    need(0 < stride <= width <= depth, "invalid decoder window")
    starts = list(range(0, depth - width + 1, stride))
    if starts[-1] != depth - width:
        starts.append(depth - width)
    return [(a, a + width) for a in starts]


class Prefix:
    """Only tokens before the earliest modified query can be reused."""

    def __init__(self):
        self.saved = {}
        self.start = None

    def update(self, k, v, i, *args):
        if self.start is None:
            self.saved[i] = (k, v)
            return k, v
        if not self.start:
            return k, v
        return tuple(
            torch.cat((prev[:, :, : self.start], new), dim=2) for prev, new in zip(self.saved[i], (k, v))
        )


class ScanReplay:
    """Cache one native pass and explicitly replay visual injections in early windows."""

    def __init__(self, model, batch, ans):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.lm = base.model.language_model
        self.head = base.lm_head
        self.ans = ans
        self.cache = Prefix()
        self.inputs = []
        self.inject = []
        self.last = []

        def visual(module, args, kw):
            mask = kw["visual_pos_masks"]
            for values in kw["deepstack_visual_embeds"]:
                x = values.new_zeros((*mask.shape, values.shape[-1]))
                x[mask] = values
                self.inject.append(x)

        def save(module, args, kw):
            need(
                kw.get("attention_mask") is None and kw.get("past_key_values") is None,
                "expected unpadded prefill",
            )
            self.inputs.append((args[0], kw))
            return args, dict(kw, past_key_values=self.cache)

        def capture(module, args, out):
            self.last.append(out[:, -1].clone())

        with ExitStack() as hooks:
            hooks.callback(self.lm.register_forward_pre_hook(visual, with_kwargs=True).remove)
            for layer in self.lm.layers:
                hooks.callback(layer.register_forward_pre_hook(save, with_kwargs=True).remove)
                hooks.callback(layer.register_forward_hook(capture).remove)
            scores = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            self.native = scores[:, ans]
            self.token = scores.argmax(-1)
        need(len(self.cache.saved) == len(self.lm.layers) == len(self.last), "incomplete cache")
        self.last = torch.stack(self.last)
        self.projection = self.head.weight[ans]
        self.causal = torch.ones(
            (batch["input_ids"].shape[1],) * 2, device=self.last.device, dtype=torch.bool
        ).tril()

    def replay(self, interval, mask, cut, *, patch=None, capture=None):
        """Return every layer's last position and final full-head candidate scores."""
        a, b = interval
        need(0 <= a < b <= len(self.inputs) and 0 <= cut < len(self.causal), "invalid replay interval")
        self.cache.start = cut
        h = self.inputs[a][0][:, cut:]
        if patch is not None:
            positions, donor = patch
            need(min(positions) >= cut and max(positions) < len(self.causal), "patch outside replay")
            h = h.clone()
            h[:, torch.as_tensor(positions, device=h.device) - cut] = donor
        states = self.last.clone()
        for i in range(a, len(self.inputs)):
            kw = self.inputs[i][1].copy()
            kw["past_key_values"] = self.cache
            kw["position_embeddings"] = tuple(t[:, cut:] for t in kw["position_embeddings"])
            kw["attention_mask"] = (mask if i < b else self.causal)[None, None, cut:]
            for name in ("position_ids", "cache_position"):
                if kw.get(name) is not None:
                    kw[name] = kw[name][..., cut:]
            h = self.lm.layers[i](h, **kw)
            if capture is not None:
                capture(i, h)
            states[i] = h[:, -1]
            if i < len(self.inject):
                h = h + self.inject[i][:, cut:]
        return states, self.head(self.lm.norm(h[:, -1:]))[:, 0, self.ans].float()


def aligned_batch(engine, c, block, view):
    feeds = []
    regions = info = None
    for r in block:
        x, z = prepare(engine.proc, c, r, view)
        reg = mapped_regions(engine.proc, x, r["prompt"], c)
        if regions is not None:
            need(
                reg == regions and info == [z["input_sha"], z["answer_ids"], z["grid"]], "misaligned quartet"
            )
        regions = reg
        info = [z["input_sha"], z["answer_ids"], z["grid"]]
        feeds.append(x)
    device = engine.model.device
    batch = {k: torch.cat([x[k] for x in feeds]).to(device) for k in feeds[0]}
    return batch, regions, info


def scan_group(engine, c, block, weights, intercept, selected=None):
    g = c["mapping"]
    batch, regions, info = aligned_batch(engine, c, block, c["analysis"]["view"])
    device = engine.model.device
    plain = engine.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, info[1]].float()
    replay = ScanReplay(engine.model, batch, info[1])
    need(torch.equal(replay.native, plain), "cache capture changed logits")
    win = selected["windows"] if selected else windows(len(replay.inputs), g["window"], g["stride"])

    def values(states, logits):
        logits_l = torch.nn.functional.linear(replay.lm.norm(states), replay.projection).float()
        logits_l[-1] = logits
        readouts = states.float() @ weights + intercept[:, None]
        return torch.cat([logits_l, readouts], -1)

    baseline = values(replay.last, replay.native)

    def check(start, cut):
        state, logits = replay.replay((start, len(replay.inputs)), replay.causal, cut)
        err = (values(state, logits) - baseline).abs().max().item()
        need(err <= g["tolerance"], f"identity drift {err}")
        return err

    drift = [check(0, 0)]
    reference_error = []
    effects = []
    detail = []
    seen = set()
    for j, target in enumerate(g["paths"]):
        if selected and target != selected["path"]:
            continue
        seed = c["seed"] + int(digest([block[0]["group"], j])[:8], 16)
        causal, t, _ = masks(regions, target, seed)
        blocked = causal & ~t
        cut = int(torch.where(blocked)[0].min())
        variants = [t, control_edges(causal, t, seed), control_edges(causal, t, seed, g["distance_bin"])]
        detail.append(
            dict(
                edges=int(blocked.sum()),
                cut=cut,
                overlap=[float((blocked & ~v).sum() / blocked.sum()) for v in variants[1:]],
            )
        )
        variants = [v.to(device) for v in variants]
        for interval in win:
            if (interval[0], cut) not in seen:
                drift.append(check(interval[0], cut))
                seen.add((interval[0], cut))
            effects.append(torch.stack([values(*replay.replay(interval, v, cut)) for v in variants]))
            if interval == win[0] and cut not in {a[0] for a in reference_error}:
                ref = values(*replay.replay(interval, variants[0], 0))
                difference = (ref - effects[-1][0]).abs().max().item()
                need(difference <= g["tolerance"], f"prefix mismatch {difference}")
                reference_error.append((cut, difference))
    drift.append(check(0, 0))
    result = torch.stack(effects).reshape(len(detail), len(win), 3, *baseline.shape)
    need(torch.isfinite(result).all(), "nonfinite scan")
    return (
        dict(
            windows=win,
            prefix_errors=reference_error,
            controls=detail,
            max_drift=max(drift),
            ids=[r["id"] for r in block],
        ),
        baseline.cpu().numpy(),
        result.cpu().numpy(),
    )


def scan_report(folder):
    plan = read(folder / "plan.json")
    g = plan["mapping"]
    arrays = []
    controls = []
    drift = []
    win = None
    buckets = defaultdict(list)
    for i, block in enumerate(plan["groups"]):
        row = read(folder / f"{i}.json")
        path = folder / f"{i}.npz"
        need(
            row["key"] == plan["key"] and row["ids"] == block["ids"] and row["sha"] == file_sha(path),
            "invalid scan receipt",
        )
        if win is None:
            win = row["windows"]
        need(win == row["windows"] and row["max_drift"] <= g["tolerance"], "invalid scan window or drift")
        drift.append(row["max_drift"])
        controls.append(row["controls"])
        with np.load(path) as z:
            vals = z["effects"].astype(float)
            base = z["baseline"].astype(float)
        need(
            vals.shape == (len(g["paths"]), len(win), 3, *base.shape)
            and base.shape[1] == 4
            and np.isfinite(vals).all(),
            "invalid scan arrays",
        )

        def score(a):
            return (a[..., -1, :, 0] - a[..., -1, :, 1]) @ np.array([1, -1, -1, 1]) / 4

        x = score(vals)
        arrays.append(np.stack([score(base) - x[..., 0], x[..., 1] - x[..., 0], x[..., 2] - x[..., 0]], -1))
        buckets[block["cluster"]].append(arrays[-1])
    paired = np.stack([np.mean(v, 0) for v in buckets.values()])
    means = paired.mean(0)
    count = len(paired)
    rng = np.random.default_rng(plan["seed"])
    # Exact signs for small development scans, otherwise Monte Carlo.
    if count <= 16:
        signs = 1.0 - 2 * ((np.arange(1 << count)[:, None] >> np.arange(count)) & 1)
    else:
        signs = rng.choice([-1.0, 1.0], (plan["bootstrap"], count))
    tail = ((signs @ paired.reshape(count, -1)) >= paired.sum(0).reshape(1, -1) - 1.0e-10).sum(0)
    ps = ((tail + int(count > 16)) / (len(signs) + int(count > 16))).reshape(means.shape)
    out = []
    for i, name in enumerate(["raw", "low", "distance"]):
        adj = holm(ps[:, :, i].flatten())
        for j, path in enumerate(g["paths"]):
            for k, interval in enumerate(win):
                out.append(
                    dict(
                        comparison=name,
                        path=path,
                        window=interval,
                        loss=means[j, k, i],
                        p=ps[j, k, i],
                        holm=adj[j * len(win) + k],
                    )
                )
    result = dict(clusters=count, max_drift=max(drift), effects=out, controls=controls[0])
    write(folder / "report.json", result)
    return dict(report=str(folder / "report.json"), clusters=count, max_drift=max(drift))


def nominate(report):
    """Maximize the worst loss among native and both controls, on development data."""
    table = defaultdict(dict)
    for row in report["effects"]:
        table[row["path"], tuple(row["window"])][row["comparison"]] = row["loss"]
    need(
        table
        and all(
            set(v) == {"raw", "low", "distance"} and np.isfinite(list(v.values())).all()
            for v in table.values()
        ),
        "incomplete discovery results",
    )
    path, (a, b) = max(table, key=lambda key: min(table[key].values()))
    sizes = sorted({b - a, 1, max(1, (b - a) // 2)}, reverse=True)
    return dict(
        path=path, windows=[[i, i + w] for w in sizes for i in range(a, b - w + 1)], discovery=digest(report)
    )


@torch.inference_mode()
def scan(c, records, hashes, confirm=False, readouts=None):
    g = c.get("mapping", {})
    need(g.get("enabled"), "enable mapping first")
    root = Path(c["output"])
    flow = root / "flow"
    folder = root / ("confirmation" if confirm else "scan")
    run = read(flow / "run.json")
    receipt = read(flow / "receipt.json")
    need(run["records"] == records and run["pixels"] == hashes and run["config"] == c, "incompatible inputs")
    readouts = readouts or flow / "readouts.npz"
    need(
        file_sha(flow / "run.json") == receipt["run.json"] and file_sha(readouts) == receipt["readouts.npz"],
        "modified flow",
    )
    m = c["model"]
    need(run["model"] == model_receipt(m["path"], m["adapter"]), "changed model")
    coarse_key = digest([run["key"], receipt["readouts.npz"], g])
    chosen = None
    if confirm:
        need(g["split"] == "dev", "confirmation requires a development scan")
        discovery = root / "scan"
        need(read(discovery / "plan.json")["key"] == coarse_key, "incompatible discovery")
        scan_report(discovery)
        chosen = nominate(read(discovery / "report.json"))
        g = dict(g, split="test", paths=[chosen["path"]])
    selected = [
        r
        for r in records
        if r["split"] == g["split"] and (not g["domains"] or r.get("domain") in g["domains"])
    ]
    groups = [[selected[i] for i in ix] for ix in quartet_indices(selected, g["factor"], c["answers"][0])]
    for group in groups:
        need(len({(r["prompt"], r.get("cluster", r["group"])) for r in group}) == 1, "unaligned group")
    with np.load(readouts) as z:
        j = (
            z["regions"].tolist().index("last")
            if "regions" in z
            else read(flow / "0.json")["regions"].index("last")
        )
        w = z["weights"][:, j]
        b = z["intercept"][:, j]
        names = z["targets"].tolist()
    key = digest([coarse_key, chosen]) if confirm else coarse_key
    folder.mkdir(exist_ok=True)
    plan = dict(
        key=key,
        mapping=g,
        seed=c["seed"],
        bootstrap=c["analysis"]["bootstrap"],
        targets=names,
        groups=[
            dict(ids=[r["id"] for r in group], cluster=group[0].get("cluster", group[0]["group"]))
            for group in groups
        ],
    )
    if chosen:
        plan["selection"] = chosen
    if (folder / "plan.json").exists():
        need(plan == read(folder / "plan.json"), "changed scan plan")
    write(folder / "plan.json", plan)
    if all((folder / f"{i}.json").exists() for i in range(len(groups))):
        return scan_report(folder)
    engine = Qwen(m)
    if g["precision"] == "float32":
        engine.model.float()
    torch.set_float32_matmul_precision("highest")
    device = engine.model.device
    w = torch.tensor(w, device=device)
    b = torch.tensor(b, device=device)
    with sdpa_kernel(SDPBackend.MATH):
        for i, block in enumerate(groups):
            path = folder / f"{i}.npz"
            tag = folder / f"{i}.json"
            if not tag.exists():
                row, baseline, effects = scan_group(engine, c, block, w, b, chosen)
                np.savez(path, baseline=baseline, effects=effects)
                write(tag, dict(**row, key=key, sha=file_sha(path)))
            print(f"{i + 1}/{len(groups)} {block[0]['group']}", flush=True)
    return scan_report(folder)
