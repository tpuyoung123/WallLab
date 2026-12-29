"""Matched residual substitution and edge interventions using one frozen experiment."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import digest, file_sha, need, read, write
from .flow import quartet_indices, ridge_fit, targets
from .model import Qwen, model_receipt
from .scan import ScanReplay, aligned_batch


def cached(folder, name, key, compute):
    path = folder / (name + ".npz")
    tag = path.with_suffix(".json")
    if not tag.exists():
        data = compute()
        need(all(np.isfinite(x).all() for x in data.values()), "invalid pathway output")
        np.savez(path, **data)
        write(tag, dict(key=key, sha=file_sha(path)))
    need(read(tag) == dict(key=key, sha=file_sha(path)), f"stale pathway cache {name}")
    with np.load(path) as f:
        return dict(f)


def features(engine, c, block, primary):
    p = c["pathway"]
    a = c["analysis"]["view"]
    data = {}
    for view in c["data"]["views"] if primary else [a]:
        batch, reg, info = aligned_batch(engine, c, block, view)
        if view == a:
            r = ScanReplay(engine.model, batch, info[1])
            pool = r.inputs[p["pool_layer"] + 1][0][:, reg[p["destination"]]].mean(1)
            data["states"] = (
                torch.stack((pool, r.last[p["pool_layer"]], r.last[p["last_layer"]]), 1).float().cpu().numpy()
            )
            logits = r.native
            token = r.token
            del r
        else:
            scores = engine.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            logits = scores[:, info[1]]
            token = scores.argmax(-1)
        data["logits_" + view] = logits.cpu().numpy()
        data["token_" + view] = token.cpu().numpy()
        data["answers"] = np.array(info[1])
    return data


@torch.inference_mode()
def run(c, records, hashes, folder, fit_only):
    need("pathway" in c, "configure pathway first")
    p, g, m = c["pathway"], c["mapping"], c["model"]
    need(all("cluster" in row and "domain" in row for row in records), "pathways require cluster and domain")
    need(any(row["split"] == "train" for row in records), "missing training split")
    order = quartet_indices(records, g["factor"], c["answers"][0]).ravel()
    records = [records[i] for i in order]
    groups = [records[i : i + 4] for i in range(0, len(records), 4)]
    selected = {}
    alternate = {}
    for block in groups:
        row = block[0]
        need(len({(r["cluster"], r["domain"], r["split"]) for r in block}) == 1, "mixed group")
        if row["split"] == g["split"]:
            dest = alternate if row["domain"] == p["alternate"] else selected
            need(
                row["cluster"] not in dest and (dest is alternate or row["domain"] in g["domains"]),
                "unexpected cluster",
            )
            dest[row["cluster"]] = block
    need(selected and selected.keys() == alternate.keys(), "missing alternate groups")
    plan = dict(
        config=c,
        records=records,
        pixels=hashes,
        model=model_receipt(m["path"], m["adapter"]),
        reference=file_sha(Path(p["reference"])),
        roi={
            r["id"]: file_sha(Path(p["roi_dir"]) / (r["id"] + ".npz"))
            for block in selected.values()
            for r in block
        },
    )
    reference = Path(p["reference"])
    receipt = reference.parent / "receipt.json"
    if receipt.is_file():
        manifest = read(receipt)
        source = reference.parent / "run.json"
        need(
            manifest.get(reference.name) == plan["reference"]
            and manifest.get("run.json") == file_sha(source)
            and read(source)["model"] == plan["model"],
            "incompatible reference readout",
        )
    key = digest(plan)
    tag = folder / "plan.json"
    if tag.exists():
        need(digest(read(tag)) == key, "changed pathway inputs")
    else:
        write(tag, plan)
    engines = []

    def engine():
        if not engines:
            e = Qwen(m)
            if g["precision"] == "float32":
                e.model.float()
            torch.set_float32_matmul_precision("highest")
            engines.append(e)
        return engines[0]

    with sdpa_kernel(SDPBackend.MATH):
        values = []
        for i, block in enumerate(groups):
            is_primary = block[0]["domain"] in g["domains"] and block[0]["split"] == g["split"]
            values.append(cached(folder, f"fit{i}", key, lambda: features(engine(), c, block, is_primary)))
            if i % 10 == 0:
                print("fit", i, len(groups), flush=True)
        x = np.concatenate([v["states"] for v in values])[:, :, None]
        names, _, y = targets(records, c)
        train = np.array([r["split"] == "train" for r in records])

        def fit():
            w, b = ridge_fit(x[train], y[train], c["analysis"]["ridge"])
            return dict(weights=w[:, 0], intercept=b[:, 0])

        fitdata = cached(folder, "readouts", key, fit)
        write(folder / "targets.json", names)
        if not fit_only:
            intervene(
                engine,
                c,
                selected,
                alternate,
                folder,
                fitdata,
                names,
                digest([key, file_sha(folder / "readouts.npz")]),
            )
    return dict(groups=len(groups), selected=len(selected), key=key)


def block_edges(causal, keys, queries):
    need(len(keys) > 0 and len(queries) > 0 and max(keys) < min(queries), "invalid edge set")
    mask = causal.clone()
    mask[torch.tensor(queries)[:, None], list(keys)] = False
    return mask


def alternatives(reg, p, causal, rng):
    """Compare removal and retention inside the same early visual key set."""
    src, other, q = (reg[p[k]] for k in ("source", "other", "destination"))
    pool = sorted(src + other)
    need(len(set(pool)) == len(pool), "overlapping sources")
    keep = block_edges(causal, other, q)
    random_remove = causal.clone()
    random_keep = causal.clone()
    for i in q:
        keys = rng.permutation(pool)
        random_remove[i, keys[: len(src)]] = False
        random_keep[i, keys[len(src) :]] = False
    return dict(keep=keep, random_remove=random_remove, random_keep=random_keep)


def object_paths(reg, p, causal, roi, grid, merge, rng, *, exclusive=False):
    """Use the union over the quartet, sharing masks across answers and trajectories."""
    t, h, w = grid
    h, w = h // merge, w // merge
    video = np.array(reg["early"] + reg["middle"] + reg["late"]).reshape(t, h, w)
    n, f, y, x = roi.shape
    need(
        f == 2 * t and y % h == x % w == 0 and set(np.unique(roi)) <= {0, *p["objects"].values()},
        "ROI mismatch",
    )
    cube = roi.reshape(n, t, 2, h, y // h, w, x // w)
    ids = {}
    for name, value in p["objects"].items():
        cells = (cube == value).any((0, 2, 4, 6))
        ids[name] = set(video[cells])
    occupied = set.union(*ids.values())

    def tokens(spec):
        region, _, name = spec.partition(".")
        return sorted(set(reg[region]) & ids[name]) if name else reg[region]

    for route in p["routes"]:
        source, dest = route.split(">")
        keys, queries = tokens(source), tokens(dest)
        if exclusive:
            if not source.startswith(p["source"] + "."):
                continue
            label = source.split(".")[1]
            keys = sorted(set(keys).difference(*(v for k, v in ids.items() if k != label)))
            route = "exclusive_" + route
        bg = []
        for tile in video:
            count = len(set(tile.flat) & set(keys))
            choices = sorted(set(tile.flat) - occupied)
            need(count <= len(choices), "insufficient background tokens")
            bg.extend(rng.choice(choices, count, replace=False).tolist())
        yield (
            route,
            block_edges(causal, keys, queries),
            block_edges(causal, bg, queries),
            len(keys),
            len(queries),
        )


def projections(p, names, fitdata, device):
    path = Path(p["reference"])
    with np.load(path) as old:
        need(names == old["targets"].tolist(), "reference targets mismatch")
        regions = old["regions"].tolist() if "regions" in old else read(path.parent / "0.json")["regions"]
        idx = p["last_layer"], regions.index("last")
        w = np.concatenate((fitdata["weights"], old["weights"][idx][None]))
        b = np.concatenate((fitdata["intercept"], old["intercept"][idx][None]))
    w, b = [torch.tensor(x, device=device) for x in (w, b)]

    def project(pool, states, logits):
        last = states[p["last_layer"]]
        x = torch.stack([pool, states[p["pool_layer"]], last, last]).float()
        return torch.cat((logits, (x @ w + b[:, None]).transpose(0, 1).flatten(1)), dim=1)

    return project


def trial(engine, c, block, alt, names, fit, seed):
    from .mechanism import control_edges, masks

    g, p = c["mapping"], c["pathway"]
    rng = np.random.default_rng(seed)
    view = c["analysis"]["view"]
    window = p["window"]
    a, b = window
    batch, reg, info = aligned_batch(engine, c, alt, view)
    src = reg[p["source"]]
    dest = reg[p["destination"]]
    # Full sequence preserves the native GEMM shape, including ill-conditioned readouts.
    cut = 0
    alt_run = ScanReplay(engine.model, batch, info[1])
    nuisance = alt_run.inputs[a][0][:, src].clone()
    del alt_run
    batch, regions, actual = aligned_batch(engine, c, block, view)
    need(regions == reg and actual == info, "unaligned alternate")
    plain = engine.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, info[1]].float()
    r = ScanReplay(engine.model, batch, info[1])
    need(torch.equal(plain, r.native), "prefill changed")
    device = r.native.device
    project = projections(p, names, fit, device)
    pool_layer = p["pool_layer"]
    native = project(r.inputs[pool_layer + 1][0][:, dest].mean(1), r.last, r.native)

    residuals = {}

    def replay(mask, donor=None, start=cut, interval=window):
        pooled = []

        def capture(i, h):
            if i == pool_layer:
                pooled.append(h[:, [j - start for j in dest]].mean(1))

        patch = None if donor is None else (src, donor)
        states, logits = r.replay(interval, mask.to(device), start, patch=patch, capture=capture)
        out = project(pooled[0], states, logits)
        residuals[id(out)] = states[p["last_layer"]].float().cpu().numpy()
        return out

    def error(x, y):
        val = (x - y).abs().max().item()
        need(val <= g["tolerance"], f"pathway drift {val}")
        return val

    original = r.inputs[a][0][:, src]
    donor = original[[2, 3, 0, 1]]
    delta = donor - original
    shuffled = original + delta[:, rng.permutation(len(src))]
    need(
        torch.allclose((shuffled - original).flatten(1).norm(dim=1), delta.flatten(1).norm(dim=1), rtol=1e-4),
        "norm mismatch",
    )
    causal, blocked, _ = masks(reg, p["source"] + "-to-" + p["destination"], seed)
    variants = dict(
        clean=causal,
        remove=blocked,
        low=control_edges(causal, blocked, seed),
        distance=control_edges(causal, blocked, seed, g["distance_bin"]),
    )
    results = {}
    detail = []
    for name, mask in variants.items():
        for label, value in (("", None), ("_swap", donor), ("_shuffle", shuffled), ("_same", nuisance)):
            results[name + label] = replay(mask, value)
        if name != "clean":
            detail.append([int((causal & ~mask).sum()), int((causal & ~mask & ~blocked).sum())])
    drift = [
        error(native, results["clean"]),
        error(results["clean"], replay(causal, original)),
        error(results["remove_swap"], replay(blocked, donor, 0)),
    ]
    for name, mask in alternatives(reg, p, causal, rng).items():
        results[name] = replay(mask)
        results[name + "_swap"] = replay(mask, donor)
    width = b - a
    for name, interval in (("earlier", (a - width, a)), ("later", (b, b + width))):
        if interval[0] >= 0 and interval[1] <= pool_layer + 1:
            results[name] = replay(blocked, interval=interval)
            drift.append(error(native, replay(causal, interval=interval)))
    for layer in range(a, b):
        interval = (layer, layer + 1)
        for name, mask in variants.items():
            results[f"layer{layer}_{name}"] = replay(mask, interval=interval)
        drift.append(error(native, results[f"layer{layer}_clean"]))
    roi = np.stack([np.load(Path(p["roi_dir"]) / (row["id"] + ".npz"))["mask"] for row in block])
    counts = []
    merge = engine.proc.video_processor.merge_size
    for route, mask, bg, nk, nq in object_paths(reg, p, causal, roi, info[2][0], merge, rng):
        need(torch.equal(mask.sum(1), bg.sum(1)), "ROI edge counts")
        counts.append([nk, nq])
        results[route] = replay(mask)
        results[route + "_bg"] = replay(bg)
        if route.startswith(p["source"] + "."):
            results[route + "_swap"] = replay(mask, donor)
            results[route + "_bg_swap"] = replay(bg, donor)
    for route, mask, bg, nk, nq in object_paths(reg, p, causal, roi, info[2][0], merge, rng, exclusive=True):
        need(torch.equal(mask.sum(1), bg.sum(1)), "exclusive ROI edge counts")
        counts.append([nk, nq])
        results[route] = replay(mask)
        results[route + "_bg"] = replay(bg)
    drift.append(error(native, replay(causal)))
    return dict(
        residuals=np.stack([residuals[id(x)] for x in results.values()]),
        drift=np.array(drift),
        counts=np.array(counts),
        edges=np.array(detail),
        native=native.cpu().numpy(),
        **{k: v.cpu().numpy() for k, v in results.items()},
    )


def intervene(engine, c, selected, alternate, folder, fit, names, key):
    for i, (cluster, block) in enumerate(selected.items()):
        seed = c["seed"] + int(digest(cluster)[:8], 16)
        result = cached(
            folder, f"trial{i}", key, lambda: trial(engine(), c, block, alternate[cluster], names, fit, seed)
        )
        print("trial", i, cluster, result["drift"].max(), flush=True)
