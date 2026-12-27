"""Factor-isolated prompts and crossed single-factor residual interventions."""

import re

import numpy as np
import torch

from walllab.analysis import counterfactual as cf
from walllab.analysis import trace
from walllab.analysis.calibration import pin
from walllab.analysis.confirmation import build_plan
from walllab.analysis.residual import positions, prefill
from walllab.config.core import HOME, digest, fields, file_sha, need, read
from walllab.config.settings import PATHS, PHYSICAL
from walllab.inference.backend import model_receipt, prepare


def validate(cfg):
    s = cfg["composition"]
    fields(
        s,
        "previous previous_sha256 exclusions source simulator_seed simulator_sha256 groups gravity tolerance_m factor_layer downstream_layer patch_regions prompts",
    )
    h = cfg["hidden_states"]
    need(
        not cfg["smoke"]
        and not ({"followup", "calibration"} & cfg.keys())
        and not cfg["attention_knockout"]["layers"]
        and cfg["linear_probe"]["enabled"]
        and cfg["linear_probe"]["targets"] == ["strength", "pad_far", "contact"]
        and not cfg["linear_probe"]["cross_time"]
        and h["regions"] == trace.REGIONS
        and s["factor_layer"] in h["layers"]
        and s["downstream_layer"] in h["layers"]
        and len(cfg["activation_patching"]["layers"]) == 1
        and cfg["activation_patching"]["layers"][0] < s["downstream_layer"]
        and s["patch_regions"] == ["early", "late"]
        and set(s["prompts"]) == set(s["patch_regions"])
        and all(
            len(q) == 2 and q[0] != q[1] and all(isinstance(x, str) and x for x in q)
            for q in s["prompts"].values()
        )
        and type(s["groups"]) is int
        and s["groups"] > 0
        and re.fullmatch(r"[\w-]+", s["source"]),
        "invalid composition protocol",
    )


def archive(cfg, name):
    root = HOME / cfg["composition"]["previous"]
    folder = root.parent / name
    hashes = read(folder / "hashes.json")
    for key in ("features.npy", "samples.json", "run.json"):
        need(file_sha(folder / key) == hashes[key], "training archive changed")
    meta = read(folder / "run.json")
    need(
        meta["plan_sha256"] == digest(read(root))
        and meta["model"] == name
        and meta["experiment"]["models"][name] == cfg["models"][name]
        and meta["experiment"]["hidden_states"] == cfg["hidden_states"],
        "archive metadata",
    )
    return folder, hashes, meta["weights"]


def preflight(cfg, d):
    from transformers import AutoProcessor

    s = cfg["composition"]
    src = trace.ROOT / s["source"] / PATHS["scene_manifest"]
    need(read(src)["program"] == s["simulator_sha256"], "scene generator changed")
    proc = AutoProcessor.from_pretrained(
        HOME / next(iter(cfg["models"].values()))["path"], local_files_only=True
    )
    plan = build_plan(dict(followup=dict(s, sha256=file_sha(src))), proc)
    groups = {k: v for k, v in plan["groups"].items() if v[0]["source"] == s["source"]}
    need(len(groups) == s["groups"], "missing factorial")

    def keys(groups):
        return {
            val
            for rows in groups.values()
            for x in rows
            for val in (
                x["family"],
                x["sha"],
                *x["inputs"]["M_mid"]["raw"][::2],
                *x["inputs"]["M_mid"]["processed"][::2],
            )
        }

    fresh = keys(groups)
    for p, sha in s["exclusions"].items():
        need(
            file_sha(HOME / p) == sha and fresh.isdisjoint(keys(read(HOME / p)["groups"])),
            "historical overlap",
        )
    weights, archives = {}, {}
    for name, m in cfg["models"].items():
        _, archives[name], weights[name] = archive(cfg, name)
        need(
            weights[name] == model_receipt(HOME / m["path"], HOME / m["adapter"] if "adapter" in m else None),
            "weights changed",
        )
    pin(
        d / "plan.json",
        dict(
            config=digest(cfg),
            groups=groups,
            weights=weights,
            archives=archives,
            source=file_sha(src),
            max_error_m=plan["max_error_m"],
        ),
    )
    print("verified", len(groups), "new families", plan["max_error_m"], flush=True)


def ask(engine, row, v, region, questions, cache):
    rgb = cf.load_video(row, v)
    if region == "early":
        rgb[cf.RESET :] = PHYSICAL["gray"]
    else:
        rgb[: cf.EARLY_END] = PHYSICAL["gray"]
    key = (region, cf.pixels(rgb))
    if key not in cache:
        logits = []
        for prompt in questions:
            feed, receipt = prepare(
                engine.proc,
                dict(
                    media=[dict(kind="video", rgb=rgb, local=row["indices"], fps=cf.FPS)],
                    prompt=prompt,
                    labels=[""],
                    separator="\n",
                    tokens=["YES", "NO"],
                ),
            )
            logits.append(engine.score(feed, receipt["answer_ids"]))
        cache[key] = dict(pixels=key[1], logits=logits)
    return cache[key]


def run_block(engine, rows, layers, patch_layers, cfg):
    s = cfg["composition"]
    (layer,) = patch_layers
    post = s["downstream_layer"]
    samples, features, effects = [], [], []
    cache, answers = {}, {}
    for v in trace.VIEWS:
        for r in rows:
            feed, ids, spans, sig = trace.encode(engine.proc, r, v)
            need(sig == r["inputs"][v], "input drift")
            regions = positions(spans, feed.input_ids.shape[1])
            regions["question"] = trace.question_positions(
                feed.input_ids[0].tolist(),
                engine.proc.tokenizer.encode(trace.PROMPT, add_special_tokens=False),
            )
            need(
                list(regions) == trace.REGIONS and min(regions["question"]) > max(regions["late"]),
                "prompt alignment",
            )
            inputs = (engine.model, feed, ids, regions)
            logits, states, bank = prefill(*inputs, layers=layers, save_region=tuple(s["patch_regions"]))
            features.extend(states[index].numpy() for index in layers)
            prompts = {k: ask(engine, r, v, k, qs, answers) for k, qs in s["prompts"].items()}
            samples.append(
                dict(
                    **{k: r[k] for k in ("family", "i", "split", "gold", "pad", "strength")},
                    view=v,
                    logits=logits,
                    input_sha256=digest(sig),
                    prompts=prompts,
                )
            )
            cache[v, r["strength"], r["pad"]] = (inputs, logits, bank[layer], r)
    need(len(answers) == 5, "isolated factor leakage")
    for (v, strength, pad), (args, base, bank, r) in cache.items():
        alt = "NEAR" if pad == "FAR" else "FAR"
        need(torch.equal(bank["early"], cache[v, strength, alt][2]["early"]), "early leakage")
        if v == "B3":
            other = cache[v, 1 - strength, pad]
            need(other[1] == base and all(torch.equal(other[2][k], bank[k]) for k in bank), "blank drift")
            need(prefill(*args, patch=(layer, "early", other[2]["early"]))[0] == base, "blank patch drift")
            continue
        for region in s["patch_regions"]:
            donor_key = (v, 1 - strength, pad) if region == "early" else (v, strength, alt)
            _, donor_logits, source, other = cache[donor_key]
            need(other["gold"] != r["gold"], "donor must flip label")
            own = bank[region]
            donor = source[region]
            need(prefill(*args, patch=(layer, region, own))[0] == base, "self patch drift")
            seed = cfg["statistics"]["seed"] + r["block"]
            record = dict(
                recipient=r["i"],
                donor=other["i"],
                region=region,
                layer=layer,
                seed=seed,
                baseline=base,
                donor_baseline=donor_logits,
            )
            for label, state in (("patched", donor), ("shuffled", trace.shuffled_delta(own, donor, seed))):
                out, hidden, _ = prefill(*args, patch=(layer, region, state), layers=[post], save_region=None)
                record[label] = out
                features.append(hidden[post].numpy())
            effects.append(record)
        need(prefill(*args)[0] == base, "patch cleanup")
    return samples, np.stack(features), effects
