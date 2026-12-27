"""Synthetic static 2x2 pilot builder + tiny generic image-pair probe runner."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from walllab.config.core import file_sha
from walllab.config.settings import SETTINGS

STATIC = SETTINGS["static"]
BUILD = STATIC["build"]
RUN = STATIC["run"]
PROMPT = PROMPT_LAND = STATIC["prompt"]
PROMPT_MISS = STATIC["prompt_miss"]
PARSE = STATIC["parse"]
TOKENS = STATIC["tokens"]
MAPS = STATIC["maps"]
OBS_LABELS = tuple(STATIC["obs_labels"])


def _norm1000(x: float, width: int = STATIC["size"]) -> int:
    return int(round(x / (width - 1) * 1000))


def _draw_center_marker(d: ImageDraw.ImageDraw, x: int, y: int):
    d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255), outline=(20, 20, 20), width=1)


def _draw_scene(
    path: Path,
    wall_side: str,
    wall_x: int,
    wall_w: int,
    floor_y: int,
    shape: str,
    color,
    obj_x: int | None,
    pad_x: int | None,
    pad_half: int,
    radius: int,
    gray: bool = False,
    center_markers: bool = True,
):
    w = h = STATIC["size"]
    if gray:
        Image.new("RGB", (w, h), (127, 127, 127)).save(path)
        return
    img = Image.new("RGB", (w, h), (244, 246, 249))
    d = ImageDraw.Draw(img)
    d.line([(0, floor_y), (w, floor_y)], fill=(185, 188, 194), width=2)
    # wall and its nearest vertical face
    d.rectangle(
        [wall_x - wall_w // 2, 32, wall_x + wall_w // 2, floor_y],
        fill=(139, 94, 52),
        outline=(90, 60, 34),
        width=2,
    )
    wall_face_x = wall_x - wall_w // 2 if wall_x > w // 2 else wall_x + wall_w // 2
    d.line([(wall_face_x, 32), (wall_face_x, floor_y)], fill=(55, 35, 20), width=3)
    # subtle vertical grain lines on wall
    for k in range(3):
        xx = wall_x - wall_w // 2 + 4 + k * 5
        d.line([(xx, 34), (xx, floor_y)], fill=(120, 80, 44), width=1)
    if pad_x is not None:
        pad_top = floor_y - 2 * pad_half
        d.rounded_rectangle(
            [pad_x - pad_half, pad_top, pad_x + pad_half, floor_y],
            radius=4,
            fill=(242, 205, 54),
            outline=(150, 115, 10),
            width=2,
        )
        if center_markers:
            _draw_center_marker(d, pad_x, floor_y - pad_half)
    if obj_x is not None:
        cy = floor_y - radius - 2
        box = [obj_x - radius, cy - radius, obj_x + radius, cy + radius]
        outline = (25, 25, 30)
        if shape == "circle":
            d.ellipse(box, fill=color, outline=outline, width=2)
        elif shape == "square":
            d.rectangle(box, fill=color, outline=outline, width=2)
        elif shape == "triangle":
            d.polygon(
                [(obj_x, cy - radius), (obj_x - radius, cy + radius), (obj_x + radius, cy + radius)],
                fill=color,
                outline=outline,
            )
        elif shape == "diamond":
            d.polygon(
                [(obj_x, cy - radius), (obj_x + radius, cy), (obj_x, cy + radius), (obj_x - radius, cy)],
                fill=color,
                outline=outline,
            )
        else:  # hexagon
            pts = [
                (obj_x + radius * math.cos(math.pi / 3 * k), cy + radius * math.sin(math.pi / 3 * k))
                for k in range(6)
            ]
            d.polygon(pts, fill=color, outline=outline)
        if center_markers:
            _draw_center_marker(d, obj_x, cy)
    img.save(path)


def build_synthetic_pilot(out_dir: Path, n_scenes: int = BUILD["n_scenes"], seed: int = BUILD["seed"]):
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    shapes = STATIC["shapes"]
    colors = list(map(tuple, STATIC["colors"]))
    pad_half = STATIC["pad_half"]
    radius = STATIC["radius"]
    cases = []
    scenes = []
    for i in range(n_scenes):
        wall_side = "right" if i % 2 == 0 else "left"
        wall_x = STATIC["wall_x"][wall_side]
        wall_w = STATIC["wall_width"]
        floor_y = STATIC["floor_y"]
        inner = wall_x - (wall_w // 2) if wall_side == "right" else wall_x + (wall_w // 2)
        dirx = -1 if wall_side == "right" else 1
        r_w = int(rng.integers(*STATIC["weak"]))
        delta = int(rng.integers(*STATIC["delta"]))
        r_s = r_w + delta
        # keep all centers away from wall and canvas edges
        need_lo = (inner + dirx * 6, inner + dirx * (r_s + 2))
        lo, hi = sorted(need_lo)
        assert 8 <= lo and hi <= 248, (wall_side, inner, r_w, r_s, lo, hi)
        shape = shapes[i % len(shapes)]
        color = colors[i % len(colors)]
        paths = {}
        object_centers = {}
        pad_centers = {}
        for e in ("weak", "strong"):
            p = img_dir / f"scene{i:02d}_early_{e}.png"
            R = r_w if e == "weak" else r_s
            x_obj = int(round(inner + dirx * R))
            object_centers[e] = x_obj
            _draw_scene(
                p,
                wall_side,
                wall_x,
                wall_w,
                floor_y,
                shape,
                color,
                obj_x=x_obj,
                pad_x=None,
                pad_half=pad_half,
                radius=radius,
            )
            paths[f"early_{e}"] = f"images/{p.name}"
        for late in ("near", "far"):
            p = img_dir / f"scene{i:02d}_late_{late}.png"
            D = r_w if late == "near" else r_s
            x_pad = int(round(inner + dirx * D))
            pad_centers[late] = x_pad
            _draw_scene(
                p,
                wall_side,
                wall_x,
                wall_w,
                floor_y,
                shape,
                color,
                obj_x=None,
                pad_x=x_pad,
                pad_half=pad_half,
                radius=radius,
            )
            paths[f"late_{late}"] = f"images/{p.name}"
        gray = img_dir / f"scene{i:02d}_gray.png"
        _draw_scene(
            gray,
            wall_side,
            wall_x,
            wall_w,
            floor_y,
            shape,
            color,
            obj_x=None,
            pad_x=None,
            pad_half=pad_half,
            radius=radius,
            gray=True,
        )
        paths["gray"] = f"images/{gray.name}"
        scene = dict(
            scene_id=f"scene{i:02d}",
            scene_index=i,
            wall_side=wall_side,
            wall_x=wall_x,
            wall_face_x=inner,
            dirx=dirx,
            floor_y=floor_y,
            shape=shape,
            color=list(color),
            r_weak=r_w,
            r_strong=r_s,
            pad_half=pad_half,
            object_radius=radius,
            object_width_px=2 * radius,
            pad_width_px=2 * pad_half,
            object_centers=object_centers,
            pad_centers=pad_centers,
            center_markers=True,
            images=paths,
        )
        scenes.append(scene)
        for e in ("weak", "strong"):
            R = r_w if e == "weak" else r_s
            for late in ("near", "far"):
                D = r_w if late == "near" else r_s
                truth = bool(abs(R - D) <= pad_half)
                x_obj = object_centers[e]
                x_pad = pad_centers[late]
                cases.append(
                    dict(
                        id=f"{scene['scene_id']}_E{e}_L{late}",
                        pair_id=scene["scene_id"],
                        condition="2x2",
                        scene_index=i,
                        e=e,
                        l=late,
                        image_a=paths[f"early_{e}"],
                        image_b=paths[f"late_{late}"],
                        truth=truth,
                        r_e=R,
                        d_l=D,
                        abs_gap=abs(R - D),
                        center_gap_px=abs(x_obj - x_pad),
                        object_center_x=x_obj,
                        pad_center_x=x_pad,
                        wall_face_x=inner,
                        truth_obs=dict(
                            A_obj=_norm1000(x_obj),
                            A_wall=_norm1000(inner),
                            B_pad=_norm1000(x_pad),
                            B_wall=_norm1000(inner),
                        ),
                    )
                )
        cases.append(
            dict(
                id=f"{scene['scene_id']}_gray",
                pair_id=scene["scene_id"],
                condition="gray",
                scene_index=i,
                e="gray",
                l="gray",
                image_a=paths["gray"],
                image_b=paths["gray"],
                truth=None,
                r_e=None,
                d_l=None,
                abs_gap=None,
                center_gap_px=None,
                object_center_x=None,
                pad_center_x=None,
                wall_face_x=None,
                truth_obs=None,
            )
        )
    manifest = dict(
        schema="wall_static_2x2_pilot_v2",
        n_scenes=n_scenes,
        seed=seed,
        prompt=PROMPT,
        labels=["Image A: ", " Image B: "],
        separator=" ",
        answer_tokens=TOKENS,
        answer_maps=MAPS,
        design=dict(
            factors=dict(E=["weak", "strong"], L=["near", "far"]),
            truth_rule="contact/YES iff early rebound distance R_E matches target pad distance D_L within pad_half; weak->near and strong->far are YES, cross cells NO",
            balance="18 YES / 18 NO across 4 cells x 9 scenes; gray truth=None",
            visual_design=dict(
                layout="equal_scale_center_marked_v2",
                pad_half=pad_half,
                object_radius=radius,
                object_width_px=2 * radius,
                pad_width_px=2 * pad_half,
                center_markers=True,
                wall_face_line=True,
                matched_center_gap_px=0,
                cross_center_gap_px=[74, 91],
            ),
        ),
        scenes=scenes,
        cases=cases,
    )
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


RULE_BASE = STATIC["rule_base"]
RULE_STYLES = tuple(STATIC["rule_questions"])


def rule_prompt(style: str, equal_yes: bool) -> str:
    if style not in RULE_STYLES:
        raise ValueError(f"unknown rule prompt style: {style}")
    return RULE_BASE + STATIC["rule_questions"][style][int(equal_yes)]


def make_rule_bipolar_manifest(src_path: Path, out_path: Path, style: str = STATIC["style"]):
    if style not in RULE_STYLES:
        raise ValueError(f"unknown rule prompt style: {style}")
    src = json.loads(Path(src_path).read_text())
    cases = []
    for c in src["cases"]:
        for pol, equal_yes in (("pos", True), ("neg", False)):
            prompt = rule_prompt(style, equal_yes)
            nc = dict(c)
            nc["id"] = f"{c['id']}_{pol}"
            nc["polarity"] = pol
            nc["prompt"] = prompt
            if c.get("truth") is not None:
                nc["truth"] = bool(c["truth"]) if pol == "pos" else (not bool(c["truth"]))
            cases.append(nc)
    out = dict(src)
    out["cases"] = cases
    out["prompt_style"] = style
    out["prompt_equal_yes"] = rule_prompt(style, True)
    out["prompt_diff_yes"] = rule_prompt(style, False)
    out["design"] = dict(
        src.get("design", {}),
        polarity="equal->YES vs different->YES with explicit horizontal-distance equality rule; paired score cancels YES/NO bias and removes land/miss semantic prior",
        prompt_style=style,
    )
    Path(out_path).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def make_bipolar_manifest(src_path: Path, out_path: Path):
    src = json.loads(Path(src_path).read_text())
    cases = []
    for c in src["cases"]:
        for pol, prompt in (("pos", PROMPT_LAND), ("neg", PROMPT_MISS)):
            nc = dict(c)
            nc["id"] = f"{c['id']}_{pol}"
            nc["polarity"] = pol
            nc["prompt"] = prompt
            if c.get("truth") is not None:
                nc["truth"] = bool(c["truth"]) if pol == "pos" else (not bool(c["truth"]))
            cases.append(nc)
    out = dict(src)
    out["cases"] = cases
    out["prompt_land"] = PROMPT_LAND
    out["prompt_miss"] = PROMPT_MISS
    out["design"] = dict(
        src.get("design", {}),
        polarity="each unit asked both land-on (pos) and miss (neg) YES/NO questions; paired score cancels global YES/NO bias",
    )
    Path(out_path).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _answer_spec(
    max_new_tokens: int = RUN["max_new_tokens"],
    greedy: bool = False,
    temperature: float = RUN["temperature"],
    top_p: float = RUN["top_p"],
    top_k: int = RUN["top_k"],
    no_repeat_ngram_size: int = RUN["no_repeat_ngram_size"],
    seed: int = RUN["seed"],
    stop_strings=(),
    samples: int = RUN["samples"],
    batch: int = RUN["batch"],
):
    return dict(
        scoring="generate",
        tokens=TOKENS,
        maps_to=MAPS,
        max_new_tokens=int(max_new_tokens),
        greedy=bool(greedy),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        repetition_penalty=STATIC["repetition_penalty"],
        no_repeat_ngram_size=int(no_repeat_ngram_size),
        stop_strings=list(stop_strings),
        seed=int(seed),
        parse=PARSE,
        batch=int(batch),
        samples=int(samples),
    )


def _extract_answer(text: str, spec: dict):
    """Parse the final answer after the last closing think tag; do not parse thought text."""
    surface = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    surface = surface.strip()
    if not surface:
        return None, "unparsed"
    hits = []
    for pat in (
        r"(?is)\b(?:final\s+)?answer\s*[:：]\s*\**\s*(YES|NO)\b",
        r"(?is)\b(?:answer\s+is|is\s+the\s+answer)\s*[:：]?\s*\**\s*(YES|NO)\b",
    ):
        hits.extend(re.finditer(pat, surface))
    if hits:
        got = sorted(hits, key=lambda m: m.start())[-1].group(1).upper()
    else:
        lines = [ln.strip() for ln in surface.splitlines() if ln.strip()]
        if not lines:
            return None, "unparsed"
        tail = lines[-1]
        m = re.fullmatch(r"[*_`\"'\s]*(YES|NO)[*_`\"'.\s!]*", tail, re.I)
        if not m:
            return None, "unparsed"
        got = m.group(1).upper()
    for tok in spec["tokens"]:
        if tok.upper() == got:
            return tok, "parsed"
    return None, "unparsed"


def _parse_obs(text: str):
    surface = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    m = re.search(
        r"OBS\s*:\s*A_obj\s*=\s*(\d+)\s*[,;]?\s*A_wall\s*=\s*(\d+)\s*[,;]?\s*"
        r"B_pad\s*=\s*(\d+)\s*[,;]?\s*B_wall\s*=\s*(\d+)",
        surface,
        re.I | re.S,
    )
    if not m:
        m = re.search(r"OBS\s*:\s*(?:\d+)[^\d]+(?:\d+)[^\d]+(?:\d+)[^\d]+(?:\d+)", surface, re.I)
        return None
    return {k: int(v) for k, v in zip(OBS_LABELS, m.groups())}


def _collapse_rows(raw_rows, samples: int):
    if samples <= 1:
        return raw_rows
    groups = defaultdict(list)
    for r in raw_rows:
        groups[(r.get("case_id", r["id"]), r.get("polarity"))].append(r)
    out = []
    for _, grp in groups.items():
        grp = sorted(grp, key=lambda r: r.get("sample_idx", 0))
        first = dict(grp[0])
        answers = [r["answer"] for r in grp if r["answer"] is not None]
        cnt = Counter(answers)
        if not cnt:
            maj = None
        else:
            top = cnt.most_common()
            maj = None if len(top) > 1 and top[0][1] == top[1][1] else top[0][0]
        first["answer"] = maj
        first["status"] = "parsed" if maj else "unparsed"
        first["sample_answers"] = [r["answer"] for r in grp]
        first["sample_agreement"] = float(max(cnt.values()) / len(grp)) if cnt else 0.0
        first["new_tokens"] = float(np.mean([r["new_tokens"] for r in grp]))
        out.append(first)
    return out


def _generation_stats(raw_rows, spec: dict):
    toks = [r["new_tokens"] for r in raw_rows]
    n = len(raw_rows)
    parsed = sum(r["status"] == "parsed" for r in raw_rows)
    capped = sum(r["new_tokens"] >= int(spec["max_new_tokens"]) for r in raw_rows)
    stats = dict(
        samples=int(spec.get("samples", 1)),
        rows=n,
        parsed=int(parsed),
        unparsed=int(n - parsed),
        parse_rate=float(parsed / n) if n else None,
        capped=int(capped),
        capped_rate=float(capped / n) if n else None,
        mean_new_tokens=float(np.mean(toks)) if toks else None,
        median_new_tokens=float(np.median(toks)) if toks else None,
    )
    if int(spec.get("samples", 1)) > 1:
        groups = defaultdict(list)
        for r in raw_rows:
            groups[r.get("case_id", r["id"])].append(r)
        agreements = []
        consistent = 0
        for grp in groups.values():
            answers = [r["answer"] for r in grp if r["answer"] is not None]
            cnt = Counter(answers)
            if cnt:
                agreements.append(max(cnt.values()) / len(grp))
                consistent += int(len(cnt) == 1 and len(answers) == len(grp))
        stats["sample_mean_agreement"] = float(np.mean(agreements)) if agreements else None
        stats["sample_consistent_cases"] = int(consistent)
        stats["sample_total_cases"] = len(groups)
    return stats


def _obs_stats(rows):
    sub = [r for r in rows if r.get("condition") == "2x2" and r.get("truth_obs") and r.get("obs")]
    if not sub:
        return None
    errs = [abs(r["obs"][k] - r["truth_obs"][k]) for r in sub for k in OBS_LABELS]
    return dict(
        n=len(sub),
        mae=float(np.mean(errs)),
        per_key_mae={
            k: float(np.mean([abs(r["obs"][k] - r["truth_obs"][k]) for r in sub])) for k in OBS_LABELS
        },
    )


def run_probe(
    manifest_path: Path,
    out_dir: Path,
    model_path: Path,
    batch: int = RUN["batch"],
    resume: bool = False,
    max_new_tokens: int = RUN["max_new_tokens"],
    greedy: bool = False,
    temperature: float = RUN["temperature"],
    top_p: float = RUN["top_p"],
    top_k: int = RUN["top_k"],
    no_repeat_ngram_size: int = RUN["no_repeat_ngram_size"],
    samples: int = RUN["samples"],
    seed: int = RUN["seed"],
    stop_strings=(),
    prefill_closed_think: bool = False,
):
    import torch

    from walllab.data.cohort import pixels
    from walllab.inference.backend import Qwen, prepare_generate

    manifest = json.loads(Path(manifest_path).read_text())
    root = Path(manifest_path).parent
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = max(1, int(samples))
    spec = _answer_spec(
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        no_repeat_ngram_size=no_repeat_ngram_size,
        seed=seed,
        stop_strings=stop_strings,
        samples=samples,
        batch=batch,
    )
    settings = dict(
        path=str(model_path), dtype="bfloat16", attention="sdpa", min_free_gib=STATIC["min_free_gib"]
    )
    model_abs = Path(model_path).resolve()
    engine = Qwen(settings, model_abs)
    proc = engine.proc
    tok = proc.tokenizer
    images = {}
    for c in manifest["cases"]:
        for key in ("image_a", "image_b"):
            rel = c[key]
            if rel not in images:
                arr = np.asarray(Image.open(root / rel).convert("RGB"), dtype=np.uint8)
                images[rel] = arr
    existing = []
    pred_path = out_dir / "predictions.jsonl"
    if resume and pred_path.exists():
        existing = [json.loads(late) for late in pred_path.read_text().splitlines() if late.strip()]
    done_ids = {r["id"] for r in existing}
    feed_cache = {}
    feeds = []
    meta = []
    for c in manifest["cases"]:
        for sample_idx in range(samples):
            row_id = c["id"] if samples == 1 else f"{c['id']}__s{sample_idx}"
            if row_id in done_ids:
                continue
            if c["id"] not in feed_cache:
                a = images[c["image_a"]]
                b = images[c["image_b"]]
                media = [
                    dict(kind="image", rgb=a, sha=pixels(a), indices=[0], local=[0], fps=30),
                    dict(kind="image", rgb=b, sha=pixels(b), indices=[0], local=[0], fps=30),
                ]
                mi = dict(
                    prompt=c.get("prompt", manifest["prompt"]),
                    media=media,
                    labels=manifest["labels"],
                    tokens=TOKENS,
                    separator=manifest["separator"],
                )
                feed, receipt = prepare_generate(
                    proc, mi, assistant_prefill="</think>\n\n" if prefill_closed_think else None
                )
                feed_cache[c["id"]] = (feed, receipt)
            feed, receipt = feed_cache[c["id"]]
            feeds.append(feed)
            meta.append((c, sample_idx, row_id, receipt))
    rows = list(existing)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    from itertools import groupby

    def group_key(i):
        f = feeds[i]
        return (tuple(int(x) for x in f["input_ids"].shape), meta[i][1])

    order = sorted(range(len(feeds)), key=group_key)
    mode = "a" if (resume and existing) else "w"
    total = len(feeds)
    done = 0
    with pred_path.open(mode, encoding="utf-8") as out:
        for (_, sample_idx), grp in groupby(order, key=group_key):
            idx_group = list(grp)
            for start in range(0, len(idx_group), batch):
                idxs = idx_group[start : start + batch]
                chunk_feeds = [feeds[i] for i in idxs]
                chunk_meta = [meta[i] for i in idxs]
                batch_seed = int(spec["seed"]) + int(sample_idx) * STATIC["batch_stride"]
                torch.manual_seed(batch_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(batch_seed)
                out_ids = engine.generate(chunk_feeds, spec)
                nlen = chunk_feeds[0]["input_ids"].shape[1]
                for (c, sample_idx, row_id, receipt), ids in zip(chunk_meta, out_ids):
                    gen = ids[nlen:]
                    nz = (gen != pad_id).nonzero(as_tuple=False)
                    actual = int(nz[-1].item()) + 1 if len(nz) else 0
                    text = tok.decode(gen[:actual], skip_special_tokens=False).split("<|im_end|>")[0].strip()
                    answer, status = _extract_answer(text, spec)
                    row = dict(
                        id=row_id,
                        case_id=c["id"],
                        sample_idx=sample_idx,
                        pair_id=c["pair_id"],
                        condition=c["condition"],
                        scene_index=c["scene_index"],
                        e=c["e"],
                        l=c["l"],
                        truth=c["truth"],
                        answer=answer,
                        status=status,
                        new_tokens=actual,
                        polarity=c.get("polarity"),
                        prompt=c.get("prompt", manifest.get("prompt")),
                        obs=_parse_obs(text),
                        truth_obs=c.get("truth_obs"),
                        object_center_x=c.get("object_center_x"),
                        pad_center_x=c.get("pad_center_x"),
                        wall_face_x=c.get("wall_face_x"),
                        center_gap_px=c.get("center_gap_px"),
                        text=text,
                        image_a=c["image_a"],
                        image_b=c["image_b"],
                        image_a_sha=receipt["pixel_hashes"][0],
                        image_b_sha=receipt["pixel_hashes"][1],
                        input_ids_sha256=receipt["input_ids_sha256"],
                    )
                    rows.append(row)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                done += len(idxs)
                print(f"generated {done}/{total}", flush=True)
    raw_rows = list(rows)
    rows = _collapse_rows(raw_rows, samples)
    gen_stats = _generation_stats(raw_rows, spec)
    obs_stats = _obs_stats(rows)
    run_meta = dict(
        manifest=str(Path(manifest_path).resolve()),
        manifest_sha=file_sha(Path(manifest_path)),
        model=str(model_abs),
        prompt_style=manifest.get("prompt_style"),
        torch=torch.__version__,
        transformers=__import__("transformers").__version__,
        gpu=torch.cuda.get_device_name(0),
        batch=batch,
        samples=samples,
        max_new_tokens=int(max_new_tokens),
        greedy=bool(greedy),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        no_repeat_ngram_size=int(no_repeat_ngram_size),
        stop_strings=list(stop_strings),
        seed=int(seed),
        prefill_closed_think=bool(prefill_closed_think),
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    # metrics: bipolar branch if polarity field present
    def sem(row):
        if row["answer"] is None:
            return None
        return row["answer"] == "YES"

    if any(r.get("polarity") for r in rows):
        main = [r for r in rows if r["condition"] == "2x2"]
        gray = [r for r in rows if r["condition"] == "gray"]
        cells = {}
        for r in main:
            cells.setdefault((r["pair_id"], r["e"], r["l"]), {})[r["polarity"]] = r
        cell_rows = []
        by_scene = defaultdict(list)
        patterns = Counter()
        for (pid, e, late), d in cells.items():
            pr = d.get("pos")
            nr = d.get("neg")
            pat = (pr["answer"] if pr else None, nr["answer"] if nr else None)
            patterns[pat] += 1
            okp = bool(pr and sem(pr) is not None and sem(pr) == pr["truth"])
            okn = bool(nr and sem(nr) is not None and sem(nr) == nr["truth"])
            score = (float(okp) + float(okn)) / 2.0
            rec = dict(
                pair_id=pid,
                e=e,
                l=late,
                pos_answer=pat[0],
                neg_answer=pat[1],
                pos_correct=okp,
                neg_correct=okn,
                paired_score=score,
                both_correct=okp and okn,
                both_wrong=(not okp) and (not okn),
                opposite=(pat[0] is not None and pat[1] is not None and pat[0] != pat[1]),
            )
            cell_rows.append(rec)
            by_scene[pid].append(rec)
        scores = [r["paired_score"] for r in cell_rows]
        scene_means = {pid: float(np.mean([r["paired_score"] for r in v])) for pid, v in by_scene.items()}
        sv = list(scene_means.values())
        rng = np.random.default_rng(STATIC["stats"]["seed"])
        ci = (
            np.quantile(
                np.array(sv)[rng.integers(0, len(sv), (STATIC["stats"]["draws"], len(sv)))].mean(1),
                STATIC["stats"]["quantiles"],
            ).tolist()
            if sv
            else None
        )

        def edge(vals, key):
            by = {(r["e"], r["l"]): r for r in vals}
            out = []
            if key == "early":
                for late in ("near", "far"):
                    out.append(by[("weak", late)]["both_correct"] and by[("strong", late)]["both_correct"])
            else:
                for e in ("weak", "strong"):
                    out.append(by[(e, "near")]["both_correct"] and by[(e, "far")]["both_correct"])
            return out

        early = [x for pid, v in by_scene.items() for x in edge(v, "early")]
        late = [x for pid, v in by_scene.items() for x in edge(v, "late")]
        gray_cells = {}
        for r in gray:
            gray_cells.setdefault(r["pair_id"], {})[r["polarity"]] = r
        gray_patterns = Counter()
        gray_opposite = 0
        for pid, d in gray_cells.items():
            a = d.get("pos", {}).get("answer")
            b = d.get("neg", {}).get("answer")
            gray_patterns[(a, b)] += 1
            gray_opposite += int(a is not None and b is not None and a != b)
        per_cell = {}
        for e in ("weak", "strong"):
            for late in ("near", "far"):
                sub = [r for r in cell_rows if r["e"] == e and r["l"] == late]
                per_cell[f"E{e}_L{late}"] = dict(
                    n=len(sub),
                    paired_score_mean=float(np.mean([r["paired_score"] for r in sub])),
                    both_correct=sum(r["both_correct"] for r in sub),
                    opposite=sum(r["opposite"] for r in sub),
                    pos_choice=dict(Counter(r["pos_answer"] for r in sub)),
                    neg_choice=dict(Counter(r["neg_answer"] for r in sub)),
                )
        metrics = dict(
            schema="wall_static_2x2_bipolar_metrics_v2",
            model=str(model_abs),
            prompt_style=manifest.get("prompt_style"),
            rows=len(raw_rows),
            main_calls=len(main),
            gray_calls=len(gray),
            generation=gen_stats,
            obs=obs_stats,
            main_paired_accuracy=float(np.mean(scores)) if scores else None,
            scene_mean=float(np.mean(sv)) if sv else None,
            scene_ci95=ci,
            cell_patterns={str(k): v for k, v in patterns.items()},
            cells_both_correct=sum(r["both_correct"] for r in cell_rows),
            cells_both_wrong=sum(r["both_wrong"] for r in cell_rows),
            cells_opposite=sum(r["opposite"] for r in cell_rows),
            scene_all4_both_correct=sum(all(c["both_correct"] for c in v) for v in by_scene.values()),
            early_swap_edges_both_correct=int(sum(early)),
            early_swap_total=len(early),
            late_swap_edges_both_correct=int(sum(late)),
            late_swap_total=len(late),
            main_choices_pos=dict(Counter(r["answer"] for r in main if r["polarity"] == "pos")),
            main_choices_neg=dict(Counter(r["answer"] for r in main if r["polarity"] == "neg")),
            gray_patterns={str(k): v for k, v in gray_patterns.items()},
            gray_opposite=gray_opposite,
            gray_total=len(gray_cells),
            per_cell=per_cell,
            run=run_meta,
        )
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
        (out_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
        return metrics
    main = [r for r in rows if r["condition"] == "2x2"]
    gray = [r for r in rows if r["condition"] == "gray"]
    correct = [sem(r) == r["truth"] for r in main]
    by_scene = defaultdict(list)
    for r, ok in zip(main, correct):
        by_scene[r["pair_id"]].append((r, bool(ok)))
    all4 = sum(all(ok for _, ok in v) for v in by_scene.values())

    def edge_correct(cell):
        return all(ok for _, ok in cell)

    early_edges = []
    late_edges = []
    for pid, vals in by_scene.items():
        m = {(r["e"], r["l"]): (r, ok) for r, ok in vals}
        for late in ("near", "far"):
            early_edges.append(edge_correct([m[("weak", late)], m[("strong", late)]]))
        for e in ("weak", "strong"):
            late_edges.append(edge_correct([m[(e, "near")], m[(e, "far")]]))
    early_flip = []
    for pid, vals in by_scene.items():
        m = {(r["e"], r["l"]): r["answer"] for r, _ in vals}
        for late in ("near", "far"):
            a, b = m[("weak", late)], m[("strong", late)]
            early_flip.append(a is not None and b is not None and a != b)
    metrics = dict(
        schema="wall_static_2x2_pilot_metrics_v2",
        model=str(model_abs),
        prompt_style=manifest.get("prompt_style"),
        rows=len(raw_rows),
        main_calls=len(main),
        gray_calls=len(gray),
        generation=gen_stats,
        obs=obs_stats,
        main_correct=int(sum(bool(x) for x in correct)),
        main_accuracy=float(np.mean(correct)) if main else None,
        scene_all4=all4,
        n_scenes=len(by_scene),
        early_swap_both_correct=int(sum(early_edges)),
        early_swap_total=len(early_edges),
        late_swap_both_correct=int(sum(late_edges)),
        late_swap_total=len(late_edges),
        early_swap_answer_flips=int(sum(early_flip)),
        early_swap_answer_flip_total=len(early_flip),
        main_choices=dict(Counter(r["answer"] for r in main)),
        gray_choices=dict(Counter(r["answer"] for r in gray)),
        per_cell={
            f"E{e}_L{late}": dict(
                n=sum(r["e"] == e and r["l"] == late for r in main),
                correct=int(sum(ok for r, ok in zip(main, correct) if r["e"] == e and r["l"] == late)),
            )
            for e in ("weak", "strong")
            for late in ("near", "far")
        },
        run=run_meta,
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    return metrics


def parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--n-scenes", type=int, default=BUILD["n_scenes"])
    b.add_argument("--seed", type=int, default=BUILD["seed"])
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default=RUN["model"])
    r.add_argument("--batch", type=int, default=RUN["batch"])
    r.add_argument("--resume", action="store_true")
    r.add_argument("--max-new-tokens", type=int, default=RUN["max_new_tokens"])
    r.add_argument("--greedy", action="store_true")
    r.add_argument("--temperature", type=float, default=RUN["temperature"])
    r.add_argument("--top-p", type=float, default=RUN["top_p"])
    r.add_argument("--top-k", type=int, default=RUN["top_k"])
    r.add_argument("--no-repeat-ngram-size", type=int, default=RUN["no_repeat_ngram_size"])
    r.add_argument("--samples", type=int, default=RUN["samples"])
    r.add_argument("--seed", type=int, default=RUN["seed"])
    r.add_argument(
        "--stop-on-answer",
        action="store_true",
        help="use legacy stop strings; default leaves thoughts intact and parses after </think>",
    )
    r.add_argument(
        "--prefill-closed-think",
        action="store_true",
        help="append an empty closed think block to force direct final-answer generation",
    )
    bp = sub.add_parser("bipolar")
    bp.add_argument("--src", required=True)
    bp.add_argument("--out", required=True)
    rb = sub.add_parser("rule-bipolar")
    rb.add_argument("--src", required=True)
    rb.add_argument("--out", required=True)
    rb.add_argument("--style", choices=RULE_STYLES, default=STATIC["style"])
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "build":
        m = build_synthetic_pilot(Path(a.out), a.n_scenes, a.seed)
        print(json.dumps(dict(cases=len(m["cases"]), scenes=len(m["scenes"])), ensure_ascii=False))
    elif a.cmd == "bipolar":
        m = make_bipolar_manifest(Path(a.src), Path(a.out))
        print(json.dumps(dict(cases=len(m["cases"]), scenes=len(m["scenes"])), ensure_ascii=False))
    elif a.cmd == "rule-bipolar":
        m = make_rule_bipolar_manifest(Path(a.src), Path(a.out), a.style)
        print(json.dumps(dict(cases=len(m["cases"]), scenes=len(m["scenes"])), ensure_ascii=False))
    else:
        stop_strings = (
            ["\nANSWER: YES", "\nANSWER: NO", "ANSWER: YES", "ANSWER: NO"] if a.stop_on_answer else ()
        )
        metrics = run_probe(
            Path(a.manifest),
            Path(a.out),
            Path(a.model),
            a.batch,
            a.resume,
            max_new_tokens=a.max_new_tokens,
            greedy=a.greedy,
            temperature=a.temperature,
            top_p=a.top_p,
            top_k=a.top_k,
            no_repeat_ngram_size=a.no_repeat_ngram_size,
            samples=a.samples,
            seed=a.seed,
            stop_strings=stop_strings,
            prefill_closed_think=a.prefill_closed_think,
        )
        print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
