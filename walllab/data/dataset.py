"""Dataset construction and SFT data loading for WallLab.

Combines the frozen Stage-1 pilot builder (Physion manifest, programmatic labels,
views/prompts) with the runtime SFT dataset/collator/dataloaders. Config validation,
preflight, dry-run and model training live in ``walllab.train``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

from walllab.config.core import file_sha, need, read, write
from walllab.config.settings import PHYSICAL, SETTINGS, location
from walllab.data.cohort import PhysionArrays, mask
from walllab.data.sft import DEFAULT_INTERPOLATION as DEFAULT_INTERPOLATION
from walllab.data.sft import GENERATION_MARKER as GENERATION_MARKER
from walllab.data.sft import INSTRUCT_GENERATION_MARKER as INSTRUCT_GENERATION_MARKER
from walllab.data.sft import RESIZE_MODES as RESIZE_MODES
from walllab.data.sft import VIDEO_FPS as VIDEO_FPS
from walllab.data.sft import SFTCollator as SFTCollator
from walllab.data.sft import SFTDataset as SFTDataset
from walllab.data.sft import _apply_cue_highlight as _apply_cue_highlight
from walllab.data.sft import assistant_target_text as assistant_target_text
from walllab.data.sft import build_dataloaders as build_dataloaders
from walllab.data.sft import make_sft_dataset as make_sft_dataset
from walllab.data.sft import processor_media_kwargs as processor_media_kwargs
from walllab.data.sft import render_media as render_media

PILOT = SETTINGS["pilot"]
WINDOWS = PILOT["windows"]
STATIC_OFFSET = WINDOWS["static"][0]
HIDE_END = PHYSICAL["original_cuts"][1]


def collision_indices(entry, offsets):
    """Resolve inclusive offsets around the first wall hit."""
    lo, hi = offsets
    need(lo <= hi, "invalid collision window")
    return list(range(entry["impact"] + lo, entry["impact"] + hi + 1))


DEFAULT_SUBSET = location("subset")
WALL_SCALE = np.array(PILOT["wall_scale"])
W, H = PHYSICAL["size"]
MIN_AREA = PILOT["min_area"]
SHAPES = PILOT["shapes"]
POSITIVE = set(PILOT["positive"])
_ACTIVE_USAGE = None
_USAGE_CAP = PILOT["usage_cap"]


def _cand_tids(c):
    if "trial_ids" in c:
        return list(c["trial_ids"])
    return [c["trial"]["trial_id"]]


def _can_use_tids(tids, extra=1):
    return _ACTIVE_USAGE is None or all(_ACTIVE_USAGE[t] + extra <= _USAGE_CAP for t in tids)


def _use_tids(tids, extra=1):
    if _ACTIVE_USAGE is not None:
        for t in tids:
            _ACTIVE_USAGE[t] += extra


PLAN = PILOT["plan"]
PROMPTS = PILOT["prompts"]


def rng_for(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def resolve(subset_root, rel):
    p = (Path(subset_root) / rel).resolve()
    need(p.is_relative_to(Path(subset_root).resolve()), f"path escapes subset root: {rel}")
    return p


def _normal_from_collision(frames, first, target_id, wall_id):
    for frame in range(first, min(first + 2, len(frames))):
        c = frames[f"{frame:04d}"]["collisions"]
        for idx, (pair, state) in enumerate(zip(c["object_ids"], c["states"])):
            if set(map(int, pair)) == {target_id, wall_id} and state == b"enter":
                if idx >= len(c["contacts"]):
                    idx = 0
                n = np.asarray(c["contacts"][idx][0], float)
                norm = float(np.linalg.norm(n))
                if norm > 1e-8:
                    return n / norm
    return None


_MASKS_CACHE = {}
_CENT_CACHE = {}


def load_masks(video_path):
    video_path = Path(video_path)
    key = str(video_path)
    if key not in _MASKS_CACHE:
        stem = video_path.name.removesuffix("_img.mp4")
        p = video_path.with_name(stem + "_id.json")
        need(p.exists(), f"missing id.json: {p}")
        _MASKS_CACHE[key] = json.loads(p.read_text())
    return _MASKS_CACHE[key]


def centroid_from_masks(masks, frame, obj_index):
    rows = masks.get(f"{frame:04d}", [])
    mm = mask(rows, obj_index)
    if mm is None:
        return None
    ys, xs = np.where(mm)
    if len(xs) < MIN_AREA:
        return None
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def inspect_trial(subset_root, pool, pkl_path):
    root = Path(subset_root)
    video_rel = (
        pool
        + "/bouncy_wall_pp/"
        + str(pkl_path.relative_to(root / pool / "bouncy_wall_pp").parent)
        + "/"
        + pkl_path.stem
        + "_img.mp4"
    )
    video_path = root / video_rel
    need(video_path.exists(), f"missing video for {pkl_path}")
    with pkl_path.open("rb") as f:
        raw = PhysionArrays(f).load()
    st, fr = raw["static"], raw["frames"]
    ids = list(map(int, st["object_ids"]))
    target_id = int(st["target_id"])
    ti = ids.index(target_id)
    ws = [j for j, s in enumerate(st["scale"]) if np.allclose(s, WALL_SCALE)]
    need(len(ws) == 1, f"expected one wall in {pkl_path}, got {ws}")
    wi = ws[0]
    wall_id = ids[wi]
    reset = int(st["start_frame_of_the_clip"])
    cutoff = int(st["start_frame_for_prediction"])
    nframes = len(fr)
    events = []
    hits = [int(k) for k in sorted(fr) if bool(fr[k]["labels"]["target_contacting_zone"])]
    for k in sorted(fr):
        fn = int(k)
        if fn >= reset:
            break
        for pair, state in zip(fr[k]["collisions"]["object_ids"], fr[k]["collisions"]["states"]):
            if set(map(int, pair)) == {target_id, wall_id} and state == b"enter":
                events.append(fn)
    static_contact = bool(st["does_target_contact_zone"])
    reasons = []
    if not events:
        reasons.append("no_pre_reset_wall_collision")
    if any(h <= cutoff for h in hits):
        reasons.append("precut_zone_contact")
    if bool(hits) != static_contact:
        reasons.append("contact_label_inconsistent")
    impact = min(events) if events else None
    normal = _normal_from_collision(fr, impact, target_id, wall_id) if impact is not None else None
    if normal is None or abs(float(normal[0])) <= 0.99:
        reasons.append("invalid_wall_normal")
    # summary masks at t66
    masks = load_masks(video_path)
    t66 = (impact + STATIC_OFFSET) if impact is not None else None
    tgt66 = centroid_from_masks(masks, t66, ti) if t66 is not None and t66 < nframes else None
    wall66 = centroid_from_masks(masks, t66, wi) if t66 is not None and t66 < nframes else None
    if tgt66 is None:
        reasons.append("target_not_visible_t66")
    if wall66 is None:
        reasons.append("wall_not_visible_t66")

    def normal_dist(frame):
        if normal is None or frame < 0 or frame >= nframes:
            return None
        pos = np.asarray(fr[f"{frame:04d}"]["objects"]["center"], float)
        return abs(float((pos[ti] - pos[wi]) @ normal))

    ratio = None
    vpre = vpost = None
    if normal is not None and impact is not None and 0 < impact < nframes:
        pos_prev = np.asarray(fr[f"{impact - 1:04d}"]["objects"]["velocities"], float)
        pos_now = np.asarray(fr[f"{impact:04d}"]["objects"]["velocities"], float)
        vpre = float(pos_prev[ti] @ normal)
        vpost = float(pos_now[ti] @ normal)
        if abs(vpre) > 1e-6:
            ratio = abs(vpost) / abs(vpre)
    # cheap trajectory summary for split diagnostics
    entry = dict(
        trial_id=f"{pool}/{pkl_path.parent.name}/{pkl_path.stem}",
        pool=pool,
        source_pkl=str(pkl_path.relative_to(root)),
        video_rel=video_rel,
        dir=pkl_path.parent.name,
        stem=pkl_path.stem,
        target_mesh=str(
            st["model_names"][ti].decode()
            if isinstance(st["model_names"][ti], bytes)
            else st["model_names"][ti]
        ),
        target_index=ti,
        wall_index=wi,
        object_ids=ids,
        impact=impact,
        reset=reset,
        cutoff=cutoff,
        nframes=nframes,
        contact=static_contact,
        elastic=float(st["star_bouncy"]),
        normal=[float(x) for x in normal] if normal is not None else None,
        v_pre=vpre,
        v_post=vpost,
        ratio=ratio,
        wall_cx=wall66[0] if wall66 else None,
        wall_side=("LEFT" if wall66[0] < W / 2 else "RIGHT") if wall66 else None,
        target_xy_t66=[tgt66[0], tgt66[1]] if tgt66 else None,
        d66=normal_dist(t66) if t66 is not None else None,
        eligible=not reasons,
        ineligible_reasons=reasons,
        split=None,
    )
    if entry["eligible"]:
        # diagnostics for stratified dev-dir selection
        def cx(frame):
            z = centroid_from_masks(masks, frame, ti)
            return None if z is None else z[0]

        entry["dir_post12"] = (
            (cx(impact + WINDOWS["direction"]["post12"][1]) - cx(impact))
            if cx(impact + WINDOWS["direction"]["post12"][1]) is not None and cx(impact) is not None
            else None
        )
        a, b, c = cx(impact - 3), cx(impact - 8), cx(impact + 3) if impact + 3 < nframes else None
        h1 = None if a is None or b is None else a - b
        h2 = None if a is None or c is None else c - a
        entry["rev_h1"], entry["rev_h2"] = h1, h2
        entry["rev_eligible"] = bool(h1 is not None and h2 is not None and abs(h1) >= 1.5 and abs(h2) >= 1.5)
        entry["rev_yes"] = bool(entry["rev_eligible"] and h1 * h2 < 0)
    return entry


def select_dev_dirs(trials):
    dirs = collections.defaultdict(list)
    for t in trials:
        if t["pool"] == "train" and t["eligible"]:
            dirs[t["dir"]].append(t)
    d0 = sorted(d for d in dirs if "zld=0-" in d)
    d2 = sorted(d for d in dirs if "zld=2-" in d)
    allv = [t for d in dirs for t in dirs[d]]
    overall_contact = np.mean([t["contact"] for t in allv])
    overall_wallr = np.mean([t["wall_side"] == "RIGHT" for t in allv])
    best = None
    for a in d0:
        for b in d2:
            rows = dirs[a] + dirs[b]
            n = len(rows)
            rev_yes = sum(t["rev_yes"] for t in rows)
            rev_elig = sum(t["rev_eligible"] for t in rows)
            contact = np.mean([t["contact"] for t in rows])
            wallr = np.mean([t["wall_side"] == "RIGHT" for t in rows])
            dirpos = np.mean([(t["dir_post12"] or 0) > 0 for t in rows])
            ratio_med = np.median([t["ratio"] for t in rows if t["ratio"] is not None])
            score = (
                abs(n - 100) / 100
                + 2 * abs(contact - overall_contact)
                + abs(wallr - overall_wallr)
                + 2 * abs(dirpos - 0.5)
                + abs(ratio_med - 0.36)
                + max(0, 7 - rev_yes) * 0.3
            )
            constraints = (
                80 <= n <= 120
                and rev_yes >= 6
                and 0.4 <= contact <= 0.68
                and 0.35 <= wallr <= 0.65
                and 0.35 <= dirpos <= 0.65
            )
            record = dict(
                dirs=[a, b],
                n=n,
                contact_rate=float(contact),
                wall_right_rate=float(wallr),
                dir_post_positive=float(dirpos),
                ratio_median=float(ratio_med),
                rev_eligible=int(rev_elig),
                rev_yes=int(rev_yes),
                score=float(score),
                constraints_met=bool(constraints),
            )
            if constraints and (best is None or score < best["score"]):
                best = record
    need(best is not None, "no valid dev-dir pair satisfies constraints")
    return best


def build_manifest(subset_root, out_path):
    subset_root = Path(subset_root)
    receipt_path = subset_root / "fetch_receipt.json"
    need(receipt_path.exists(), f"missing fetch receipt: {receipt_path}")
    receipt = read(receipt_path)
    trials = []
    for pool in ("train", "readout"):
        base = subset_root / pool / "bouncy_wall_pp"
        for p in sorted(base.rglob("[0-9][0-9][0-9][0-9].pkl")):
            trials.append(inspect_trial(subset_root, pool, p))
    train_clean = [t for t in trials if t["pool"] == "train" and t["eligible"]]
    need(len(train_clean) > 0, "no eligible train trials")
    dev_info = select_dev_dirs(trials)
    dev_dirs = set(dev_info["dirs"])
    for t in trials:
        if t["pool"] == "train":
            t["split"] = "dev" if t["dir"] in dev_dirs else "train"
        else:
            t["split"] = "readout_calibration"
    counts = collections.Counter((t["pool"], t["split"], t["eligible"]) for t in trials)
    manifest = dict(
        schema="wall_train_manifest_v1",
        subset_root=str(subset_root.resolve()),
        fetch_receipt_sha256=file_sha(receipt_path),
        archive_receipts={
            k: dict(
                archive=v.get("archive"),
                archive_size=v.get("archive_size"),
                entries_selected=v.get("entries_selected"),
                range_sha256=v.get("range_sha256"),
            )
            for k, v in receipt.items()
        },
        split_policy=dict(
            unit="scene directory (bouncy_wall config) for train/dev; readout kept separate calibration pool",
            dev_dirs=dev_info,
            note="No testdata_v1 trial or file is used for training, dev, or calibration.",
        ),
        counts={
            f"{pool}/{split}/{'eligible' if eligible else 'ineligible'}": n
            for (pool, split, eligible), n in sorted(counts.items())
        },
        trials=trials,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write(out_path, manifest)
    return manifest


# ----------------------------- transformations -----------------------------


def crop_trajectory(traj, crop, out_size=(W, H)):
    x0, y0, x1, y1 = crop if crop else (0, 0, W, H)
    sx, sy = out_size[0] / (x1 - x0), out_size[1] / (y1 - y0)
    out = []
    for item in traj:
        if item is None:
            out.append(None)
        else:
            x, y, a = item
            out.append(((x - x0) * sx, (y - y0) * sy, a * sx * sy))
    return out


def flip_trajectory(traj, out_width=W):
    return [None if t is None else (out_width - 1 - t[0], t[1], t[2]) for t in traj]


def reverse_trajectory(traj):
    return list(reversed(traj))


def project_trajectory(traj, crop=None, out_size=(W, H), flip=False, reverse=False):
    """Matches WallLab cohort.render order: crop/resize -> horizontal flip -> reverse."""
    out = crop_trajectory(traj, crop, out_size)
    if flip:
        out = flip_trajectory(out, out_size[0])
    if reverse:
        out = reverse_trajectory(out)
    return out


def screen_direction_label(traj, min_abs=0.0):
    need(len(traj) >= 2 and traj[0] is not None and traj[-1] is not None, "missing trajectory endpoints")
    dx = traj[-1][0] - traj[0][0]
    if abs(dx) <= min_abs:
        return None, dx
    return ("LEFT" if dx < 0 else "RIGHT"), dx


def span_label(traj, min_abs=0.0):
    keys = PILOT["keyframes"]["span"]
    need(len(traj) > max(keys), "missing span frames")
    pts = [traj[i] for i in keys]
    need(all(p is not None for p in pts), "missing span key frame")
    d_first = abs(pts[1][0] - pts[0][0])
    d_last = abs(pts[3][0] - pts[2][0])
    diff = d_first - d_last
    if abs(diff) <= min_abs:
        return None, dict(first=d_first, last=d_last, diff=diff)
    return ("FIRST" if diff > 0 else "LAST"), dict(first=d_first, last=d_last, diff=diff)


def reversal_label(traj, min_abs=0.0):
    keys = PILOT["keyframes"]["reversal"]
    need(len(traj) > max(keys), "missing reversal frames")
    pts = [traj[i] for i in keys]
    need(all(p is not None for p in pts), "missing reversal key frame")
    d1 = pts[1][0] - pts[0][0]
    d2 = pts[2][0] - pts[1][0]
    if abs(d1) <= min_abs or abs(d2) <= min_abs:
        return None, dict(d1=d1, d2=d2)
    return ("YES" if d1 * d2 < 0 else "NO"), dict(d1=d1, d2=d2)


def wall_side_label(cx, width=W):
    need(cx is not None, "missing wall centroid")
    return "LEFT" if cx < width / 2 else "RIGHT"


def motion_crop(
    traj,
    margin=PILOT["crop"]["margin"],
    min_side=PILOT["crop"]["min_side"],
    out=W,
    align=PILOT["crop"]["align"],
    source_wh=(W, H),
):
    xs = [t[0] for t in traj if t is not None]
    ys = [t[1] for t in traj if t is not None]
    need(xs and ys, "empty trajectory for crop")
    w_src, h_src = source_wh
    side = max(min_side, max(xs) - min(xs) + 2 * margin, max(ys) - min(ys) + 2 * margin)
    side = min(min(w_src, h_src), int(math.ceil(side / align) * align))
    if side >= min(w_src, h_src):
        return None, out / min(w_src, h_src)
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = max(0, min(w_src - side, x0))
    y0 = max(0, min(h_src - side, y0))
    return [x0, y0, x0 + side, y0 + side], out / side


def c1_answer(relation, first_dist, second_dist):
    """relation is 'farther from' or 'closer to'; returns YES/NO and positive semantic."""
    need(relation in ("farther from", "closer to"), f"unknown relation {relation}")
    yes = (second_dist > first_dist) if relation == "farther from" else (second_dist < first_dist)
    return ("YES" if yes else "NO"), yes


def c1_trace(relation, first_dist, second_dist):
    need(relation in ("farther from", "closer to"), f"unknown relation {relation}")
    if second_dist > first_dist:
        first_rel, second_rel = "closer to", "farther from"
    else:
        first_rel, second_rel = "farther from", "closer to"
    return (
        f"OBS_A: The small object is {first_rel} the wooden wall than in the second image.\n"
        f"OBS_B: The small object is {second_rel} the wooden wall than in the first image."
    )


def ocp_trace(answer):
    need(answer in ("YES", "NO"), f"unknown OCP answer {answer}")
    tail = "carries" if answer == "YES" else "does not carry"
    return (
        f"The colored target pad is on the floor, and the visible motion of the small object near the end of the clip "
        f"{tail} it onto the pad after the clip."
    )


def ocp_schedule(cutoff, n=PILOT["ocp_frames"]):
    idx = np.rint(np.linspace(0, cutoff, n)).astype(int).tolist()
    need(
        len(idx) == n and len(set(idx)) == n and idx == sorted(idx) and idx[-1] == cutoff,
        f"invalid {n}-frame schedule for cutoff={cutoff}: {idx}",
    )
    return idx


class Trial:
    """Lazy access to one trial's masks and trajectory for pilot generation."""

    def __init__(self, subset_root, entry):
        self.root = Path(subset_root)
        self.e = entry
        self.pool = entry["pool"]
        self.tid = entry["trial_id"]
        self.ti, self.wi = entry["target_index"], entry["wall_index"]
        self.impact, self.reset, self.cutoff = entry["impact"], entry["reset"], entry["cutoff"]
        self.nframes = entry["nframes"]
        self.normal = np.asarray(entry["normal"], float)
        self.video_rel = entry["video_rel"]
        self.video_path = resolve(subset_root, self.video_rel)
        self._masks = None
        self._cent = {}
        self._raw = None

    def _load_masks(self):
        if self._masks is None:
            self._masks = load_masks(self.video_path)
        return self._masks

    def _load_raw(self):
        if self._raw is None:
            pkl = self.video_path.with_name(self.video_path.name.removesuffix("_img.mp4") + ".pkl")
            with pkl.open("rb") as f:
                self._raw = PhysionArrays(f).load()
        return self._raw

    def centroid(self, frame):
        if frame < 0 or frame >= self.nframes:
            return None
        frame = int(frame)
        key = (self.video_rel, frame, self.ti)
        if key not in _CENT_CACHE:
            _CENT_CACHE[key] = centroid_from_masks(self._load_masks(), frame, self.ti)
        return _CENT_CACHE[key]

    def wall_centroid(self, frame):
        if frame < 0 or frame >= self.nframes:
            return None
        return centroid_from_masks(self._load_masks(), frame, self.wi)

    def traj(self, frames):
        return [self.centroid(int(f)) for f in frames]

    def normal_distance(self, frame):
        fr = self._load_raw()["frames"]
        need(0 <= frame < self.nframes, f"frame out of bounds: {frame}")
        pos = np.asarray(fr[f"{frame:04d}"]["objects"]["center"], float)
        return abs(float((pos[self.ti] - pos[self.wi]) @ self.normal))

    def wall_side_at(self, frame):
        z = self.wall_centroid(frame)
        return None if z is None else wall_side_label(z[0])


def summary_trials(manifest, split=None):
    out = []
    for e in manifest["trials"]:
        if e["pool"] != "train" or not e["eligible"]:
            continue
        if split is not None and e["split"] != split:
            continue
        out.append(e)
    return out


def choose_pairs(
    rows,
    count,
    value_fn,
    margin_min,
    margin_max=None,
    same_dir=False,
    agree_fn=None,
    seed=0,
    max_uses=1,
    exclude_pairs=None,
    usage_reserve=1,
    exclude_fn=None,
):
    """Pick trial pairs within one pool/split; respects global per-trial usage cap."""
    rng = rng_for("pair", seed, count, margin_min)
    exclude_pairs = exclude_pairs or set()
    rows = list(rows)
    if exclude_fn is not None:
        rows = [r for r in rows if not exclude_fn(r)]
    rng.shuffle(rows)
    uses = collections.Counter()
    pairs, attempts = [], 0
    while len(pairs) < count and attempts < 200000:
        attempts += 1
        a = rows[attempts % len(rows)]
        if uses[a["trial_id"]] >= max_uses or not _can_use_tids([a["trial_id"]], usage_reserve):
            continue
        pool_b = [
            b
            for b in rows
            if b["trial_id"] != a["trial_id"]
            and (not same_dir or b["dir"] == a["dir"])
            and uses[b["trial_id"]] < max_uses
            and _can_use_tids([b["trial_id"]], usage_reserve)
            and tuple(sorted((a["trial_id"], b["trial_id"]))) not in exclude_pairs
        ]
        rng.shuffle(pool_b)
        found = None
        for b in pool_b[: PILOT["pair_candidates"]]:
            if uses[a["trial_id"]] >= max_uses:
                break
            va, vb = value_fn(a), value_fn(b)
            if va is None or vb is None:
                continue
            key = tuple(sorted((a["trial_id"], b["trial_id"])))
            if key in exclude_pairs:
                continue
            x, y = (a, b) if va <= vb else (b, a)
            vx, vy = (va, vb) if va <= vb else (vb, va)
            diff = vy - vx
            if diff < margin_min or (margin_max is not None and diff > margin_max):
                continue
            if agree_fn is not None and not agree_fn(x, y, vx, vy):
                continue
            found = (x, y, vx, vy)
            break
        if found is None:
            continue
        x, y, vx, vy = found
        key = tuple(sorted((x["trial_id"], y["trial_id"])))
        if key in exclude_pairs:
            continue
        exclude_pairs.add(key)
        uses[x["trial_id"]] += 1
        uses[y["trial_id"]] += 1
        _use_tids([x["trial_id"], y["trial_id"]], usage_reserve)
        pairs.append(dict(first=x, second=y, v_first=vx, v_second=vy))
    need(
        len(pairs) == count,
        f"only found {len(pairs)}/{count} pairs (same_dir={same_dir}, margin={margin_min}..{margin_max}, cap={_USAGE_CAP})",
    )
    return pairs


def _sorted_label_keys(cands):
    keys = sorted({c["answer"] for c in cands})
    need(len(keys) == 2, f"expected two labels, got {keys}")
    return keys


def _take_available(queue, want, cap_label):
    """Pop up to want candidates whose trials still have global capacity."""
    got = []
    while queue and len(got) < want:
        c = queue.popleft()
        tids = _cand_tids(c)
        if _can_use_tids(tids, 1):
            _use_tids(tids, 1)
            got.append(c)
    need(
        len(got) == want,
        f"insufficient capacity/candidates for {cap_label}: got {len(got)} < {want} (usage cap {_USAGE_CAP})",
    )
    return got


def take_balanced(cands, n, seed, key="answer"):
    need(n >= 2, "need at least two samples")
    by = collections.defaultdict(list)
    for c in cands:
        by[c[key]].append(c)
    keys = _sorted_label_keys(cands)
    base, rem = divmod(n, 2)
    wants = {keys[0]: base + rem, keys[1]: base}
    rng = rng_for("take_balanced", seed, n)
    out = []
    for k in keys:
        pool = list(by[k])
        rng.shuffle(pool)
        out.extend(_take_available(collections.deque(pool), wants[k], k))
    rng.shuffle(out)
    return out


def take_balanced_by_flag(cands, n, seed, key="answer", flag="flip", forced_flag=None):
    """Balance labels 50/50; within each label balance flag as evenly as possible, under usage cap."""
    keys = _sorted_label_keys(cands)
    rng = rng_for("take_balanced_flag", seed, n, flag)
    groups = collections.defaultdict(list)
    for c in cands:
        groups[(c[key], c.get(flag))].append(c)
    queues = {}
    for k, v in groups.items():
        v = list(v)
        rng.shuffle(v)
        queues[k] = collections.deque(v)
    out = []
    n_left = n // 2
    wants = {keys[0]: n_left, keys[1]: n - n_left}
    for k in keys:
        want = wants[k]
        if forced_flag is not None:
            picks = _take_available(
                queues.get((k, forced_flag), collections.deque()), want, f"{k}/{flag}={forced_flag}"
            )
        else:
            qf, qt = queues.get((k, False), collections.deque()), queues.get((k, True), collections.deque())
            want_f, want_t = want // 2, want - want // 2
            got_f, got_t = [], []

            # Try primary quotas without failing hard; borrow from the other flag if capacity/candidates run out.
            def pop_soft(queue, quota):
                got = []
                while queue and len(got) < quota:
                    c = queue.popleft()
                    tids = _cand_tids(c)
                    if _can_use_tids(tids, 1):
                        _use_tids(tids, 1)
                        got.append(c)
                return got

            got_f = pop_soft(qf, want_f)
            got_t = pop_soft(qt, want_t)
            deficit = want - len(got_f) - len(got_t)
            if deficit > 0:
                more_f = pop_soft(qf, deficit)
                deficit -= len(more_f)
                more_t = pop_soft(qt, deficit) if deficit > 0 else []
                got_f += more_f
                got_t += more_t
            picks = got_f + got_t
            need(
                len(picks) == want,
                f"insufficient capacity/candidates for label {k}: got {len(picks)} < {want} (usage cap {_USAGE_CAP})",
            )
        out.extend(picks)
    need(len(out) == n, f"flag-balanced selection got {len(out)} != {n}")
    rng.shuffle(out)
    return out


def make_messages(views, prompt, labels, separator, trace, answer_text):
    content = []
    for label, v in zip(labels, views):
        if label:
            content.append({"type": "text", "text": label})
        content.append({"type": v["kind"]})
    content.append({"type": "text", "text": separator + prompt})
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "reasoning_content": trace, "content": f"ANSWER: {answer_text}"},
    ]


def media_record(trial, view):
    return {
        "kind": "video" if view.get("layout") in ("video", "dual_video") else "image",
        "video_rel": trial.video_rel,
        "video_abs": str(trial.video_path),
        "indices": view["indices"],
        "crop": view.get("crop"),
        "size": view.get("size", [W, H]),
        "flip": view.get("flip"),
        "reverse": bool(view.get("reverse", False)),
        "hide_slots": view.get("hide_slots"),
        "window": view.get("window"),
        "trial_id": trial.tid,
    }


def build_record(
    rid,
    split,
    group,
    task,
    pair_group,
    trial_ids,
    views,
    labels,
    separator,
    prompt,
    allowed_tokens,
    answer,
    label_source,
    evidence,
    trace,
    semantics=None,
):
    prompt_views = [dict(v) for v in views]
    rec = dict(
        schema="wall_sft_pilot_v1",
        id=rid,
        split=split,
        group=group,
        task=task,
        pair_group=pair_group,
        trial_ids=trial_ids,
        media=prompt_views,
        labels=labels,
        separator=separator,
        prompt=prompt,
        allowed_tokens=allowed_tokens,
        answer_token=answer,
        label_source=label_source,
        evidence_audit=evidence,
        messages=make_messages(prompt_views, prompt, labels, separator, trace, answer),
    )
    if semantics is not None:
        rec["semantic_positive"] = bool(semantics)
    return rec


# ----------------------------- task candidate builders -----------------------------


def candidates_curtain(rows, subset_root):
    good = [
        e
        for e in rows
        if e["impact"] + WINDOWS["curtain"][0] >= 0 and e["impact"] + WINDOWS["curtain"][1] < e["cutoff"]
    ]
    return good


def build_A_curtain(trials_by_split, plan, seed):
    # each selected trial contributes both curtain=NO (full) and curtain=YES (hidden)
    out = []
    idx = 0
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        rows = trials_by_split[split]
        eligible = [e for e in candidates_curtain(rows, None) if _can_use_tids([e["trial_id"]], 2)]
        need(len(eligible) >= n // 2, f"curtain needs {n // 2} trials in {split}, got {len(eligible)}")
        rng = rng_for("L1_curtain", split, seed)
        pick = list(eligible)
        rng.shuffle(pick)
        pick = pick[: n // 2]
        for e in pick:
            _use_tids([e["trial_id"]], 2)
            tr = Trial(DEFAULT_SUBSET, e)
            inds = collision_indices(e, WINDOWS["curtain"])
            traj = tr.traj(inds)
            need(
                len(inds) == PILOT["ocp_frames"] and all(z is not None for z in traj),
                "curtain frames not visible",
            )
            for has_curtain in (False, True):
                view = dict(
                    kind="video",
                    layout="video",
                    window={"anchor": "first_wall_collision", "offsets": WINDOWS["curtain"]},
                    indices=inds,
                    crop=None,
                    size=[W, H],
                    flip=None,
                    reverse=False,
                    hide_slots=[0, HIDE_END] if has_curtain else None,
                )
                answer = "YES" if has_curtain else "NO"
                trace = (
                    "The early frames are covered by a flat uniform gray block, so the gray curtain is present."
                    if has_curtain
                    else "The early frames show the physical scene rather than a flat uniform gray block, so no gray curtain is present."
                )
                ev = dict(
                    hide_slots=view["hide_slots"],
                    window=view["window"],
                    trial_impact=e["impact"],
                    label_rule=f"gray curtain present iff early {HIDE_END}/{PILOT['ocp_frames']} slots replaced by gray",
                )
                idx += 1
                out.append(
                    build_record(
                        f"{split}/L1_curtain_detection/{idx:04d}",
                        split,
                        plan["group"],
                        plan["task"],
                        e["trial_id"],
                        [e["trial_id"]],
                        [media_record(tr, view)],
                        [""],
                        "\n",
                        PROMPTS["curtain"],
                        ["YES", "NO"],
                        answer,
                        "programmatic_view_occlusion",
                        ev,
                        trace,
                        semantics=has_curtain,
                    )
                )
    return out


def build_A_wall_side(trials_by_split, plan, seed):
    cands = collections.defaultdict(list)
    for split in ("train", "dev"):
        for e in trials_by_split[split]:
            tr = Trial(DEFAULT_SUBSET, e)
            f = e["impact"] + STATIC_OFFSET
            z = tr.wall_centroid(f)
            if z is None:
                continue
            cx0 = z[0]
            if abs(cx0 - W / 2) < PILOT["wall_center_margin"]:
                continue
            for flip in (False, True):
                cx = (W - 1 - cx0) if flip else cx0
                side = wall_side_label(cx)
                view = dict(
                    kind="image",
                    layout="image",
                    window={"anchor": "first_wall_collision", "offsets": WINDOWS["static"]},
                    indices=[f],
                    crop=None,
                    size=[W, H],
                    flip="horizontal" if flip else None,
                    reverse=False,
                )
                trace = f"The upright wooden wall occupies the {side.lower()} side of the image."
                ev = dict(wall_cx_original=cx0, wall_cx_projected=cx, frame=f, flip=flip)
                cands[split].append(
                    dict(answer=side, flip=flip, trial=e, tr=tr, view=view, trace=trace, ev=ev)
                )
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        chosen = take_balanced_by_flag(cands[split], n, seed=f"wall_side_{seed}")
        for i, c in enumerate(chosen, 1):
            out.append(
                build_record(
                    f"{split}/L2_wall_side/{split[0]}{i:04d}",
                    split,
                    plan["group"],
                    plan["task"],
                    c["trial"]["trial_id"],
                    [c["trial"]["trial_id"]],
                    [media_record(c["tr"], c["view"])],
                    [""],
                    "\n",
                    PROMPTS["wall_side"],
                    ["LEFT", "RIGHT"],
                    c["answer"],
                    "programmatic_wall_mask_centroid",
                    c["ev"],
                    c["trace"],
                    semantics=c["answer"] == "LEFT",
                )
            )
    return out


def _build_static_pairs(trials_by_split, plan, seed, margin_min, margin_max, force_mirror=False):
    out = []
    idx = 0
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        need(n % 4 == 0, "static C1 counts must be multiple of 4")
        n_pairs = n // 4
        rows = [e for e in trials_by_split[split] if e["eligible"]]
        pairs = choose_pairs(
            rows,
            n_pairs,
            lambda e: e["d66"],
            margin_min,
            margin_max,
            same_dir=True,
            seed=f"static_{seed}_{split}_{force_mirror}",
            max_uses=1,
            usage_reserve=4,
            exclude_fn=lambda e: bool(e.get("rev_yes")),
        )
        for p in pairs:
            a, b = p["first"], p["second"]
            ta, tb = Trial(DEFAULT_SUBSET, a), Trial(DEFAULT_SUBSET, b)
            fa, fb = a["impact"] + STATIC_OFFSET, b["impact"] + STATIC_OFFSET
            za, zb = ta.centroid(fa), tb.centroid(fb)
            need(za is not None and zb is not None, "static pair target missing")
            for order in ("AB", "BA"):
                for rel_key, relation in (("gt", "farther from"), ("lt", "closer to")):
                    ordered = (
                        [(a, ta, fa, p["v_first"]), (b, tb, fb, p["v_second"])]
                        if order == "AB"
                        else [(b, tb, fb, p["v_second"]), (a, ta, fa, p["v_first"])]
                    )
                    (e1, t1, f1, d1), (e2, t2, f2, d2) = ordered
                    answer, positive = c1_answer(relation, d1, d2)
                    views = []
                    flip = "horizontal" if force_mirror else None
                    for e, t, f, d in ordered:
                        view = dict(
                            kind="image",
                            layout="dual_image",
                            window={"anchor": "first_wall_collision", "offsets": WINDOWS["static"]},
                            indices=[f],
                            crop=None,
                            size=[W, H],
                            flip=flip,
                            reverse=False,
                        )
                        views.append(media_record(t, view))
                    prompt = PROMPTS["c1"].format(relation=relation)
                    trace = c1_trace(relation, d1, d2)
                    ev = dict(
                        distances_first_second=[d1, d2],
                        frame_indices=[f1, f2],
                        order=order,
                        relation=relation,
                        flip=flip,
                        margin=abs(d2 - d1),
                        pair_trial_ids=[e1["trial_id"], e2["trial_id"]],
                    )
                    pair_group = "|".join(sorted((e1["trial_id"], e2["trial_id"])))
                    idx += 1
                    rec = build_record(
                        f"{split}/{plan['task']}/{idx:05d}",
                        split,
                        plan["group"],
                        plan["task"],
                        pair_group,
                        [e1["trial_id"], e2["trial_id"]],
                        views,
                        ["Image A: ", " Image B: "],
                        " ",
                        prompt,
                        ["YES", "NO"],
                        answer,
                        "programmatic_wall_normal_distance",
                        ev,
                        trace,
                        semantics=positive,
                    )
                    rec["order"] = order
                    rec["relation"] = relation
                    out.append(rec)
    return out


def direction_candidates(trials_by_split, split, forced_flip=None, windows=tuple(WINDOWS["direction"])):
    cands = []
    for e in trials_by_split[split]:
        tr = Trial(DEFAULT_SUBSET, e)
        for wname in windows:
            offsets = WINDOWS["direction"][wname]
            inds = collision_indices(e, offsets)
            if inds[0] < 0 or inds[-1] >= e["nframes"] or inds[-1] > e["cutoff"]:
                continue
            traj = tr.traj(inds)
            if any(z is None for z in traj):
                continue
            crop, scale = motion_crop(traj)
            for flip in (False, True) if forced_flip is None else (forced_flip,):
                pt = project_trajectory(traj, crop=crop, flip=flip, reverse=False)
                label, dx = screen_direction_label(pt, min_abs=6.0)
                if label is None:
                    continue
                x0, y0, x1, y1 = crop if crop else (0, 0, W, H)
                view = dict(
                    kind="video",
                    layout="video",
                    window={
                        "anchor": "first_wall_collision",
                        "offsets": offsets,
                    },
                    indices=inds,
                    crop=crop,
                    size=[W, H],
                    flip="horizontal" if flip else None,
                    reverse=False,
                    hide_slots=None,
                )
                trace = f"From the first to the last frame of the clip, the small object's horizontal position moves toward the {label.lower()} side of the image."
                ev = dict(
                    window=wname,
                    flip=flip,
                    crop=crop,
                    scale=scale,
                    dx_projected=dx,
                    dx_abs_threshold=6.0,
                    projected_start=pt[0][0],
                    projected_end=pt[-1][0],
                )
                cands.append(
                    dict(
                        answer=label,
                        flip=flip,
                        trial=e,
                        tr=tr,
                        view=view,
                        trace=trace,
                        ev=ev,
                        window=wname,
                        crop=crop,
                        scale=scale,
                        dx=dx,
                    )
                )
    return cands


def build_B_direction(trials_by_split, plan, seed):
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        cands = direction_candidates(trials_by_split, split)
        chosen = take_balanced_by_flag(cands, n, seed=f"direction_{seed}")
        for i, c in enumerate(chosen, 1):
            rec = build_record(
                f"{split}/{plan['task']}/{split[0]}{i:04d}",
                split,
                plan["group"],
                plan["task"],
                c["trial"]["trial_id"],
                [c["trial"]["trial_id"]],
                [media_record(c["tr"], c["view"])],
                [""],
                "\n",
                PROMPTS["direction"],
                ["LEFT", "RIGHT"],
                c["answer"],
                "programmatic_projected_mask_centroid",
                c["ev"],
                c["trace"],
                semantics=c["answer"] == "LEFT",
            )
            rec["window"] = c["window"]
            out.append(rec)
    return out


def build_B_span(trials_by_split, plan, seed, forced_reverse=None):
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        cands = []
        for e in trials_by_split[split]:
            tr = Trial(DEFAULT_SUBSET, e)
            inds = collision_indices(e, WINDOWS["span"])
            if inds[0] < 0 or inds[-1] >= e["nframes"] or inds[-1] > e["cutoff"]:
                continue
            traj = tr.traj(inds)
            if any(z is None for z in traj):
                continue
            crop, scale = motion_crop(traj)
            for reverse in (False, True) if forced_reverse is None else (forced_reverse,):
                pt = project_trajectory(traj, crop=crop, flip=False, reverse=reverse)
                label, parts = span_label(pt, min_abs=4.0)
                if label is None:
                    continue
                view = dict(
                    kind="video",
                    layout="video",
                    window={"anchor": "first_wall_collision", "offsets": WINDOWS["span"]},
                    indices=inds,
                    crop=crop,
                    size=[W, H],
                    flip=None,
                    reverse=reverse,
                    hide_slots=None,
                )
                trace = f"The small object's horizontal displacement is larger in the {'first' if label == 'FIRST' else 'last'} quarter of the clip."
                ev = dict(
                    reverse=reverse,
                    crop=crop,
                    scale=scale,
                    first_quarter=parts["first"],
                    last_quarter=parts["last"],
                    diff=parts["diff"],
                    diff_abs_threshold=4.0,
                )
                cands.append(
                    dict(
                        answer=label,
                        flip=False,
                        reverse=reverse,
                        trial=e,
                        tr=tr,
                        view=view,
                        trace=trace,
                        ev=ev,
                    )
                )
        if forced_reverse is None:
            chosen = take_balanced_by_flag(cands, n, seed=f"span_{seed}", flag="reverse")
        else:
            chosen = take_balanced_by_flag(
                cands, n, seed=f"span_forced_{seed}", flag="reverse", forced_flag=forced_reverse
            )
        for i, c in enumerate(chosen, 1):
            rec = build_record(
                f"{split}/{plan['task']}/{split[0]}{i:04d}",
                split,
                plan["group"],
                plan["task"],
                c["trial"]["trial_id"],
                [c["trial"]["trial_id"]],
                [media_record(c["tr"], c["view"])],
                [""],
                "\n",
                PROMPTS["span"],
                ["FIRST", "LAST"],
                c["answer"],
                "programmatic_projected_span",
                c["ev"],
                c["trace"],
                semantics=c["answer"] == "FIRST",
            )
            out.append(rec)
    return out


def build_B_reversal(trials_by_split, plan, seed, forced_flip=None):
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        cands = []
        for e in trials_by_split[split]:
            tr = Trial(DEFAULT_SUBSET, e)
            inds = collision_indices(e, WINDOWS["collision"])
            if inds[0] < 0 or inds[-1] >= e["nframes"] or inds[-1] > e["cutoff"]:
                continue
            traj = tr.traj(inds)
            if any(z is None for z in traj):
                continue
            crop, scale = motion_crop(traj)
            variants = [("orig", False, False), ("flip", True, False), ("reverse", False, True)]
            for vname, flip, reverse in variants:
                if forced_flip is not None and flip != forced_flip:
                    continue
                pt = project_trajectory(traj, crop=crop, flip=flip, reverse=reverse)
                label, parts = reversal_label(pt, min_abs=4.0)
                if label is None:
                    continue
                d1, d2 = parts["d1"], parts["d2"]
                s1 = "left" if d1 < 0 else "right"
                s2 = "left" if d2 < 0 else "right"
                view = dict(
                    kind="video",
                    layout="video",
                    window={"anchor": "first_wall_collision", "offsets": WINDOWS["collision"]},
                    indices=inds,
                    crop=crop,
                    size=[W, H],
                    flip="horizontal" if flip else None,
                    reverse=reverse,
                    hide_slots=None,
                )
                if label == "YES":
                    trace = f"In the first half the object moves toward the {s1}; in the second half it moves toward the {s2}. Its horizontal direction therefore reverses."
                else:
                    trace = f"In the first half the object moves toward the {s1}; in the second half it moves toward the {s2}. Its horizontal direction does not reverse."
                ev = dict(
                    variant=vname,
                    flip=flip,
                    reverse=reverse,
                    crop=crop,
                    scale=scale,
                    d1=d1,
                    d2=d2,
                    abs_threshold=4.0,
                    answer_rule="YES iff d1*d2 < 0",
                )
                cands.append(
                    dict(
                        answer=label, flip=flip, trial=e, tr=tr, view=view, trace=trace, ev=ev, variant=vname
                    )
                )
        chosen = take_balanced_by_flag(
            cands, n, seed=f"reversal_{seed}", flag="flip", forced_flag=forced_flip
        )
        for i, c in enumerate(chosen, 1):
            rec = build_record(
                f"{split}/{plan['task']}/{split[0]}{i:04d}",
                split,
                plan["group"],
                plan["task"],
                c["trial"]["trial_id"],
                [c["trial"]["trial_id"]],
                [media_record(c["tr"], c["view"])],
                [""],
                "\n",
                PROMPTS["reversal"],
                ["YES", "NO"],
                c["answer"],
                "programmatic_projected_mask_centroid_reversal",
                c["ev"],
                c["trace"],
                semantics=c["answer"] == "YES",
            )
            out.append(rec)
    return out


def build_B_next_distance(trials_by_split, plan, seed):
    cands = collections.defaultdict(list)
    for split in ("train", "dev"):
        for e in trials_by_split[split]:
            tr = Trial(DEFAULT_SUBSET, e)
            for wname, (lo, hi) in WINDOWS["forecast"].items():
                inds = collision_indices(e, (lo, hi))
                k = inds[-1]
                if (
                    inds[0] < 0
                    or inds[-1] >= e["nframes"]
                    or k + 1 >= e["nframes"]
                    or k + 1 > e["cutoff"] + 1
                ):
                    continue
                if any(tr.centroid(f) is None for f in inds):
                    continue
                try:
                    delta = tr.normal_distance(k + 1) - tr.normal_distance(k)
                except Exception:
                    continue
                if abs(delta) < 0.005:
                    continue
                answer = "INCREASE" if delta > 0 else "DECREASE"
                view = dict(
                    kind="video",
                    layout="video",
                    window={"anchor": "first_wall_collision", "offsets": [lo, hi]},
                    indices=inds,
                    crop=None,
                    size=[W, H],
                    flip=None,
                    reverse=False,
                    hide_slots=None,
                )
                trace = (
                    f"Near the end of the clip the small object is moving {'away from' if delta > 0 else 'toward'} the wall, "
                    f"so the gap in the next frame will {'increase' if delta > 0 else 'decrease'}."
                )
                ev = dict(
                    window=wname,
                    k=k,
                    distance_k=tr.normal_distance(k),
                    distance_k1=tr.normal_distance(k + 1),
                    delta=delta,
                    abs_threshold=0.005,
                )
                cands[split].append(
                    dict(
                        answer=answer, flip=False, window=wname, trial=e, tr=tr, view=view, trace=trace, ev=ev
                    )
                )
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        chosen = take_balanced(cands[split], n, seed=f"next_distance_{seed}")
        for i, c in enumerate(chosen, 1):
            rec = build_record(
                f"{split}/{plan['task']}/{split[0]}{i:04d}",
                split,
                plan["group"],
                plan["task"],
                c["trial"]["trial_id"],
                [c["trial"]["trial_id"]],
                [media_record(c["tr"], c["view"])],
                [""],
                "\n",
                PROMPTS["next_step"],
                ["INCREASE", "DECREASE"],
                c["answer"],
                "programmatic_wall_normal_distance_step",
                c["ev"],
                c["trace"],
                semantics=c["answer"] == "INCREASE",
            )
            rec["window"] = c["window"]
            out.append(rec)
    return out


def build_pair_clips(trials_by_split, plan, seed, task_kind):
    """task_kind: 'elasticity' or 'forecast_long'. Both use two ordered clips x 2 orders."""
    out = []
    idx = 0
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        need(n % 2 == 0, "pair tasks need even counts")
        n_pairs = n // 2
        rows = trials_by_split[split]

        def value(entry):
            return entry["elastic" if task_kind == "elasticity" else "d66"]

        def agree(x, y, _vx, _vy):
            return (
                x["ratio"] is not None
                and y["ratio"] is not None
                and y["ratio"] - x["ratio"] >= PILOT["min_ratio_difference"]
            )

        margin_min, margin_max = PILOT["motion_margins"][task_kind], None
        pairs = choose_pairs(
            rows,
            n_pairs,
            value,
            margin_min,
            margin_max,
            same_dir=True,
            agree_fn=agree,
            seed=f"{task_kind}_{seed}_{split}",
            max_uses=1,
            usage_reserve=2,
            exclude_fn=lambda e: bool(e.get("rev_yes")),
        )
        for p in pairs:
            low, high = p["first"], p["second"]
            tl, th = Trial(DEFAULT_SUBSET, low), Trial(DEFAULT_SUBSET, high)
            inds_l = collision_indices(low, WINDOWS["collision"])
            inds_h = collision_indices(high, WINDOWS["collision"])
            need(
                all(t.centroid(f) is not None for t, inds in ((tl, inds_l), (th, inds_h)) for f in inds),
                "pair clip target not visible",
            )
            for order in ("AB", "BA"):
                if order == "AB":
                    first, second, tf, ts, fi, si, df, ds = (
                        low,
                        high,
                        tl,
                        th,
                        inds_l,
                        inds_h,
                        p["v_first"],
                        p["v_second"],
                    )
                else:
                    first, second, tf, ts, fi, si, df, ds = (
                        high,
                        low,
                        th,
                        tl,
                        inds_h,
                        inds_l,
                        p["v_second"],
                        p["v_first"],
                    )
                if task_kind == "elasticity":
                    answer = "YES" if ds > df else "NO"
                    trace = (
                        "The object in the second clip rebounds more strongly than the object in the first clip, "
                        "so the second object is more bouncy."
                        if answer == "YES"
                        else "The object in the second clip rebounds less strongly than the object in the first clip, "
                        "so the second object is not more bouncy."
                    )
                    prompt = PROMPTS["elasticity"]
                else:
                    answer = "YES" if ds > df else "NO"
                    trace = (
                        "The rebound in the second clip is stronger than in the first clip, so 2.2 seconds after the "
                        "first wall impact the second object will be farther from the wooden wall."
                        if answer == "YES"
                        else "The rebound in the second clip is weaker than in the first clip, so 2.2 seconds after the "
                        "first wall impact the second object will not be farther from the wooden wall."
                    )
                    prompt = PROMPTS["forecast_long"]
                views = []
                for t, inds in ((tf, fi), (ts, si)):
                    v = dict(
                        kind="video",
                        layout="dual_video",
                        window={"anchor": "first_wall_collision", "offsets": WINDOWS["collision"]},
                        indices=inds,
                        crop=None,
                        size=[W, H],
                        flip=None,
                        reverse=False,
                        hide_slots=None,
                    )
                    views.append(media_record(t, v))
                ev = dict(
                    value_first=df,
                    value_second=ds,
                    ratio_first=first["ratio"],
                    ratio_second=second["ratio"],
                    order=order,
                    source_dir=first["dir"],
                    margin=abs(ds - df),
                )
                pair_group = "|".join(sorted((low["trial_id"], high["trial_id"])))
                idx += 1
                rec = build_record(
                    f"{split}/{plan['task']}/{idx:05d}",
                    split,
                    plan["group"],
                    plan["task"],
                    pair_group,
                    [first["trial_id"], second["trial_id"]],
                    views,
                    ["First trial: ", " Second trial: "],
                    " ",
                    prompt,
                    ["YES", "NO"],
                    answer,
                    "programmatic_star_bouncy"
                    if task_kind == "elasticity"
                    else "programmatic_future_wall_distance",
                    ev,
                    trace,
                    semantics=answer == "YES",
                )
                rec["order"] = order
                out.append(rec)
    return out


def build_C_ocp(trials_by_split, plan, seed):
    cache = trials_by_split
    out = []
    idx = 0
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        n_b0 = n // 2
        n_b3 = n - n_b0
        for arm, count in (("B0", n_b0), ("B3", n_b3)):
            cands = []
            for e in cache[split]:
                tr = Trial(DEFAULT_SUBSET, e)
                inds = ocp_schedule(e["cutoff"])
                need(e["cutoff"] < e["nframes"], "cutoff beyond frames")
                answer = "YES" if e["contact"] else "NO"
                view = dict(
                    kind="video",
                    layout="video",
                    window={"anchor": "cutoff", "offsets": [0, e["cutoff"]]},
                    indices=inds,
                    crop=None,
                    size=[W, H],
                    flip=None,
                    reverse=False,
                    hide_slots=[0, HIDE_END] if arm == "B3" else None,
                )
                trace = ocp_trace(answer)
                ev = dict(
                    arm=arm,
                    contact=bool(e["contact"]),
                    cutoff=e["cutoff"],
                    reset=e["reset"],
                    impact=e["impact"],
                    schedule_rule=f"round(linspace(0, cutoff, {PILOT['ocp_frames']}))",
                    hide_slots=view["hide_slots"],
                )
                cands.append(dict(answer=answer, flip=False, trial=e, tr=tr, view=view, trace=trace, ev=ev))
            chosen = take_balanced(cands, count, seed=f"ocp_{arm}_{seed}_{split}")
            for i, c in enumerate(chosen, 1):
                idx += 1
                rec = build_record(
                    f"{split}/L7_ocp_contact/{idx:05d}",
                    split,
                    plan["group"],
                    plan["task"],
                    c["trial"]["trial_id"],
                    [c["trial"]["trial_id"]],
                    [media_record(c["tr"], c["view"])],
                    [""],
                    "\n",
                    PROMPTS["ocp"],
                    ["YES", "NO"],
                    c["answer"],
                    "programmatic_zone_contact",
                    c["ev"],
                    c["trace"],
                    semantics=c["answer"] == "YES",
                )
                rec["arm"] = arm
                out.append(rec)
    return out


def build_E_replay(trials_by_split, plan, seed):
    cache = trials_by_split
    out = []
    idx = 0
    # open shape QA
    p = next(x for x in PLAN if x["task"] == "E_shape_open")
    for split, n in (("train", p["total"] - p["dev"]), ("dev", p["dev"])):
        rows = [e for e in cache[split] if _can_use_tids([e["trial_id"]], 1)]
        rng = rng_for("shape_open", split, seed)
        pick = list(rows)
        rng.shuffle(pick)
        pick = pick[:n]
        need(len(pick) == n, f"E_shape_open capacity: {len(pick)} < {n}")
        for e in pick:
            _use_tids([e["trial_id"]], 1)
            tr = Trial(DEFAULT_SUBSET, e)
            f = e["impact"] + STATIC_OFFSET
            view = dict(
                kind="image",
                layout="image",
                window={"anchor": "first_wall_collision", "offsets": WINDOWS["static"]},
                indices=[f],
                crop=None,
                size=[W, H],
                flip=None,
                reverse=False,
            )
            shape = e["target_mesh"]
            trace = f"The small moving object has the shape of a {shape}."
            ev = dict(frame=f, shape_from_static=shape, task="generic_shape_replay")
            idx += 1
            rec = build_record(
                f"{split}/E_shape_open/{idx:05d}",
                split,
                p["group"],
                p["task"],
                e["trial_id"],
                [e["trial_id"]],
                [media_record(tr, view)],
                [""],
                "\n",
                PROMPTS["shape_open"],
                SHAPES,
                shape,
                "programmatic_static_mesh_name",
                ev,
                trace,
                semantics=None,
            )
            out.append(rec)
    # binary shape verification, balanced YES/NO
    p = next(x for x in PLAN if x["task"] == "E_shape_verify")
    for split, n in (("train", p["total"] - p["dev"]), ("dev", p["dev"])):
        need(n % 2 == 0, "shape verify needs even count")
        rng = rng_for("shape_verify", split, seed)
        rows = [e for e in cache[split] if _can_use_tids([e["trial_id"]], 1)]
        rng.shuffle(rows)
        yes_rows, no_rows = rows[: n // 2], rows[n // 2 : n]
        need(len(yes_rows) == n // 2 and len(no_rows) == n // 2, f"E_shape_verify capacity in {split}")
        chosen = []
        for e in yes_rows:
            chosen.append((e, e["target_mesh"], "YES"))
        for e in no_rows:
            wrong = [s for s in SHAPES if s != e["target_mesh"]]
            chosen.append((e, rng.choice(wrong), "NO"))
        rng.shuffle(chosen)
        for e, asked, answer in chosen:
            _use_tids([e["trial_id"]], 1)
            tr = Trial(DEFAULT_SUBSET, e)
            f = e["impact"] + STATIC_OFFSET
            view = dict(
                kind="image",
                layout="image",
                window={"anchor": "first_wall_collision", "offsets": WINDOWS["static"]},
                indices=[f],
                crop=None,
                size=[W, H],
                flip=None,
                reverse=False,
            )
            true_shape = e["target_mesh"]
            trace = (
                f"The small moving object is a {asked}."
                if answer == "YES"
                else f"The small moving object is a {true_shape}, not a {asked}."
            )
            ev = dict(frame=f, true_shape=true_shape, asked_shape=asked, task="generic_shape_replay")
            idx += 1
            rec = build_record(
                f"{split}/E_shape_verify/{idx:05d}",
                split,
                p["group"],
                p["task"],
                e["trial_id"],
                [e["trial_id"]],
                [media_record(tr, view)],
                [""],
                "\n",
                PROMPTS["shape_verify"].format(shape=asked),
                ["YES", "NO"],
                answer,
                "programmatic_static_mesh_name",
                ev,
                trace,
                semantics=answer == "YES",
            )
            out.append(rec)
    return out


def generate_pilot(subset_root, manifest_path, out_dir, total=PILOT["total"], seed=PILOT["seed"]):
    global DEFAULT_SUBSET
    DEFAULT_SUBSET = Path(subset_root)
    manifest = read(Path(manifest_path))
    need(sum(p["total"] for p in PLAN) == total, "plan total does not match requested total")
    c = {s: summary_trials(manifest, s) for s in ("train", "dev")}
    records = []
    by_task = {p["task"]: p for p in PLAN}
    global _ACTIVE_USAGE, _USAGE_CAP
    _USAGE_CAP = PILOT["usage_cap"]
    _ACTIVE_USAGE = collections.Counter()
    # Reserve paired multi-question trials first, spreading them across distinct trials.
    records += _build_static_pairs(
        c,
        by_task["L3_c1_static_distance"],
        seed,
        margin_min=PILOT["pair_margins"]["standard"],
        margin_max=None,
        force_mirror=False,
    )
    records += _build_static_pairs(
        c,
        by_task["D_hard_static_c1"],
        seed,
        margin_min=PILOT["pair_margins"]["hard_min"],
        margin_max=PILOT["pair_margins"]["hard_max"],
        force_mirror=False,
    )
    records += build_pair_clips(c, by_task["L4c_elasticity_order"], seed, "elasticity")
    records += build_pair_clips(c, by_task["L6_forecast_long"], seed, "forecast_long")
    # Single-trial tasks fill remaining capacity under the global cap.
    records += build_A_curtain(c, by_task["L1_curtain_detection"], seed)
    records += build_A_wall_side(c, by_task["L2_wall_side"], seed)
    records += build_B_direction(c, by_task["L4a_screen_direction"], seed)
    records += build_B_span(c, by_task["L4b_span_compare"], seed, forced_reverse=None)
    records += build_B_reversal(c, by_task["L4b_screen_reversal"], seed)
    records += build_B_next_distance(c, by_task["L5_next_distance"], seed)
    records += build_C_ocp(c, by_task["L7_ocp_contact"], seed)
    records += _build_D_mirror_direction(c, by_task["D_mirror_direction"], seed)
    records += _build_D_reverse_span(c, by_task["D_reverse_span"], seed)
    records += build_B_reversal(c, by_task["D_screen_reversal"], seed, forced_flip=True)
    records += build_E_replay(c, by_task["E_shape_open"], seed)
    need(len(records) == total, f"generated {len(records)} != {total}")
    # deterministic order by group/task/split/id; assign global zero-padded ids already unique
    records.sort(key=lambda r: (r["group"], r["task"], r["split"], r["id"]))
    ids = [r["id"] for r in records]
    need(len(set(ids)) == len(ids), "duplicate sample ids")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "pilot.jsonl"
    tmp = out_dir / "pilot.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(jsonl)
    return records


def _build_D_reverse_span(trials_by_split, plan, seed):
    """Half natural FIRST clips, half time-reversed LAST clips: balanced labels + 50% reversed."""
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        need(n % 2 == 0, "D_reverse_span needs even count")
        cands = []
        for e in trials_by_split[split]:
            tr = Trial(DEFAULT_SUBSET, e)
            inds = collision_indices(e, WINDOWS["span"])
            if inds[0] < 0 or inds[-1] >= e["nframes"] or inds[-1] > e["cutoff"]:
                continue
            traj = tr.traj(inds)
            if any(z is None for z in traj):
                continue
            crop, scale = motion_crop(traj)
            for reverse in (False, True):
                pt = project_trajectory(traj, crop=crop, flip=False, reverse=reverse)
                label, parts = span_label(pt, min_abs=4.0)
                if label is None:
                    continue
                view = dict(
                    kind="video",
                    layout="video",
                    window={"anchor": "first_wall_collision", "offsets": WINDOWS["span"]},
                    indices=inds,
                    crop=crop,
                    size=[W, H],
                    flip=None,
                    reverse=reverse,
                    hide_slots=None,
                )
                trace = f"The small object's horizontal displacement is larger in the {'first' if label == 'FIRST' else 'last'} quarter of the clip."
                ev = dict(
                    reverse=reverse,
                    crop=crop,
                    scale=scale,
                    first_quarter=parts["first"],
                    last_quarter=parts["last"],
                    diff=parts["diff"],
                    diff_abs_threshold=4.0,
                )
                if _can_use_tids([e["trial_id"]], 1):
                    cands.append(
                        dict(
                            answer=label,
                            flip=False,
                            reverse=reverse,
                            trial=e,
                            tr=tr,
                            view=view,
                            trace=trace,
                            ev=ev,
                        )
                    )
        rng = rng_for("d_reverse_span", split, seed)
        first_orig = [c for c in cands if c["answer"] == "FIRST" and not c["reverse"]]
        last_rev = [c for c in cands if c["answer"] == "LAST" and c["reverse"]]
        need(
            len(first_orig) >= n // 2 and len(last_rev) >= n // 2,
            f"D_reverse_span insufficient candidates in {split}: first_orig={len(first_orig)}, last_rev={len(last_rev)}",
        )
        rng.shuffle(first_orig)
        rng.shuffle(last_rev)
        chosen = first_orig[: n // 2]
        used_ids = set()
        for c in chosen:
            _use_tids([c["trial"]["trial_id"]], 1)
            used_ids.add(c["trial"]["trial_id"])
        picked_rev = []
        for c in last_rev:
            if len(picked_rev) >= n // 2:
                break
            tid = c["trial"]["trial_id"]
            if tid in used_ids or not _can_use_tids([tid], 1):
                continue
            _use_tids([tid], 1)
            used_ids.add(tid)
            picked_rev.append(c)
        need(
            len(picked_rev) == n // 2,
            f"D_reverse_span reverse capacity in {split}: {len(picked_rev)} < {n // 2}",
        )
        chosen = chosen + picked_rev
        rng.shuffle(chosen)
        for i, c in enumerate(chosen, 1):
            rec = build_record(
                f"{split}/{plan['task']}/{split[0]}{i:04d}",
                split,
                plan["group"],
                plan["task"],
                c["trial"]["trial_id"],
                [c["trial"]["trial_id"]],
                [media_record(c["tr"], c["view"])],
                [""],
                "\n",
                PROMPTS["span"],
                ["FIRST", "LAST"],
                c["answer"],
                "programmatic_projected_span",
                c["ev"],
                c["trace"],
                semantics=c["answer"] == "FIRST",
            )
            rec["counterfactual_kind"] = "time_reverse" if c["reverse"] else "natural_first_control"
            out.append(rec)
    return out


def _build_D_mirror_direction(trials_by_split, plan, seed):
    out = []
    for split, n in (("train", plan["total"] - plan["dev"]), ("dev", plan["dev"])):
        cands = direction_candidates(trials_by_split, split, forced_flip=True)
        chosen = take_balanced_by_flag(cands, n, seed=f"d_mirror_{seed}", flag="flip", forced_flag=True)
        for i, c in enumerate(chosen, 1):
            rec = build_record(
                f"{split}/{plan['task']}/{split[0]}{i:04d}",
                split,
                plan["group"],
                plan["task"],
                c["trial"]["trial_id"],
                [c["trial"]["trial_id"]],
                [media_record(c["tr"], c["view"])],
                [""],
                "\n",
                PROMPTS["direction"],
                ["LEFT", "RIGHT"],
                c["answer"],
                "programmatic_projected_mask_centroid",
                c["ev"],
                c["trace"],
                semantics=c["answer"] == "LEFT",
            )
            rec["window"] = c["window"]
            rec["counterfactual_kind"] = "horizontal_mirror"
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--subset-root", default=str(DEFAULT_SUBSET))
    m.add_argument("--out", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--subset-root", default=str(DEFAULT_SUBSET))
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--total", type=int, default=PILOT["total"])
    p.add_argument("--seed", type=int, default=PILOT["seed"])
    a = ap.parse_args()
    if a.cmd == "manifest":
        man = build_manifest(a.subset_root, a.out)
        print(
            json.dumps(
                {
                    "manifest": str(a.out),
                    "counts": man["counts"],
                    "dev_dirs": man["split_policy"]["dev_dirs"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        recs = generate_pilot(a.subset_root, a.manifest, a.out_dir, total=a.total, seed=a.seed)
        print(f"wrote {len(recs)} pilot records to {Path(a.out_dir) / 'pilot.jsonl'}")


if __name__ == "__main__":
    main()
