"""Deterministic paired curriculum run by the configured build utility."""

import json
import random
from collections import Counter, defaultdict
from itertools import product

from review import EARLY, V4, ZONES, D, R, file_sha, read, write

from walllab.config.settings import PHYSICAL as P
from walllab.data.dataset import make_messages
from walllab.protocols.presentation import specification

seed = R["seed"]
rng = random.Random(seed)
prompts = specification("base")["prompts"]
rows = read(D / "review.json")
train, dev = ([r for r in rows if r["split"] == s] for s in ("train", "dev"))
assert (len(train), len(dev)) == tuple(R["source_counts"])
for r in train + dev:
    r["video_abs"] = str(D / "subset" / r["video_rel"])
    r["mask_json_abs"] = r["video_abs"].replace("_img.mp4", "_id.json")
cells = list(product(["NEAR", "FAR"], [True, False]))


def cell(r):
    return r["pad"], r["contact"]


def tid(r):
    return r["trial_id"]


def yn(b):
    return "YES" if b else "NO"


def fmt(x):
    return f"{x:.1f}" if abs(x) >= 0.05 else "0.0"


def direction(x):
    return "AWAY" if x > 0 else "TOWARD"


def shuffle(a):
    return rng.sample(a, len(a))


def select(a, n):
    # proportional allocation by shape and hardness, without replacement
    bins = defaultdict(list)
    for r in shuffle(a):
        bins[r["mesh"], bool(r["hard"])].append(r)
    return [
        r
        for _, r in sorted(
            (((j + 0.5) / len(v), r) for v in bins.values() for j, r in enumerate(v)), key=lambda x: x[0]
        )
    ][:n]


core = []
for c in cells:
    core += select([r for r in train if cell(r) == c], R["core_per_cell"])
coreids = set(map(tid, core))
for r in train + dev:
    r["core"] = tid(r) in coreids
assert len(coreids) == 4 * R["core_per_cell"]
records = []


def media(r, arm):
    if arm == "CF":
        return dict(
            kind="video",
            source=P["simulation_source"],
            video_abs=str(D / r["video_rel"]),
            video_rel=r["video_rel"],
            indices=r["schedule"],
            size=P["size"],
            rgb_sha256=r["sha"],
            trial_id=tid(r),
        )
    ix = {"early": EARLY, "pre": R["frames"]["pre"], "post": R["frames"]["post"]}.get(arm, r["schedule"])
    hl = None
    if len(ix) == P["clip_shape"][0]:
        hl = dict(
            mask_json_abs=r["mask_json_abs"],
            frame=ix[-1],
            target_idx=r["target_idx"],
            zone_idx=r["zone_idx"],
        )
    return dict(
        kind="video",
        trial_id=tid(r),
        video_rel=r["video_rel"],
        video_abs=r["video_abs"],
        indices=ix,
        size=P["size"],
        hide_slots={"B3": [0, P["cuts"][1]], "M_mid": P["cuts"]}.get(arm),
        highlight=hl,
    )


def add(group, task, rs, arm, prompt, out, allowed=None, info=None):
    split = rs[0]["split"] if rs else "train"
    ids = list(map(tid, rs))
    views = [media(r, arm) for r in rs]
    labels = ["Video A: ", "\nVideo B: "] if len(rs) == 2 else [""] * len(rs)
    sep = "\n" if rs else ""
    msg = make_messages(views, prompt, labels, sep, "", out)
    msg[1]["content"] = out
    ans = out.splitlines()[-1].split(": ")[-1]
    records.append(
        dict(
            schema=P["direct_schema"],
            id=f"{split}/{task}/{len(records):05}",
            task=task,
            group=group,
            split=split,
            trial_ids=ids,
            pair_group="|".join(ids),
            media=views,
            labels=labels,
            separator=sep,
            messages=msg,
            prompt=prompt,
            answer_token=ans,
            allowed_tokens=allowed or [ans],
            arm=arm,
            evidence_audit=info or {},
            label_source="given_rule" if not rs else "pybullet" if arm == "CF" else "physion",
        )
    )


binary = ["YES", "NO"]
pads = ["NEAR", "FAR"]


def sample(n):
    return shuffle([r for c in cells for r in rng.sample([x for x in train if cell(x) == c], n // 4)])


def view(j):
    return "B0" if j % 5 < 2 else "M_mid"


for j, r in enumerate(sample(R["visibility"])):
    add(
        "T1",
        "pad",
        [r],
        view(j),
        "Is the yellow pad in the final frame NEAR or FAR from the wooden wall? Return only NEAR or FAR.",
        r["pad"],
        pads,
    )
    for task, span, arm in [
        ("early_visibility", "first 16", "B3" if j % 2 else "M_mid"),
        ("middle_visibility", "middle eight (17–24)", "M_mid" if j % 2 else "B0"),
    ]:
        add(
            "T1",
            task,
            [r],
            arm,
            f"Are the {span} frames all solid gray? Return VISIBILITY: OCCLUDED if all gray, otherwise VISIBILITY: VISIBLE.",
            "VISIBILITY: " + ("VISIBLE" if j % 2 == 0 else "OCCLUDED"),
            ["VISIBLE", "OCCLUDED"],
        )
dist = "horizontal distance between the moving object center and the wall center plane"
short = "Return just the number with one decimal place."
for task, n, q, fn in [
    ("distance", R["regression"]["distance"], dist + " in meters", lambda r: r["d"]),
    ("speed", R["regression"]["speed"], "absolute wall-normal speed in m/s", lambda r: abs(r["v"])),
    (
        "height",
        R["regression"]["height"],
        "height of the bottom of the moving object above the floor in meters",
        lambda r: r["b"],
    ),
]:
    picks = sample(n)
    if task == "distance":
        # Include every non-core trajectory in auxiliary supervision only.
        picks = shuffle([x for x in train if not x["core"]] + rng.sample(core, n - (len(train) - len(core))))
    for r in picks:
        add("T2", task, [r], "early", f"Estimate the {q} in the last frame. " + short, fmt(fn(r)))
for arm, picks in [
    ("pre", sample(R["direction"])),
    ("post", rng.sample([r for r in train if r["v"] > 0.2], R["direction"])),
]:
    for r in picks:
        add(
            "T2",
            "direction",
            [r],
            arm,
            "Is the moving object traveling toward or away from the wall at the end? Return TOWARD or AWAY.",
            direction(r["pre"][1] if arm == "pre" else r["v"]),
            ["TOWARD", "AWAY"],
        )
used = set()
for j in range(R["comparison"]):
    a, b = rng.choice(
        [
            (x, y)
            for x in rng.sample(train, R["comparison_pool"])
            for y in train
            if x["mesh"] == y["mesh"]
            and x["pad"] == y["pad"]
            and x["d"] > y["d"] + R["min_pair_gap"]
            and tid(x) not in used
            and tid(y) not in used
        ]
    )
    used.update(map(tid, [a, b]))
    add(
        "T2",
        "compare",
        [a, b] if j % 2 else [b, a],
        "early",
        "Which video ends with the larger " + dist + "? Return A or B.",
        "A" if j % 2 else "B",
        ["A", "B"],
    )
intro = "In this 32-frame video, frames 1–16 show the first trial through its rebound. Frames 25–32 show a reset trial. Some frames may be gray. "
definition = "Use the " + dist + " in frame 16 rounded to 0.1 m. Below 1.7 m is NEAR, otherwise FAR. "
for task, n in R["auxiliary"].items():
    picks = [r for p in pads for r in rng.sample([x for x in train if x["early"] == p], n // 2)]
    if task == "motion":
        picks = [r for sign in [-1, 1] for r in rng.sample([x for x in train if x["v"] * sign > 0.1], 60)]
    for j, r in enumerate(shuffle(picks)):
        q, out, allowed = {
            "recall": ("Estimate the " + dist + " in frame 16 in meters. " + short, fmt(r["d"]), None),
            "classify": (definition + "Return NEAR or FAR.", r["early"], pads),
            "motion": (
                "In frame 16 report absolute wall-normal speed in m/s to one decimal and direction. Use two lines SPEED: number and DIRECTION: AWAY or TOWARD.",
                f"SPEED: {fmt(abs(r['v']))}\nDIRECTION: {direction(r['v'])}",
                ["AWAY", "TOWARD"],
            ),
            "read": (
                definition
                + "Also classify the final yellow pad relative to the wall. Return two lines EARLY_REBOUND: NEAR or FAR and LATE_PAD: NEAR or FAR.",
                f"EARLY_REBOUND: {r['early']}\nLATE_PAD: {r['pad']}",
                pads,
            ),
        }[task]
        add("T3", task, [r], view(j), intro + q, out, allowed)
rules = [
    "Answer YES exactly when the two categories match, otherwise NO.",
    "Same category means YES. Different categories mean NO.",
    "Use equality only. Equal labels give YES, unequal labels give NO.",
    "If both labels are NEAR or both are FAR, return YES. Otherwise return NO.",
    "Return NO for different labels and YES for identical labels.",
]
for a, b in product(pads, repeat=2):
    for rule, (key1, key2), rev, first in product(
        rules,
        [("EARLY_REBOUND", "LATE_PAD"), ("Rebound", "Pad"), ("Early class", "Late class")],
        range(2),
        range(2),
    ):
        fields = [key1 + ": " + a, key2 + ": " + b]
        data = "\n".join(fields[::-1] if rev else fields)
        add(
            "T4",
            "match",
            [],
            "text",
            (rule + "\n" + data if first else data + "\n" + rule) + "\nReturn YES or NO only.",
            yn(a == b),
            binary,
            dict(a=a, b=b),
        )
for p in pads:
    lo, hi = [round(x * 100) for x in ZONES[p]]
    for x in [
        lo,
        hi,
        *rng.sample(range(lo + 1, hi), 58),
        *rng.sample(range(1, lo), min(30, lo - 1)),
        *rng.sample(range(hi + 1, hi + 81), 60 - min(30, lo - 1)),
    ]:
        add(
            "T4",
            "interval",
            [],
            "text",
            f"A point lands at {x / 100:.2f} m. Is it inside the closed interval [{lo / 100:.2f}, {hi / 100:.2f}] m, including the endpoints? Return YES or NO only.",
            yn(lo <= x <= hi),
            binary,
            dict(cm=x, pad=p),
        )


def physical(r, arm, task, variant=0):
    q = (
        prompts["E6"]
        .split("\nGive your best")[0]
        .replace(
            "The object approaches the wall with the same horizontal speed in both trials.",
            "The object approaches the wall in both trials. The approach speeds may differ.",
        )
    )
    if variant:
        q = q.replace(
            "After the video ends, will the object touch this pad in the second trial?",
            [
                "Will the moving object make contact with the yellow pad later in trial two?",
                "Predict whether the red object will touch the yellow pad after the last frame.",
            ][variant - 1],
        )
    ans = yn(r["contact"])
    fields = dict(
        DISTANCE_M=fmt(r["d"]),
        SPEED_M_S=fmt(abs(r["v"])),
        DIRECTION=direction(r["v"]),
        HEIGHT_M=fmt(r["b"]),
        LATE_PAD=r["pad"],
        ANSWER=ans,
    )
    if task == "gt":
        lo, hi = ZONES[r["pad"]]
        q += f"\nAdditional measurements in frame 16 of 32: {dist} {r['d']:.3f} m, wall-normal velocity {r['v']:+.3f} m/s (positive away), vertical velocity {r['vy']:+.3f} m/s (positive up), bottom height {r['b']:.3f} m. The second pad spans [{lo}, {hi}] m from the wall center plane. Predict actual contact; return only YES or NO."
        group = "T4"
        out = ans
    elif task == "autonomous":
        q += "\nGive your best prediction even if some frames are hidden. Answer only YES or NO."
        group = "T6"
        out = ans
    else:
        group = "T5"
        if task == "qualitative":
            q += (
                "\n"
                + definition
                + "Classify the final pad relative to the wall. Return exactly three lines.\nEARLY_REBOUND: NEAR or FAR\nLATE_PAD: NEAR or FAR\nANSWER: YES or NO"
            )
            fields = dict(EARLY_REBOUND=r["early"], LATE_PAD=r["pad"], ANSWER=ans)
        else:
            q += "\nFor frame 16 of 32 estimate the " + dist + " in meters"
            if task == "state":
                q += ", absolute wall-normal speed in m/s, direction relative to the wall and object bottom height above the floor in meters"
            else:
                fields = {k: fields[k] for k in ["DISTANCE_M", "LATE_PAD", "ANSWER"]}
            q += (
                ". Classify the final pad relative to the wall. Use one decimal place. Return exactly these lines:\n"
                + "\n".join(
                    k
                    + ": "
                    + dict(DIRECTION="AWAY or TOWARD", LATE_PAD="NEAR or FAR", ANSWER="YES or NO").get(
                        k, "number"
                    )
                    for k in fields
                )
            )
        out = "\n".join(k + ": " + v for k, v in fields.items())
    add(group, task, [r], arm, q, out, binary, dict(hard=r["hard"], pad=r["pad"], contact=r["contact"]))


usage = Counter()


def draw(pool, n, h):
    good = [r for r in pool if r["hard"]]
    easy = [r for r in pool if not r["hard"]]
    h = max(n - len(easy), min(len(good), h))

    def pick(a, k):
        return sorted(shuffle(a), key=lambda r: usage[tid(r)])[:k]

    a = shuffle(pick(good, h) + pick(easy, n - h))
    assert len(a) == n
    usage.update(map(tid, a))
    return a


for c in cells:
    pool = [r for r in core if cell(r) == c]
    for task, n in R["supervision"].items():
        for j, r in enumerate(draw(pool, n, round(R["hard_fraction"] * n))):
            physical(r, view(j), task)
    # Every core trajectory occurs at least once with the middle hidden.
    usage.clear()
    order = shuffle(pool)
    for r in order:
        physical(r, "M_mid", "autonomous")
    nh = sum(bool(r["hard"]) for r in order)
    mid = R["extra_mid"]

    def target(n):
        return round(R["hard_fraction"] * (len(order) + mid + n))

    extra = draw(order, mid, min(mid, max(0, target(0) - nh)))
    for j, r in enumerate(extra):
        physical(r, "M_mid", "autonomous", 1 + j % 2)
    for j, r in enumerate(
        draw(order, R["visible"], max(0, target(R["visible"]) - nh - sum(bool(r["hard"]) for r in extra)))
    ):
        physical(r, "B0", "autonomous", j % 3)
    usage.clear()
sim = read(D / "scenes.json")
scenes = sim["rows"]
for r in scenes:
    r.update(
        split="train",
        pool=P["simulation_source"],
        trial_id=f"cf/{r['i']:03}",
        video_rel=f"media/{r['i']}.npy",
        schedule=sim["indices"],
    )
for edge, (a, b) in enumerate([(0, 2), (1, 3), (0, 1), (2, 3)]):
    for j, k in enumerate(shuffle(list(range(R["simulation_groups"])))):
        rs = [scenes[4 * k + i] for i in (a, b)]
        if j % 2:
            rs.reverse()
        assert rs[0]["gold"] != rs[1]["gold"]
        q = "Each video shows a red ball rebounding from a wall, a gray gap and then a fresh launch with the same ball and wall as in that video. In the second launch, which video will have the ball touch the yellow pad at its first landing? Return A or B only."
        add(
            "T7",
            "vary_restitution" if edge < 2 else "vary_pad",
            rs,
            "CF",
            q,
            "A" if rs[0]["gold"] else "B",
            ["A", "B"],
            dict(block=k, edge=edge),
        )
for r in dev:
    r["eval_eligible"] = min(r["areas"]) >= P["area"]
    if not r["eval_eligible"]:
        continue
    for arm in ("B0", "M_mid"):
        for task in ("qualitative", "autonomous"):
            physical(r, arm, task)
rng.shuffle(records)
write(
    D / R["manifest"],
    dict(
        subset_root=str(D / "subset"),
        source_sha=file_sha(V4),
        review_sha=file_sha(D / "review.json"),
        seed=seed,
        trials=train + dev + scenes,
    ),
)
write(D / "core.json", sorted(coreids))
with (D / R["pilot"]).open("w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(Counter((r["split"], r["group"]) for r in records))
