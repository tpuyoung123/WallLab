"""Validate the serialized records independently of build.py before pinning the YAML."""

import json
import re
from collections import Counter
from pathlib import Path

from review import EARLY, V4, ZONES, D, R, file_sha, read, write

from walllab.config.settings import PHYSICAL
from walllab.data.dataset import make_messages
from walllab.training.train import parse_eval_answer

if not __debug__:
    raise RuntimeError("assertions required")
P = D / R["pilot"]
M = D / R["manifest"]
A = D / R["audit"]
manifest = read(M)
rows = read(D / "review.json")
staged = read(D / "staged.json")
assert manifest["source_sha"] == file_sha(V4) and manifest["review_sha"] == file_sha(D / "review.json")
assert len(rows) == R["review_count"] and len(staged) == sum(R["source_counts"])
for key in ("video_sha", "frames_sha", "traj_sha"):
    assert len({x[key] for x in rows}) == R["review_count"]
by = {x["trial_id"]: x for x in manifest["trials"]}
assert len(by) == sum(R["source_counts"]) + 4 * R["simulation_groups"]
core = set(read(D / "core.json"))


def cell(x):
    return x["pad"] + "_" + ("YES" if x["contact"] else "NO")


def counts(a):
    return dict(Counter(map(cell, a)))


train = [r for r in rows if r["split"] == "train"]
dev = [r for r in rows if r["split"] == "dev" and min(r["areas"]) >= PHYSICAL["area"]]
assert (
    len(train) == R["source_counts"][0]
    and len(dev) == R["dev_eligible"]
    and not {x["mesh"] for x in train} & {x["mesh"] for x in dev}
)
assert len(core) == 4 * R["core_per_cell"] and set(counts([by[t] for t in core]).values()) == {
    R["core_per_cell"]
}
for r in rows:
    if r["split"] not in ("train", "dev"):
        continue
    t = r["trial_id"]
    x = by[t]
    assert all(r[k] == x[k] for k in r if k not in ("video_abs", "mask_json_abs"))
    assert x["core"] == (t in core) and x["late"][1] < 0 and x["pre"][1] < 0
    assert x["contact"] == (x["first_contact"] is not None) and (
        not x["contact"] or x["first_contact"] > x["clean_cutoff"]
    )
    for key in ["video_abs", "mask_json_abs"]:
        p = Path(x[key])
        h = file_sha(p)
        assert h == staged[t][p.name] and (key != "video_abs" or h == x["video_sha"])
sim = read(D / "scenes.json")
assert len(read(D / "verified_physics.json")) == 240
for r in sim["rows"]:
    s = by[f"cf/{r['i']:03}"]
    assert all(s[k] == v for k, v in r.items()) and r["gold"] == r["check"]["gold"]
data = list(map(json.loads, P.open()))
assert len(set(x["id"] for x in data)) == len(data) == R["train"] + R["dev"]
assert len({(x["prompt"], str(x["media"])) for x in data}) == len(data)
tr = [x for x in data if x["split"] == "train"]
ev = [x for x in data if x["split"] == "dev"]
assert Counter(x["group"] for x in tr) == dict(zip(["T" + str(i) for i in range(1, 8)], R["group_counts"]))
assert {t for x in tr if x["group"] != "T7" for t in x["trial_ids"]} == {x["trial_id"] for x in train}
assert {t for x in ev for t in x["trial_ids"]} == {x["trial_id"] for x in dev}
assert {t for x in tr if x["group"] == "T6" for t in x["trial_ids"]} == core
assert Counter((x["task"], x["arm"]) for x in ev) == {
    (t, a): R["dev_eligible"] for t in ("qualitative", "autonomous") for a in ("B0", "M_mid")
}
rx = r"(?m)^(?:ANSWER: )?(YES|NO)$"


def yn(v):
    return "YES" if v else "NO"


def number(v):
    return f"{v:.1f}" if abs(v) >= 0.05 else "0.0"


for x in data:
    task = x["task"]
    arm = x["arm"]
    q = x["prompt"]
    out = x["messages"][1]["content"]
    info = x["evidence_audit"]
    rr = [by[t] for t in x["trial_ids"]]
    assert [m["trial_id"] for m in x["media"]] == x["trial_ids"] and all(r["split"] == x["split"] for r in rr)
    assert make_messages(x["media"], q, x["labels"], x["separator"], "", "")[0] == x["messages"][0]
    assert (
        "same horizontal speed" not in q
        and "ANSWER: OCCLUDED" not in out
        and x["answer_token"] in x["allowed_tokens"]
    )
    if rr:
        r = rr[0]
    for m, z in zip(x["media"], rr):
        ix = m["indices"]
        assert ix == sorted(set(ix)) and m["size"] == PHYSICAL["size"] and m["video_rel"] == z["video_rel"]
        if arm == "CF":
            assert ix == sim["indices"] and m["rgb_sha256"] == z["sha"]
            continue
        assert min(z["areas"]) >= PHYSICAL["area"] and m["video_abs"] == z["video_abs"]
        if arm in ("B0", "M_mid", "B3"):
            assert (
                ix == z["schedule"]
                and ix[: PHYSICAL["cuts"][0]] == EARLY
                and ix[PHYSICAL["cuts"][0]] == PHYSICAL["mid_start"]
                and ix[PHYSICAL["cuts"][1] - 1] == z["reset"] - 1
                and ix[PHYSICAL["cuts"][1]] == z["reset"]
                and ix[-1] == z["first_late_wall_coll"] - 2
            )
            assert m["hide_slots"] == dict(B0=None, M_mid=PHYSICAL["cuts"], B3=[0, PHYSICAL["cuts"][1]])[arm]
            assert m["highlight"] == dict(
                mask_json_abs=z["mask_json_abs"],
                frame=ix[-1],
                target_idx=z["target_idx"],
                zone_idx=z["zone_idx"],
            )
            if arm == "B3":
                assert task == "early_visibility"
        else:
            assert (
                ix == dict(early=EARLY, pre=R["frames"]["pre"], post=R["frames"]["post"])[arm]
                and not m["highlight"]
                and not m["hide_slots"]
            )
    if task == "match":
        assert " " + info["a"] in q and " " + info["b"] in q
        expected = yn(info["a"] == info["b"])
    elif task == "interval":
        v, lo, hi = map(float, re.findall(r"\d+\.\d+", q))
        expected = yn(lo <= v <= hi)
    elif arm == "CF":
        a, b = rr
        assert a["block"] == b["block"] and a["params"] == b["params"] and a["gold"] != b["gold"]
        assert (a["e"] == b["e"]) == (task == "vary_pad") and (a["pad"] == b["pad"]) == (
            task == "vary_restitution"
        )
        expected = "A" if a["gold"] else "B"
    elif task.endswith("visibility"):
        expected = "VISIBILITY: " + (
            "OCCLUDED" if arm == ("B3" if task == "early_visibility" else "M_mid") else "VISIBLE"
        )
    elif task == "compare":
        assert abs(r["d"] - rr[1]["d"]) > R["min_pair_gap"]
        expected = "A" if r["d"] > rr[1]["d"] else "B"
    else:
        d = number(r["d"])
        speed = number(abs(r["v"]))
        height = number(r["b"])
        direction = "TOWARD" if (r["pre"][1] if arm == "pre" else r["v"]) < 0 else "AWAY"
        early = "FAR" if float(d) >= PHYSICAL["threshold_m"] else "NEAR"
        pad = r["pad"]
        ans = yn(r["contact"])
        pair = f"EARLY_REBOUND: {early}\nLATE_PAD: {pad}"
        end = f"LATE_PAD: {pad}\nANSWER: {ans}"
        motion = f"SPEED: {speed}\nDIRECTION: {direction}"
        expected = dict(
            distance=d,
            recall=d,
            pad=pad,
            speed=speed,
            height=height,
            direction=direction,
            classify=early,
            read=pair,
            motion=motion,
            qualitative=pair + "\nANSWER: " + ans,
            quantitative=f"DISTANCE_M: {d}\n" + end,
            state=f"DISTANCE_M: {d}\nSPEED_M_S: {speed}\nDIRECTION: {direction}\nHEIGHT_M: {height}\n" + end,
            gt=ans,
            autonomous=ans,
        )[task]
        if task in ("gt", "qualitative", "quantitative", "state", "autonomous"):
            assert arm in ("B0", "M_mid") and (x["split"] == "dev" or r["trial_id"] in core)
            assert parse_eval_answer(out, rx, x["allowed_tokens"]) == ans and info["hard"] == r["hard"]
            if task == "gt":
                assert all(
                    v in q
                    for v in [
                        f"{r['d']:.3f}",
                        f"{r['v']:+.3f}",
                        f"{r['vy']:+.3f}",
                        f"{r['b']:.3f}",
                        str(ZONES[pad][0]),
                        str(ZONES[pad][1]),
                    ]
                )
            else:
                assert "Additional measurements" not in q
    assert out == expected and out.splitlines()[-1].split(": ")[-1] == x["answer_token"], x["id"]
summary = {}
for task, n in [
    ("qualitative", 320),
    ("quantitative", 400),
    ("state", 240),
    ("gt", 240),
    ("autonomous", 1200),
]:
    a = [x for x in tr if x["task"] == task]
    assert len(a) == n
    for arm, k in [("B0", n // 10), ("M_mid", n * 3 // 20)]:
        cc = counts([by[x["trial_ids"][0]] for x in a if x["arm"] == arm])
        assert len(cc) == 4 and set(cc.values()) == {k}
    hard = sum(bool(x["evidence_audit"]["hard"]) for x in a)
    assert R["hard_limits"][0] <= hard / n <= R["hard_limits"][1]
    summary[task] = dict(
        total=n,
        hard=hard,
        unique=len(set(x["trial_ids"][0] for x in a)),
        B0_per_cell=n // 10,
        M_mid_per_cell=n * 3 // 20,
    )
assert Counter((x["evidence_audit"]["a"], x["evidence_audit"]["b"]) for x in tr if x["task"] == "match") == {
    (a, b): 60 for a in ZONES for b in ZONES
}
assert Counter((x["evidence_audit"]["edge"], x["answer_token"]) for x in tr if x["arm"] == "CF") == {
    (a, b): 30 for a in range(4) for b in "AB"
}
assert (
    len({(x["evidence_audit"]["block"], x["evidence_audit"]["edge"]) for x in tr if x["arm"] == "CF"}) == 240
)
write(
    A,
    dict(
        passed=True,
        failures=[],
        pilot_sha256=file_sha(P),
        manifest_sha256=file_sha(M),
        source_counts=counts(train),
        core_counts={
            key: Counter(cell(by[t]) for t in core)[key]
            for key in ("FAR_NO", "NEAR_YES", "FAR_YES", "NEAR_NO")
        },
        dev_counts=counts(dev),
        dev_excluded=[
            x["trial_id"] for x in rows if x["split"] == "dev" and min(x["areas"]) < PHYSICAL["area"]
        ],
        unique_fingerprints_per_method=R["review_count"],
        physical=summary,
        hard_candidates=sum(bool(x["hard"]) for x in train),
        flags=Counter(f for x in train for f in x["hard"]),
        train_tasks=Counter(x["task"] for x in tr),
        dev_tasks=Counter(x["task"] for x in ev),
    ),
)
print(A.read_text())
