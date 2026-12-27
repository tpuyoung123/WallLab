"""Fixed-window rule, two independent turns and transfer to readout."""

from pathlib import Path

import numpy as np

import walllab.data.cohort as data
from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import PHYSICAL as P
from walllab.config.settings import PROTOCOLS, frozen, location
from walllab.evaluation.plan import media_item, record
from walllab.protocols import presentation as e  # noqa: F401
from walllab.protocols.hierarchy import EARLY

EARLY_END, LATE_START = P["cuts"]
PREFIX = PROTOCOLS["prefixes"]["split"]
ROOT = location("artifacts")


def specification(key):
    return frozen(PREFIX + key)


_DEFAULT = specification("transfer_base")
PAIRS = [tuple(row) for row in _DEFAULT["assistance"]["fields"]]


def samples(cfg, root):
    ds = cfg["dataset"]
    if cfg["pool"] == "wall":
        need(file_sha(root / ds["cohort"]) == ds["sha256"], "cohort changed")
        for p in read(root / ds["cohort"])["pairs"]:
            for j, c in enumerate(p["clips"]):
                s = data.native((root / ds["root"]).resolve(), c)
                rgb, m = data.scheduled(
                    s, cfg["sampling"]["schedule"], dict(crop=None, size=P["size"]), P["interpolation"]
                )
                yield p["pair_id"], j, s, rgb, m["indices"], None
    else:
        from walllab.data.sft import _apply_cue_highlight

        need(all(file_sha(ROOT / s) == h for s, h in ds["sources"].items()), "readout metadata changed")
        records, overlap, manifest = ds["sources"]
        need(not read(ROOT / overlap)["overlap"], "readout overlap")
        trials = {r["trial_id"]: r for r in read(ROOT / manifest)["trials"] if r["pool"] == "readout"}
        for a in read(ROOT / records):
            r = trials[a["trial"]]
            p = Path(r["video_abs"])
            s = data.native(p.parent, dict(video=p.name, impact=a["impact"]))
            k = s["anchors"]["cutoff"]
            u = s["anchors"]["reset"]
            ix = (
                EARLY
                + np.rint(np.linspace(P["mid_start"], u - 1, LATE_START - EARLY_END)).astype(int).tolist()
                + [u, u + P["late_offset"], *range(k + 1 - P["cutoff_tail"], k + 1)]
            )
            dec = data.decode(p, ix, cfg["sampling"]["fps"])
            dec[k] = _apply_cue_highlight(
                dec[k],
                dict(
                    mask_json_abs=r["mask_json_abs"], frame=k, target_idx=s["target"], zone_idx=r["zone_idx"]
                ),
            )
            rgb = np.stack([dec[t] for t in ix])
            check = rgb.copy()
            check[EARLY_END:LATE_START] = P["gray"]
            need(data.pixels(check) == a["sha"], "readout visible frames changed")
            yield a["trial"], 0, s, rgb, ix, a


def compile_split(cfg, root):
    from walllab.protocols.hierarchy import ZONES

    cases, images, audit = [], {}, {}

    def add(task, view, ans, items, pid, j, gold, **fields):
        cond = dict(model=next(iter(cfg["models"])), task=task, template=task, view=view, answer=ans)
        prompt = cfg["prompts"][task].format(**fields)
        cases.append(
            record(
                cond, pid, j, "AB", "gt", gold, prompt, items, [""] * len(items), cfg["answers"][ans], "\n"
            )
        )

    for pid, j, s, rgb, ix, prior in samples(cfg, root):
        k = s["anchors"]["cutoff"]
        u = s["anchors"]["reset"]
        need(
            ix == sorted(set(ix))
            and ix[:EARLY_END] == EARLY
            and ix[LATE_START:] == [u, u + P["late_offset"], *range(k + 1 - P["cutoff_tail"], k + 1)]
            and k == u + P["reset_gap"],
            "schedule",
        )
        i = s["target"]
        w = s["wall"]
        z = list(s["static"]["object_ids"]).index(s["static"]["zone_id"])

        def obj(t):
            return s["frames"][f"{t:04d}"]["objects"]

        def x(t, index):
            return float(obj(t)["center"][index, 0]) - float(obj(t)["center"][w, 0])

        def vx(t):
            return float(obj(t)["velocities"][i, 0])

        need(
            abs(x(k, i)) < abs(x(k - 1, i))
            and x(k, i) * vx(k) < 0
            and np.isclose(
                abs(vx(k)),
                abs(vx(s["anchors"]["first_wall_collision"] - P["impact_lead"])),
                atol=P["speed_tolerance"],
            ),
            "motion mismatch",
        )
        pad = "NEAR" if abs(x(k, z)) < P["threshold_m"] else "FAR"
        half = float(s["static"]["scale"][z, 0]) / 2
        need(
            np.allclose([abs(x(k, z)) - half, abs(x(k, z)) + half], ZONES[pad], atol=P["geometry_tolerance"]),
            "pad mismatch",
        )
        need(
            not any(f["labels"]["target_contacting_zone"] for t, f in s["frames"].items() if int(t) <= k),
            "pre-cut contact",
        )
        gold = bool(data.measure(s, dict(measure="contact"), k))
        if prior:
            need((gold, pad) == (prior["contact"], prior["pad"]), "label mismatch")
        records = audit.setdefault(pid, [])
        need(len(records) == j, "bad order")
        records.append(
            dict(
                contact=gold,
                pad=pad,
                indices=ix,
                **{PROTOCOLS["receipt_fields"]["distance"]: abs(x(EARLY[-1], i))},
                mesh=prior["mesh"] if prior else None,
            )
        )
        for v, start in cfg["hide_from"].items():
            arr = rgb.copy()
            if start is not None:
                arr[start:LATE_START] = P["gray"]
            obs = [media_item(images, arr, "video", ix, cfg["sampling"]["fps"], cfg["sampling"]["time"])]
            add("E5R", v, "structured", obs, pid, j, gold)
            add("Read", v, "read", obs, pid, j, pad)
            if prior:
                add("E5", v, "structured", obs, pid, j, gold)
                add("E6", v, "direct", obs, pid, j, gold)
    for task in ("Decide", "DecideR"):
        for a, b in cfg["assistance"]["fields"]:
            add(task, "text", "text", [], "decision_table", a + "/" + b, None, early=a, pad=b)
    n = cfg["dataset"]["expected_pairs"]
    need(
        len(audit) == n
        and len(cases)
        == len({c["id"] for c in cases})
        == sum(len(v) for v in audit.values())
        * len(cfg["hide_from"])
        * (4 if cfg["pool"] == "transfer" else 2)
        + len(cfg["assistance"]["fields"]) * len(cfg["assistance"]["arms"]),
        "incomplete design",
    )
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=n,
        planned=len(cases),
        excluded=[],
        audit=audit,
        cases=cases,
        **{PROTOCOLS["receipt_fields"]["presentation"]: True},
    ), images
