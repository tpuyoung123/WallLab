"""Matched L7 presentation and response contrasts at a fixed horizon."""

import cv2
import numpy as np

import walllab.data.cohort as data
from walllab.config.core import digest, file_sha, need, read
from walllab.config.settings import PHYSICAL as P
from walllab.config.settings import PROTOCOLS, frozen
from walllab.evaluation.plan import media_item, record

EARLY_END, LATE_START = P["cuts"]
PREFIX = PROTOCOLS["prefixes"]["presentation"]


def specification(model):
    return frozen(PREFIX + model)


RULE = P["legacy_rule"]
COMMON = P["legacy_text"]["common"]


def grids(rgb, ix, hide):
    tiles = rgb.copy()
    for i, t in enumerate(tiles):
        label = f"s{i:02d} GRAY" if hide is not None and hide <= i < LATE_START else f"s{i:02d} f={ix[i]:03d}"
        cv2.rectangle(t, (2, 2), (132, 22), (20, 20, 20), -1)
        cv2.putText(t, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    pages, rows, cols = P["grid"]
    h, w, c = tiles.shape[1:]
    return np.ascontiguousarray(
        tiles.reshape(pages, rows, cols, h, w, c).transpose(0, 1, 3, 2, 4, 5)
    ).reshape(pages, rows * h, cols * w, c)


def compile_presentation(cfg, root):
    from walllab.protocols.hierarchy import EARLY, ZONES

    ds = cfg["dataset"]
    need(file_sha(root / ds["cohort"]) == ds["sha256"], "cohort changed")
    cases, images, audit = [], {}, {}
    for p in read(root / ds["cohort"])["pairs"]:
        pid = p["pair_id"]
        entries = audit[pid] = []
        for j, c in enumerate(p["clips"]):
            s = data.native((root / ds["root"]).resolve(), c)
            rgb, m = data.scheduled(
                s, cfg["sampling"]["schedule"], dict(crop=None, size=P["size"]), P["interpolation"]
            )
            ix = m["indices"]
            r, k = s["anchors"]["reset"], s["anchors"]["cutoff"]
            need(
                ix
                == EARLY
                + np.rint(np.linspace(P["mid_start"], r - 1, LATE_START - EARLY_END)).astype(int).tolist()
                + [r, r + P["late_offset"], *range(k + 1 - P["cutoff_tail"], k + 1)],
                "wrong timing",
            )
            i, w = s["target"], s["wall"]
            z = list(s["static"]["object_ids"]).index(s["static"]["zone_id"])

            def offset(t, obj):
                x = s["frames"][f"{t:04d}"]["objects"]["center"][:, 0].astype(float)
                return float(x[obj] - x[w])

            zone = abs(offset(k, z))
            half = float(s["static"]["scale"][z, 0]) / 2
            pad = "NEAR" if zone < P["threshold_m"] else "FAR"
            need(
                np.allclose([zone - half, zone + half], ZONES[pad], atol=P["geometry_tolerance"]),
                "pad changed",
            )

            def vx(t):
                return float(s["frames"][f"{t:04d}"]["objects"]["velocities"][i, 0])

            need(
                abs(offset(k, i)) < abs(offset(k - 1, i))
                and offset(k, i) * vx(k) < 0
                and np.isclose(
                    abs(vx(k)), abs(vx(c["impact"] - P["impact_lead"])), atol=P["speed_tolerance"]
                ),
                "approach speed mismatch",
            )
            gold = bool(data.measure(s, dict(measure="contact"), k))
            entries.append(
                dict(
                    contact=gold,
                    pad=pad,
                    **{PROTOCOLS["receipt_fields"]["distance"]: abs(offset(EARLY[-1], i))},
                    indices=ix,
                    source=c["video"],
                    vx_first=vx(c["impact"] - P["impact_lead"]),
                    vx_last=vx(k),
                )
            )
            for view, hide in cfg["hide_from"].items():
                arr = rgb.copy()
                if hide is not None:
                    arr[hide:LATE_START] = P["gray"]
                grid = grids(arr, ix, hide)
                media = {
                    "video": [
                        media_item(images, arr, "video", ix, cfg["sampling"]["fps"], cfg["sampling"]["time"])
                    ]
                }
                for layout, parts in [
                    ("grid4", grid),
                    ("grid2", grid.reshape(-1, P["grid_rows"] * rgb.shape[1], *grid.shape[2:])),
                ]:
                    media[layout] = [
                        media_item(
                            images, x[None], "image", [0], cfg["sampling"]["fps"], cfg["sampling"]["time"]
                        )
                        for x in parts
                    ]
                for task, (layout, style) in cfg["assistance"]["arms"].items():
                    spec = "direct" if style == "direct" else "structured"
                    cond = dict(
                        model=next(iter(cfg["models"])), task=task, view=view, template=task, answer=spec
                    )
                    items = media[layout]
                    cases.append(
                        record(
                            cond,
                            pid,
                            j,
                            "AB",
                            "gt",
                            gold,
                            cfg["prompts"][task],
                            items,
                            [""] * len(items),
                            cfg["answers"][spec],
                            "\n",
                        )
                    )
        need(
            len(entries) == 2
            and entries[0]["contact"] != entries[1]["contact"]
            and entries[0]["pad"] == entries[1]["pad"],
            "pair mismatch",
        )
    need(
        len(audit) == ds["expected_pairs"]
        and len(cases)
        == len({c["id"] for c in cases})
        == sum(map(len, audit.values())) * len(cfg["hide_from"]) * len(cfg["assistance"]["arms"]),
        "incomplete design",
    )
    return dict(
        format=3,
        config_sha256=digest(cfg),
        eligible_pairs=len(audit),
        planned=len(cases),
        excluded=[],
        audit=audit,
        cases=cases,
        **{PROTOCOLS["receipt_fields"]["presentation"]: True},
    ), images
