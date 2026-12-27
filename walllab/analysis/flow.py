"""CPU alignment checks before interventions on a single native video."""

from walllab.analysis.mechanism import token_map_from_processor_inputs
from walllab.config.core import HOME, config, digest, need
from walllab.config.settings import PHYSICAL, ROOT, SETTINGS


def align_video(mapping, indices, cuts, temporal_patch_size, hidden=()):
    """Return half-open token ranges. Never absorb timestamps into visual spans."""
    need(len(mapping.blocks) == len(mapping.video_blocks) == 1, "expected one video")
    slices = mapping.video_blocks[0].temporal_slices
    need(
        temporal_patch_size > 0 and len(indices) == len(slices) * temporal_patch_size,
        "processor resampling or padding changed slot count",
    )
    a, b = cuts
    need(0 < a < b < len(indices), "invalid segment boundaries")
    if hidden:
        need(0 <= hidden[0] < hidden[1] <= len(indices), "invalid hidden interval")
    need(all(x % temporal_patch_size == 0 for x in (*cuts, *hidden)), "mixed temporal patch")
    rows = []
    for i, span in enumerate(slices):
        start = i * temporal_patch_size
        rows.append(
            dict(
                segment="early" if start < a else "middle" if start < b else "late",
                hidden=bool(hidden and hidden[0] <= start < hidden[1]),
                frames=indices[start : start + temporal_patch_size],
                tokens=list(span),
            )
        )
    return rows


def smoke_alignment():
    from transformers import AutoProcessor

    from walllab.evaluation.plan import build_input, compile_plan
    from walllab.inference.backend import prepare, prepare_generate

    cfg = config(ROOT / SETTINGS["paths"]["legacy_smoke"])
    plan, images = compile_plan(cfg, HOME)
    proc = AutoProcessor.from_pretrained(
        HOME / next(iter(cfg["models"].values()))["path"], local_files_only=True
    )
    rows, signatures = {}, {}
    for case in plan["cases"]:
        cond = case["condition"]
        view = cond["view"]
        method = prepare if cond["answer"] == "binary" else prepare_generate
        inputs, receipt = method(proc, build_input(case, images))
        mapping = token_map_from_processor_inputs(inputs, proc)
        spans = align_video(
            mapping,
            case["input"]["media"][0]["indices"],
            PHYSICAL["original_cuts"],
            proc.video_processor.temporal_patch_size,
            cfg["views"][view].get("hide_slots", ()),
        )
        key = (case["pair_id"], case["copy"], view)
        signature = digest([receipt["input_ids_sha256"], receipt["pixel_hashes"], spans])
        need(signatures.setdefault(key, signature) == signature, "scoring modes received different inputs")
        rows[case["id"]] = dict(
            view=view, copy=case["copy"], scoring=cond["answer"], signature=signature, slices=spans
        )
    need(
        len(signatures) * len(cfg["answers"]) == len(rows) == SETTINGS["doctor"]["smoke_calls"],
        "incomplete smoke alignment",
    )
    return dict(plan_sha256=digest(plan), cases=rows)
