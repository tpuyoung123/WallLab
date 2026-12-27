"""Single-example prefill probes and decoder output activation patching."""

from contextlib import ExitStack

import torch

from walllab.analysis.mechanism import find_attention_layers
from walllab.config.core import need


def positions(spans, length):
    regions = {name: [] for name in ("early", "middle", "late")}
    for span in spans:
        a, b = span["tokens"]
        need(0 <= a < b < length, "invalid visual slice")
        regions[span["segment"]].extend(range(a, b))
    flat = sum(regions.values(), [])
    need(all(regions.values()) and sorted(set(flat)) == flat, "overlapping or missing regions")
    return dict(**regions, last=[length - 1])


@torch.inference_mode()
def prefill(model, feed, answers, regions, layers=(), patch=None, save_region="early"):
    """Capture means and optional donor states, or replace one layer's chosen rows.

    patch = (zero-based layer, region name, unpooled donor tensor). The hook
    runs after a decoder block and before any following DeepStack addition.
    """
    need(not model.training and feed["input_ids"].shape[0] == 1, "requires eval and batch size one")
    length = feed["input_ids"].shape[1]
    modules = find_attention_layers(model)
    need(len(answers) == 2 and answers[0] != answers[1], "expected YES and NO ids")
    need(patch is None or all(i > patch[0] for i in layers), "capture only downstream of patch")
    selected = ([patch[0]] if patch is not None else []) + list(layers)
    need(
        len(set(selected)) == len(selected) and all(0 <= i < len(modules) for i in selected),
        "invalid layer selection",
    )
    for ix in regions.values():
        need(ix and min(ix) >= 0 and max(ix) < length and len(ix) == len(set(ix)), "invalid token positions")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in feed.items()}
    features, bank, calls = {}, {}, set()

    def hook(i):
        def apply(module, args, output):
            need(i not in calls, "hook fired twice")
            calls.add(i)
            h = output[0] if isinstance(output, tuple) else output
            need(h.ndim == 3 and h.shape[:2] == (1, length), "unexpected decoder output")
            if patch is None or i != patch[0]:
                features[i] = torch.stack([h[0, ix].float().mean(0) for ix in regions.values()]).cpu()
                if isinstance(save_region, tuple):
                    bank[i] = {key: h[0, regions[key]].detach().cpu().clone() for key in save_region}
                elif save_region is not None:
                    bank[i] = h[0, regions[save_region]].detach().cpu().clone()
                return None
            _, region, donor = patch
            ix = regions[region]
            need(
                donor.shape == (len(ix), h.shape[-1])
                and donor.dtype == h.dtype
                and torch.isfinite(donor).all().item(),
                "invalid donor tensor",
            )
            changed = h.clone()
            changed[0, ix] = donor.to(h.device)
            return (changed, *output[1:]) if isinstance(output, tuple) else changed

        return apply

    with ExitStack() as cleanup:
        for i in selected:
            cleanup.callback(modules[i].register_forward_hook(hook(i)).remove)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        need(calls == set(selected), "missing hook")
        logits = out.logits[0, -1, answers].float()
        need(torch.isfinite(logits).all().item(), "nonfinite readout")
        return logits.cpu().tolist(), features, bank
