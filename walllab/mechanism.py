"""Decoder interventions on a single Qwen3-VL video prefill."""

import functools
import inspect
from contextlib import ExitStack, contextmanager

import numpy as np
import torch

from .config import need


def positions(proc, feed, prompt, cuts):
    ids = feed.input_ids[0].tolist()
    places = np.flatnonzero(np.array(ids) == proc.video_token_id)
    t, h, w = feed.video_grid_thw[0].tolist()
    width = h * w // proc.video_processor.merge_size**2
    need(len(places) == t * width, "unexpected visual token count")
    blocks = places.reshape(t, width)
    need(np.all(np.diff(blocks, axis=1) == 1), "broken temporal patch")
    a, b = cuts
    need(0 < a < b < 2 * t and a % 2 == b % 2 == 0, "mixed temporal patch")
    result = {
        k: z.flatten().tolist()
        for k, z in zip(("early", "middle", "late"), np.split(blocks, [a // 2, b // 2]))
    }
    result["question"] = question_positions(ids, proc.tokenizer.encode(prompt, add_special_tokens=False))
    return dict(**result, last=[len(ids) - 1])


def masks(regions, target, seed):
    source, dest = target.split("-to-")
    groups = dict(regions, video=regions["early"] + regions["middle"] + regions["late"])
    need(source in groups and dest in groups, "unknown attention region")
    causal = torch.ones((groups["last"][0] + 1,) * 2, dtype=torch.bool).tril()
    allowed = causal.clone()
    allowed[torch.tensor(groups[dest])[:, None], groups[source]] = False
    need(allowed.diagonal().all() and not torch.equal(causal, allowed), "invalid attention direction")
    return causal, allowed, matched_mask(causal, allowed, seed)


def matched_mask(causal, allowed, seed):
    """Shuffle eligible keys separately in each query, preserving the diagonal."""
    gen = torch.Generator().manual_seed(seed)
    control = causal.clone()
    counts = (causal & ~allowed).sum(1)
    for q in counts.nonzero().flatten().tolist():
        keys = torch.randperm(q, generator=gen)[: int(counts[q])]
        control[q, keys.to(causal.device)] = False
    need(
        torch.equal(control.sum(1), allowed.sum(1)) and control.diagonal().all().item(),
        "invalid matched control",
    )
    return control


def _combine_attention_mask(attention_mask, allowed, batch_size, seq_len, device):
    allowed_b = allowed.to(device=device, dtype=torch.bool)
    need(
        allowed_b.shape == (seq_len, seq_len),
        f"attention knockout mask shape {tuple(allowed_b.shape)} != prefill shape {(seq_len, seq_len)}",
    )
    allowed_b = allowed_b[None, None, :, :]
    if attention_mask is None:
        return allowed_b.expand(batch_size, -1, seq_len, -1).contiguous()
    m = attention_mask
    if m.dtype == torch.bool:
        if m.ndim == 2:
            m = m[:, None, None, :]
        elif m.ndim == 3:
            m = m[:, None, :, :]
        need(m.ndim == 4, f"unsupported bool attention_mask shape {tuple(m.shape)}")
        need(m.shape[-1] == seq_len, f"attention_mask key length {m.shape[-1]} != {seq_len}")
        return m & allowed_b
    if m.ndim == 2:
        m = m[:, None, None, :]
    elif m.ndim == 3:
        m = m[:, None, :, :]
    need(m.ndim == 4, f"unsupported additive attention_mask shape {tuple(m.shape)}")
    need(m.shape[-1] == seq_len, f"attention_mask key length {m.shape[-1]} != {seq_len}")
    return m.masked_fill(~allowed_b, torch.finfo(m.dtype).min)


def _wrap_attention_forward(forward_fn, allowed):
    sig = inspect.signature(forward_fn)

    @functools.wraps(forward_fn)
    def wrapped(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        hidden = bound.arguments.get("hidden_states")
        if hidden is None and args:
            hidden = args[0]
        need(
            hidden is not None and hasattr(hidden, "shape"), "attention wrapper could not find hidden_states"
        )
        seq_len = int(hidden.shape[1])
        need(
            allowed.shape[0] == seq_len,
            f"AttentionKnockout currently requires a prefill forward matching mask length {allowed.shape[0]}, got {seq_len}",
        )
        batch_size = int(hidden.shape[0])
        orig = bound.arguments.get("attention_mask", None)
        bound.arguments["attention_mask"] = _combine_attention_mask(
            orig, allowed, batch_size, seq_len, hidden.device
        )
        return forward_fn(*bound.args, **bound.kwargs)

    return wrapped


def find_attention_layers(model):
    """Locate the language-model decoder layers with self_attn on Qwen3-VL/PEFT."""
    found = []
    for name, module in model.named_modules():
        layers = getattr(module, "layers", None)
        if not isinstance(layers, (torch.nn.ModuleList, list)) or not len(layers):
            continue
        if all(hasattr(layer, "self_attn") for layer in layers):
            found.append((name, list(layers)))
    need(found, "could not locate decoder layers with self_attn")
    lang = [item for item in found if "language_model" in item[0]]
    chosen = lang or found
    need(len(chosen) == 1, f"ambiguous language layers: {[n for n, _ in chosen]}")
    return chosen[0][1]


def question_positions(ids, prompt_ids):
    starts = [k for k in range(len(ids)) if ids[k : k + len(prompt_ids)] == prompt_ids]
    need(prompt_ids and len(starts) == 1, "ambiguous question tokens")
    return list(range(starts[0], starts[0] + len(prompt_ids)))


def shuffled_delta(recipient, donor, seed):
    # Preserve perturbation norm before casting back to the model dtype.
    order = np.random.default_rng(seed).permutation(len(donor))
    difference = donor.float() - recipient.float()
    return (recipient.float() + difference[order]).to(recipient.dtype)


@torch.inference_mode()
def prefill(model, feed, answers, regions, layers=(), patch=None, save_regions=()):
    """Capture means and optional donor states, or replace one layer's chosen rows.

    patch = (zero-based layer, region name, unpooled donor tensor). The hook
    runs after a decoder block and before any following DeepStack addition.
    """
    need(not model.training and feed["input_ids"].shape[0] == 1, "requires eval and batch size one")
    length = feed["input_ids"].shape[1]
    modules = find_attention_layers(model)
    need(len(answers) == 2 and answers[0] != answers[1], "expected distinct answer ids")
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
                if save_regions:
                    bank[i] = {key: h[0, regions[key]].detach().cpu().clone() for key in save_regions}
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


@contextmanager
def intervene(model, layer, mask):
    layers = find_attention_layers(model)
    need(0 <= layer < len(layers), "invalid attention layer")
    attn = layers[layer].self_attn
    original = attn.forward
    try:
        attn.forward = _wrap_attention_forward(original, mask)
        yield
    finally:
        attn.forward = original


def knockout(inputs, a, seed):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    controls = masks(inputs[-1], a["target"], seed)
    result = []
    with sdpa_kernel(SDPBackend.MATH):
        baseline = prefill(*inputs)[0]
        for layer in a["knockout_layers"]:
            item = dict(layer=layer, baseline=baseline)
            for name, mask in zip(("identity", "blocked", "random"), controls):
                with intervene(inputs[0], layer, mask):
                    item[name] = prefill(*inputs)[0]
            need(item["identity"] == baseline, "attention identity failed")
            item["edges"] = int((controls[0] != controls[1]).sum())
            item["overlap"] = int(((controls[0] != controls[1]) & (controls[0] != controls[2])).sum())
            result.append(item)
    return result


class DecoderReplay:
    """Replay a suffix of a Qwen3-VL decoder after the last visual injection.

    Capture one native prefill. Every intervention starts with the unchanged
    batch, position embeddings and cache-free layer arguments from that prefill.
    """

    @torch.inference_mode()
    def __init__(self, model, inputs, start, regions, answer_ids):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.layers = find_attention_layers(base)
        self.norm = base.model.language_model.norm
        self.head = base.lm_head
        deep = base.config.vision_config.deepstack_visual_indexes
        need(
            not model.training and len(deep) <= start < len(self.layers),
            "replay must start after DeepStack in eval mode",
        )
        self.start = start
        self.inputs = {}
        self.regions = regions
        self.answer_ids = answer_ids

        def hook(i):
            def save(module, args, kwargs):
                need(len(args) == 1 and kwargs.get("past_key_values") is None, "unexpected decoder call")
                self.inputs[i] = (args[0], kwargs)

            return save

        with ExitStack() as stack:
            for i in range(start, len(self.layers)):
                stack.callback(self.layers[i].register_forward_pre_hook(hook(i), with_kwargs=True).remove)
            out = model(**inputs, use_cache=False, logits_to_keep=1)
        self.native = out.logits[:, -1].float()
        need(len(self.inputs) == len(self.layers) - start, "incomplete suffix capture")
        self.weights = torch.zeros(len(regions), inputs["input_ids"].shape[1], device=self.native.device)
        for j, ix in enumerate(regions.values()):
            self.weights[j, ix] = 1 / len(ix)

    @torch.inference_mode()
    def replay(self, read_layer, patch=None, masks=None):
        """Patch a decoder output or override attention masks keyed by block."""
        need(self.start <= read_layer < len(self.layers), "invalid read layer")
        masks = {} if masks is None else masks
        need(all(i in self.inputs for i in masks), "mask outside replay window")
        if patch is None:
            start = self.start
            h = self.inputs[start][0]
        else:
            layer, region, donor = patch
            need(not masks and self.start <= layer < read_layer, "patch must precede readout")
            start = layer + 1
            h = self.inputs[start][0].clone()
            ix = self.regions[region]
            need(donor.shape == (len(h), len(ix), h.shape[-1]) and donor.dtype == h.dtype, "invalid donor")
            h[:, ix] = donor
        for i in range(start, len(self.layers)):
            kw = self.inputs[i][1]
            if i in masks:
                mask = masks[i]
                need(
                    kw.get("attention_mask") is None
                    and mask.dtype == torch.bool
                    and mask.shape == h.shape[1:2] * 2,
                    "invalid replay mask",
                )
                kw = dict(kw, attention_mask=mask[None, None])
            h = self.layers[i](h, **kw)
            if i == read_layer:
                pooled = self.weights @ h.float()
        logits = self.head(self.norm(h)[:, -1:])[:, 0].float()
        return logits[:, self.answer_ids], logits.argmax(-1), pooled


def control_edges(causal, allowed, seed, bin_width=None):
    """Randomize blocked keys, minimizing intersection within each distance bin.

    Without binning this attains the global minimum overlap per query. With
    binning it matches the exact distance histogram at the chosen resolution.
    """
    need(
        causal.device.type == "cpu"
        and causal.shape == allowed.shape
        and causal.ndim == 2
        and causal.dtype == allowed.dtype == torch.bool
        and causal.shape[0] == causal.shape[1]
        and torch.equal(causal, torch.ones_like(causal).tril())
        and not (allowed & ~causal).any()
        and allowed.diagonal().all(),
        "invalid causal mask",
    )
    need(bin_width is None or type(bin_width) is int and bin_width > 0, "invalid distance bin")
    span = bin_width or len(causal)
    rng = np.random.default_rng(seed)
    target = (causal & ~allowed).numpy()
    out = causal.clone()
    for q in np.where(target.any(1))[0]:
        keys = np.arange(q)
        bins = (q - 1 - keys) // span
        for b in np.unique(bins[target[q, :q]]):
            block = keys[bins == b]
            hit = target[q, block]
            count = int(hit.sum())
            choices = np.concatenate((rng.permutation(block[~hit]), rng.permutation(block[hit])))
            out[q, choices[:count]] = False
    need(torch.equal(out.sum(1), allowed.sum(1)) and out.diagonal().all(), "control count mismatch")
    return out


def mapped_regions(proc, feed, prompt, c):
    """Use actual temporal patch IDs and prompt offsets, never template tokens."""
    import re

    result = positions(proc, feed, prompt, c["data"]["cuts"])
    g = c.get("mapping", {})
    if not g.get("enabled"):
        return result
    flat = result["early"] + result["middle"] + result["late"]
    blocks = np.array(flat).reshape(len(c["data"]["frames"]) // 2, -1)
    for name, (a, b) in g["segments"].items():
        result[name] = blocks[a // 2 : b // 2].flatten().tolist()
    tok = proc.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    need(tok["input_ids"] == feed.input_ids[0, result["question"]].tolist(), "prompt offsets mismatch")
    for name, words in g["keywords"].items():
        indices = set()
        for word in words:
            matches = list(re.finditer(r"(?<!\w)" + re.escape(word) + r"(?!\w)", prompt, re.I))
            need(matches, f"keyword not found: {word}")
            for match in matches:
                indices.update(
                    j
                    for j, (a, b) in enumerate(tok["offset_mapping"])
                    if a < match.end() and b > match.start()
                )
        need(indices, "empty keyword group")
        result[name] = [result["question"][j] for j in sorted(indices)]
    return result
