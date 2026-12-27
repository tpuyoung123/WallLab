"""Map-the-Flow-style causal analysis primitives for Qwen3-VL in WallLab.

Provides token-span mapping (vision/video temporal slices/text/question/last),
attention-knockout masks, random-block controls, a context-manager attention
hook for Qwen3-VL language layers, and next-token log-probability readouts.
It ports the intervention ideas from third_party/map-the-flow without importing
its LLaVA/InternVL-specific dependencies or modifying the main environment.
"""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass, field

import torch

from walllab.config.core import need
from walllab.config.settings import ANALYSIS

_TOKENS = ANALYSIS["tokens"]
DEFAULT_IMAGE_TOKEN_ID = _TOKENS["image"]
DEFAULT_VIDEO_TOKEN_ID = _TOKENS["video"]
DEFAULT_VISION_START_ID = _TOKENS["vision_start"]
DEFAULT_VISION_END_ID = _TOKENS["vision_end"]
DEFAULT_MERGE_SIZE = _TOKENS["merge"]


@dataclass
class VisionBlock:
    block_id: int
    media_index: int
    kind: str
    grid: tuple[int, int, int]
    token_start: int
    token_end: int
    merge_size: int = DEFAULT_MERGE_SIZE
    slice_ranges: list[tuple[int, int]] = field(default=None)

    def __post_init__(self):
        t, h, w = self.grid
        need(h * w % (self.merge_size**2) == 0, f"grid {self.grid} not merge-aligned")
        slice_len = (h * w) // (self.merge_size**2)
        if self.slice_ranges is None:
            need(
                slice_len * t == self.token_end - self.token_start,
                f"vision block token count {self.token_end - self.token_start} != grid {self.grid} / merge {self.merge_size}",
            )
            self.slice_ranges = [
                (self.token_start + i * slice_len, self.token_start + (i + 1) * slice_len) for i in range(t)
            ]
        else:
            self.slice_ranges = [(int(a), int(b)) for a, b in self.slice_ranges]
            need(
                len(self.slice_ranges) == t,
                f"expected {t} temporal slices for grid {self.grid}, got {len(self.slice_ranges)}",
            )
            need(all(0 <= a < b for a, b in self.slice_ranges), "invalid temporal slice range")
            need(
                sum(b - a for a, b in self.slice_ranges) == slice_len * t,
                f"vision slice tokens != grid {self.grid} / merge {self.merge_size}",
            )

    @property
    def num_tokens(self):
        return sum(b - a for a, b in self.slice_ranges)

    @property
    def temporal_slices(self):
        return list(self.slice_ranges)


@dataclass
class TokenMap:
    seq_len: int
    ids: list[int]
    blocks: list[VisionBlock]
    vision_positions: list[int]
    text_positions: list[int]
    question_positions: list[int]
    last_positions: list[int]
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID
    video_token_id: int = DEFAULT_VIDEO_TOKEN_ID
    vision_start_id: int = DEFAULT_VISION_START_ID
    vision_end_id: int = DEFAULT_VISION_END_ID
    merge_size: int = DEFAULT_MERGE_SIZE
    extra: dict = field(default_factory=dict)

    @property
    def video_blocks(self):
        return [b for b in self.blocks if b.kind == "video"]

    @property
    def image_blocks(self):
        return [b for b in self.blocks if b.kind == "image"]

    def summary(self):
        return dict(
            seq_len=self.seq_len,
            vision_tokens=len(self.vision_positions),
            text_tokens=len(self.text_positions),
            question_tokens=len(self.question_positions),
            last_positions=self.last_positions,
            blocks=[
                dict(
                    block_id=b.block_id,
                    media_index=b.media_index,
                    kind=b.kind,
                    grid=list(b.grid),
                    token_start=b.token_start,
                    token_end=b.token_end,
                    temporal_slice_ranges=b.temporal_slices,
                )
                for b in self.blocks
            ],
        )


def _as_1d_ids(input_ids):
    if torch.is_tensor(input_ids):
        x = input_ids.reshape(-1).tolist()
    else:
        x = list(input_ids)
        if x and isinstance(x[0], (list, tuple)):
            need(len(x) == 1, "expected a single sequence")
            x = list(x[0])
    return [int(v) for v in x]


def _grid_rows(grids):
    if grids is None:
        return []
    if torch.is_tensor(grids):
        rows = grids.reshape(-1, 3).tolist()
    else:
        rows = [list(map(int, g)) for g in grids]
    for g in rows:
        need(len(g) == 3 and all(type(v) is int and v > 0 for v in g), f"invalid grid_thw row {g}")
    return [tuple(g) for g in rows]


def build_token_map(
    input_ids,
    image_grids=(),
    video_grids=(),
    *,
    image_token_id=DEFAULT_IMAGE_TOKEN_ID,
    video_token_id=DEFAULT_VIDEO_TOKEN_ID,
    vision_start_id=DEFAULT_VISION_START_ID,
    vision_end_id=DEFAULT_VISION_END_ID,
    merge_size=DEFAULT_MERGE_SIZE,
    question_positions=None,
):
    """Build token spans for a prefill input using processor vision grids.

    ``image_grids`` and ``video_grids`` follow the order of image/video blocks in
    the rendered prompt (Qwen3-VL processor ``image_grid_thw``/``video_grid_thw``).
    The default token ids match Qwen3-VL-4B tokenizers. Qwen3-VL video inputs
    render one vision span per temporal patch (with timestamp text between spans),
    so a grid row ``(T,H,W)`` is grouped from T spans of ``H*W/merge_size**2``
    pad tokens; a single contiguous span of T times that length is also accepted.
    """
    ids = _as_1d_ids(input_ids)
    seq_len = len(ids)
    need(seq_len > 0, "empty input_ids")
    img_rows = _grid_rows(image_grids)
    vid_rows = _grid_rows(video_grids)
    runs = []
    delimiters = []
    vision_positions = []
    i = 0
    while i < seq_len:
        if ids[i] == vision_start_id:
            delimiters.append(i)
            j = i + 1
            while j < seq_len and ids[j] not in (vision_end_id, vision_start_id):
                j += 1
            pad_ids = ids[i + 1 : j]
            need(
                pad_ids and all(v in (image_token_id, video_token_id) for v in pad_ids),
                f"vision block at {i} contains non-pad tokens",
            )
            kind = "image" if pad_ids[0] == image_token_id else "video"
            need(
                all((v == image_token_id) == (kind == "image") for v in pad_ids),
                "mixed image/video pad tokens inside one vision block",
            )
            if j < seq_len and ids[j] == vision_end_id:
                delimiters.append(j)
                next_i = j + 1
            else:
                next_i = j
            runs.append(dict(kind=kind, start=i + 1, end=j))
            vision_positions.extend(range(i + 1, j))
            i = next_i
        elif ids[i] in (image_token_id, video_token_id):
            kind = "image" if ids[i] == image_token_id else "video"
            start = i
            pad = image_token_id if kind == "image" else video_token_id
            while i < seq_len and ids[i] == pad:
                i += 1
            runs.append(dict(kind=kind, start=start, end=i))
            vision_positions.extend(range(start, i))
        else:
            i += 1
    blocks = []
    img_i = vid_i = run_i = 0
    while run_i < len(runs):
        kind = runs[run_i]["kind"]
        rows = img_rows if kind == "image" else vid_rows
        row_idx = img_i if kind == "image" else vid_i
        need(row_idx < len(rows), f"missing {kind} grid row for block {len(blocks)}")
        grid = rows[row_idx]
        t, h, w = grid
        need(h * w % (merge_size**2) == 0, f"grid {grid} not merge-aligned")
        slice_len = (h * w) // (merge_size**2)
        if run_i + t <= len(runs) and all(
            runs[run_i + k]["kind"] == kind and runs[run_i + k]["end"] - runs[run_i + k]["start"] == slice_len
            for k in range(t)
        ):
            grouped = runs[run_i : run_i + t]
            run_i += t
        elif runs[run_i]["end"] - runs[run_i]["start"] == t * slice_len:
            s0 = runs[run_i]["start"]
            grouped = [
                dict(kind=kind, start=s0 + k * slice_len, end=s0 + (k + 1) * slice_len) for k in range(t)
            ]
            run_i += 1
        else:
            actual = runs[run_i]["end"] - runs[run_i]["start"]
            need(False, f"{kind} block has {actual} pad tokens, expected {slice_len} x {t} for grid {grid}")
        slices = [(g["start"], g["end"]) for g in grouped]
        block = VisionBlock(
            block_id=len(blocks),
            media_index=len(blocks),
            kind=kind,
            grid=grid,
            token_start=slices[0][0],
            token_end=slices[-1][1],
            merge_size=merge_size,
            slice_ranges=slices,
        )
        blocks.append(block)
        if kind == "image":
            img_i += 1
        else:
            vid_i += 1
    need(img_i == len(img_rows), f"unused image grid rows: used {img_i}, got {len(img_rows)}")
    need(vid_i == len(vid_rows), f"unused video grid rows: used {vid_i}, got {len(vid_rows)}")
    vision_set = set(vision_positions)
    delim_set = set(delimiters)
    text_positions = [p for p in range(seq_len) if p not in vision_set and p not in delim_set]
    last_positions = [seq_len - 1]
    if question_positions is None:
        last_end = max([p for p in delimiters if ids[p] == vision_end_id], default=-1)
        question_positions = [p for p in text_positions if p > last_end and p != seq_len - 1]
        if not question_positions:
            question_positions = [p for p in text_positions if p != seq_len - 1]
    else:
        question_positions = [int(p) for p in question_positions]
        need(all(0 <= p < seq_len for p in question_positions), "question_positions out of range")
    return TokenMap(
        seq_len=seq_len,
        ids=ids,
        blocks=blocks,
        vision_positions=vision_positions,
        text_positions=text_positions,
        question_positions=question_positions,
        last_positions=last_positions,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_id=vision_start_id,
        vision_end_id=vision_end_id,
        merge_size=merge_size,
    )


def token_map_from_processor_inputs(inputs, processor, **kwargs):
    """Convenience wrapper for Qwen3-VL processor/prepare_generate outputs."""
    tok = processor.tokenizer

    def token_id(name, fallback):
        try:
            v = int(tok.convert_tokens_to_ids(name))
        except Exception:
            v = fallback
        return v if v is not None and v >= 0 else fallback

    image_grids = inputs.get("image_grid_thw", None)
    video_grids = inputs.get("video_grid_thw", None)
    return build_token_map(
        inputs["input_ids"],
        image_grids=() if image_grids is None else image_grids,
        video_grids=() if video_grids is None else video_grids,
        image_token_id=int(getattr(processor, "image_token_id", DEFAULT_IMAGE_TOKEN_ID)),
        video_token_id=int(getattr(processor, "video_token_id", DEFAULT_VIDEO_TOKEN_ID)),
        vision_start_id=token_id("<|vision_start|>", DEFAULT_VISION_START_ID),
        vision_end_id=token_id("<|vision_end|>", DEFAULT_VISION_END_ID),
        **kwargs,
    )


def _positions_to_tensor(positions, device):
    return torch.tensor(list(positions), dtype=torch.long, device=device)


def blocked_pairs_mask(token_map, target, device="cpu"):
    """Return a bool [S,S] matrix where True marks a query-key edge to block."""
    s = token_map.seq_len
    blocked = torch.zeros((s, s), dtype=torch.bool, device=device)
    target = str(target)
    if target == "cross-frame":
        for b in token_map.video_blocks:
            slices = b.temporal_slices
            for qi, (qs, qe) in enumerate(slices):
                for ki, (ks, ke) in enumerate(slices):
                    if qi != ki:
                        blocked[qs:qe, ks:ke] = True
        return blocked
    video = _positions_to_tensor(token_map.vision_positions, device)
    # restrict video positions to video-kind blocks for video targets
    video_only = _positions_to_tensor(
        [p for b in token_map.video_blocks for a, e in b.temporal_slices for p in range(a, e)], device
    )
    image_only = _positions_to_tensor(
        [p for b in token_map.image_blocks for a, e in b.temporal_slices for p in range(a, e)], device
    )
    qpos = _positions_to_tensor(token_map.question_positions, device)
    text = _positions_to_tensor(token_map.text_positions, device)
    last = _positions_to_tensor(token_map.last_positions, device)
    if target == "video-to-question":
        q, k = qpos, video_only
    elif target == "video-to-text":
        q, k = text, video_only
    elif target == "video-to-last":
        q, k = last, video_only
    elif target == "question-to-last":
        q, k = last, qpos
    elif target == "video-question-to-last":
        q = last
        k = torch.unique(torch.cat([video_only, qpos]))
    elif target == "vql-to-ql":
        q = torch.unique(torch.cat([video_only, qpos, last]))
        k = torch.unique(torch.cat([qpos, last]))
    elif target == "image-to-question":
        q, k = qpos, image_only
    elif target == "all-vision-to-last":
        q, k = last, video
    else:
        raise ValueError(f"unknown knockout target {target!r}")
    if q.numel() and k.numel():
        blocked[q[:, None], k[None, :]] = True
    return blocked


def allowed_from_blocked(blocked, seq_len=None):
    s = int(seq_len if seq_len is not None else blocked.shape[0])
    causal = torch.ones((s, s), dtype=torch.bool, device=blocked.device).tril()
    return causal & ~blocked


def knockout_mask(token_map, target, device="cpu"):
    """Return allowed bool [S,S] mask (causal minus target blocked edges)."""
    blocked = blocked_pairs_mask(token_map, target, device=device)
    return allowed_from_blocked(blocked, token_map.seq_len)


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


def random_control_mask(token_map, target, seed=ANALYSIS["control_seed"], device="cpu", allowed_ref=None):
    """Randomize causal keys within each affected query, protecting self attention."""
    if allowed_ref is None:
        allowed_ref = knockout_mask(token_map, target, device=device)
    s = token_map.seq_len
    causal = torch.ones((s, s), dtype=torch.bool, device=device).tril()
    return matched_mask(causal, allowed_ref, seed)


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


class AttentionKnockout:
    """Context manager patching selected Qwen3-VL self-attention forwards.

    ``allowed`` may be a single bool [S,S] mask applied to all selected layers,
    or a list/dict keyed by layer index for layer-specific masks. Only prefill
    forwards with query length == S are supported.
    """

    def __init__(self, model, allowed, layer_indices=None):
        self.layers = find_attention_layers(model)
        if layer_indices is None:
            self.layer_indices = list(range(len(self.layers)))
        else:
            self.layer_indices = [int(i) for i in layer_indices]
        need(
            self.layer_indices and all(0 <= i < len(self.layers) for i in self.layer_indices),
            "invalid layer_indices",
        )
        if isinstance(allowed, dict):
            self.masks = {i: allowed[i] for i in self.layer_indices if i in allowed}
        elif isinstance(allowed, (list, tuple)) and allowed and torch.is_tensor(allowed[0]):
            need(len(allowed) == len(self.layers), "per-layer mask list must match number of layers")
            self.masks = {i: allowed[i] for i in self.layer_indices}
        elif torch.is_tensor(allowed):
            self.masks = {i: allowed for i in self.layer_indices}
        else:
            raise TypeError("allowed must be a bool tensor, list of tensors, or dict by layer index")
        need(self.masks, "no knockout masks supplied for selected layers")
        self._patched = []

    def __enter__(self):
        self._patched = []
        for i in self.layer_indices:
            if i not in self.masks:
                continue
            attn = self.layers[i].self_attn
            orig = attn.forward
            attn.forward = _wrap_attention_forward(orig, self.masks[i])
            self._patched.append((attn, orig))
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        for attn, orig in reversed(self._patched):
            attn.forward = orig
        self._patched = []
        return False


@torch.inference_mode()
def next_token_logprobs(model, inputs, candidate_ids):
    """Compute candidate-token probabilities/log-probs at the final prompt position."""
    need(
        len(candidate_ids) == 2 and candidate_ids[0] != candidate_ids[1],
        "need two distinct candidate token ids",
    )
    device = next(model.parameters()).device
    feed = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    logits = model(**feed, use_cache=False).logits[0, -1, :].float()
    logp = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    c = [int(x) for x in candidate_ids]
    return dict(
        ids=c,
        logits={i: float(logits[i].item()) for i in c},
        logprobs={i: float(logp[i].item()) for i in c},
        probs={i: float(probs[i].item()) for i in c},
        margin=float((logp[c[0]] - logp[c[1]]).item()),
    )


def knockout_readout(model, inputs, candidate_ids, allowed, layer_indices=None):
    """Run prefill next-token readout under an AttentionKnockout mask context."""
    with AttentionKnockout(model, allowed, layer_indices=layer_indices):
        return next_token_logprobs(model, inputs, candidate_ids)
