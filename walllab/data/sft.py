"""Training media integrity, rendering and supervised batching."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from walllab.config.core import HOME, file_sha, need
from walllab.config.settings import PHYSICAL, SETTINGS
from walllab.data.cohort import decode, mask

PILOT = SETTINGS["pilot"]
TRAIN = SETTINGS["training"]


def _config_path(rel):
    return (HOME / rel).resolve()


VIDEO_FPS = TRAIN["media_fps"]
GENERATION_MARKER = PILOT["generation_marker"]
INSTRUCT_GENERATION_MARKER = PILOT["instruct_generation_marker"]
DEFAULT_INTERPOLATION = PHYSICAL["interpolation"]
RESIZE_MODES = {"bicubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}
_MASK_JSON_CACHE: dict[str, dict] = {}


def _load_mask_json(path_str: str) -> dict:
    if path_str not in _MASK_JSON_CACHE:
        if len(_MASK_JSON_CACHE) > 256:
            _MASK_JSON_CACHE.clear()
        _MASK_JSON_CACHE[path_str] = json.loads(Path(path_str).read_text(encoding="utf-8"))
    return _MASK_JSON_CACHE[path_str]


def _apply_cue_highlight(frame_rgb: np.ndarray, hl: dict) -> np.ndarray:
    """Blend official red/yellow object/zone cue highlight onto an RGB frame."""
    masks = _load_mask_json(hl["mask_json_abs"])
    rows = masks.get(f"{int(hl['frame']):04d}", [])
    ar = mask(rows, int(hl["target_idx"]))
    tr = mask(rows, int(hl["zone_idx"]))
    need(
        ar is not None and tr is not None,
        f"missing highlight mask at frame {hl['frame']} in {hl['mask_json_abs']}",
    )
    out = frame_rgb.copy()
    cue = PHYSICAL["cue"]
    raw_weight, cue_weight = cue["blend"]
    for m_arr, col in ((ar, cue["target"]), (tr, cue["zone"])):
        out[m_arr] = (out[m_arr] * raw_weight + np.asarray(col) * cue_weight).astype(np.uint8)
    return out


def render_media(media, interpolation=DEFAULT_INTERPOLATION):
    """Render one pilot media spec to uint8 RGB of shape (T, H, W, C) after all transforms."""
    need(media["kind"] in ("image", "video"), f"unknown media kind {media['kind']}")
    need(interpolation in RESIZE_MODES, f"unknown interpolation {interpolation}")
    indices = media["indices"]
    need(
        isinstance(indices, list)
        and indices
        and indices == sorted(set(indices))
        and all(type(i) is int and i >= 0 for i in indices),
        "media indices must be sorted unique non-negative ints",
    )
    if media.get("source") == PHYSICAL["simulation_source"]:
        clip = np.load(media["video_abs"], allow_pickle=False)
        need(
            clip.dtype == np.uint8
            and clip.shape == tuple(PHYSICAL["clip_shape"])
            and len(indices) == PHYSICAL["clip_shape"][0]
            and hashlib.sha256(clip.tobytes()).hexdigest() == media["rgb_sha256"],
            "simulated clip integrity failure",
        )
        return clip
    frames = decode(media["video_abs"], indices, VIDEO_FPS)
    raw = np.stack([frames[i] for i in indices])
    hl = media.get("highlight")
    if hl is not None:
        slot = indices.index(int(hl["frame"]))
        raw[slot] = _apply_cue_highlight(raw[slot], hl)
    hide = media.get("hide_slots")
    if hide is not None:
        need(
            isinstance(hide, list) and len(hide) == 2 and all(type(x) is int for x in hide),
            "invalid hide_slots",
        )
        i, j = hide
        need(0 <= i < j <= len(raw), f"hide_slots {hide} outside {len(raw)} sampled frames")
        raw[i:j] = PHYSICAL["gray"]
    src_h, src_w = raw.shape[1], raw.shape[2]
    crop = media.get("crop")
    x, y, u, b = crop if crop is not None else (0, 0, src_w, src_h)
    need(0 <= x < u <= src_w and 0 <= y < b <= src_h, f"invalid crop {crop} for {src_w}x{src_h}")
    out = raw[:, y:b, x:u]
    w, h = media["size"]
    need(w > 0 and h > 0, f"invalid media size {media['size']}")
    if out.shape[1:3] != (h, w):
        out = np.stack([cv2.resize(f, (w, h), interpolation=RESIZE_MODES[interpolation]) for f in out])
    flip = media.get("flip")
    need(flip in (None, "horizontal"), f"unsupported flip {flip}")
    if flip == "horizontal":
        out = np.ascontiguousarray(out[:, :, ::-1])
    if media.get("reverse"):
        out = np.ascontiguousarray(out[::-1])
    return np.ascontiguousarray(out)


def assistant_target_text(record, chat_template=TRAIN["chat_template"]):
    msg = record["messages"][1]
    need(msg["role"] == "assistant", f"{record.get('id')}: second message must be assistant")
    if chat_template == "qwen3_vl_instruct":
        need(
            isinstance(msg.get("content"), str) and bool(msg["content"].strip()),
            f"{record.get('id')}: missing assistant content",
        )
        return msg["content"].lstrip("\n") + "<|im_end|>\n"
    need(
        isinstance(msg.get("reasoning_content"), str) and bool(msg["reasoning_content"].strip()),
        f"{record.get('id')}: missing assistant reasoning_content",
    )
    return (
        msg["reasoning_content"].strip("\n") + "\n</think>\n\n" + msg["content"].lstrip("\n") + "<|im_end|>\n"
    )


def processor_media_kwargs(media, rgb_items):
    images, videos, vmeta = [], [], []
    for m, rgb in zip(media, rgb_items):
        if m["kind"] == "image":
            need(rgb.shape[0] == 1, "image media must have exactly one rendered frame")
            images.append(np.ascontiguousarray(rgb[0]))
        else:
            videos.append(np.ascontiguousarray(rgb))
            ix = m["indices"]
            local = [i - ix[0] for i in ix]
            vmeta.append(
                dict(
                    fps=PHYSICAL["simulation_fps"]
                    if m.get("source") == PHYSICAL["simulation_source"]
                    else VIDEO_FPS,
                    frames_indices=local,
                    total_num_frames=local[-1] + 1,
                )
            )
    kw = {}
    if images:
        kw["images"] = images
    if videos:
        kw.update(videos=videos, do_sample_frames=False, video_metadata=vmeta)
    return kw


class SFTDataset(Dataset):
    """Map-style torch Dataset returning unpadded token/label tensors and per-sample vision tensors."""

    def __init__(
        self,
        records,
        processor,
        max_seq_length=TRAIN["max_seq_length"],
        interpolation=DEFAULT_INTERPOLATION,
        chat_template=TRAIN["chat_template"],
    ):
        need(
            processor.chat_template is not None or bool(getattr(processor.tokenizer, "chat_template", None)),
            "processor has no chat template",
        )
        need(
            chat_template in ("qwen3_vl_thinking", "qwen3_vl_instruct"),
            f"unsupported chat_template {chat_template}",
        )
        self.records = list(records)
        self.processor = processor
        self.max_seq_length = int(max_seq_length)
        self.interpolation = interpolation
        self.chat_template = chat_template
        self.merge_size = int(processor.image_processor.merge_size)
        self.image_token_id = int(processor.image_token_id)
        self.video_token_id = int(processor.video_token_id)
        tok = processor.tokenizer
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.vision_special_ids = torch.tensor(
            sorted(
                {
                    self.image_token_id,
                    self.video_token_id,
                    int(tok.convert_tokens_to_ids("<|vision_start|>")),
                    int(tok.convert_tokens_to_ids("<|vision_end|>")),
                }
            ),
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        proc, tok = self.processor, self.processor.tokenizer
        user_msg = r["messages"][0]
        need(user_msg["role"] == "user", "first message must be user")
        media_types = [c["type"] for c in user_msg["content"] if c.get("type") in ("image", "video")]
        need(
            media_types == [m["kind"] for m in r["media"]],
            f"{r['id']}: user media placeholders mismatch media list",
        )
        rgb_items = [render_media(m, self.interpolation) for m in r["media"]]
        mm_kw = processor_media_kwargs(r["media"], rgb_items)
        prompt_text = proc.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
        target_text = assistant_target_text(r, self.chat_template)
        full_text = prompt_text + target_text
        if self.chat_template == "qwen3_vl_instruct":
            msgs = [user_msg, {"role": "assistant", "content": r["messages"][1]["content"]}]
            marker = INSTRUCT_GENERATION_MARKER
            prefix = "" if r.get("schema") == PHYSICAL["direct_schema"] else "ANSWER: "
            expected_suffix = f"{prefix}{r['answer_token']}<|im_end|>\n"
        else:
            msgs = r["messages"]
            marker = GENERATION_MARKER
            expected_suffix = f"\n</think>\n\nANSWER: {r['answer_token']}<|im_end|>\n"
        full_template = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        need(full_text == full_template, f"{r['id']}: chat template render mismatch")
        args = dict(text=[full_text], do_resize=False, return_tensors="pt", **mm_kw)
        if "videos" in mm_kw:
            args.update(do_sample_frames=False)
        out = proc(**args)
        ids = out["input_ids"][0].to(dtype=torch.long)
        suf = tok.encode(target_text, add_special_tokens=False)
        need(
            ids.numel() > len(suf) and ids[-len(suf) :].tolist() == suf,
            f"{r['id']}: assistant target is not an exact token suffix of rendered sequence",
        )
        plen = ids.numel() - len(suf)
        need(
            tok.decode(ids[max(0, plen - 10) : plen]).endswith(marker),
            f"{r['id']}: prompt mask boundary is not generation prompt",
        )
        target_dec = tok.decode(ids[plen:])
        need(
            target_dec.endswith(expected_suffix),
            f"{r['id']}: decoded supervised span does not match expected ANSWER line",
        )
        labels = torch.full_like(ids, -100)
        labels[plen:] = ids[plen:]
        need(
            not bool(torch.isin(ids[labels != -100], self.vision_special_ids).any()),
            f"{r['id']}: vision tokens leaked into supervised labels",
        )
        need(
            ids.numel() <= self.max_seq_length,
            f"{r['id']}: token length {ids.numel()} exceeds max_seq_length {self.max_seq_length}; refusing truncation",
        )
        merge_area = self.merge_size**2
        item = dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids))
        if "image_grid_thw" in out:
            grid = out["image_grid_thw"]
            expected_img_tokens = int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum().item() // merge_area)
            need(
                int((ids == self.image_token_id).sum().item()) == expected_img_tokens,
                f"{r['id']}: image token count differs from image_grid_thw",
            )
            item["pixel_values"] = out["pixel_values"]
            item["image_grid_thw"] = grid
        if "video_grid_thw" in out:
            grid = out["video_grid_thw"]
            expected_vid_tokens = int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum().item() // merge_area)
            need(
                int((ids == self.video_token_id).sum().item()) == expected_vid_tokens,
                f"{r['id']}: video token count differs from video_grid_thw",
            )
            item["pixel_values_videos"] = out["pixel_values_videos"]
            item["video_grid_thw"] = grid
        item["meta"] = dict(
            id=r["id"],
            task=r["task"],
            group=r["group"],
            answer=r["answer_token"],
            seq_len=int(ids.numel()),
            target_len=int((labels != -100).sum().item()),
            media_kind=r["media"][0]["kind"] if r["media"] else "text",
        )
        return item


class SFTCollator:
    """Right-pad input_ids/labels/attention_mask and concatenate flattened vision patch tensors."""

    def __init__(self, pad_token_id, pad_to_multiple_of=TRAIN["pad_to_multiple_of"], keep_meta=False):
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of
        self.keep_meta = keep_meta

    def __call__(self, features):
        bsz = len(features)
        max_len = max(f["input_ids"].numel() for f in features)
        if self.pad_to_multiple_of:
            max_len = int(math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, f in enumerate(features):
            n = f["input_ids"].numel()
            input_ids[i, :n] = f["input_ids"]
            labels[i, :n] = f["labels"]
            attention_mask[i, :n] = f["attention_mask"]
        batch = dict(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            vals = [f[key] for f in features if key in f]
            if vals:
                batch[key] = torch.cat(vals, dim=0)
        if self.keep_meta:
            batch["_meta"] = [f["meta"] for f in features]
        return batch


def make_sft_dataset(cfg, processor, role="train", records=None, **kwargs):
    need(role in ("train", "eval"), f"role must be train or eval, got {role}")
    ds = cfg["dataset"]
    if records is None:
        pilot_path = _config_path(ds["pilot"])
        need(pilot_path.is_file(), f"missing pilot file {pilot_path}")
        need(file_sha(pilot_path) == ds["pilot_sha256"], "pilot.jsonl sha256 differs from frozen config pin")
        all_records = [
            json.loads(line) for line in pilot_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        split = ds["train_split"] if role == "train" else ds["eval_split"]
        records = [r for r in all_records if r["split"] == split]
        expected = ds["expect_train"] if role == "train" else ds["expect_eval"]
        need(len(records) == expected, f"{role} record count {len(records)} != expected {expected}")
    tr = cfg["training"]
    ct = cfg.get("model", {}).get("chat_template", "qwen3_vl_thinking")
    return SFTDataset(records, processor, max_seq_length=tr["max_seq_length"], chat_template=ct, **kwargs)


def build_dataloaders(cfg, processor, batch_size=None, num_workers=None, keep_meta=False):
    """Build seeded shuffled train and unshuffled dev DataLoaders following the YAML training block."""
    tr = cfg["training"]
    train_ds = make_sft_dataset(cfg, processor, role="train")
    eval_ds = make_sft_dataset(cfg, processor, role="eval")
    bsz = int(batch_size or tr["per_device_train_batch_size"])
    workers = int(tr["dataloader_num_workers"] if num_workers is None else num_workers)
    gen = torch.Generator()
    gen.manual_seed(tr["seed"])
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    collator = SFTCollator(pad_id, pad_to_multiple_of=TRAIN["pad_to_multiple_of"], keep_meta=keep_meta)
    common = dict(
        batch_size=bsz,
        num_workers=workers,
        collate_fn=collator,
        pin_memory=bool(torch.cuda.is_available()),
        persistent_workers=False,
    )
    train_loader = DataLoader(train_ds, shuffle=tr["shuffle"], generator=gen, **common)
    eval_loader = DataLoader(eval_ds, shuffle=False, **common)
    return train_loader, eval_loader
