"""Local Qwen3-VL backend. It accepts prompts and visual observations, not labels."""

import json
import math
import re
import struct
from pathlib import Path

from walllab.config.core import file_sha, need
from walllab.config.settings import SETTINGS


def model_receipt(path, adapter=None):
    path = Path(path).resolve()
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    need(shards and all(Path(n).name == n for n in shards), "invalid checkpoint index")
    names = set(shards) | {p.name for p in path.iterdir() if p.suffix in (".json", ".txt", ".jinja")}
    need("config.json" in names and all((path / n).is_file() for n in names), "model files incomplete")
    for n in shards:
        with (path / n).open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            need(2 <= size <= 100_000_000, "invalid tensor header")
            json.loads(f.read(size))
    receipt = dict(path=str(path), file_sha256={n: file_sha(path / n) for n in sorted(names)})
    if adapter is not None:
        ap = Path(adapter).resolve()
        need(ap.is_dir(), f"missing adapter directory: {ap}")
        weight = [n for n in ("adapter_model.safetensors", "adapter_model.bin") if (ap / n).is_file()]
        need(weight and (ap / "adapter_config.json").is_file(), "adapter files incomplete")
        anames = set(weight) | {p.name for p in ap.iterdir() if p.suffix in (".json",)}
        receipt.update(
            adapter_path=str(ap), adapter_file_sha256={n: file_sha(ap / n) for n in sorted(anames)}
        )
    return receipt


class Qwen:
    def __init__(self, settings, path, adapter=None):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        need(torch.cuda.device_count() == 1, "set CUDA_VISIBLE_DEVICES to exactly one idle GPU")
        free, total = torch.cuda.mem_get_info()
        need(free > settings["min_free_gib"] * 1024**3, "insufficient free CUDA memory")
        budget = max(1024**3, free - int(SETTINGS["training"]["reserve_gib"] * 1024**3))
        torch.cuda.set_per_process_memory_fraction(min(SETTINGS["training"]["max_fraction"], budget / total))
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        base = AutoModelForImageTextToText.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
        )
        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                base, str(Path(adapter).resolve()), is_trainable=False
            ).eval()
        else:
            self.model = base.eval()
        self.environment = dict(
            torch=torch.__version__,
            transformers=transformers.__version__,
            device=torch.cuda.get_device_name(0),
            cuda=torch.version.cuda,
        )

    def score(self, feed, ids):
        with self.torch.inference_mode():
            logits = self.model(**feed.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[0, -1, ids]
            return logits.float().tolist()

    def generate(self, feeds, spec):
        """Greedy/sampled generation for an answer with scoring='generate'. Batched when shapes match."""
        torch = self.torch
        tok = self.proc.tokenizer
        kwargs = dict(
            do_sample=not spec["greedy"],
            max_new_tokens=spec["max_new_tokens"],
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
        if spec.get("repetition_penalty", 1.0) != 1.0:
            kwargs["repetition_penalty"] = spec["repetition_penalty"]
        if spec.get("no_repeat_ngram_size", 0):
            kwargs["no_repeat_ngram_size"] = spec["no_repeat_ngram_size"]
        if not spec["greedy"]:
            for k in ("temperature", "top_p", "top_k"):
                if k in spec:
                    kwargs[k] = spec[k]
        if spec.get("stop_strings"):
            kwargs["tokenizer"] = tok
            kwargs["stop_strings"] = list(spec["stop_strings"])
        kwargs["use_cache"] = True
        if spec.get("record_yesno_logits"):
            kwargs.update(return_dict_in_generate=True, output_logits=True)
        if len(feeds) == 1:
            x = feeds[0].to("cuda:0")
        else:
            keys = set(feeds[0])
            need(all(set(f) == keys for f in feeds), "generation batch keys differ")
            for k in keys:
                for f in feeds[1:]:
                    need(
                        f[k].shape == feeds[0][k].shape
                        if k in ("input_ids", "attention_mask")
                        else f[k].shape[1:] == feeds[0][k].shape[1:],
                        "generation batch shapes differ",
                    )
            x = {k: torch.cat([f[k] for f in feeds], dim=0).to("cuda:0") for k in keys}
        with torch.inference_mode():
            result = self.model.generate(**x, **kwargs)
            if spec.get("record_yesno_logits"):
                return result.sequences, result.logits
            return result


def yesno_readout(tok, generated, answer, logits, batch_index):
    """Read raw logits at the actual emitted choice, preserving its space and case."""
    if answer is None:
        return None
    ids = generated.tolist()
    candidates = []
    for prefix in ("", " "):
        for words in [("YES", "NO"), ("Yes", "No"), ("yes", "no")]:
            pair = [tok.encode(prefix + w, add_special_tokens=False) for w in words]
            if not all(len(p) == 1 for p in pair):
                continue
            tokens = [p[0] for p in pair]
            for step, token in enumerate(ids):
                if token == tokens[int(answer == "NO")]:
                    candidates.append((step, tokens))
    if len(candidates) != 1:
        return None
    step, tokens = candidates[0]
    yes, no = logits[step][batch_index, tokens].float().tolist()
    return dict(step=step, token_ids=tokens, logits=[yes, no], margin=yes - no)


def prepare(proc, model_input):
    from walllab.data.cohort import pixels

    content = []
    media = model_input["media"]
    for label, m in zip(model_input["labels"], media, strict=True):
        if label:
            content.append(dict(type="text", text=label))
        content.append(dict(type=m["kind"]))
    content.append(dict(type="text", text=model_input["separator"] + model_input["prompt"]))
    t = proc.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    tok = proc.tokenizer
    base = tok.encode(t, add_special_tokens=False)
    ids = []
    for label in model_input["tokens"]:
        seq = tok.encode(t + label, add_special_tokens=False)
        need(seq[:-1] == base, "answer must be a single continuation token")
        ids.append(seq[-1])
    need(len(set(ids)) == 2, "colliding tokens")
    args = {}
    expected = []
    tags = []
    kind = None
    if media:
        kind = media[0]["kind"]
        need(all(m["kind"] == kind for m in media), "mixed media")
        args = dict(do_resize=False)
        if kind == "video":
            args.update(videos=[m["rgb"] for m in media], do_sample_frames=False, video_metadata=[])
            for m in media:
                ix = m["local"]
                fps = m["fps"]
                need(len(ix) % 2 == 0 and len(ix) == len(m["rgb"]), "invalid frame grouping")
                tags.extend(f"{(a / fps + b / fps) / 2:.1f}" for a, b in zip(ix[::2], ix[1::2]))
                args["video_metadata"].append(dict(fps=fps, frames_indices=ix, total_num_frames=ix[-1] + 1))
        else:
            args["images"] = [m["rgb"] for m in media]
        for m in media:
            h, w = m["rgb"].shape[-3:-1]
            patch = proc.image_processor.patch_size
            expected.append([len(m["rgb"]) // 2 if kind == "video" else 1, h // patch, w // patch])
    x = proc(text=[t], return_tensors="pt", **args)
    hashes = []
    if media:
        grid = x[kind + "_grid_thw"].tolist()
        need(grid == expected, "unexpected grid")
        values = x["pixel_values_videos" if kind == "video" else "pixel_values"]
        hashes = [pixels(v.numpy()) for v in values.split([a * b * c for a, b, c in grid])]
    need(re.findall(r"<([0-9.]+) seconds>", tok.decode(x.input_ids[0])) == tags, "timestamps changed")
    return x, dict(
        grid=expected,
        tokens=x.input_ids.shape[1],
        tags=tags,
        answer_ids=ids,
        input_ids_sha256=pixels(x.input_ids.numpy()),
        pixel_hashes=hashes,
    )


def prepare_generate(proc, model_input, assistant_prefill=None):
    """Build the generative prompt (no answer continuation tokens appended)."""
    from walllab.data.cohort import pixels

    content = []
    media = model_input["media"]
    for label, m in zip(model_input["labels"], media, strict=True):
        if label:
            content.append(dict(type="text", text=label))
        content.append(dict(type=m["kind"]))
    content.append(dict(type="text", text=model_input["separator"] + model_input["prompt"]))
    t = proc.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    if assistant_prefill:
        need(
            t.endswith("<think>\n") or t.endswith("<|im_start|>assistant\n"),
            "unexpected generation prefix for prefill",
        )
        t = t + assistant_prefill
    tok = proc.tokenizer
    args = {}
    expected = []
    tags = []
    kind = None
    if media:
        kind = media[0]["kind"]
        need(all(m["kind"] == kind for m in media), "mixed media")
        args = dict(do_resize=False)
        if kind == "video":
            args.update(videos=[m["rgb"] for m in media], do_sample_frames=False, video_metadata=[])
            for m in media:
                ix = m["local"]
                fps = m["fps"]
                need(len(ix) % 2 == 0 and len(ix) == len(m["rgb"]), "invalid frame grouping")
                tags.extend(f"{(a / fps + b / fps) / 2:.1f}" for a, b in zip(ix[::2], ix[1::2]))
                args["video_metadata"].append(dict(fps=fps, frames_indices=ix, total_num_frames=ix[-1] + 1))
        else:
            args["images"] = [m["rgb"] for m in media]
        for m in media:
            h, w = m["rgb"].shape[-3:-1]
            patch = proc.image_processor.patch_size
            expected.append([len(m["rgb"]) // 2 if kind == "video" else 1, h // patch, w // patch])
    x = proc(text=[t], return_tensors="pt", **args)
    hashes = []
    if media:
        grid = x[kind + "_grid_thw"].tolist()
        need(grid == expected, "unexpected grid")
        values = x["pixel_values_videos" if kind == "video" else "pixel_values"]
        hashes = [pixels(v.numpy()) for v in values.split([a * b * c for a, b, c in grid])]
    need(re.findall(r"<([0-9.]+) seconds>", tok.decode(x.input_ids[0])) == tags, "timestamps changed")
    return x, dict(
        grid=expected,
        tokens=x.input_ids.shape[1],
        tags=tags,
        input_ids_sha256=pixels(x.input_ids.numpy()),
        pixel_hashes=hashes,
    )


def parse_generated(spec, text):
    """Map a generated answer text to one of spec['tokens'] via spec['parse'] (single capture group)."""
    m = re.search(spec["parse"], text, re.I)
    if not m:
        return None, "unparsed"
    got = (m.group(1) if m.lastindex else m.group(0)).strip().upper()
    for token in spec["tokens"]:
        if token.upper() == got:
            return token, "parsed"
    return None, "unparsed"


def parse_observation(spec, text):
    """Validate a two- or four-number observation line; external scoring derives the relation."""
    m = re.search(spec["parse"], text, re.I)
    if not m:
        return None, "unparsed"
    groups = m.groups()
    if len(groups) not in (2, 4) or any(g is None for g in groups):
        return None, "unparsed"
    try:
        vals = [float(g) for g in groups]
    except (TypeError, ValueError):
        return None, "unparsed"
    if not all(math.isfinite(v) for v in vals):
        return None, "unparsed"
    return "OBS", "parsed"


def score_image_batch(engine, feeds, ids):
    """Batch only equal-length independent still-image prompts without padding."""
    torch = engine.torch
    keys = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
    need(all(set(f) == keys for f in feeds), "unexpected batch inputs")
    need(all(f.input_ids.shape == feeds[0].input_ids.shape for f in feeds), "variable length batch")
    with torch.inference_mode():
        x = {k: torch.cat([f[k] for f in feeds], dim=0).to("cuda:0") for k in keys}
        logits = engine.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids]
        need(logits.shape == (len(feeds), 2), "batch output dimensions")
        return logits.float().tolist()
