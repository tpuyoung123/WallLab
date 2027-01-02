"""Local Qwen3-VL backend for Physion++ clips. Accepts prompts and video frames only."""

import json
import re
import struct
from pathlib import Path

from .config import file_sha, need
from .data import pixels, video, view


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
    def __init__(self, settings):
        path, adapter = settings["path"], settings["adapter"]
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        need(torch.cuda.device_count() == 1, "set CUDA_VISIBLE_DEVICES to exactly one GPU")
        free, total = torch.cuda.mem_get_info()
        need(free > settings["min_free_gib"] * 1024**3, "insufficient free CUDA memory")
        budget = max(1024**3, free - int(settings["reserve_gib"] * 1024**3))
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total))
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

    def predict(self, feed, info, settings):
        feed = feed.to("cuda:0")
        tok = self.proc.tokenizer
        with self.torch.inference_mode():
            scores = (
                self.model(**feed, use_cache=False, logits_to_keep=1)
                .logits[0, -1, info["answer_ids"]]
                .float()
                .tolist()
            )
            result = dict(logits=scores, margin=scores[0] - scores[1])
            if settings["generate"]:
                ids = self.model.generate(
                    **feed,
                    do_sample=False,
                    temperature=None,
                    top_k=None,
                    top_p=None,
                    max_new_tokens=settings["max_new_tokens"],
                )
                result["text"] = tok.decode(ids[0, info["tokens"] :], skip_special_tokens=True)
        return result


def prepare(proc, c, r, name):
    return encode(proc, c, view(video(r, c["data"]), c["data"], name), r["frames"])


def encode(proc, c, rgb, ix):
    d = c["data"]
    fps = d["fps"]
    need(isinstance(ix, list) and len(ix) == d["frames"] and len(ix) % 2 == 0, "expected frame indices")
    content = [dict(type="video"), dict(type="text", text="\n" + c["prompt"])]
    t = proc.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    tok = proc.tokenizer
    base = tok.encode(t, add_special_tokens=False)
    ids = []
    for label in c["answers"]:
        seq = tok.encode(t + label, add_special_tokens=False)
        need(seq[:-1] == base, "each answer must be one continuation token")
        ids.append(seq[-1])
    need(len(set(ids)) == 2, "colliding tokens")
    x = proc(
        text=[t],
        videos=[rgb],
        do_sample_frames=False,
        do_resize=False,
        return_tensors="pt",
        video_metadata=[dict(fps=fps, frames_indices=ix, total_num_frames=ix[-1] + 1)],
    )
    tags = [f"{(a / fps + b / fps) / 2:.1f}" for a, b in zip(ix[::2], ix[1::2])]
    need(re.findall(r"<([0-9.]+) seconds>", tok.decode(x.input_ids[0])) == tags, "timestamps changed")
    patch = proc.video_processor.patch_size
    need(
        all(dim % (patch * proc.video_processor.merge_size) == 0 for dim in rgb.shape[1:3]),
        "video dimensions must align with merged patches",
    )
    grid = x.video_grid_thw.tolist()
    need(grid == [[len(tags), rgb.shape[1] // patch, rgb.shape[2] // patch]], "unexpected grid")
    return x, dict(
        grid=grid,
        tokens=x.input_ids.shape[1],
        answer_ids=ids,
        input_sha=pixels(x.input_ids.numpy()),
        pixel_sha=pixels(x.pixel_values_videos.numpy()),
    )
