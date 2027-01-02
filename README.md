# WallLab (Physion++ Edition)

Minimal, receipt-verified framework for Qwen3-VL LoRA training, alignment, inference, and matched-pair evaluation on real **Physion++** videos.

## Workflow

All commands read a single YAML under `config/` (only `config/walllab.yaml` is tracked in Git):

```bash
python -m walllab plan     --config walllab
python -m walllab check    --config walllab
CUDA_VISIBLE_DEVICES=0 python -m walllab dry-run  --config walllab
CUDA_VISIBLE_DEVICES=0 python -m walllab train    --config walllab
CUDA_VISIBLE_DEVICES=0 python -m walllab run      --config walllab
python -m walllab evaluate --config walllab
python -m walllab compare  --config walllab
```

## Physion++ Data Format

- `data.frames` is a positive even integer (e.g., `32`) specifying the exact per-record frame count.
- Each line in `data.manifest` (`.jsonl`) must include:
  - `id`, `split` (`train`/`dev`/`test`), `video` (`.npy` `(T, H, W, 3)` uint8 or `.mp4`), `answer` (in `answers`), and `frames` (strictly increasing list of `data.frames` source frame indices for exact `<t seconds>` timestamps).
  - Optional metadata: `group` (e.g. Physion++ matched `pair_id`), `pad` (`NEAR`/`FAR`), `prompt` (must equal shared `prompt`), `target` (e.g. 3-line readout or `YES`/`NO`), `domain`, `truth` (numeric dict).
- Cross-split `video`, `group`, and pixel SHA-256 overlap are strictly rejected.
- Observation conditions use canonical names: `full`, `middle_hidden`, `late_only`（中文统一称“完整”“中段”“后期”）.

## Training & Alignment

- Multi-view assistant-only LoRA (+ optional `merger` via `save_merger: true`).
- Set `training.init_adapter` to continue alignment from an existing PEFT checkpoint, or `null` to train from scratch.
- Set `training.mask_late_only_answer: true` to replace `EARLY_REBOUND: NEAR|FAR` with `OCCLUDED` and mask tokens after `ANSWER:` on `late_only`.

## Evaluation & Receipts

- `run` writes `run.json`, `predictions.json`, `receipt.json` (SHA-256), and `report.json`.
- `evaluate` replays metrics offline after verifying `receipt.json`, reporting `accuracy`, `by_pad`, matched-pair `pairs / both_correct / pair_rank / aligned_margin`, and 3-line `readout` (`format_rate`, `occluded_rate`, `pad_accuracy`, `early_accuracy`, `self_consistency`).
- `compare` verifies identical test records, pixel hashes, and model inputs before diffing accuracies.

## Legacy Scripts

Pre-Physion++ PyBullet data loaders, quartet probes, and mechanistic analysis scripts are archived in `legacy/` (excluded from Git via `.gitignore`).
