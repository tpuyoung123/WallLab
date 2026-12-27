# WallLab 统一实验入口

从 Git 根目录运行。使用 Python 3.11，按仓库根 requirements.txt 开头说明安装匹配的 torch 和 torchvision，再安装 WallLab/requirements.txt。基准环境为 torch 2.7.1、torchvision 0.22.1、CUDA 12.6。历史绘图和数据构造还需根 requirements.txt。模型、媒体和历史结果需另行挂载。第三方 Map the Flow 环境独立维护。

```bash
export PYTHONPATH=WallLab
C=WallLab/configs/experiments
D=outputs/check_01
python -m walllab --help
python -m walllab verify-migration
python -m walllab resolve --config "$C/wall_smoke.yaml"
```

[分层配置的写法和迁移清单](configs/README.md) · [研究记录](../STATUS.md) · [机制分析的测量与对照](../docs/WALLLAB_MECHANISMS.md)

## 命令和路径

| 命令 | 可用配置 | 行为 |
|---|---|---|
| resolve | 全部 | 展开并校验，输出 JSON。可用 --out 指定单个 JSON 文件 |
| plan | 全部 | 行为实验编译视频输入。机制实验审计反事实。训练写入配置快照。工具显示任务与目的目录 |
| preflight | 全部 | 行为实验核对处理器与复用，训练检查数据和模型，机制实验核对所选输入与权重，工具检查输入路径 |
| dry-run | training | 加载训练样本，可选 --smoke-model 执行单微批前反向，不更新权重 |
| run | 全部 | 按 kind 执行。**training 会真正启动训练**，也可使用 train 子命令 |
| replay | 行为与机制运行目录 | 读取归档和摘要，重算指标。无需 YAML 和 GPU |
| doctor | 无需配置 | 检查配置，可加 --workspace、--archives、--alignment、--smoke 运行目录 |
| verify-migration | 无需配置 | 逐份对比旧协议、新入口及迁移前摘要，校验新增入口 |

除 resolve 外，统一入口的 --out 指父目录，最终目录为 `<out>/<run_id>`，默认在 WallLab/outputs。--config、--plan、--out、--run 均相对当前工作目录。YAML 内数据和模型路径相对 WallLab。不同运行使用独立目录。历史绝对路径须恢复原挂载点，或重建并重新冻结。运行时保存展开后的 config.resolved.json，旧归档不需要重写。

## 视频推理与回放

选择一张满足显存要求的空闲 GPU。小样本配置依赖本地 Qwen3-VL-4B-Instruct、V5 Epoch 2、Physion++ testdata_v1 和 wall_rerun_16 的固定帧缓存。运行时先编译计划，缺少预检时自动执行。

```bash
python -m walllab plan --config "$C/wall_smoke.yaml" --out "$D"
python -m walllab preflight --config "$C/wall_smoke.yaml" --out "$D"
python -m walllab run --config "$C/wall_smoke.yaml" --out "$D"
python -m walllab replay --run "$D/wall_smoke_v5_e2"
python -m walllab doctor --smoke "$D/wall_smoke_v5_e2"
```

相同代码、计划和输入的中断推理可加 --resume。--archive 只用于格式 3 的行为结果。候选词分数、自由生成和结构化回答分别评价。Wall45 与 readout 迁移入口为 wall_v5_transfer_Wall45.yaml 和 wall_v5_transfer_readout.yaml。

## 数据、LoRA 与选点

```bash
T="$C/wall_stage2_mid_v5_instruct_lora.yaml"
python -m walllab preflight --config "$T" --out "$D"
python -m walllab dry-run --config "$T" --out "$D" --num-workers 2 --max-samples 40 --smoke-model
```

正式训练另行执行 `python -m walllab train --config "$T" --out "$D"`。尚无优化器状态续训。训练配置在预检和干跑时传给原始训练器，保留 V5 文件哈希。旧模块 `python -m walllab.train train` 的 --out 仍直接指向最终目录。

- 需要从已审计的候选轨迹和仿真素材重建训练集时，执行 `python -m walllab run --config "$C/build_v5.yaml" --out "$D"`。隔离复制仿真媒体，复用原 subset 和源清单，需约 1.5 GiB 额外空间。后续用生成的 `$D/build_v5/training.yaml`。新路径会改变文件哈希。原始 Physion 审计与 PyBullet 从零模拟仍由[冻结配方](../outputs/training_v5/reproduce.sh)负责。
- 复核原有训练的开发集选点用 `python -m walllab run --config "$C/select_v5.yaml" --out "$D"`。新训练需在副本中修改 options.run 和相应的 options.training。默认按任务、视图、垫位和接触标签等权，平分取早轮。可选 strict_accuracy 和 later。只读开发集，不自动修改适配器或冻结迁移协议。

## 隐藏状态、线性探测、激活替换与注意力阻断

```bash
M="$C/mechanism_smoke.yaml"
python -m walllab plan --config "$M" --out "$D"
python -m walllab preflight --config "$M" --out "$D"
python -m walllab run --config "$M" --out "$D"
python -m walllab replay --run "$D/mechanism_smoke"
```

- plan 审计完整物理队列，依赖处理器、V5 迁移视频及 outputs/{training_v5,wall_dynamics_v8} 中的 scenes.json 和 media。可用 --plan 指定已审计的 JSON，执行前重新校验实际输入。机制主目录下每个模型分别存档，也可单独 replay 模型子目录。
- mechanism_smoke 只运行 V5，取 4/2/2 个拟合、开发、测试场景。mechanism_comparison 默认顺序运行 base、v4e1、v5，使用 48/12/16 个场景，未启用注意力阻断。全量包含验收样本，若据此调参须另行冻结确认集。
- features.npy 的轴为样本、层、区域和隐藏维度。samples.json 保存回答和阻断读出，effects.json 保存双向替换及对照。逐 token 激活只在场景内临时保留。replay 核验 hashes.json，用保存的参数重新拟合线性探测器并写 report.json。改变替换位置需重新前向。

## 验收与兼容性

```bash
python -m pytest -q tests/test_layered.py tests/test_framework.py tests/test_lora_train.py tests/test_mechanism.py -k 'not processor'
# 以下命令需要历史实验工作区
python -m walllab doctor --workspace --archives
python -m pytest -q tests
```

旧版行为配置和 train、trace、cohorts、dataset、probes、doctor 模块仍可直接调用。doctor --workspace 检查 V5 日志、开发集、适配器及三组迁移回放，--archives 逐个比对 test_results/wall_eval_yaml 下带 config.resolved.json 的实验。--alignment 检查原协议小样本时间片。配置校验成功不代表本机已挂载所有素材。
