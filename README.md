# WallLab 统一实验入口

在本仓库根目录运行，Python 3.11。先安装与本机 CUDA 匹配的 PyTorch 和 torchvision，再执行 `python -m pip install -r requirements.txt`。基准环境为 torch 2.7.1、torchvision 0.22.1、CUDA 12.6。外部模型、原始媒体、适配器和历史归档需单独挂载。第三方 Map the Flow 环境独立维护。

```bash
C=configs/experiments
D=outputs/check_01
python -m walllab --help
python -m walllab verify-migration
python -m walllab resolve --config "$C/wall_smoke.yaml"
```

[按实验特征选择配置与检查点](configs/README.md#按实验特征选择配置) · [分层配置与迁移清单](configs/README.md) · [机制分析的测量与对照](docs/mechanisms.md)

## 目录

| 路径 | 用途 |
|---|---|
| walllab/config、configs | YAML 组合、冻结校验、路径、数据与运行参数 |
| walllab/data、recipes | 轨迹和媒体、训练样本、合成探针、独立的课程构建与审计配方 |
| walllab/protocols | 分层、分阶段、呈现、距离与迁移五类计划编译器 |
| walllab/inference、walllab/training | 模型后端、LoRA 预检、训练及开发集选点 |
| walllab/evaluation | 计划、执行、断点检查、打分及回放 |
| walllab/analysis | 输入核验、隐藏状态、线性读出、激活替换、注意力阻断和配对分析 |
| walllab/tools、walllab/compat | 健康检查、数据工具与旧命令兼容 |
| tests | 单元测试和依赖本地材料的集成测试 |

日常实验编辑分层 YAML。机器级覆盖用 `WALLLAB_SETTINGS=/path/to/settings.local.yaml`，可用字段和相对路径基准见[配置说明](configs/README.md)。运行时保留 `config.resolved.json` 和 `runtime.resolved.json`。旧回放使用原记录，新运行请使用独立输出目录。配置文件和代码纳入 Git，权重、视频和结果不纳入。

## 命令和路径

| 命令 | 可用配置 | 行为 |
|---|---|---|
| resolve | 全部 | 展开并校验，输出 JSON。可用 --out 指定单个 JSON 文件 |
| plan | 全部 | 行为实验编译视频输入。机制实验审计反事实。训练写入配置快照。工具显示任务与目的目录 |
| preflight | 全部 | 行为实验核对处理器与复用，训练检查数据和模型，机制实验核对所选输入与权重，工具检查输入路径 |
| dry-run | training | 加载训练样本，可选 --smoke-model 执行单微批前反向，不更新权重 |
| run | 全部 | 按 kind 执行。**training 会真正启动训练**，也可使用 train 子命令 |
| replay | 行为与机制运行目录 | 读取归档和摘要，重算指标。无需 YAML 和 GPU |
| compare | 完整的多模型机制运行目录 | 核对输入与对照，按场景配对汇总到 comparison.json |
| doctor | 无需配置 | 检查配置，可加 --workspace、--archives、--alignment、--smoke 运行目录 |
| verify-migration | 无需配置 | 逐份对比旧协议、新入口及迁移前摘要，校验新增入口 |

除 resolve 外，统一入口的 --out 指父目录，最终目录为 `<out>/<run_id>`，默认在 WallLab/outputs。--config、--plan、--out、--run 均相对当前工作目录。YAML 内数据和模型路径相对 WallLab。不同运行使用独立目录。历史绝对路径须恢复原挂载点，或重建并重新冻结。运行时保存展开后的 config.resolved.json，旧归档不需要重写。

## 视频推理与回放

选择一张满足显存要求的空闲 GPU。小样本配置依赖本地 Qwen3-VL-4B-Instruct、配对多任务 Epoch 2、Physion++ testdata_v1 和 wall_rerun_16 的固定帧缓存。运行时先编译计划，缺少预检时自动执行。

```bash
python -m walllab plan --config "$C/wall_smoke.yaml" --out "$D"
python -m walllab preflight --config "$C/wall_smoke.yaml" --out "$D"
python -m walllab run --config "$C/wall_smoke.yaml" --out "$D"
python -m walllab replay --run "$D/wall_smoke_v5_e2"
python -m walllab doctor --smoke "$D/wall_smoke_v5_e2"
```

相同代码、计划和输入的中断推理可加 --resume。--archive 只用于格式 3 的行为结果。候选词分数、自由生成和结构化回答分别评价。Wall45 与 readout 迁移入口为 wall45_autonomous_vs_structured.yaml 和 readout_autonomous_vs_structured.yaml。

## 数据、LoRA 与选点

```bash
T="$C/train_paired_multitask.yaml"
python -m walllab preflight --config "$T" --out "$D"
python -m walllab dry-run --config "$T" --out "$D" --num-workers 2 --max-samples 40 --smoke-model
```

正式训练另行执行 `python -m walllab train --config "$T" --out "$D"`。尚无优化器状态续训。训练配置在预检和干跑时传给原始训练器，保留配对多任务数据的文件哈希。旧模块 `python -m walllab.train train` 的 --out 仍直接指向最终目录。

- 需要从已审计的候选轨迹和仿真素材重建训练集时，执行 `python -m walllab run --config "$C/build_paired_multitask.yaml" --out "$D"`。隔离复制仿真媒体，复用原 subset 和源清单，需约 1.5 GiB 额外空间。后续用生成的 `$D/build_v5/training.yaml`。新路径会改变文件哈希。[仓库内配方](recipes/paired_curriculum/)从已审计的轨迹与已生成的仿真材料开始，不包含原始 Physion 下载或 PyBullet 场景合成。
- 复核原有训练的开发集选点用 `python -m walllab run --config "$C/select_paired_multitask.yaml" --out "$D"`。新训练需在副本中修改 options.run 和相应的 options.training。默认按任务、视图、垫位和接触标签等权，平分取早轮。可选 strict_accuracy 和 later。只读开发集，不自动修改适配器或冻结迁移协议。

## 隐藏状态、线性探测、激活替换与注意力阻断

```bash
M="$C/mechanism_smoke.yaml"
python -m walllab plan --config "$M" --out "$D"
python -m walllab preflight --config "$M" --out "$D"
python -m walllab run --config "$M" --out "$D"
python -m walllab replay --run "$D/mechanism_smoke"
```

- plan 审计完整物理队列，依赖处理器、配对多任务迁移视频及 outputs/{training_v5,wall_dynamics_v8} 中的 scenes.json 和 media。可用 --plan 指定已审计的 JSON，执行前重新校验实际输入。机制主目录下每个模型分别存档，也可单独 replay 模型子目录。
- mechanism_smoke 只运行配对多任务模型，取 4/2/2 个拟合、开发、测试场景。mechanism_comparison 默认顺序运行基座、接触与遮挡诊断、配对多任务，使用 48/12/16 个场景，未启用注意力阻断。全量包含验收样本，若据此调参须另行冻结确认集。
- features.npy 的轴为样本、层、区域和隐藏维度。samples.json 保存回答和阻断读出，effects.json 保存双向替换及对照。逐 token 激活只在场景内临时保留。replay 核验 hashes.json，用保存的参数重新拟合线性探测器并写 report.json。改变替换位置需重新前向。

### 三模型受控实验

```bash
M="$C/mechanism_controlled.yaml"
python -m walllab plan --config "$M" --out "$D"
python -m walllab preflight --config "$M" --out "$D"
CUDA_VISIBLE_DEVICES=0 python -m walllab run --config "$M" --out "$D"
python -m walllab compare --run "$D/mechanism_controlled"
```

多卡可在计划和预检后分别为三个进程指定独立的 CUDA_VISIBLE_DEVICES 和 `--only-model base`、`--only-model contact_diagnostic_epoch1`、`--only-model paired_multitask_epoch2`。不要同时启动顺序运行命令。所有模型目录写入 hashes.json 后再比较。当前协议的层号从 0 开始，输入是 M_mid 和 B3；未测 B0。首词 YES/NO 分差与生成答案分开解释。

## 验收与兼容性

```bash
python -m pytest -q tests/test_layered.py tests/test_framework.py tests/test_lora_train.py tests/test_mechanism.py tests/test_comparison.py -k 'not processor'
# 以下命令需要历史实验工作区
python -m walllab doctor --workspace --archives
python -m pytest -q tests
```

旧版行为配置和 train、trace、cohorts、dataset、probes、doctor 模块仍可直接调用。doctor --workspace 检查配对多任务训练日志、开发集、适配器及三组迁移回放，--archives 逐个比对 test_results/wall_eval_yaml 下带 config.resolved.json 的实验。--alignment 检查原协议小样本时间片。配置校验成功不代表本机已挂载所有素材。
