# WallLab 实验入口

从 Git 根目录运行以下命令。研究结果见 [STATUS.md](../STATUS.md)，机制实验设计见 [分析接口规划](../docs/WALLLAB_MECHANISMS.md)。

## 先检查代码和配置

使用 Python 3.11。参考环境为 torch 2.7.1、torchvision 0.22.1、CUDA 12.6。按仓库根 requirements.txt 开头说明安装匹配的 torch 和 torchvision，再安装 WallLab 依赖。历史分析和绘图还需根 requirements.txt。第三方 Map the Flow 环境独立维护。

```bash
python -m pip install -r WallLab/requirements.txt
export PYTHONPATH=WallLab
python -m walllab.doctor
python -m pytest -q tests/test_framework.py tests/test_lora_train.py tests/test_mechanism.py -k 'not processor'
```

默认 doctor 逐份调用评测和训练配置解析器，失败返回非零退出码。它不加载模型，也不保证每份配置的外部数据可用。完整测试需本机模型、视频、旧队列及结果，执行 `python -m pytest -q tests`。

## 目录和依赖

| 入口 | 作用 | 主要外部依赖 |
|---|---|---|
| walllab.core、cohort、plan | 校验配置、构造刺激、固定样本与标签 | 实验用的源视频、元数据、帧缓存 |
| walllab.backend、__main__ | 处理器签名、候选词打分、生成、复用和断点续推 | models/ 下的本地权重和配置指定的适配器 |
| walllab.dataset、train | 多任务 SFT、LoRA、逐轮开发集评价与存档 | 训练清单、媒体、GPU |
| walllab.score、v5_transfer | 按条件、配对及场景重算指标 | 完整运行目录及冻结协议 |
| walllab.mechanism、flow | 视觉时间片定位、干预原语、输入一致性检查 | CPU 对齐需要处理器和素材 |

配置中的数据路径以 WallLab 为基准。命令行 --out 相对当前工作目录。Git 保留源码、测试、配置、研究文档和少量冻结清单。outputs 下已跟踪的构建、选点、导入与验证程序保留原路径，部分脚本通过自身路径定位数据。新增运行产物默认忽略。模型、视频、历史输出、环境和 third_party 下的独立仓库需另行挂载。部分旧清单使用本机绝对路径，跨机需恢复原挂载点或重建清单并重新冻结哈希。

## 推理与回放

最小配置使用原始 Wall45 的第一对视频，需 data/physion_plusplus/testdata_v1、outputs/wall_rerun_16/clips、Qwen3-VL-4B-Instruct 及 V5 Epoch 2。选择一张满足配置显存要求的 GPU。plan 也会读取媒体。使用全新的输出目录以免覆盖已有运行。

```bash
cfg=WallLab/configs/wall_smoke.yaml
out=outputs/check_01
python -m walllab plan --config "$cfg" --out "$out"
python -m walllab preflight --config "$cfg" --out "$out"
python -m walllab run --config "$cfg" --out "$out"
python -m walllab replay --run "$out/wall_smoke_v5_e2"
python -m walllab.doctor --smoke "$out/wall_smoke_v5_e2"
python -m walllab.doctor --alignment > "$out/alignment.json"
```

run 会自动完成缺少的前置步骤。相同代码和输入的中断运行可加 --resume。回放检查计划与预测并重新计分，doctor 额外比对已保存指标。原始协议的候选词打分与严格生成解析各自统计。完整迁移协议的自主回答与结构化回答也须分开统计。

## 训练检查和正式入口

已有 V5 数据时可先核验四个文件。重建依赖旧版候选轨迹、物理模拟素材及 PyBullet，参见 [数据流程](../outputs/training_v5/reproduce.sh)。该脚本会写入原数据目录，复现时用隔离副本。

```bash
sha256sum -c outputs/training_v5/pins.sha256
train_cfg=WallLab/configs/train/wall_stage2_mid_v5_instruct_lora.yaml
root=outputs/check_01/train
python -m walllab.train preflight --config "$train_cfg" --out "$root"
python -m walllab.train dry-run --config "$train_cfg" --out "$root" --num-workers 2 --max-samples 40 --smoke-model
```

去掉 --smoke-model 只检查数据通路。正式训练会更新权重，单独启动。preflight 和 dry-run 自动追加 run_id，train 的 --out 必须直接指定最终目录。训练器尚无优化器续训入口。已完成运行应始终保留在独立目录。

```bash
python -m walllab.train train --config "$train_cfg" --out "$root/wall_stage2_mid_v5_instruct_lora"
```

[开发集选点](../outputs/wall_v5_transfer/score.py) 和 [迁移流程](../outputs/wall_v5_transfer/pipeline.sh) 使用冻结的 V5 路径，尚未自动接收任意新训练目录。选点只用开发集，按任务、视图、垫位和接触标签等权，平分取早轮。迁移集禁止参与选点。

在已恢复本项目历史产物的工作区运行 `python -m walllab.doctor --workspace`。该命令核对 V5 数据摘要、日志步数、数值有限性、两轮开发集 ID 与标签、已记录的选点分数和所选适配器哈希，重放 Wall45、readout、原始协议并比对指标。它跳过基座权重逐文件哈希和全量 token 估算，也不重新拟合或生成开发集预测。

## 隐藏状态探测与 Activation Patching

在根目录设置 `PYTHONPATH=WallLab`。audit 只用 CPU，依赖本地 Qwen3-VL 处理器、V5 迁移视频以及 outputs/{training_v5,wall_dynamics_v8} 下的 scenes.json 和 media。run 前选择一张空闲 GPU，输出目录须尚未创建。replay 只读取保存的数组和 JSON。

```bash
d=outputs/trace_check
python -m walllab.trace audit --out "$d/plan.json"
python -m walllab.trace run --plan "$d/plan.json" --out "$d/v5" \
  --model v5 --layers 4 16 30 --patch-layers 16 --smoke
python -m walllab.trace replay --run "$d/v5"
```

- 模型名为 base、v4e1、v5，每个模型用独立目录。层号从 0 开始。省略 --patch-layers 只采集探测特征。指定的替换层必须包含在 --layers 中。
- --smoke 按固定次序取 4 个训练、2 个开发、2 个测试场景。移除该参数会使用全部 48/12/16 个场景，包含已看过的验收场景。若根据小样本调参，应另行冻结未查看的确认集。
- run.json 保存计划、代码和模型的摘要，samples.json 对应 features.npy 的样本轴，另外三轴依次为层、区域和隐藏维度。effects.json 保存双向干预和对照分数。replay 校验 hashes.json 后重新拟合固定超参数的线性探测器，重算场景配对效应并写 report.json。原始逐 token 激活只在单个场景内临时保留，修改替换位置需重新前向。
- [实验契约](../docs/WALLLAB_MECHANISMS.md) 说明输入筛选、因果方向、标签和对照的含义。本接口不修改模型权重。
