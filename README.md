# WallLab

用一套视频输入比较 Qwen3-VL 基座与 LoRA 的二分类回答，并定位反弹和垫位信息在解码器中的作用。训练、推理和机制分析共用 [walllab.yaml](walllab.yaml)、JSONL 清单和视频处理器。仓库只跟踪这一份实验配置。

## 开始使用

在仓库根目录使用 Python 3.11。先安装适合本机 CUDA 的 PyTorch 和 torchvision，再运行以下命令。CPU 单测不需要下载权重或数据。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m walllab --help
python -m walllab resolve
```

编辑 YAML 中的 `model.path`、`data.manifest` 和 `output`，路径均相对 YAML 文件。模型、适配器、媒体和实验结果保存在本地。用 `--config 文件名` 可指定一份完整的本地配置。重复键、缺少字段和未知字段会报错。

| 命令 | 用途 |
| --- | --- |
| `python -m walllab plan` | 统计各划分样本数及推理输入数 |
| `python -m walllab check` | 在 CPU 检查视频、权重文件、令牌分段、时间戳、监督标签与分组 |
| `python -m walllab run` | 运行推理并写入 `output/run` |
| `python -m walllab evaluate outputs/experiment/run` | 从运行快照和逐条预测校验摘要、离线重算指标 |
| `python -m walllab compare outputs/base/run outputs/adapter/run` | 校验数据和模型输入一致，计算右侧减左侧的准确率差 |
| `python -m walllab analyze` | 写入 `output/analyze` 下的探测结果与干预记录 |
| `python -m walllab dry-run` | 在一条训练样本上检查前向、反向与梯度，不更新权重 |
| `python -m walllab train` | 训练文本解码器 LoRA，按开发集平均损失选轮次 |

GPU 命令需要一张可见、支持 BF16 的 CUDA 卡。多卡环境先设置 `CUDA_VISIBLE_DEVICES`。使用本地 Qwen3-VL Instruct、SDPA 和单视频输入。复现实测环境可使用 torch 2.7.1、torchvision 0.22.1、transformers 4.57.6、peft 0.22.0。

每次更换模型时改用新的 `output`。先令 `model.adapter` 为 null 运行基座，再填写适配器目录并运行同一命令。已存在的阶段目录会阻止覆盖。`run.json` 保存展开的配置、数据清单、输入及权重摘要和运行环境。`report.json` 保存结果。只有 `train` 会执行优化器更新并保存每轮适配器。

## 数据契约

JSONL 每行一个对象。下面的一行展示原始视频的格式。

```json
{"id":"scene-a-1","split":"test","video":"clips/a.mp4","answer":"YES","group":"scene-a","strength":0,"pad":"NEAR"}
```

- 必填字段为唯一字符串 `id`、`split`、`video`、`answer`。划分取 train、dev 或 test。视频路径相对清单。相同场景、视频路径或完全相同的抽帧像素不能跨划分。可用 `prompt` 和 `target` 单独指定问题与监督文本。
- 支持 OpenCV 可解码的视频和 RGB uint8 的 THWC 数组 `.npy`。原始输入按 `data.frames` 的零基帧号取样。预抽帧数组须在该行提供与配置完全一致的 `frames`。时间戳使用 `data.fps`，图像尺寸须与模型的合并视觉块对齐。处理器不会二次采样或缩放。
- `data.cuts` 把帧槽分为前、中、后三段。视图设为 null 时保留输入，单区间写法如 `[8, 24]` 要求帧对齐。多个左闭右开灰色遮挡区间按顺序列出且不可重叠。嵌套写法如 `[[0, 15], [16, 24]]` 可在帧对中间切分，此时会重新编码受影响的帧对。原始材料已遮挡时，`full` 仅保留已有画面，不能恢复缺失信息。
- 推理需要 test。两个候选答案须各占一个续写令牌，第一个为正类。原始分数为正类与负类的 logit 差。开启校准时需要含两类的 dev，只用全部开发视图拟合一个阈值。贪心生成单独评分，出现两种或零种答案均计错。报告含分垫位准确率和完整四元组全对率。
- 训练需要 train 和 dev，并将 `model.adapter` 设为 null。每步处理一条视频，仅对助手文本与结束令牌计损失。用 `training.accumulation` 调整梯度累积。

## 机制分析

层号从 0 开始。把相应的层列表清空可单独关闭某种分析。

- 线性探测在 train 上标准化并拟合岭分类器，在 test 上评价。保留分段、问题和末位置的均值向量及样本 ID。提供强度和垫位时，同时计算“弱配近、强配远”的组合准确率。
- 激活替换要求每个 `group` 完整覆盖 `strength` 的 0、1 与 `pad` 的 NEAR、FAR 四种组合。检查同组问题、中段及无关因素像素一致性。前段固定垫位，后段固定强度。记录自身替换、供体替换和打乱差分三种结果。普通二分类数据请将 `patch_layers` 设为空列表。
- 注意力阻断的 `target` 按信息源到接收位置命名，例如 `video-to-last`。可用区域有 early、middle、late、video、question、last。使用相同的数学 SDPA 后端核对恒等掩码和逐查询等边数随机对照。探测可读性与干预后的预测变化应分别解释。

## 多域行为与全层探测

清单可选填 `domain` 和 `truth`。前者是分布名称，后者是以物理量名称为键、有限数值为值的对象。两者仅用于分层和评估，不拼入提示词。把要回归的字段名写入 `analysis.continuous`，将 `analysis.probe_layers` 设为待测的零基层号列表。普通非四格数据先清空 `patch_layers` 和 `knockout_layers`。使用 `flow` 时将 `inference.generate` 设为 true、`max_new_tokens` 设为 1。需要长回答时另用 `run`。

```bash
python -m walllab flow
python -m walllab flow-report outputs/experiment/flow
python -m walllab flow-report outputs/experiment/flow --frozen outputs/experiment/flow/readouts.npz
```

- `flow` 同时采集候选词分数、全词表贪心首词和解码块输出。每组内的提示词、划分、分布和图像尺寸须一致。训练行仅采集 `analysis.view`，其余行采集所有视图。按视觉帧对复用 Qwen3-VL 视觉编码和 DeepStack 特征，每种划分及分布的首组抽查原生编码一致性。批量矩阵运算的 BF16 舍入可能改变边界决策，比较模型时固定 `analysis.batch_size`。与单条前向的差异保存在组文件的 `checks` 中。
- 采集按组保存，配置、输入及权重摘要相同且已保存状态校验通过时可续跑。状态数组的维度依次为去重输入、解码层、区域、通道。区域向量先以 FP32 求均值，再以 FP16 保存。采集前评估磁盘空间。不要并发写同一个输出目录。
- `flow-report` 在 CPU 上用训练行标准化，拟合每层每个区域的独立岭回归。二元目标编码为 0 和 1，判定阈值为 0.5。连续量报告 MAE 和 R²，真值无方差时 R² 为空。传入 `--frozen` 则跳过拟合，要求同一模型、层、区域、目标及训练视图。输出覆盖目录中的上一次统计结果，不改变采集文件。归档多个探针结果前请分别复制结果文件。
- `readouts.npz` 保存含标准化变换的线性参数。`scores.npz` 按样本和视图、层、区域、目标存储预测。`report.json` 提供分布和视图分层结果。行为校准仅使用 dev，置信区间优先按清单可选字段 `cluster` 重抽样，缺失时回退到 `group` 或样本 ID。同一 cluster 可包含多个 group，不能跨划分。重抽样次数由 `analysis.bootstrap` 指定。探针和外部几何规则需要独立监督，不能作为自主回答的成绩。


### 分析接口

- `walllab.flow.sweep(..., all_train_views=True)` 返回当前组的全部训练视图。用返回任务的 index 对齐特征。比较视图内重新拟合和跨视图迁移时应分别保存参数，并固定测试集与层位。
- `walllab.mechanism.DecoderReplay` 在 eval 模式下捕获 Qwen3-VL 无缓存前向的解码层输入。起始层必须位于最后一次 DeepStack 注入之后。调用 `replay(read_layer, patch=(layer, region, donor))` 替换指定层的输出，供体形状为批次、区域长度、隐藏维度。返回候选分数、贪心词元 ID 和读出层各区域的均值。使用前核对原生结果和自替换，结束后复查无干预输出。
- `replay(read_layer, masks={layer: allowed})` 支持连续多层，布尔方阵中的真值表示可见。此接口要求无填充的因果预填充。调用 `control_edges(causal, allowed, seed, bin_width=None)` 可按查询匹配阻断边数，指定正整数箱宽还可匹配键距分布。须报告与目标的重叠，比较时在相同层使用显式因果掩码作恒等对照。
