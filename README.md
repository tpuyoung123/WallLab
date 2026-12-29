# WallLab

用一套视频输入比较 Qwen3-VL 基座与 LoRA 的二分类回答，并定位反弹和垫位信息在解码器中的作用。训练、推理和机制分析共用 [config/walllab.yaml](config/walllab.yaml)、JSONL 清单和视频处理器。每次只读取一份完整 YAML。可在 `config/` 下保存多套文件，Git 默认只跟踪公共模板。

## 开始使用

在仓库根目录使用 Python 3.11。先安装适合本机 CUDA 的 PyTorch 和 torchvision，再运行以下命令。CPU 单测不需要下载权重或数据。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m walllab --help
python -m walllab resolve
```

编辑 YAML 中的 `model.path`、`data.manifest` 和 `output`，路径均相对 YAML 文件。模型、适配器、媒体和实验结果保存在本地。用 `--config 名称`、`--config 名称.yaml` 或 `--config config/名称.yaml` 选择文件。命令行只接受仓库 `config/` 下的 YAML。重复键、缺少字段和未知字段会报错。

直接运行 `python -m walllab` 使用默认文件中的 `task`。按需复制一份配置，修改其中的任务和路径，再用同一个文件运行全部阶段。命令中写入任务名时，仅本次覆盖 YAML 的 task。

```bash
cp config/walllab.yaml config/my_experiment.yaml
python -m walllab --config my_experiment
python -m walllab plan --config my_experiment
python -m walllab --config my_experiment check
```

回放只读取当前 YAML 和已有结果。下列选项不会改变模型及输入的冻结校验。

- `replay.evaluate` 选择 `output/run` 或 `output/flow`，取值为 run 或 flow。
- `replay.compare` 填两个结果目录，如 `[../outputs/base/flow, ../outputs/adapter/flow]`。不读取另一个模型的 YAML。
- `replay.frozen` 取 false 时拟合，true 时复用当前实验的 `output/flow/readouts.npz`，也可填一份已保存参数的路径。
- `replay.scan` 取 scan 或 confirmation，分别回放开发扫描或独立确认。`flow-report` 总是处理当前 output 的 flow 目录。`resolve` 会显示当前设置及解析后的路径。

| 命令 | 用途 |
| --- | --- |
| `python -m walllab plan` | 统计各划分样本数及推理输入数 |
| `python -m walllab check` | 在 CPU 检查视频、权重文件、令牌分段、时间戳、监督标签与分组 |
| `python -m walllab run` | 运行推理并写入 `output/run` |
| `python -m walllab evaluate` | 从运行快照和逐条预测校验摘要、离线重算指标 |
| `python -m walllab compare` | 校验数据和模型输入一致，计算右侧减左侧的准确率差 |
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
python -m walllab flow-report
```

- `flow` 同时采集候选词分数、全词表贪心首词和解码块输出。每组内的提示词、划分、分布和图像尺寸须一致。训练行仅采集 `analysis.view`，其余行采集所有视图。按视觉帧对复用 Qwen3-VL 视觉编码和 DeepStack 特征，每种划分及分布的首组抽查原生编码一致性。批量矩阵运算的 BF16 舍入可能改变边界决策，比较模型时固定 `analysis.batch_size`。与单条前向的差异保存在组文件的 `checks` 中。
- 采集按组保存，配置、输入及权重摘要相同且已保存状态校验通过时可续跑。状态数组的维度依次为去重输入、解码层、区域、通道。区域向量先以 FP32 求均值，再以 FP16 保存。采集前评估磁盘空间。不要并发写同一个输出目录。
- `flow-report` 在 CPU 上用训练行标准化，拟合每层每个区域的独立岭回归。二元目标编码为 0 和 1，判定阈值为 0.5。连续量报告 MAE 和 R²，真值无方差时 R² 为空。在本文件将 `replay.frozen` 设为 true 或指定路径 则跳过拟合，要求同一模型、层、区域、目标及训练视图。输出覆盖目录中的上一次统计结果，不改变采集文件。归档多个探针结果前请分别复制结果文件。
- `readouts.npz` 保存含标准化变换的线性参数。`scores.npz` 按样本和视图、层、区域、目标存储预测。`report.json` 提供分布和视图分层结果。行为校准仅使用 dev，置信区间优先按清单可选字段 `cluster` 重抽样，缺失时回退到 `group` 或样本 ID。同一 cluster 可包含多个 group，不能跨划分。重抽样次数由 `analysis.bootstrap` 指定。探针和外部几何规则需要独立监督，不能作为自主回答的成绩。


### 分析接口

- `walllab.flow.sweep(..., all_train_views=True)` 返回当前组的全部训练视图。用返回任务的 index 对齐特征。比较视图内重新拟合和跨视图迁移时应分别保存参数，并固定测试集与层位。
- `walllab.mechanism.DecoderReplay` 在 eval 模式下捕获 Qwen3-VL 无缓存前向的解码层输入。起始层必须位于最后一次 DeepStack 注入之后。调用 `replay(read_layer, patch=(layer, region, donor))` 替换指定层的输出，供体形状为批次、区域长度、隐藏维度。返回候选分数、贪心词元 ID 和读出层各区域的均值。使用前核对原生结果和自替换，结束后复查无干预输出。
- `replay(read_layer, masks={layer: allowed})` 支持连续多层，布尔方阵中的真值表示可见。此接口要求无填充的因果预填充。调用 `control_edges(causal, allowed, seed, bin_width=None)` 可按查询匹配阻断边数，指定正整数箱宽还可匹配键距分布。须报告与目标的重叠，比较时在相同层使用显式因果掩码作恒等对照。

## Map the Flow 实验

用同一份 YAML 运行。将 `mapping.enabled` 设为 true，`analysis.probe_layers` 列出从 0 到模型末层的全部层号，`analysis.continuous` 填写实际清单提供的物理量。清单中 `truth[mapping.factor]` 为 0 或 1，分别对应近、远落点。每个 group 必须与 NEAR、FAR 两种 pad 交叉，匹配的两个格使用 `answers[0]`，其余格使用 `answers[1]`。同一物理场景衍生的多组样本须给相同的 cluster。每次换数据或视图需换输出目录。

```bash
python -m walllab flow --config walllab
python -m walllab flow-report
python -m walllab scan --config walllab
python -m walllab scan-report
python -m walllab scan-confirm --config walllab
# 将 replay.scan 改为 confirmation 后回放独立确认
python -m walllab scan-report
```

- `segments` 为按帧槽定义的半开区间，边界须对齐视觉帧对。`keywords` 通过正文字符偏移映射到真实词元，忽略大小写，匹配所有独立出现的关键词，找不到则报错。换题面也要更新关键词。时间段是否覆盖实际撞墙事件由实验数据验收。
- `flow` 在原始最后词元上用最终归一化和词表投影读出。任务记录内 `lens` 每层依次保存两项候选 logit、两项完整词表 log 概率及两项排名，平局按严格大于候选的词元数加一。末层直接保存原生输出。`lens.json` 按划分和视图报告概率、排名、正确率及逐组交互。交互等于两个匹配格的分差之和减去两个不匹配格的分差之和后除以四。按 cluster 重抽样。二选一条件概率与词表概率含义不同。
- `transfers` 每项为训练区域、应用区域。仅在训练划分的主视图拟合标准化与回归，直接将源区域参数应用到同层目标区域。输出 `transfer.npz` 的轴为记录、层、迁移对和变量。`transfer.json` 按域和视图给出迁移误差及准确率。区域间尺度差可能造成严重外推，建议同时比较目标区域独立拟合结果。
- `scan` 只使用主视图，按 `split`、`domains` 选样，域列表为空时不筛选。每次处理一个完整四格。按 `window`、`stride` 扫描全部解码层，最后一个窗口贴齐末层。路径名称为键所在区域到查询所在区域。查询行逐一匹配阻断数量，另以 `distance_bin` 匹配键距直方图。禁止自连接被屏蔽。使用数学 SDPA，`precision` 为 float32 时上转模型并关闭 TF32。冻结的 BF16 前向探针需单独检查精度迁移偏差。
- 全层回放从窗口起始块开始，保留原始位置编码和早层 DeepStack 注入，只复用最早受影响查询之前的键值。每组检查无缓存前向、显式恒等、复原和抽样完整序列重算。分数最大误差超过 `tolerance` 时停止。每个组写入独立文件，配置和输入不变时可续跑。
- `scan/*.npz` 中 `baseline` 的轴为层、四格、读数。读数先是两个候选 logit，再按 plan 中的目标名排列末位探针输出。`effects` 在这些轴之前增加路径、窗口、处理三个轴。处理顺序为目标阻断、低重叠对照、距离分箱对照。四格顺序为低档近垫、低档远垫、高档近垫、高档远垫。窗口编号为左闭右开。
- `scan-report` 校验归档并按族进行单侧符号翻转，16 族以内穷举，更大样本按 `analysis.bootstrap` 次数随机抽样。每个模型内分对照做 Holm 校正，多模型联合推断需另行校正。`raw` 表示原生减目标阻断后的末层交互，`low` 和 `distance` 表示对应对照减目标。正值代表目标路径被阻断后关系信号下降。
- `scan-confirm` 要求已有开发集扫描结果。按原始损失和两种净损失三者中的最小值最大化，选择单条路径与窗口，并在相同域的 test 中复核该窗口及其半宽和单层滑窗。平局按扫描顺序选择。即使开发集没有显著结果也会提名，提名本身没有显著性含义。确认结果与开发集分目录保存。

## 反事实路径复核

在同一份配置中启用 `mapping` 并填写模板底部的 `pathway`。用 `python -m walllab pathway-fit --config my_experiment` 单独提取和拟合，或用 `python -m walllab pathways --config my_experiment` 一次完成拟合和干预。两者共用 `output/pathways`，再次运行会验证配置、模型、像素、参考探针、分割文件及各组结果的摘要。更改设计后应换输出目录。

- 按 cluster 划分 train、dev 和 test。每个评估族提供两个独立 group，分别属于 mapping.domains 指定的唯一主域和 pathway.alternate 指定的对照域。每个 group 是完整的落点 × 垫位四格，跨域保持同一垫位、落点类别与答案。主视图必须能看到干预源和目的区域。
- window 使用从零计数、左闭右开的解码层编号。替换发生在首层输入，供体是同垫、相反落点的样本。删除只作用于窗口内从 source 到 destination 的注意力。保留实验在 source 与 other 的并集内比较，外部边不动。另有等范数置乱、同答案、邻窗和逐层对照。
- roi_dir 下每条主测试输入必须有同名 ID 的 npz，内含与 RGB 时空对齐的整型 mask，背景为 0。按处理器的时空合并网格取四格并集，在相同时间片选择等量背景源。exclusive 只排除与其他物体共用的源词元。应预先确认每条路径均有独占源和足量背景。
- reference 指向相同模型、相同目标顺序的 flow 读出存档，旧存档需保留相邻的 0.json 区域顺序。主读出器只用当前训练集重新拟合。fit 文件保存四格隐藏状态、首词和候选分数。trial 文件每个条件的前两列为候选分数，随后依次为 pool_layer 目的区域均值、该层末位、last_layer 末位以及该末位的参考读出，每组列名见 targets.json。drift、edges、counts 分别记录数值误差、边数与重叠、物体词元数量。
