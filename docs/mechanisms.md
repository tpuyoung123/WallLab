# 早期物理证据的机制分析接口规划

研究问题是模型在第二阶段作答时，能否读出第一阶段的物理证据，以及改变该证据是否改变预测。以同一视频协议下基座、接触与遮挡诊断 Epoch 1、配对多任务 Epoch 2 的配对差异为比较单位。原始接触题与 V5 修正题面单独报告。

## 已实现的 trace 接口

运行方法见 [WallLab 入口](../README.md)。统一 YAML 入口覆盖下表 0–2 的单视频直接回答路径和第 3 步的逐层注意力阻断。结构化生成干预和 ROI 仍在规划中。

1. [反事实检查](../walllab/analysis/counterfactual.py) 先检查 Wall45 和 readout 是否有严格配对，再校验两个冻结 PyBullet 数据源的 2×2 四格。固定垫位换恢复系数时，早段必须变化、中晚段必须相同。固定恢复系数换垫时，早中段必须相同、晚段必须变化。检查原始像素、预处理张量、输入 ID、题面、帧号、时间戳、视觉网格和 YES/NO 词元。任一仿真组不符即停止。数据沿用原仿真的 150 fps 和首次落地题，不能与 Physion 任意时刻接触题合并。中间 8 帧原本是灰帧，没有 B0 条件。
2. [隐藏状态读取](../walllab/analysis/residual.py) 使用单样本 prefill，在语言解码块输出、后续 DeepStack 注入之前读取残差。按处理器真实视觉片段聚合，早、中、晚为 8/4/4 片。问题仅包含正文，另取答案前最后位置。所有 hook 在退出或异常时移除。
3. [线性探测](../walllab/analysis/linear_probe.py) 用 V5 仿真第 0–47 组拟合，第 48–59 组开发，独立旧仿真 16 组测试。训练与开发场景曾用于 V5 数据构造，不作为模型独立泛化证据。仅对训练 M_mid 拟合标准化和岭回归，默认 alpha=1。强反弹、远垫、接触按 0.5 阈值报告准确率，81 帧的距离、高度按米，水平离墙速度、带符号竖直速度按米每秒报告 MAE。比较同位置读出、早段训练后跨位置读出、打乱标签及 B3。灰帧上的可读性可能来自前文传播。
4. [激活替换](../walllab/analysis/trace.py) 在测试场景内固定垫位，弱、强反弹互换同一层全部早段视觉位置，保留接收者其余残差。读出 YES 减 NO 的 logit 分差。供体为 YES 时采用替换后减替换前，供体为 NO 时反号。signed_input 采用未修改的供体与接收者分差作同向比较。自身替换、同强度另一垫位的早段替换、卸载 hook 后的分数应与基线完全一致。随机对照打乱供受体激活差值的 token 顺序后加回接收者，保留转换精度前的扰动范数。minus_shuffled 是目标效应减随机对照。分垫位、视图和层聚合，先平均同场景两个方向，再按场景重抽样，默认 10,000 次。

5. 注意力阻断优先比较同一 SDPA 数学后端的无钩子、恒等因果掩码和目标阻断。恒等 logits 不一致则停止。max_identity_drift 记录该检查的最大分差变化，max_backend_shift 单列默认后端和数学后端之间的差异。mean_gold_margin_drop 使用恒等分差减阻断分差，并按真实标签确定方向。该读出仅供排查，[受控入口](../configs/experiments/mechanism_controlled.yaml) 还按查询位置和因果键数生成随机对照，保护对角线并记录遮断边交集。

B3 保留相同时间戳并抹去前 24 帧，固定垫位的两端输入完全相同。这是实现校验，不能单独排除模型的捷径。当前测试集来自已有实验，任何参考其结果选择层或模型的分析均需新场景确认。

## 已有原语和边界

- [mechanism.py](../walllab/analysis/mechanism.py) 可定位视觉块和时间片，建立注意力阻断掩码，通过上下文管理器在语言层 prefill 阶段干预，并读出下一词对数概率。可通过 [attention_knockout.yaml](../configs/analysis/attention_knockout.yaml) 开启测试集逐层阻断，默认关闭。probes.py 中的合成题不提供隐藏状态线性探测。
- [flow.py](../walllab/analysis/flow.py) 的 align_video 输入为处理器映射、源帧号、两个分段位置、时间补丁长度和遮挡区间。输出逐片的源帧、可见性和左闭右开 token 区间。仅接受单视频且不跨分段的时间片。张量中的时间戳和模板词不计入视觉区间。doctor --alignment 仅验证原协议小样本。V5 的 16/8/8 采样应另行核对 8/4/4 时间片，禁止直接套用原协议切点。
- 参考独立检出 third_party/map-the-flow 的 566f3ed064d324408fdf96f7a921ebf1e65f0908，在 analysis 下对照 causal_intervention_tools、information_flow_analysis、effective_pathway_analysis、logit_lens_analysis 和 attention_visualization。保留本项目 Qwen3-VL 处理器及 PEFT 路径，避免将旧架构的层号、词位或依赖直接移入主环境。

## 实施顺序与验收条件

| 顺序 | 拟接入能力 | 核心对照与停止条件 |
|---|---|---|
| 0 | 配对行为筛选与输入审计 | 独立物理 2×2 场景，固定晚段像素、题面、时间戳和垫位，仅换早段。两种垫位分别检查预期相反的响应，加入同标签替换和 B3。若晚段不一致，排除出严格反事实集并报告覆盖率。 |
| 1 | hidden_states、linear_probe、temporal_probe | 保存视觉分段、问题正文、答案前位置的逐层表示。探测早段距离、方向、速度、高度与晚段垫位。按轨迹族隔离训练、开发与测试，标准化和选层仅使用训练及开发集。加入随机标签、灰帧和晚段基线。 |
| 2 | activation_patch | 同一场景内双向交换早段残差，固定接收者晚段和问题。预注册层与位置，先验收自身替换、同标签替换、随机等长片段及 hook 清理。报告朝供体标签方向的差值。 |
| 3 | attention_knockout、information_flow | 从早段键 K 到晚段、问题正文、答案前查询 Q 分别阻断。按层、查询行、可见键数和时间距离匹配随机对照。保护对角线，禁止全屏蔽行。当前已逐行匹配边数，时间距离匹配和早段分路径检验仍需单独设计。 |
| 4 | roi、logit_lens、attention_summary | 将球、墙、垫位 ROI 映射到视觉网格，与等面积背景比较。读出层间变化和注意力路径作辅助描述，单独标明使用真实标注的分析。 |

## 后续接入契约

沿用 plan → preflight → run → replay。以下为**设计字段，尚不能直接交给 CLI**。

- plan 关联不可变的行为 plan_sha256、case_id、input_id、pair_id、供体和接收者、视图、模型及适配器摘要，冻结分析方法、层窗、位置、随机种子与主要统计量。训练探测器另存轨迹分组清单。
- preflight 从真实 processor 输入重建时间片，按模板明确定位问题正文，排除角色标记。核对像素、位置、token 和时间戳。真实模型上比较无 hook、恒等 hook 和移除 hook 后的输出，先量化浮点误差。检查干预确实触发且无未来信息泄漏。失败立即停止。
- run 每条记录保存原始与干预后的候选词分数、条件、遮挡边数、层和异常状态。直接回答使用 log P(YES) − log P(NO)。结构化回答要另存完整生成及解析率，在相同回答前缀下比较 ANSWER 位置，避免将首个字段当作最终决策。当前 prefill hook 不覆盖自回归解码。
- replay 按独立场景聚类做配对 bootstrap，报告样本数、无效回答、差值及 95% 区间。模型差异比较同一场景的干预效应差，层扫描用开发集选窗并在留出集确认。预注册主要方向和多重比较处理。

先在留出集确认两种垫位的方向均正确，关键干预相对匹配对照的效应区间下界大于零，再解释为支持早期证据的因果利用。若行为门槛未通过，仍可报告表征可读性或探索性干预，不能据此认定 LoRA 提升物理理解。


## 配对分析

受控协议将 48 个场景用于拟合、12 个用于开发、16 个用于测试。每个场景有强弱反弹与远近垫位的四种组合，两种视图共 8 条输入。每个模型只在训练场景的 M_mid 上拟合标准化与岭回归。二元任务报告准确率，连续任务报告原始量纲的 MAE。打乱标签的探测器使用同一拆分。交叉位置结果另存于 probes。

`compare` 校验每份 SHA-256、场景顺序、实际处理器输入摘要、共同基座权重、配置和干预记录。对每个视图、层和垫位，先在场景内合并方向，再按场景配对重抽样。effects 中的 minus_baseline 表示适配器减基座，准确率和 MAE 的优劣方向相反。区间未做多重比较校正，层扫描只能用于探索。

- patch_minus_shuffled 为换入供体减打乱扰动后的分差，供体为 NO 时反号。
- knockout_minus_random 为随机阻断减目标阻断的分差，真实答案为 NO 时反号。两种阻断使用相同数学后端。重合比例越高，两种掩码的可区分度越低。
- logit_accuracy_half_ties 依据答案前位置 YES、NO 两个原始分数，平分计 0.5。与真实生成、格式解析或完整原始视频正确率不可混用。
- B3 对照下强弱反弹对应相同输入，双向早段替换必须精确为零。阻断全部视频仍可能影响可见的晚段，因此 B3 的单样本阻断不要求为零。

## 独立场景确认

[受控复核配置](../configs/experiments/pathway_confirmation.yaml) 固定既有测试场景用于诊断，另外引入一份独立场景清单。预检从历史计划核对拟合、开发和测试场景，拒绝重复的场景参数、视频、早段或晚段像素摘要。新场景的物理标签同时检查解析落点和高时间分辨率仿真。运行依赖已有场景文件和原始模型回执。

```bash
C=configs/experiments/pathway_confirmation.yaml
D=../outputs
python -m walllab preflight --config "$C" --out "$D"
# 分别在不同空闲卡执行，或在一张卡上顺序执行
for model in base contact_diagnostic_epoch1 paired_multitask_epoch2; do
  CUDA_VISIBLE_DEVICES=0 python -m walllab run --config "$C" --out "$D" --only-model "$model" || exit 1
done
python -m walllab compare --run "$D/pathway_confirmation"
```

各模型逐场景保存 JSON 与特征数组。相同代码、设备环境、计划和模型可以跳过已完成的场景。回放在三个模型全部完成后运行，分别报告 diagnostic 和 confirmation 的场景配对区间。第 4、16、30 层替换使用早段全部视觉位置。第 16 层按早段视觉键到晚段视觉、问题正文、答案前位置三条路径独立阻断。随机对照在每个查询行、每 512 个因果 token 距离范围内匹配边数，保留对角线，并记录重合比例。距离按序列位置计算，不能解释为物理时间完全一致。

直接读出比较 YES 和 NO，两个前缀条件分别附加 `ANSWER:` 和 `Answer:`，后接带前导空格的答案词。前缀同时改变词元形式和上下文，不能把差异仅归于大小写。二选一平分计半分，四格全对指标要求每格严格正确。前缀条件不代表模型自主生成格式。

## 全局阈值与自由生成

在 WallLab 目录运行。开发数据依赖已归档的 mechanism_controlled 结果。独立场景由实验目录中的 simulate.py 生成，使用既有 PyBullet 依赖。对已有数据回放时只需要最后一行命令及完整结果目录。

```bash
C=configs/experiments/decision_calibration.yaml
D=../outputs
python -m walllab plan --config "$C" --out "$D"
# 首次准备时在安装 PyBullet 的环境中运行，保留已有独立场景时跳过
PYTHONPATH=. python "$D/calibration_scenes/simulate.py"
python -m walllab preflight --config "$C" --out "$D"
for model in base contact_diagnostic_epoch1 paired_multitask_epoch2; do
  python -m walllab run --config "$C" --out "$D" --only-model "$model" || exit 1
done
python -m walllab compare --run "$D/decision_calibration"
python -m walllab replay --run "$D/decision_calibration"
```

每个检查点仅用 12 个开发场景的 48 条 M_mid 记录拟合一个阈值。候选包括零、相邻不同分差的中点以及两端外侧。最大化准确率，平局时优先绝对值最小者，其次取较小者。锁定阈值、开发输入、模型权重、配置摘要后，在新场景的两种垫位和两种视图共用。原始和校准读出均比较 YES 减 NO 的首词元分差，等于阈值计半分，另列平局固定选 YES 或 NO 的结果。自由生成沿用原题，不添加答案前缀或限制候选，贪心解码最多 16 个新词元，去除外围空白和大小写差异后只接受 YES 或 NO，无效答案计错。四格全对必须全部严格答对。

比较时逐场景校验四格、跨模型输入和 B3 同垫位两次生成的一致性。区间按场景成组重采样。单侧检验将同一场景四格标签一起翻转，在场景得分关于 50% 对称的假设下计算精确尾概率，自由生成出现无效答案时保守地不拒绝零假设。三个模型的 M_mid 校准和自由生成共六项使用 Holm 校正。原始分数和 B3 仅作参照。

## 因子读出、组合与因果替换

[实验配置](../configs/experiments/factor_composition.yaml) 使用独立仿真数据和受控机制实验的训练特征。按场景预检输入，再依次执行以下命令。已有完整归档时，回放需要保留原训练特征、样本、清单与模型元数据。

```bash
C=configs/experiments/factor_composition.yaml
D=../outputs
python -m walllab preflight --config "$C" --out "$D"
for model in base contact_diagnostic_epoch1 paired_multitask_epoch2; do
  python -m walllab run --config "$C" --out "$D" --only-model "$model" || exit 1
done
python -m walllab compare --run "$D/factor_composition"
python -m walllab replay --run "$D/factor_composition"
```

单独提问时保留原帧号，只显示对应阶段。正反两种题面的 YES 减 NO 分差相减，正数表示强反弹或远垫，零和负数表示弱反弹或近垫。只在强远或弱近时判接触。该规则仅适用于严格四格仿真。独立探针使用 M_mid 早段强度和 B3 晚段垫位，标准化与岭回归均只拟合历史训练组。逐层、逐位置读出则统一用 M_mid 训练。指标数组依次为强度、远垫、接触三个真实标签探针，随后为相同顺序的乱序标签对照。

每个场景的数组先按视图、四格、层保存基线，再按四格、替换区域、真实替换和打乱扰动保存下游层特征。固定垫位换早段，固定强度换晚段，所有方向均执行。后者替换的是已经整合上下文的晚段视觉状态。输出方向按供体接触标签确定，因子方向按供体强度或垫位确定。输出跨阈值按分差严格大于零判 YES。比较采用场景配对，正向净效应表示真实替换比打乱扰动更接近供体标签。探针预测改善不能单独证明模型已利用该信息作答。
