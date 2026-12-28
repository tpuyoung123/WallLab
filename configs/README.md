# 分层 YAML

新实验放在 [experiments](experiments/)。根目录及 train 下的旧文件保留供历史脚本和冻结哈希使用。[迁移清单](migration.json) 记录旧路径、分层入口和迁移前解析摘要。新增实验用新的文件名和 run_id，避免直接修改共享片段。

| 类型 | 示例 | 可组合内容 |
|---|---|---|
| evaluation | [最小推理](experiments/wall_smoke.yaml) | models、datasets、sampling、prompts、answers、statistics 和实验内的视图与任务 |
| training | [配对多任务训练](experiments/train_paired_multitask.yaml) | models、datasets、lora、training、evaluation |
| analysis | [三模型](experiments/mechanism_comparison.yaml)、[验收](experiments/mechanism_smoke.yaml) | 模型映射、冻结反事实队列、层、区域、线性探测、激活替换、注意力阻断和统计 |
| utility | [队列](experiments/cohort_wall45.yaml)、[选点](experiments/select_paired_multitask.yaml) | tool、action、options |

## 按实验特征选择配置

入口名描述任务、输入或训练方式。模型规模、实际训练轮次、帧数与场景数保留。表中的旧名仅用于定位历史记录。

| 旧名 | 训练入口 | 主要特征 | 检查点配置 |
|---|---|---|---|
| V1 | [train_thinking_pilot](experiments/train_thinking_pilot.yaml) | Thinking 模型，多种观察、运动与预测任务的先导实验 | [thinking_pilot_epoch1](models/thinking_pilot_epoch1.yaml) |
| V3 | [train_rebound_unclear](experiments/train_rebound_unclear.yaml) | 反弹证据不足时允许报告 UNCLEAR，最终接触仍二选一 | 无对应的已选检查点配置 |
| V4 | [train_contact_diagnostic](experiments/train_contact_diagnostic.yaml) | 强制二选一接触判断与允许 OCCLUDED 的遮挡诊断分开 | [contact_diagnostic_epoch1](models/contact_diagnostic_epoch1.yaml) |
| V5 | [train_paired_multitask](experiments/train_paired_multitask.yaml) | 配对反事实、距离和状态估计、匹配、自主与辅助回答 | [paired_multitask_epoch2](models/paired_multitask_epoch2.yaml) |

分析命令的 `--only-model` 接受模型配置文件名去掉 `.yaml` 后的名称，也接受原有结果键。选择的模型配置必须唯一匹配本次实验中的完整模型参数。三模型对照中可用 `base`、`contact_diagnostic_epoch1`、`paired_multitask_epoch2`。归档目录仍按 `base`、`v4e1`、`v5` 读取。

| 实验目的 | 入口 |
|---|---|
| 构建配对多任务样本、开发集选点 | [build_paired_multitask](experiments/build_paired_multitask.yaml) · [select_paired_multitask](experiments/select_paired_multitask.yaml) |
| 原始视频接触预测 | [original_contact_paired_multitask](experiments/original_contact_paired_multitask.yaml) |
| 自主与结构化回答迁移 | [wall45_autonomous_vs_structured](experiments/wall45_autonomous_vs_structured.yaml) · [readout_autonomous_vs_structured](experiments/readout_autonomous_vs_structured.yaml) |
| 原题与修正物理题的任务拆分 | [task_decomposition_original](experiments/task_decomposition_original.yaml) · [task_decomposition_physics](experiments/task_decomposition_physics.yaml) |
| 采样窗口、网格与视频、先读取再决策 | `contact_sampling_windows_*`、`distance_sampling_windows_*`、`grid_vs_video_*`、`wall45_read_then_decide_*`、`transfer_read_then_decide_*`。后缀为 `base` 或 `contact_diagnostic` |
| 机制干预、路径复核、阈值与变量组合 | [mechanism_controlled](experiments/mechanism_controlled.yaml) · [pathway_confirmation](experiments/pathway_confirmation.yaml) · [decision_calibration](experiments/decision_calibration.yaml) · [factor_composition](experiments/factor_composition.yaml) |

旧的 `--config configs/experiments/…` 命令通过[迁移清单](migration.json)和[工具入口别名](runtime/entry_aliases.yaml)找到新文件。直接读取 YAML 或在自定义配置中使用 `$ref` 时请改用新路径。历史 `run_id`、协议标识、任务字段、数据文件和结果目录保持原值，便于复核冻结摘要。

## 组合规则

每个入口包含 schema、kind 和 config。引用路径以引用它的 YAML 文件所在目录为准，限制在 WallLab/configs 内。外部自建入口限制在其父目录下。只允许相对 .yaml 文件。拒绝重复键、跨根访问、循环和过深的引用。override 递归合并字典，列表和标量整个替换，不执行字符串插值或脚本。展开后执行原有字段校验，冻结协议仍需与清单中的原始 YAML 摘要完全一致。修改已迁移配置会导致 verify-migration 的等价性检查失败。

例如将以下内容保存为 experiments/readout_only.yaml。它保留三模型，只提取指定位置，不进行激活替换或注意力阻断。

```yaml
schema: walllab/v1
kind: analysis
config:
  $ref: ../analysis/comparison.yaml
  override:
    run_id: readout_only
    smoke: true
    hidden_states:
      layers: [4, 16]
      regions: [early, late, last]
    activation_patching:
      layers: []
    linear_probe:
      targets: [strength, contact]
      alpha: 2.0
    statistics:
      seed: 721
      bootstrap: 2000
      confidence: 0.95
```

层从 0 开始。修改单个模型时可复制 mechanism_smoke.yaml 并显式列出所需模型。映射合并不会删除未列出的模型。模型定义应与 Qwen3-VL-4B-Instruct 兼容。反事实协议的帧率、题面、分段、来源哈希、划分及双向替换对照被冻结。

- [隐藏状态](analysis/hidden_states.yaml) 可选 early、middle、late、question、last。
- [线性探测](analysis/linear_probe.yaml) 支持关闭、岭回归正则、阈值、目标和跨位置读出。仅在训练 M_mid 上拟合。
- [激活替换](analysis/activation_patching.yaml) 的层须属于采集层。保留自身、同早段换垫、位置打乱、B3 对照。
- [注意力阻断](analysis/attention_knockout.yaml) 空层列表即关闭，可选 video-to-last、video-to-question、question-to-last 和 cross-frame。对每层分别计算同一数学后端的无干预、恒等掩码与阻断分数，独立记录相对默认后端的数值差异。在 [受控实验](experiments/mechanism_controlled.yaml) 中配置 control_seed，逐查询行匹配因果键数量并保留对角线。记录重叠边数，不保证时间距离匹配。
- [工具配置](experiments/) 包括 cohort_wall45、cohort_mid、cohort_subset、cohort_crops，build_physion_manifest、build_thinking_pilot、build_paired_multitask、select_paired_multitask，以及 static_pilot、static_bipolar、static_rule、static_run。静态工具中 runs/ 前缀的输入相对同一个 --out 父目录。先生成 static_pilot，再派生问题或调用模型。工具写入全新目录。

[命令、路径与验收](../README.md)


## 框架默认参数

[runtime/defaults.yaml](runtime/defaults.yaml) 组合路径、物理窗口、训练、试题和分析默认值。[协议清单](runtime/protocols.yaml) 按冻结协议声明编译器和旧记录字段；协议身份与输出目录分开处理。仅把旧名称用于归档与兼容。迁移清单锁定历史 YAML 的解析内容，不能替代输入、运行时设置和代码摘要。

机器路径可通过 `WALLLAB_SETTINGS` 指向的 YAML 做局部覆盖，例如下列文件。覆盖仅允许已定义的键和兼容类型。相对目录以本仓库为基准。已有实验 YAML 中明确指定的模型和数据文件仍以那份配置为准。变更冻结的物理条件时应新建协议和输出目录，不能沿用旧结果做等价回放。

```yaml
paths:
  outputs: outputs/local
  archives: ../test_results/wall_eval_yaml
```
