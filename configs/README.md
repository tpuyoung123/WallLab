# WallLab 配置

日常只需编辑仓库根目录的 [walllab.yaml](../walllab.yaml)。在仓库根目录运行 `python -m walllab list` 查看入口，`python -m walllab resolve -e factor_composition` 检查展开后的参数。

| 主文件中的位置 | 修改内容 |
|---|---|
| `default` | 省略 `-e` 时的默认实验，初始值为 `wall_smoke` |
| `models` | 模型和适配器路径、精度、注意力后端、显存要求 |
| `experiments.<名称>.config` | 数据、采样、题面、评价、训练、机制分析和工具参数 |
| `runtime` | 输出与归档根目录、数据处理、物理与研究框架默认参数 |
| `protocols`、`frozen` | 历史协议、编译器与冻结参数，经 [migration.json](migration.json) 校验 |
| `aliases` | 旧版工具入口别名 |

## 常用实验

| 目的 | `-e` 名称 |
|---|---|
| 小样本推理、原始视频接触预测 | `wall_smoke`、`original_contact_paired_multitask` |
| 构造配对多任务数据、训练、选点 | `build_paired_multitask`、`train_paired_multitask`、`select_paired_multitask` |
| 其他训练配方 | `train_thinking_pilot`、`train_rebound_unclear`、`train_contact_diagnostic` |
| 自主与结构化回答迁移 | `wall45_autonomous_vs_structured`、`readout_autonomous_vs_structured` |
| 物理题拆分 | `task_decomposition_original`、`task_decomposition_physics` |
| 机制分析与受控干预 | `mechanism_smoke`、`mechanism_comparison`、`mechanism_controlled` |
| 路径、阈值、变量组合 | `pathway_confirmation`、`decision_calibration`、`factor_composition` |

`&` 定义 YAML 锚点，`*` 复用同一段参数。修改共享定义前检查引用。仅改一个实验时可将引用替换为独立映射，并使用新的 `run_id`。训练和开发集选点共享训练配置。冻结协议保留单独的模型参数，防止常规修改改变历史实验条件。

模型选择支持 `--only-model base`、`--only-model contact_diagnostic_epoch1` 和 `--only-model paired_multitask_epoch2`。旧结果目录仍用 `base`、`v4e1` 和 `v5`。单机修改可复制主文件到 `walllab.local.yaml`，运行前设置 `export WALLLAB_CONFIG="$PWD/walllab.local.yaml"`。机器级运行参数也可用 `WALLLAB_SETTINGS` 指定局部覆盖。相对数据路径基于仓库根目录。

## 历史实验

当前分支只跟踪主 YAML。此目录保留数据队列和迁移摘要。每次运行写入解析快照，回放使用运行目录中的快照。旧版独立 YAML 和分层引用仍可通过 `--config` 读取。没有包含在主文件里的历史专用实验需要原配置。

完整历史 YAML 存于提交 `1b0e8e2`。旧版测试可直接从本地 Git 历史读取所需测试样本，核对摘要后使用。浅克隆缺少历史时跳过依赖这些样本的测试。需要重新运行旧实验时，在没有同名本地配置的检出中执行以下命令，仅恢复工作区文件。已有本地修改时先另存，避免覆盖。

```bash
git restore --source=1b0e8e2 --worktree -- ':(glob)configs/**/*.yaml'
python -m walllab verify-migration
```

主配置外的 YAML 默认由 Git 忽略。模型权重、原始视频、实验输出和本地数据集需单独准备。
