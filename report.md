# 基于 LeRobot ACT 的 CALVIN 视觉-动作策略训练与跨环境泛化实验报告

## 摘要

本文围绕 CALVIN 数据集上的视觉-动作策略学习任务，基于 LeRobot 框架中集成的 Action Chunking Transformer（ACT）算法实现了基础策略训练、多环境混合训练以及 zero-shot 跨环境泛化测试。实验首先仅使用环境 B 数据训练一个 B-only 基础模型；随后使用环境 A/B/C 的合并数据训练 ABC 混合模型；最后在训练过程中未使用的环境 D 上进行跨环境 zero-shot 评估。本文同时报告离线动作误差指标和 sampled CALVIN simulator rollout 指标：前者包括 Action L1、Action MSE、Action RMSE、Action L2、首步动作 L1 以及动作分组 L1，后者包括 Success Rate 和平均连续完成任务数。实验结果表明，在相同训练步数和相同超参数设置下，ABC 混合训练模型在环境 D sampled zero-shot 离线动作误差上优于 B-only 模型。针对最初在线 rollout 成功率明显低于离线误差趋势的问题，本文进一步补充了 task-conditioned ACT：将 canonical task one-hot 拼接到机器人状态中，并在 simulator rollout 时使用同一任务映射。该改进使 20 条 sampled rollout 中的平均连续完成任务数从 B-only 0.05、ABC 0.00 提升到 B-taskcond 0.30、ABC-taskcond 0.35，但当前 2000 step 训练预算仍不足以获得稳定长程闭环能力。

## 1. 实验目的

本实验的目标是完成以下三项任务：

1. 使用 LeRobot 框架中的 ACT 算法，在 CALVIN 数据集环境 B 上训练基础视觉-动作策略模型。
2. 使用环境 A/B/C 的混合数据训练 ACT 策略模型，并与 B-only 基础模型保持相同网络结构和训练超参数。
3. 在未参与训练的环境 D 上进行 zero-shot 跨环境泛化测试，比较 B-only 与 ABC 混合训练模型的动作预测误差。

## 2. 数据集与预处理

### 2.1 原始数据来源

本实验使用作业提供的 Hugging Face 数据集：

```text
xiaoma26/calvin-lerobot
```

本地数据目录为：

```text
data/hf/xiaoma26/calvin-lerobot
```

原始仓库为 LeRobot v2.1 格式，包含 `splitA`、`splitB`、`splitC`、`splitD` 四个环境分割。各 split 的规模如下。

| split | 用途 | episode 数 | 原始目录大小 |
| --- | --- | ---: | ---: |
| splitA | ABC 混合训练 | 6089 | 17G |
| splitB | B-only 训练；ABC 混合训练 | 6115 | 19G |
| splitC | ABC 混合训练 | 5666 | 17G |
| splitD | zero-shot 测试 | 5124 | 15G |

### 2.2 v2.1 到 v3 格式转换

当前 LeRobot 训练代码要求 v3 数据格式，而作业数据为 v2.1 格式。因此实验中新增快速转换脚本：

```text
scripts/convert_lerobot_v21_splits_fast_to_v3.py
```

主要字段映射如下：

| 原始 v2.1 字段 | 转换后 v3 字段 | 说明 |
| --- | --- | --- |
| `image` | `observation.images.top` | 静态/顶部相机图像 |
| `wrist_image` | `observation.images.wrist` | 腕部相机图像 |
| `state` | `observation.state` | 机器人状态，维度 15 |
| `actions` | `action` | 动作，维度 7 |

转换脚本直接复用 parquet 中已有的 PNG bytes，避免逐帧图片解码和重编码。对于 ABC 合并数据集，由于不同 split 中同一任务文本的 `task_index` 可能不一致，脚本按任务文本重建统一任务表，并对 frame 级 `task_index` 重新映射。此外，为兼容 LeRobot 默认的 `dataset.use_imagenet_stats=true`，转换后的 stats 中补齐了图像键的 ImageNet 归一化统计项。

转换后的 v3 数据集规模如下。

| 数据集 | repo id | 本地目录 | episode 数 | frame 数 | 目录大小 |
| --- | --- | --- | ---: | ---: | ---: |
| B-only | `local/calvin_splitB_v3` | `data/hf/local/calvin_splitB_v3` | 6115 | 367096 | 27G |
| ABC mixed | `local/calvin_abc_full_v3` | `data/hf/local/calvin_abc_full_v3` | 17870 | 1071743 | 51G |
| D test | `local/calvin_d_full_v3` | `data/hf/local/calvin_d_full_v3` | 5124 | 308918 | 14G |

## 3. 模型与训练设置

### 3.1 模型结构

本实验使用 LeRobot 内置 ACT policy。ACT 将视觉观测和机器人状态编码后，通过 Transformer 预测未来一段动作 chunk。本实验启用两路视觉输入：顶部相机和腕部相机，并使用机器人状态作为额外输入。

| 项目 | 设置 |
| --- | --- |
| Policy | ACT |
| Vision backbone | ResNet-18 |
| Backbone 预训练权重 | ImageNet-1K |
| Transformer hidden dimension | 512 |
| Transformer heads | 8 |
| Encoder layers | 4 |
| Decoder layers | 1 |
| VAE latent dimension | 32 |
| Observation steps | 1 |
| Chunk size | 32 |
| Action steps | 32 |
| 输入图像 | `observation.images.top`，`observation.images.wrist` |
| 状态输入 | `observation.state`，15 维 |
| 动作输出 | `action`，7 维 |

### 3.2 超参数搜索与训练设置

为避免直接采用默认超参数，本实验先在环境 B 上构造小规模训练/验证划分进行超参数搜索。具体做法是从 `local/calvin_splitB_v3` 中取前 500 个 episodes 作为 B-train 子集，随后 100 个 episodes 作为 B-val 子集；训练数据和验证数据均来自环境 B，因此不会使用环境 D 参与调参，避免破坏 zero-shot 评估的独立性。搜索指标为 B-val sampled Action L1。

搜索空间如下：

| 超参数 | 搜索范围 |
| --- | --- |
| Batch size | `{2, 4, 8}` |
| Learning rate | `{3e-6, 1e-5, 3e-5}` |
| Checkpoint step | `{1000, 2000}` |

超参数搜索结果显示，`batch_size=8`、`learning_rate=3e-5`、`step=2000` 在 B-val 上取得最低 Action L1，数值为 0.462968。完整搜索结果保存在 `outputs/report/hpo_b_val/hpo_summary.md`。搜索曲线如下：

![HPO 训练 Loss 曲线](outputs/report/hpo_b_val/hpo_train_loss.png)

![HPO 验证 Action L1 曲线](outputs/report/hpo_b_val/hpo_val_action_l1.png)

在确定 `batch_size=8`、`learning_rate=3e-5` 后，进一步训练到 10000 step 并比较 2000、5000、10000 step checkpoint。结果显示，训练 loss 虽然继续下降，但 B-val Action L1 从 2000 step 的 0.463292 上升到 5000 step 的 0.468734 和 10000 step 的 0.497399，说明更长训练在该小验证集上出现过拟合。因此主实验采用 2000 step，而不是继续增加训练步数。

B-only 与 ABC 混合训练最终使用完全相同的训练设置，以保证对比公平。

| 超参数 | 取值 |
| --- | ---: |
| Batch size | 8 |
| Training steps | 2000 |
| Optimizer | AdamW |
| Learning rate | 3e-5 |
| Backbone learning rate | 3e-5 |
| Weight decay | 1e-4 |
| Save frequency | 1000 steps |
| Log frequency | 100 steps |
| Loss function | ACT reconstruction loss + KL regularization |
| KL weight | 10.0 |
| Device | CUDA |
| Data workers | 4 |
| Image normalization | ImageNet mean/std |
| State/action normalization | mean/std |

从 epoch 角度看，由于数据集较大且训练仅进行 2000 step，训练覆盖的数据比例仍较小。B-only 训练约为 0.04 epoch，ABC 混合训练约为 0.01 epoch。因此本实验定位为资源约束下的可复现实验流程与对比验证，而非最终大规模收敛性能实验。

## 4. 评价指标

CALVIN 官方评测通常关注在线 rollout 表现，包括单任务成功率、连续长序列任务中的平均完成任务数等。这类指标需要在 CALVIN simulator 中执行策略并根据环境状态判断任务是否完成。本文在独立 `calvin_eval` 环境中安装了官方 CALVIN simulator，并额外实现了 LeRobot ACT 到 CALVIN 环境接口的 adapter。由于完整官方评测默认包含 1000 条长程序列，计算开销较大，本文补充报告 20 条官方序列的 sampled simulator rollout 结果，同时仍以离线动作误差作为主对比指标。

本文采用离线动作预测误差作为主要评价指标。给定模型预测的动作序列 `\hat{a}` 与数据集中专家动作 `a`，Action L1 定义为：

```text
Action L1 = mean(|a - \hat{a}|)
```

该指标越低表示模型预测动作与专家动作越接近。除 Action L1 外，本文还报告以下关键指标：

| 指标 | 含义 | 作用 |
| --- | --- | --- |
| Action MSE | 动作预测平方误差均值 | 对较大动作偏差更敏感 |
| Action RMSE | MSE 的平方根 | 与动作量纲一致，便于解释误差幅度 |
| Action L2 | 每个 action chunk 的欧氏距离均值 | 衡量整体动作向量偏差 |
| First-step Action L1 | chunk 第一步动作的 L1 误差 | 更接近实际闭环执行时的即时控制误差 |
| Translation L1 | 动作前 3 维平移分量 L1 | 反映末端位置控制误差 |
| Rotation L1 | 动作第 4-6 维旋转分量 L1 | 反映末端姿态控制误差 |
| Gripper L1 | 夹爪动作维度 L1 | 反映抓取/释放控制误差 |
| Per-dimension Action L1 | 每个动作维度的 L1 | 用于诊断误差集中在哪些控制维度 |

这些指标均为离线 imitation-learning 代理指标，可用于比较两种策略在动作预测层面的收敛情况。它们不能完全替代 CALVIN simulator 中的任务 Success Rate 和连续任务平均完成数，但能提供比单一 Action L1 更完整的策略误差分析。

zero-shot 测试使用训练中未出现的环境 D。由于 D full 全量评估包含 308918 frames，完整评估每个 checkpoint 时间较长，本文固定使用 D full 数据集前 100 个 dataloader batch 进行验证曲线绘制：

```text
eval dataset: local/calvin_d_full_v3
eval subset: first 100 batches
batch size: 128
evaluated frames per checkpoint: 12800
```

报告中的 zero-shot 数值均基于该固定 sampled D 子集，未写作 D full 全量结果。离线动作误差只在有效 action chunk 上归一化，不把 padding 动作计入分母。

为进一步提高评估子集的代表性，实验后补充构造了一个覆盖整个 D split episode 范围的均匀抽样子集：

```text
dataset: local/calvin_d_uniform200_v3
source:  local/calvin_d_full_v3
episodes: 200
frames:   12199
sampling: 从 5124 个 D episodes 中按 episode_index 等间隔抽取，覆盖 episode 0 到 5123
path: data/hf/local/calvin_d_uniform200_v3
```

该子集已完成 LeRobot v3 格式检查，可用于后续替代“前 100 batches”的验证口径。当前报告仍保留已经完成并导出图表的 `first 100 batches` 结果；因此结论表述限定为 sampled zero-shot 结果，而不声称是 D full 全量结果。

## 5. 实验结果

### 5.1 训练损失

B-only 与 ABC 模型均使用 HPO 选出的超参数完成 2000 step 训练，并在 1000 与 2000 step 保存 checkpoint。训练过程 loss 如下表所示。

| 模型 | Step 100 Loss | Step 1000 Loss | Step 2000 Loss |
| --- | ---: | ---: | ---: |
| B-only | 6.762 | 1.372 | 0.708 |
| ABC mixed | 6.757 | 1.404 | 0.733 |

两组训练在初期均快速下降，说明 ACT 模型能够正常拟合 CALVIN 视觉-动作数据。ABC 模型训练数据更大，因此相同 2000 step 对整体数据的覆盖比例更低，但最终 loss 与 B-only 基本接近。

SwanLab 导出的训练 loss 曲线如下：

![训练 Loss 曲线](outputs/report/task2_hpo_best_abc_vs_b_zero_shot_d_full_100b_swanlab/task2_train_loss_curve.png)

### 5.2 Zero-shot D 环境离线动作误差

在环境 D 的 sampled zero-shot 评估结果如下。

| 模型 | Step | Action L1 | Action MSE | Action RMSE | Action L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B-only | 1000 | 0.653862 | 0.861857 | 0.928363 | 2.275625 |
| B-only | 2000 | 0.631955 | 0.833847 | 0.913152 | 2.213894 |
| ABC mixed | 1000 | 0.637201 | 0.831644 | 0.911945 | 2.219154 |
| ABC mixed | 2000 | 0.620394 | 0.802828 | 0.896006 | 2.173506 |

从 1000 step 到 2000 step，B-only 与 ABC 模型在环境 D 上的 Action L1、MSE、RMSE 和 L2 均有所下降，说明在主训练预算内继续训练能够改善动作预测质量。在 2000 step 时，ABC mixed 模型的 Action L1 为 0.620394，低于 B-only 模型的 0.631955；Action MSE 也由 B-only 的 0.833847 降至 ABC mixed 的 0.802828，表明多环境训练在该 sampled D zero-shot 设置下带来了更明显的泛化收益。

进一步按动作类型分解 2000 step checkpoint 的误差：

| 模型 | 首步动作 L1 | 平移 L1 | 旋转 L1 | 夹爪 L1 |
| --- | ---: | ---: | ---: | ---: |
| B-only | 0.621829 | 0.690503 | 0.598870 | 0.555566 |
| ABC mixed | 0.621331 | 0.668203 | 0.610460 | 0.506769 |

ABC mixed 在平移和夹爪动作上的误差更低，旋转分量略高于 B-only。考虑到 CALVIN 操作任务中夹爪开合和平移控制对抓取和放置行为较关键，该结果说明多环境训练主要改善了位置控制和夹爪控制的跨环境泛化。

SwanLab 导出的验证指标曲线如下。该图同时包含 Action L1、Action MSE、Action RMSE 与 Action L2，反映两种策略从 1000 step 到 2000 step 的 zero-shot 收敛趋势。

![验证集 Action L1 曲线](outputs/report/offline_metrics_hpo_best_d_full_100b/offline_metric_curves.png)

2k checkpoint 的动作分组误差和逐维动作误差如下：

![动作分组误差](outputs/report/offline_metrics_hpo_best_d_full_100b/offline_action_group_l1_2k.png)

![逐维动作误差](outputs/report/offline_metrics_hpo_best_d_full_100b/offline_per_dim_action_l1_2k.png)

为减弱 `first 100 batches` 评估口径可能带来的 episode 顺序偏差，本文进一步在 `local/calvin_d_uniform200_v3` 上补充离线评估。该子集从 D full 的 5124 个 episodes 中等间隔抽取 200 个 episodes，共 12199 frames；task-conditioned 模型使用对应的 `local/calvin_d_uniform200_taskcond_v3`，其状态维度为 49。结果如下：

| 模型 | Step | 条件 | Frames | Action L1 | Action MSE | Action RMSE | Action L2 | First-step L1 | Translation L1 | Rotation L1 | Gripper L1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-only | 2000 | base | 12199 | 0.602527 | 0.784326 | 0.885622 | 2.110764 | 0.592307 | 0.626535 | 0.617824 | 0.484615 |
| ABC mixed | 2000 | base | 12199 | 0.589284 | 0.762826 | 0.873399 | 2.081683 | 0.591987 | 0.607956 | 0.623965 | 0.429227 |
| B-taskcond | 2000 | taskcond | 12199 | 0.555753 | 0.649943 | 0.806190 | 1.903042 | 0.587912 | 0.585455 | 0.570108 | 0.423585 |
| ABC-taskcond | 2000 | taskcond | 12199 | 0.528587 | 0.606406 | 0.778721 | 1.811251 | 0.560404 | 0.534447 | 0.568039 | 0.392650 |
| ABC-taskcond | 7000 | taskcond | 12199 | 0.487280 | 0.543250 | 0.737055 | 1.704860 | 0.491843 | 0.491190 | 0.546087 | 0.299130 |

uniform200 结果与前述 sampled D 结果趋势一致：ABC mixed 仍优于 B-only，task-conditioned 输入进一步降低离线动作误差，ABC-taskcond 7k 在 Action L1 和 gripper L1 上均取得最低误差。尤其是 gripper L1 从 B-only 的 0.484615、ABC mixed 的 0.429227 降至 ABC-taskcond 7k 的 0.299130，为 simulator rollout 中 task-conditioned 模型更容易完成抽屉、滑块和部分放置任务提供了离线证据。

![D uniform200 Action L1](outputs/report/offline_metrics_d_uniform200_taskcond/uniform200_action_l1_bar.png)

![D uniform200 动作分组 L1](outputs/report/offline_metrics_d_uniform200_taskcond/uniform200_action_group_l1_bar.png)

![D uniform200 逐维 Action L1](outputs/report/offline_metrics_d_uniform200_taskcond/uniform200_per_dim_action_l1.png)

### 5.3 Zero-shot D 环境 CALVIN simulator rollout

为补充官方在线指标，本文使用 CALVIN simulator 在环境 D 中进行 sampled long-horizon rollout。评估采用官方 `new_playtable_tasks.yaml` task oracle 和官方 5-step 任务序列生成逻辑，策略接口由 `scripts/eval_calvin_rollout_act.py` 将 CALVIN 环境观测转换为 LeRobot ACT 输入键，并将 ACT 输出动作转换回 CALVIN 相对动作空间。由于完整官方评测为 1000 条序列，本文先运行 20 条 sampled 序列，每个子任务最多 360 step。

| 模型 | 序列数 | 每任务最大步数 | 平均连续完成任务数 | 1/5 Success Rate | 2/5 Success Rate | 3/5 Success Rate | 4/5 Success Rate | 5/5 Success Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-only | 20 | 360 | 0.0500 | 0.0500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ABC mixed | 20 | 360 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| B-taskcond | 20 | 360 | 0.3000 | 0.3000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ABC-taskcond | 20 | 360 | 0.3500 | 0.3000 | 0.0500 | 0.0000 | 0.0000 | 0.0000 |
| ABC-taskcond-7k | 20 | 360 | 0.7500 | 0.5500 | 0.1500 | 0.0500 | 0.0000 | 0.0000 |
| ABC-taskcond-7k | 100 | 360 | 0.5100 | 0.3600 | 0.1200 | 0.0300 | 0.0000 | 0.0000 |
| ABC-taskcond-10k | 20 | 360 | 0.5500 | 0.4500 | 0.0500 | 0.0500 | 0.0000 | 0.0000 |

![CALVIN rollout 成功率](outputs/report/calvin_rollout_20seq_ep360/calvin_rollout_summary.png)

补充实验发现，最初的 ACT checkpoint 只包含两路图像和 15 维机器人状态，不包含语言任务或目标条件；因此 rollout 中的子任务文本虽然传入 adapter，但没有进入策略网络。为修复该评估不匹配问题，本文构造了 task-conditioned 版本数据集，将 34 维 canonical task one-hot 拼接到 `observation.state`，使状态维度从 15 增加到 49，并在 simulator rollout 中按当前子任务填充同一 one-hot。task-conditioned 结果保存在 `outputs/report/calvin_rollout_taskcond_20seq_ep360/`，对应图如下：

![Task-conditioned CALVIN rollout 成功率](outputs/report/calvin_rollout_taskcond_20seq_ep360/calvin_rollout_summary.png)

该结果说明，显式加入任务条件后，在线 sampled rollout 明显优于无任务条件版本：B-only 的平均连续完成任务数从 0.05 提升到 0.30，ABC mixed 从 0.00 提升到 0.35，并且 ABC-taskcond 在 20 条 sampled 序列中出现了 1 条完成前 2 个子任务的链。进一步对 ABC-taskcond 续训 checkpoint 做 sampled rollout sweep 后，7k checkpoint 在 20 条序列上取得最佳结果：平均连续完成任务数 0.75，1/5 Success Rate 0.55，2/5 Success Rate 0.15。为降低 20 条小样本偶然性，本文又对该 7k checkpoint 运行 100 条 sampled rollout，得到平均连续完成任务数 0.51、1/5 Success Rate 0.36、2/5 Success Rate 0.12、3/5 Success Rate 0.03。100 条结果更保守，说明 20 条 sweep 可用于快速选择 checkpoint，但最终 online 指标应以更大 sampled rollout 为准。

## 6. 分析与讨论

首先，B-only 模型只在环境 B 上训练，而测试环境 D 在视觉背景和场景配置上与训练环境存在差异，因此 D 上的离线动作误差可以反映一定程度的跨环境泛化能力。实验结果显示，B-only 模型从 1000 step 到 2000 step 的 Action L1 由 0.653862 降低至 0.631955，Action MSE 由 0.861857 降低至 0.833847，说明即使仅使用单环境训练，模型也能学习到部分可迁移的动作规律。

其次，ABC mixed 模型使用 A/B/C 三个环境进行联合训练，训练数据覆盖的视觉状态和场景分布更广。其在 1000 step 和 2000 step 均优于对应的 B-only checkpoint，说明多环境数据对 D 环境具有正迁移作用。2000 step 时二者 Action L1 差值为 0.011561，相对 B-only 约降低 1.83%；Action MSE 差值为 0.031020，相对降低约 3.72%。不过，20 条 sampled simulator rollout 显示无任务条件模型的闭环任务成功率很低，说明离线动作误差改善不必然转化为短训练预算下的在线任务成功率。task-conditioned 版本缓解了这一问题，ABC-taskcond 2k 的平均连续完成任务数达到 0.35，略高于 B-taskcond 的 0.30；checkpoint sweep 中 7k 进一步达到 0.75，与 ABC 离线误差更低、多环境数据更有利于泛化的趋势更一致。

uniform200 离线评估进一步修正了原先 `first 100 batches` sampled 口径的局限。该更均匀的 D 子集上，B-only 2k、ABC mixed 2k、B-taskcond 2k、ABC-taskcond 2k、ABC-taskcond 7k 的 Action L1 分别为 0.602527、0.589284、0.555753、0.528587、0.487280；gripper L1 分别为 0.484615、0.429227、0.423585、0.392650、0.299130。这说明 task-conditioned 改进不只是提高 online rollout，也在更均匀的 zero-shot D 离线口径下稳定降低动作误差，尤其显著降低夹爪维误差。

最后，训练 loss、离线 zero-shot Action L1 与在线 Success Rate 并不完全等价。ABC-taskcond checkpoint sweep 显示，5k、7k、9k、10k 的平均连续完成任务数分别为 0.65、0.75、0.65、0.55；7k 优于训练 loss 更低的 10k。gripper ablation 也显示，10k checkpoint 上 invert gripper 可将 avg_seq_len 从 0.55 提升到 0.70，但同样的 invert 在 7k 上降至 0.40，说明夹爪问题与 checkpoint 状态耦合，不能直接采用固定后处理替代训练改进。7k 的 100 条 sampled rollout 最终平均连续完成任务数为 0.51，低于 20 条结果但仍显著高于无任务条件模型和 2k task-conditioned baseline；后续应针对夹爪维度做 loss reweighting 或数据平衡。

补充 7k diagnostic 显示，当前 best checkpoint 的 postprocessed gripper 维度仍明显偏正：均值为 1.071，positive rate 为 1.0，且 `frac_abs_gt_1` 为 1.0。围绕该现象进一步做 gripper threshold sweep，结果显示阈值 0.5 和 1.0 与原始 policy 完全一致，avg_seq_len 均为 0.75；阈值 1.05 和 1.08 降至 0.70，阈值 1.10 降至 0.65。因此，简单提高 gripper 二值化阈值没有改善 7k online rollout，下一步应进入训练层面的 gripper/action loss reweighting 或任务/动作分布平衡，而不是继续做固定后处理。

## 7. 可视化与实验记录

本实验使用 SwanLab offline 模式记录并导出了训练和验证曲线。相关文件如下：

| 类型 | 文件路径 |
| --- | --- |
| HPO SwanLab offline log | `outputs/report/hpo_b_val/swanlab/run-20260607_074314-02umxsxlaa8d0k35mgvvz` |
| 主实验 SwanLab offline log | `outputs/report/task2_hpo_best_abc_vs_b_zero_shot_d_full_100b_swanlab/swanlab/run-20260607_083028-u3kitr7bwrolo32ihvyx7` |
| 多指标评估 SwanLab offline log | `outputs/report/offline_metrics_hpo_best_d_full_100b/swanlab/run-20260607_091118-qv46vhpsbx9hw5rqcrbbs` |
| HPO 训练 loss 曲线 PNG | `outputs/report/hpo_b_val/hpo_train_loss.png` |
| HPO 验证 Action L1 曲线 PNG | `outputs/report/hpo_b_val/hpo_val_action_l1.png` |
| 主实验训练 loss 曲线 PNG | `outputs/report/task2_hpo_best_abc_vs_b_zero_shot_d_full_100b_swanlab/task2_train_loss_curve.png` |
| 主实验验证 Action L1 曲线 PNG | `outputs/report/task2_hpo_best_abc_vs_b_zero_shot_d_full_100b_swanlab/task2_validation_action_l1_curve.png` |
| 多指标 zero-shot 结果表 CSV | `outputs/report/offline_metrics_hpo_best_d_full_100b/offline_metrics.csv` |
| 多指标 zero-shot 结果表 Markdown | `outputs/report/offline_metrics_hpo_best_d_full_100b/offline_metrics.md` |
| 多指标 zero-shot 曲线 PNG | `outputs/report/offline_metrics_hpo_best_d_full_100b/offline_metric_curves.png` |
| 动作分组 L1 对比 PNG | `outputs/report/offline_metrics_hpo_best_d_full_100b/offline_action_group_l1_2k.png` |
| 逐维 Action L1 对比 PNG | `outputs/report/offline_metrics_hpo_best_d_full_100b/offline_per_dim_action_l1_2k.png` |
| CALVIN rollout 结果表 CSV | `outputs/report/calvin_rollout_20seq_ep360/calvin_rollout_summary.csv` |
| CALVIN rollout 结果表 Markdown | `outputs/report/calvin_rollout_20seq_ep360/calvin_rollout_summary.md` |
| CALVIN rollout 对比图 PNG | `outputs/report/calvin_rollout_20seq_ep360/calvin_rollout_summary.png` |
| Task-conditioned CALVIN rollout 结果表 CSV | `outputs/report/calvin_rollout_taskcond_20seq_ep360/calvin_rollout_summary.csv` |
| Task-conditioned CALVIN rollout 结果表 Markdown | `outputs/report/calvin_rollout_taskcond_20seq_ep360/calvin_rollout_summary.md` |
| Task-conditioned CALVIN rollout 对比图 PNG | `outputs/report/calvin_rollout_taskcond_20seq_ep360/calvin_rollout_summary.png` |
| ABC-taskcond 2k vs 10k rollout 结果表 CSV | `outputs/report/calvin_rollout_abc_taskcond_2k_vs_10k_20seq_ep360/calvin_rollout_summary.csv` |
| ABC-taskcond 2k vs 10k rollout 结果表 Markdown | `outputs/report/calvin_rollout_abc_taskcond_2k_vs_10k_20seq_ep360/calvin_rollout_summary.md` |
| ABC-taskcond 2k vs 10k rollout 对比图 PNG | `outputs/report/calvin_rollout_abc_taskcond_2k_vs_10k_20seq_ep360/calvin_rollout_summary.png` |
| ABC-taskcond checkpoint sweep CSV | `outputs/report/calvin_rollout_abc_taskcond_checkpoint_sweep_20seq_ep360/calvin_rollout_summary.csv` |
| ABC-taskcond checkpoint sweep Markdown | `outputs/report/calvin_rollout_abc_taskcond_checkpoint_sweep_20seq_ep360/calvin_rollout_summary.md` |
| ABC-taskcond checkpoint sweep PNG | `outputs/report/calvin_rollout_abc_taskcond_checkpoint_sweep_20seq_ep360/calvin_rollout_summary.png` |
| ABC-taskcond gripper ablation CSV | `outputs/report/calvin_rollout_abc_taskcond_10k_gripper_ablation_20seq_ep360/calvin_rollout_summary.csv` |
| ABC-taskcond gripper ablation Markdown | `outputs/report/calvin_rollout_abc_taskcond_10k_gripper_ablation_20seq_ep360/calvin_rollout_summary.md` |
| ABC-taskcond gripper ablation PNG | `outputs/report/calvin_rollout_abc_taskcond_10k_gripper_ablation_20seq_ep360/calvin_rollout_summary.png` |
| ABC-taskcond 7k 20 vs 100 seq CSV | `outputs/report/calvin_rollout_abc_taskcond_7k_20_vs_100seq_ep360/calvin_rollout_summary.csv` |
| ABC-taskcond 7k 20 vs 100 seq Markdown | `outputs/report/calvin_rollout_abc_taskcond_7k_20_vs_100seq_ep360/calvin_rollout_summary.md` |
| ABC-taskcond 7k 20 vs 100 seq PNG | `outputs/report/calvin_rollout_abc_taskcond_7k_20_vs_100seq_ep360/calvin_rollout_summary.png` |
| ABC-taskcond 7k gripper threshold sweep CSV | `outputs/report/calvin_rollout_abc_taskcond_7k_gripper_threshold_sweep_20seq_ep360/calvin_rollout_summary.csv` |
| ABC-taskcond 7k gripper threshold sweep Markdown | `outputs/report/calvin_rollout_abc_taskcond_7k_gripper_threshold_sweep_20seq_ep360/calvin_rollout_summary.md` |
| ABC-taskcond 7k gripper threshold sweep PNG | `outputs/report/calvin_rollout_abc_taskcond_7k_gripper_threshold_sweep_20seq_ep360/calvin_rollout_summary.png` |
| D uniform200 离线指标 CSV | `outputs/report/offline_metrics_d_uniform200_taskcond/offline_metrics_uniform200.csv` |
| D uniform200 离线指标 Markdown | `outputs/report/offline_metrics_d_uniform200_taskcond/offline_metrics_uniform200.md` |
| D uniform200 逐维指标 Markdown | `outputs/report/offline_metrics_d_uniform200_taskcond/offline_per_dim_action_l1_uniform200.md` |
| D uniform200 Action L1 PNG | `outputs/report/offline_metrics_d_uniform200_taskcond/uniform200_action_l1_bar.png` |
| D uniform200 动作分组 L1 PNG | `outputs/report/offline_metrics_d_uniform200_taskcond/uniform200_action_group_l1_bar.png` |
| D uniform200 逐维 Action L1 PNG | `outputs/report/offline_metrics_d_uniform200_taskcond/uniform200_per_dim_action_l1.png` |

如需同步 SwanLab 远端，可运行：

```bash
swanlab sync outputs/report/task2_hpo_best_abc_vs_b_zero_shot_d_full_100b_swanlab/swanlab/run-20260607_083028-u3kitr7bwrolo32ihvyx7
swanlab sync outputs/report/offline_metrics_hpo_best_d_full_100b/swanlab/run-20260607_091118-qv46vhpsbx9hw5rqcrbbs
```

## 8. 局限性

本实验仍存在以下局限：

1. Zero-shot 离线评估仍不是完整 308918 frames 的 D full 全量评估。本文已用 `local/calvin_d_uniform200_v3` 补充更均匀的 200-episode 子集评估，缓解了“first 100 batches”口径的顺序偏差；但受服务器内存与 LeRobot parquet/PNG 解码开销限制，完整 D full 多指标评估仍未运行。
2. CALVIN simulator rollout 主要采用 20 条 sampled 官方序列进行快速 checkpoint 选择，并对当前 best 7k checkpoint 补充了 100 条 sampled 序列。100 条结果比 20 条更稳定，但仍不能完全替代官方 1000 条 leaderboard 规模评测。
3. 超参数搜索在 B 环境小划分上完成，搜索规模有限，未覆盖更大的 batch size、更复杂的学习率调度或不同 ACT 网络结构。
4. 主实验训练步数为 2000 step。虽然 B-val step 搜索显示 5000/10000 step 在小验证集上出现过拟合，但该结论不能完全替代 simulator rollout。ABC-taskcond checkpoint sweep 显示 7k online 表现最好，说明最终模型选择应以 simulator rollout 为准。
5. 当前在线 rollout 结果与离线 Action L1 结果并不完全一致：ABC mixed 的离线 sampled 动作误差更低，但无任务条件 ACT 在 20 条 sampled simulator rollout 中未取得任务成功。补充 adapter 诊断显示，CALVIN simulator 的相对动作维度和夹爪符号与当前 adapter 基本一致；主要问题是原 ACT checkpoint 的输入特征只有两路图像和 15 维机器人状态，不包含语言任务或目标条件。task-conditioned state augmentation 已将该问题部分修复，但 7k 与 10k diagnostic 中 ABC-taskcond 仍有夹爪偏开偏置，gripper positive rate 均为 1.0；gripper ablation 说明该问题确实影响 online rollout，但固定 invert 或 threshold 调整并不适用于所有 checkpoint。

## 9. 结论

本文完成了基于 LeRobot ACT 的 CALVIN 环境 B 基础策略训练、ABC 多环境混合训练以及 D 环境 zero-shot 跨环境测试。通过 B-train/B-val 超参数搜索，最终选择 `batch_size=8`、`learning_rate=3e-5`、`training steps=2000` 作为主实验设置。实验结果显示，ABC mixed 模型在 D sampled zero-shot Action L1 上取得 0.620394，优于 B-only 模型的 0.631955；在更均匀的 D uniform200 子集上，B-only 2k、ABC mixed 2k、B-taskcond 2k、ABC-taskcond 2k、ABC-taskcond 7k 的 Action L1 分别为 0.602527、0.589284、0.555753、0.528587、0.487280。针对无任务条件 ACT 在线 rollout 表现偏低的问题，本文进一步构造了 task-conditioned 数据集和 rollout adapter，将 canonical task one-hot 拼接到状态输入中。20 条 sampled CALVIN-D rollout 中，B-taskcond 的平均连续完成任务数达到 0.30，ABC-taskcond 2k 达到 0.35；ABC-taskcond checkpoint sweep 中 7k 在 20 条序列上达到 0.75。进一步扩大到 100 条 sampled rollout 后，7k checkpoint 的平均连续完成任务数为 0.51，1/5 Success Rate 为 0.36，2/5 Success Rate 为 0.12，3/5 Success Rate 为 0.03。该结果说明多环境训练的离线优势在加入任务条件后开始更稳定地反映到在线 rollout 中，同时模型选择必须结合 simulator rollout，而不能只看训练 loss。训练 loss 曲线、HPO 曲线、验证多指标曲线、动作分组误差图、task-conditioned 数据转换记录、checkpoint sweep、uniform200 离线评估和 sampled simulator rollout 图均已导出，可作为最终报告材料。

## 附录：关键命令与产物

ABC 训练命令：

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n lerobot_act python scripts/train_act.py \
  --dataset-repo-id local/calvin_abc_full_v3 \
  --dataset-root data/hf/local/calvin_abc_full_v3 \
  --output-dir outputs/train/act_calvin_abc_full_hpo_best_2k \
  --job-name act_calvin_abc_full_hpo_best_2k \
  --steps 2000 \
  --batch-size 8 \
  --num-workers 4 \
  --save-freq 1000 \
  --log-freq 100 \
  --lr 3e-5
```

主要 checkpoint：

```text
outputs/train/act_calvin_splitB_hpo_best_2k/checkpoints/002000/pretrained_model
outputs/train/act_calvin_abc_full_hpo_best_2k/checkpoints/002000/pretrained_model
```

主要结果文件：

```text
outputs/train/act_calvin_splitB_hpo_best_2k/train_metrics.csv
outputs/train/act_calvin_abc_full_hpo_best_2k/train_metrics.csv
outputs/eval/act_calvin_splitB_hpo_best_002000_on_d_full_100b_b128.json
outputs/eval/act_calvin_abc_full_hpo_best_002000_on_d_full_100b_b128.json
```
