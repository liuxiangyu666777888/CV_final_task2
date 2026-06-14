# 题目二实现方案：基于 LeRobot 的 ACT 策略跨环境泛化挑战

## 目标

只实现题目二。实验分为两个训练设置，并在未见环境 D 上 zero-shot 对比：

- `ACT-B`: 只使用 CALVIN 环境 B 的训练数据。
- `ACT-ABC`: 混合使用 CALVIN 环境 A、B、C 的训练数据。
- 测试：两个模型都不在 D 上微调，直接在环境 D 的验证/测试数据上计算动作误差。

## 数据处理

CALVIN 原始数据通常是逐帧 `.npz` 文件，并通过 `lang_annotations/auto_lang_ann.npy` 给出任务窗口。转换脚本会：

1. 读取每个环境 split 下的 `episode_*.npz`。
2. 读取语言标注里的 `[start, end]` 区间，把每个区间视为一个 imitation episode。
3. 每帧写入 LeRobotDataset：
   - `observation.images.static`: `rgb_static`
   - `observation.images.gripper`: `rgb_gripper`
   - `observation.state`: `robot_obs`
   - `action`: `rel_actions`
   - `task`: 语言任务文本
4. 分别生成：
   - `local/calvin_b`
   - `local/calvin_abc`
   - `local/calvin_d_val`

## ACT 训练配置

两个模型完全使用同一网络和超参，只改变训练数据：

| Item | Value |
| --- | --- |
| Policy | ACT |
| Cameras | static + gripper |
| State | robot_obs |
| Action | rel_actions |
| Optimizer | AdamW, LeRobot ACT preset |
| Learning rate | `1e-5` |
| Weight decay | `1e-4` |
| Batch size | `64` |
| Training steps | `100000` |
| Chunk size | `32` |
| Action steps | `32` |
| FPS | `30` |
| Logging | WandB |

如果服务器显存不足，优先把 `--batch-size` 从 `64` 降到 `32` 或 `16`，保持其它超参不变，保证两组实验公平。

## Zero-Shot 评测

离线评测脚本加载训练好的 ACT checkpoint，并在 D 的 LeRobotDataset 上计算 policy forward 返回的 `Action L1 Loss`。

这样做符合题面“成功率或动作误差”的要求，并且不依赖本地或服务器是否能完整启动 CALVIN 仿真环境。若服务器可以启动 CALVIN simulator，可以在此基础上额外补充 Success Rate，但核心对比表建议仍保留 D 上的 Action L1。

## 预期分析角度

报告重点不是只给数值，而是解释 ACT 的 action chunking 在视觉分布偏移下的表现：

- B-only 模型只见过单一背景和物体外观，视觉编码器容易过拟合环境 B 的纹理、光照和相机统计。
- ABC mixed 模型见过更多背景/纹理/布局变化，视觉特征更接近环境不变表示。
- ACT 一次预测动作块，若第一帧视觉特征偏移导致 latent 误差，后续 chunk 内多个动作会被连带影响；因此 D 上动作 L1 能反映 chunking 对 visual distribution shift 的鲁棒性。
- 若 ABC 的训练 loss 略慢收敛但 D 上误差更低，应解释为训练分布更宽带来的泛化收益，而不是训练不足。

## 服务器运行顺序

1. 按 `README.md` 创建环境并安装 LeRobot。
2. 修改 `CALVIN_ROOT` 或直接使用 README 中的显式路径。
3. 运行数据转换。
4. 分别训练 `act_calvin_b` 和 `act_calvin_abc`。
5. 在 `calvin_d_val` 上运行 `eval_action_l1.py`。
6. 运行 `analyze_results.py` 导出 CSV、Markdown 表和柱状图。
7. 把 WandB/SwanLab 曲线、D 上 Action L1 表和分析写入 PDF。

