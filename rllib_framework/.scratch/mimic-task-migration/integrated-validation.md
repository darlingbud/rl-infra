# Mimic 联合验收记录（06）

日期：2026-12-01

## 结论

- **已实现**：任务配置现在显式提供 `task.max_episode_seconds: 10.0`；增加独立验收脚本，将配置、项目轨迹/机器人资产、`ReferenceMotion`、task 下的 `MimicEpisode`、`MimicTask`、RSI 反馈、批量任务指标、RLlib `MetricsLogger` 和 TensorBoard 标量事件连接起来。
- **独立验证通过**：在本机 CUDA 张量设备上完成了合成状态的任务接口联合运行。报告中的机器人状态均标记为 `synthetic_reference_playback`，并在 RLlib 指标路径中使用 `synthetic` source；没有将回放称为真实机器人观测。
- **真实集成验证未通过/未验收**：没有项目 `MimicEnv` 或 Isaac Lab 状态/动作适配器。Isaac Lab/Isaac Sim 包可发现、CUDA 设备可见，但当前 RLlib 虚拟环境找不到 `omni` 模块，且 `ISAACLAB_PATH`、`ISAAC_SIM_PATH` 未设置。未启动仿真应用，也没有真实后端交互证据。
- **不在本票验收范围**：PPO 参数更新、收敛、检查点恢复、策略导出和四种算法/后端组合。

## 复现命令与结果

从 `rllib_framework/` 运行：

```bash
../.venv-rllib/bin/python scripts/validate_mimic_integration.py --json
../.venv-rllib/bin/python scripts/check.py
```

实际结果：

- 联合验收脚本：通过；配置缺省时长 10.0 秒，验证时短暂覆盖为 0.06 秒。
- 全量项目检查：Ruff、Black 通过；**69 passed**。
- 任务接口联合运行：4 个 transition（含终止 transition）；padding 额外添加 1 行并被排除；2 个 episode 结束。
- `tracking/total/completion`：sum `3.998929738998413` / count `4`；RLlib `MetricsLogger` 汇总后写入 TensorBoard，临时事件文件读回 1 个对应标量事件。

## 实际资产与配置

脚本从 `configs/task/mimic.yaml` 读取任务和 RSI 参数，并为 `motion.paths` 注入本项目轨迹路径（配置文件默认仍为空列表）：

- `dstudio_squat_depths/motion.npz`：327 帧、12 关节、5 刚体。
- `dstudio_ballet_steps/motion.npz`：244 帧、12 关节、5 刚体。
- 机器人模型来源 `assets/robots/go2/isaaclab/urdf/go2_description.urdf`：从 URDF 读取 12 个非固定关节和 42 个 link；NPZ 关节名集合与 URDF 一致。根刚体为 `base`，NPZ 刚体为 `base`、`FL_foot`、`FR_foot`、`RL_foot`、`RR_foot`。
- NPZ 经项目轨迹加载器校验（包含可选 SHA256 sidecar 校验），按模型名称映射后用于运行器。

## 联合行为证据

1. **失败与任务结果**：两个槽位执行任务计算。槽位 0 的合成状态仅注入基座接触力越限；`MimicTask` 产生 `base_contact`，任务终止为真，存活奖励贡献为 0，并把所有失败标记和奖励交给运行器。
2. **reset 历史隔离**：槽位 0 结束后仅重置槽位 0；其步数、奖励和动作历史清零，槽位 1 的步数、奖励及上一动作保持不变。
3. **完整时长自适应反馈**：槽位 1 完成 3/3 个可用控制步后按完整可用时长评分，最终仅截断并允许 bootstrap。得分为 `0.9997324347`；桶 86 难度从先前状态按 EMA 更新到 `1.3378263e-6`。控制频率为 50 Hz。
4. **末帧与时限重叠**：另用真实 NPZ 的一个末端有效起点验证；帧 243 是该轨迹末帧。单步后 `terminated=true`、`truncated=true`、`completed=true`、`should_bootstrap=false`，未来窗口填充为 `[243, 243, 243]`。最终机器人观测字段仅承载合成回放标记。
5. **批量日志**：对任务指标做 GPU sum/count 批量归约，终止步保留、padding 行排除；结束原因分母为 2 个已结束 episode。轨迹采样频率为两个真实轨迹各 0.5，抽样桶为 45 和 86 各 0.5。指标进入独立的 `mimic_task_metrics/synthetic/...` 命名空间，不混入 `real` 或 `predicted`。

## 张量与数据搬运

本次设备为 `cuda:0`，可用 CUDA 设备数为 1。该设备验证的是张量任务路径，不是 Isaac Lab 物理仿真。

| 边界 | Shape | dtype | device |
|---|---:|---|---|
| 参考关节位置 | `(2, 12)` | `torch.float32` | `cuda:0` |
| 参考 keybody 位置 | `(2, 4, 3)` | `torch.float32` | `cuda:0` |
| 合成机器人关节位置 | `(2, 12)` | `torch.float32` | `cuda:0` |
| 合成基座接触力 | `(2, 1, 3)` | `torch.float32` | `cuda:0` |
| 任务奖励/跟踪相似度/完成度 | `(2,)` | `torch.float32` | `cuda:0` |
| 接触失败掩码 | `(2,)` | `torch.bool` | `cuda:0` |
| 归约 sum / count | `()` / `()` | `float32` / `float64` | `cuda:0` |

NPZ 由 NumPy 在 CPU 读取；运行器把参考张量复制到选择的设备。联合脚本根据这些参考字段构造合成机器人状态，并在 GPU 上计算任务结果及批量 sum/count。日志边界把各项 sum/count 打包后统一复制到 CPU，再传给 RLlib `MetricsLogger`；TensorBoard 接收的是聚合后标量。运行器仍有 Python 控制流的设备谓词同步，本次不声称零拷贝。

## 未验收项

- 没有后端生成的机器人状态、真实动作执行、reset 执行或 Mimic EnvRunner 采集；上述 synthetic 数据只证明公开任务接口与日志管线可组合。
- `isaaclab` 与 `isaacsim` 包路径可发现，但当前验收环境中 `omni` 不可发现且 Isaac 环境路径变量未设置。由于项目没有 Mimic 后端适配，未尝试伪造/替代真实交互。
- RLlib `MetricsLogger` 到 TensorBoard 的公开指标边界通过；这不是 Mimic EnvRunner 或 PPO 实际训练结果验收。

## 验收产物

- 独立复现脚本：`scripts/validate_mimic_integration.py`
- 集成回归测试：`tests/test_mimic_integration.py`
- 联合验收配置缺省时长：`configs/task/mimic.yaml`
- synthetic source 隔离：`src/rl_infra/metrics/task_diagnostics.py`

## 审核后补强

双轴审核后，联合脚本改为汇总全部 TaskResult.diagnostics 并核对输出键；episode 时长和全部结束原因直接由实际 runner outcome 与步数构建，不再以预期常量替代。最终观测逐槽核对 source、slot、step，未结束槽位必须为 None。参考字段缓存避免重复构造搬运。再次运行专用环境 scripts/check.py，Ruff、Black 通过，69 tests passed。
