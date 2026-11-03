# G1 来源核对与入口补齐

日期：2026-11-03。对照 HoloMotion `f52dd81ae935a828b0296f5ee0f833beb7378bf0`。
本次完成 G1 MuJoCo Warp 训练入口和日志补齐，并复核已有学习循环；没有修改 Go2 在跑任务。

## 来源核对

| 环节 | HoloMotion 原实现 | rl-infra 核对结果 |
| --- | --- | --- |
| 入口 | `holomotion/scripts/training/train_supermimic.py` 调用实际训练生命周期 | 原 G1 CLI 无条件拒绝；现接入 `learning/runtime/tracking/runner.py` |
| 真实采样 | 向量环境交互，更新 real-data normalizer，写入时间×环境 Replay | 已实现；不是从参考轨迹直接当作真实转移 |
| 有效起点 | `src/algo/supermimic/learner.py::sample_valid_starts` 每批取 `2B` 候选，筛选 `f+H<=clip_end` | 已一致；新增 4096 起点测试，覆盖重复抽样、参考末端排除、重置历史填充及无可用起点报错 |
| Actor | `learner.py::policy_update` / `imagination.py`，完整逻辑 batch 一次 optimizer step | 已一致；验证完整 batch 与 microbatch 两条路径均为一次 |
| Critic | 固定本批想象状态/λ-return，5 epoch 各 4 minibatch | 已一致；拦截真实 optimizer.step 验证 20 次，不仅检查统计计数 |
| 完整片段评分 | `src/evaluation/reference_tracking/evaluation.py`，0.1×完整计划步数为分母，失败尾部不删除 | 保留 G1 分母；增加整段无失败完成率，并将评测写入 TensorBoard |

本次没有改写已对齐的 Actor/Critic 方程。G1 默认动作仍为 default pose + context offset + scaled residual。
物理动作执行裁剪，想象动作遵循原实现。两套来源配置仍为：
`supermimic_g1_holomotion`、`supermimic_g1_holomotion_30min`。

## 入口和指标

```bash
# 必须提供实际 URDF（含可用网格路径）和 G1 HDF5 manifest。
.venv-tracking/bin/python -m rl_infra.cli.train --preflight \
  experiment=supermimic_g1_holomotion \
  robot.urdf=/absolute/path/g1.urdf motion.manifest=/absolute/path/manifest.json

# 以下会启动完整来源配方，4096 环境，需要足够显存；本次没有执行这个长训练命令。
.venv-tracking/bin/python -m rl_infra.cli.train --run-name g1-holomotion \
  experiment=supermimic_g1_holomotion \
  robot.urdf=/absolute/path/g1.urdf motion.manifest=/absolute/path/manifest.json
```

`--preflight` 明确仅验证资源元数据和配置；不 import Torch/物理 SDK，不声称 GPU、HDF5
数组或训练质量已验证。实际训练才验证固定依赖版本、CUDA 和完整数组。输出目录不覆盖；
未实现的 PhysX、GUI/Rerun 请求明确报错，不自动替换后端。

G1 TensorBoard 保留 `clock/*`、`reward/real_mean_step_reward`、`optimization/*`，新增：

- `Evaluation/normalized_return`、`Evaluation/completed_clip_fraction`：周期/最终真实物理完整片段评测。
- `optimization/world_last_step_normalized_mse`：有效窗口末步归一化状态预测误差；不是回报预测准确率。
- `optimization/world_gradient_norm_before_clipping`：最近一批世界模型裁剪前梯度。
- `optimization/actor_gradient_norm_before_clipping`、`imagined_normalized_step_reward`、`imagined_survival`。

想象存活率不能当作完整片段完成率；Critic loss 目前为最近 minibatch loss。

## 实际验证

配置和 tracking 回归：190 passed、21 skipped。跳过项需要显式 GPU/数据开关；另行执行了下面的真实 GPU CLI 测试。
来源 YAML oracle 使用上述本地 HoloMotion checkout，核对两套命名配方。

本机 NVIDIA RTX 4060 Laptop GPU，MuJoCo 3.16.0 / mujoco-warp 3.16.0 / warp-lang 1.18.0。
使用公开 LAFAN1 全部 40 个 G1 片段（441,140 帧）作为真实输入；网络缩为隐藏层 16、
2 个物理环境、FP32 eager，保留 10 帧历史、10 帧未来参考、24 步想象和 Critic 5×4。
为限制验证范围，WM batch/window 和预热也显式缩小；不代表验证了默认规模或预热预算。

实际 CLI 完成：10 个真实向量步、20 个 transition、2 次世界模型优化、2 次 Actor 优化、
40 次 Critic 优化、384 个想象 transition；物理 capacity overflow 和 solver limit 均为 0。
模型权重、完整 40 片段评测、TensorBoard 标量和 TorchScript 推理（输入 `[2,10,93]`、
`[2,730]`，输出 `[2,29]`）均已检查。运行器约 6.55 秒，pytest 共 10.28 秒。

产物：`runs/tracking-g1-cli-20261103/cli-supermimic/supermimic_g1_reference/smoke/`；
日志和 JUnit：`runs/tracking-g1-cli-20261103/cli-smoke.log`、`cli-smoke.xml`。
复跑需给 `TRACKING_REAL_OUTPUT` 新目录，避免覆盖旧结果：

```bash
TRACKING_REAL_LAFAN1=1 TRACKING_REAL_OUTPUT=runs/tracking-g1-cli-new \
HOLOMOTION_SOURCE=/home/donquiheto/Zotero/supermimic/HoloMotion \
WARP_CACHE_PATH="$PWD/runs/tracking-validation-20261030/warp-cache" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-tracking/bin/python -m pytest \
  tests/tracking/test_real_lafan1.py::test_g1_cli_real_motion_history_and_source_critic_updates \
  -q -p no:cacheprovider
```

未完成项：G1 PhysX 后端、默认 4096 环境规模实测、完整来源 DR/评测协议对齐、长训练收敛和实机部署。
本次只是打通并验证训练链路，没有宣称论文复现或部署可用。

## 想象轨迹可信范围复核

后续核对 HoloMotion `src/algo/supermimic/training.py::save` 发现，其每次保存都会调用
`dynamics_diagnostics(seed+997, horizon=wm_window)`；rl-infra 已移植该函数，但此前 G1 runner
未调用。现补为 initial、周期和 final checkpoint 同步输出 `world_diagnostic_<label>.json`，
并记录 `WorldModelDiagnostics/step_<k>/*` TensorBoard 标量。仅 SuperMimic 启用，PPO 无 WM。
Replay 不足时明确输出 available=false，不用零误差代替。局部采样 Generator 不改变训练 RNG。

诊断以真实 Replay 起点和记录动作逐步展开，报告基座位置/姿态/速度、关节位置/速度物理误差，
及两种明确标注分母的归一化误差。默认仅覆盖 WM 训练窗口 8 步，不能证明 Actor 的 32 步可信；
样本可能参与过 WM 拟合，不是独立 holdout。完整片段真实评测验证策略表现，也不直接验证 WM。

两边均无模型 ensemble、不确定性门限或按模型误差动态截断想象。软终止只依赖预测高度和倾斜，
不是预测可信度。Actor 后续回报按存活概率衰减，Critic 仍等权拟合全部想象状态。
此次只补来源已有诊断输出，不改变 H、终止或 Critic 权重。
