# 01: 真实仿真中的监督里程计

**What to build:** 配置启用后，在现有 SuperMimic 参考跟踪训练采样中，以本体观测历史和上一动作预测二维水平速度，使用 yaw 真值转换并积分为动作相对位移。仅用真实仿真状态监督速度和累计位移，记录估计误差；本票策略仍使用真值位置误差。

**Blocked by:** None (can start immediately)。

**Status:** resolved

- [x] 通过现有训练入口显式启用该能力；关闭时保留原训练行为，不支持的学习路线或后端组合在启动前明确拒绝。
- [x] 固定历史窗口与 MLP、学习率、监督权重、反传长度均可配置，兼容默认值及其依据记录在实验配置中；沿用现有动作数据和策略初始化方式。
- [x] 估计器输入不包含参考轨迹、特权位置或依赖估计器的跟踪误差；标签仅来自真实仿真状态。
- [x] 速度输出位于当前机器人水平朝向系，使用真实 yaw 转换；速度区间、姿态、上一动作、积分步长与监督位置时间对齐。
- [x] 动作起点重置对应环境历史与积分；异步环境重置不影响其他环境，跨训练片段保留累计积分数值且不以真值校正。
- [x] 速度与累计位移损失分别记录并加权训练，有限序列边界截断梯度；真实仿真短采样可完成估计器参数更新。
- [x] 以已知直线与转向轨迹、异步重置和片段切分验证坐标、时间对齐、累计位移与监督行为，优先通过现有任务及训练边界测试。

## Comments

- Verification: `PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_supervised_odometry.py tests/tracking/test_factory.py tests/tracking/test_resume.py tests/tracking/test_composable_entry.py` — 36 passed.
- Full suite after Go2 route integration and reset fix: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q` — 452 passed, 10 skipped, 11 subtests passed.
- Isolated validation setup: `/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m venv --system-site-packages /tmp/opencode/learned-odometry-validation-overlay`, then `/tmp/opencode/learned-odometry-validation-overlay/bin/python -m pip install -e '.[mujoco,train]' 'mujoco==3.16.0' 'mujoco-warp==3.16.0' 'warp-lang==1.18.0'`. The overlay reused Torch 2.7.0+cu128 without modifying the shared environment; `env_isaaclab` remains on MuJoCo/MuJoCo-Warp 3.11.0 and Warp 1.16.0.
- Real Go2 Warp smoke: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m rl_infra.cli.train --project-root . --run-name issue01-odometry-smoke-4steps-final-20261127 experiment=supermimic_go2_warp54_mimic_odometry_smoke` — completed through the public entrypoint. Runtime used Python 3.11.15, Torch 2.7.0+cu128, MuJoCo 3.16.0, MuJoCo-Warp 3.16.0, Warp 1.18.0, and an NVIDIA RTX 4060 Laptop GPU. One iteration sampled 16 real transitions (4 vector steps × 4 environments); the odometry Adam state recorded step 4. Result: velocity loss 0.00454464, displacement loss 0.00000250520, velocity RMSE 0.0829609 m/s, displacement RMSE 0.00261216 m, one completed episode with endpoint error 0.00476002 m. These short, training-sampled metrics are a mechanism check, not a precision or convergence claim. Artifact: `runs/supermimic_go2_warp54_mimic_odometry_smoke/issue01-odometry-smoke-4steps-final-20261127/training_result.json`.
- The smoke recipe now uses the registered `go2_shared` Go2 Warp route; the former recipe selected the retired `tracking_shared` Go2 route. Go2 odometry supervision consumes named proprioception fields only, real pre/post `RobotState` and true yaw, and the previous executed action. Velocity/displacement metrics are emitted under `Odometry/`; optimizer and estimator state are included in the Go2 checkpoint contract.
- The initial four-vector-step run exposed a partial-reset indexing error: `_reset_action_target(q)` is already subset-local, so applying global environment IDs a second time could trigger a CUDA device-side assert. `MujocoWarpGo2Adapter._reset_ids` now assigns that subset-local target directly; `TRACKING_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=0 /tmp/opencode/learned-odometry-validation-overlay/bin/python -m pytest -q tests/tracking/test_mujoco_warp_go2.py` — 4 passed, including the partial-reset regression. The four-vector-step public smoke completes. This smoke remains shorter than a full training/evaluation acceptance; no policy/world-model updates or precision claim is made. Ticket 05 still owns loss trends and full-episode evaluation.
