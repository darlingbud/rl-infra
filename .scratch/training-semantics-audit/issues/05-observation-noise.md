# 05: 共同观测噪声

**What to build:** 四组合消费相同定义与采样语义的观测噪声，actor 输入和 critic 真值界限明确。

**Blocked by:** 01: 共同奖励输入契约贯通四组合

**Status:** ready-for-agent

- [x] 复用共同 Gaussian 噪声采样与指定 actor 项规则，单位及标准差含义跨后端一致。
- [x] 同显式样本得到相同噪声输入，critic 真值和物理状态不被污染；禁用时观测不变且不额外采样。
- [x] 真实和想象路径的噪声支持边界显式声明，不静默关闭或读取真实噪声缓存；缺能力启动前拒绝。
- [ ] 通过真实入口验证两学习路线和两后端观测确实受所选配置影响，保留原始对照证据。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

- 实现：`ReferenceTrackingTask.actor_observations` 是两后端共用的 actor-only 零均值 Gaussian 采样/应用边界。配置标准差按原始字段单位解释：机体角速度 rad/s、重力方向 unit-g、关节位置 rad、关节速度 rad/s；仅在 DR 与观测噪声均启用时采样。Isaac 真实/想象路径与 Warp 真实/想象路径均接入此边界；critic 输入和任务状态保持原值。
- 能力：选择噪声时 preflight 要求 `observation_noise`；SuperMimic 还要求 `predicted_observation_noise`。缺失能力在构造后端前拒绝，不再悄悄漏掉预测噪声。显式标准正态样本可经 task seam 注入验证字段映射和尺度；禁用分支返回原观测且不采样。
- 测试（2026-11-30，含最新 integration）：`PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking` → 279 passed, 13 skipped；`PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/config tests/learning/test_physical_randomization.py tests/backends/test_isaaclab_physical_randomization.py` → 85 passed, 1 skipped；聚焦回归 `tests/tracking/test_composable_entry.py tests/tracking/test_public_task_semantics.py tests/tracking/test_mujoco_warp_go2.py tests/learning/test_physical_randomization.py tests/backends/test_isaaclab_physical_randomization.py` → 35 passed, 6 skipped。
- 尚未完成真实验收：ticket 04 的物理随机化及逐项 Warp 能力已合入，Warp 噪声配置现可通过 preflight。尝试经公开 `cli.train` 入口运行独立 Warp PPO（`train.num_envs=2`、`train.steps_per_env=2`、`train.iterations=1`，仅启用观测噪声）时，宿主进程以 exit 137 被 OOM killer 终止，未记录训练转移或更新；未重启该运行，也未继续启动其他组合。输出快照在 `/tmp/opencode/training-semantics-noise/ppo_go2_shared_warp/issue05-warp-ppo-noise-20261130/`，仅有 resolved config/runtime contract 与空 TensorBoard 文件，不能作为生效证据。仍需在有足够主机内存的环境独立验收 PPO/SuperMimic × Isaac/Warp，保存关闭/开启噪声原始对照，核对指定 actor 项、clean critic、物理状态及 SuperMimic 想象 actor 输入。GPU Warp 接受测试因未设置 `TRACKING_GPU_TESTS=1` 仍跳过；CPU/task/preflight 测试不替代这些证据。
- 合并记录：ticket05 `b31d603` 先合入，冲突仅在 IsaacLab 随机化导入和 Warp 随机化能力集合；保留既有共同 disturbance schedule/velocity-foot-force-torque 能力，并并入共享噪声顺序及 Warp `observation_noise` 能力，材质仍按原边界不支持。合并后 CPU focused regression 的具体命令和结果记录在本文件下方；上文 exit 137 的真实入口验收缺口仍未关闭。
- 合并后复核（2026-11-30，HEAD `0a7cbe6`，包含 ticket 08 合并）：先确认工作区干净、没有活动 pytest/训练/Isaac/Kit 进程；此前未找到可复用的本次 CPU 测试日志。保留并复核已有 Warp PPO 噪声真实入口产物 `/tmp/opencode/training-semantics-noise/ppo_go2_shared_warp/issue05-warp-ppo-noise-20261130/`：该进程 exit 137，只有配置/运行契约和空 TensorBoard 文件，不是生效证据；未重试训练。CPU 命令 `env -u TRACKING_GPU_TESTS PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking` → **286 passed, 14 skipped**（日志 `/tmp/opencode/training-semantics-merger-tracking-20261130.log`）；补充命令 `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/config tests/learning/test_disturbance_pulses.py tests/learning/test_physical_randomization.py tests/backends/test_cpu_public_tracking.py` → **90 passed**（日志 `/tmp/opencode/training-semantics-merger-supporting-20261130.log`）。复核 `ReferenceTrackingTask.actor_observations` 是唯一共享 actor 字段采样/应用边界；actor 观测从干净字段构造，critic 仍使用原字段；噪声禁用分支不采样；Isaac/Warp 各自的活体组装路径只调用一次共享边界。组合预检对 SuperMimic 显式要求 `predicted_observation_noise`，缺失时在 backend 启动前拒绝。GPU/Isaac Lab 测试均未启用。ticket 12 的真实入口噪声对照仍未完成，尤其 Warp PPO 尝试 exit 137；不得将 CPU/task/preflight 结果表述为真实噪声生效验收。
- 合并回归复跑（2026-11-30，验证基于 `2f267ce`，含后续集成变更）：`env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_isaaclab_physical_randomization.py tests/backends/test_cpu_public_tracking.py tests/infrastructure/test_tensorboard_script.py tests/config/test_tracking_profile.py tests/config/test_training_route_retirement.py` → **344 passed, 15 skipped**。复核无双重噪声应用：Isaac live actor 与 Warp 的各 observation assembly 分支各自只走共享 actor noise seam 一次；critic 继续由未扰动字段组装，禁用分支不采样；SuperMimic 预测噪声能力仍由 preflight 显式要求。本任务未启用 GPU/Isaac 接受测试或启动真实训练；完成后的进程检查发现另一个正在运行的 `cli.train --run-name issue10-final-isaac-ppo-initial`，未由本回归启动且未触碰。之前 exit 137 的真实入口噪声对照仍是未解决验收缺口。
