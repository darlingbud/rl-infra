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
- 测试（2026-11-30）：`PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking` → 272 passed, 11 skipped；`PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/config` → 83 passed；聚焦回归 `tests/tracking/test_composable_entry.py tests/tracking/test_public_task_semantics.py tests/tracking/test_mujoco_warp_go2.py` → 26 passed, 3 skipped。
- 尚未完成真实验收：没有启动训练。需要通过独立 bounded 的 PPO/SuperMimic × Isaac/Warp 真实入口运行，保存未加噪对照与启用非零噪声的数据，比较 actor 指定项、clean critic、原始状态和想象 actor 输入。Warp CUDA 接受测试因未设置 `TRACKING_GPU_TESTS=1` 而跳过；当前集成分支仍需物理随机化票据提供可启用组合后再做端到端噪声验收。现有 CPU/task/preflight 测试不替代这些证据。
