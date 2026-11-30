# 04: 质量、惯量、质心和增益随机化

**What to build:** 共同样本从配置贯通两后端的物理参数施加，使用者能验证实际参数和恢复行为。

**Blocked by:** 01: 共同奖励输入契约贯通四组合

**Status:** ready-for-agent

- [ ] 共同定义及采样质量/惯量和增益倍率、以米表示的质心偏移；统一标称基准及 reset 触发时机。
- [ ] 恢复 Isaac 对所选项的入口支持，接入 Warp 施加；相同显式样本在真实两后端参数读回与契约一致，互不串 env。
- [ ] 逐项能力检查在启动前拒绝无法实现语义的配置，不以整体拒绝随机化替代；禁用时无随机采样副作用。
- [ ] 记录实际参数证据；通过真实入口和独立恢复检查新回合重采样规则、必要 RNG/采样状态，容差依据明确。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

- 已加入共同 reset 样本契约：质量/惯量按规范 body 名称使用同一标称倍率，CoM 为 base-local 米偏移，PD 刚度/阻尼使用规范关节顺序的标称倍率。两后端均在 reset 消费样本、从标称值计算，暴露物理参数读回；禁用随机化时共同采样器不消耗 RNG。
- preflight 改为逐项能力检查。Warp 声明并应用质量/惯量、CoM、PD 增益；材料、速度冲量、足端力、基座力矩、观测噪声仍逐项明确拒绝，未用整体 DR 拒绝掩盖可用项。Warp 启动时核实所选模型字段具备 per-env batch 维度，写入后核对读回值。
- 验证：`conda run -n env_isaaclab env PYTHONPATH=. pytest -q tests/learning/test_physical_randomization.py tests/tracking/test_composable_entry.py tests/tracking/test_mujoco_warp_go2.py tests/backends/test_isaaclab_physical_randomization.py` 为 **21 passed、5 skipped**。独立真实 Warp CUDA 参数施加/读回/跨 env 隔离/reset 重采样测试（`TRACKING_GPU_TESTS=1 ... -k physical_sample`）为 **1 passed**。`compileall` 与 `git diff --check` 通过；未启动训练。
- Isaac Lab/PhysX 真实入口验收尚未完成：本机 AppLauncher 子进程在 Kit/GPU 初始化后以 signal 9 退出，未产出参数读回证据，因此不计为通过。不得据此宣称 Isaac 实际施加已验收。
- 尚余验收（保持未勾选）：在可用 Isaac Lab 资源上用相同显式样本完成质量/惯量、CoM、PD 增益的真实读回及 env 隔离/reset 检查；核实 Isaac 与 Warp 的规范 body 映射和物理容差；独立恢复后验证必要 RNG/采样状态及从新回合重采样。此票未启动或重启任何训练。
- 合并后复核：将最新 `integration/training-semantics`（`9173a9c`，包含票 03 回合重置语义）合入 `bafc76e`；`tests/learning/test_physical_randomization.py`、组合 preflight、Warp 及公共 episode 语义合计 **26 passed、5 skipped**。合并后的真实 Warp CUDA 样本应用/读回/隔离/reset 重采样测试为 **1 passed**；Isaac Lab 的 signal-9 阻塞仍待可用资源解决。
- 本次合并记录（2026-11-30）：将 `34b40f9`（基于 `9173a9c`）合入包含更新版票 02 预测状态/软生存语义和票 03 RSI/reset 语义的 `integration/training-semantics`（原头 `4a42bde`）。仅 Warp 测试文件发生文本冲突；保留预测 SuperMimic 更新与物理样本应用/隔离/reset 两个独立 GPU 验收测试，后者补齐预测路径要求的已验证 URDF 输入。合并后的物理随机化、组合/preflight/reward contract、预测/survival、RSI/reset 聚焦套件：`conda run -n env_isaaclab env PYTHONPATH=. pytest -q tests/learning/test_physical_randomization.py tests/tracking/test_composable_entry.py tests/backends/test_isaaclab_physical_randomization.py tests/tracking/test_mujoco_warp_go2.py tests/tracking/test_public_task_semantics.py tests/tracking/test_public_episode_semantics.py tests/tracking/test_public_sampling.py tests/tracking/test_go2_shared.py` — **82 passed、6 skipped**。GPU 验收未在本次复核中启用；Isaac Lab/PhysX signal-9 真实参数读回仍未验证，不提升为已验收。
