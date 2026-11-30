# 07: 材料随机化与引擎映射

**What to build:** 摩擦与恢复系数从共同采样贯通两后端，并用受控实验说明引擎映射。

**Blocked by:** 04: 质量、惯量、质心和增益随机化

**Status:** ready-for-human

- [x] 明确共同材料参数和现有色板采样语义、形状分配及重置时机，同名参数不默认物理效果等价。
- [ ] 真实后端参数读回验证配置施加；受控摩擦/碰撞实验验证作用方向及数值尺度，保存原始数据。Warp 参数读回和滑动实验已完成；PhysX controlled run 尚未完成。
- [x] 记录映射依据、适用范围、误差和测试前确定的容差；Warp 不可表示的语义逐项启动前拒绝。
- [ ] 从真实训练入口验证采样与施加，恢复和重置不泄漏旧回合材料状态。Warp adapter reset/readback 已测；CLI 训练入口验收及 PhysX 重置验收仍待完成。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## 实现与证据

- 共同材料色板有 64 个 `(static friction, dynamic friction, restitution)` 样本。每次环境 reset 时，对每个 robot collision shape 独立、有放回地分配一个 palette 项。Isaac/PhysX 写入三个属性并读回；Warp 对每环境批处理 `geom_friction` 写入/读回，reset 时重新采样并同步 privileged `dr_shape_materials`。
- 映射只用于 Warp 的 robot/world-floor 接触：MuJoCo 没有独立 static/dynamic friction 字段，故只接受相同的静/动摩擦范围和值；单一 PhysX 有效摩擦系数按 PhysX combine-mode 优先规则计算，再写入 MuJoCo sliding friction。机器人 geoms priority 为 1、地面为 0，使机器人映射值用于该接触。此参数映射不声称 PhysX 与 MuJoCo 接触求解器或运动响应完全等价。
- MuJoCo Warp 没有独立恢复系数，非零 restitution 启动前拒绝；适配器直接调用也拒绝非零 restitution 或独立静/动摩擦。机器人 self-collision 尚无校准，启用随机材料时启动前拒绝 self-collision。没有为这些差异做隐式近似或补偿。
- 映射适用配置和 Warp 受控实验、原始数值及预先声明的 1 mm 绝对位移容差见 [`evidence/mujoco-warp-material-friction.json`](../evidence/mujoco-warp-material-friction.json)。测试中输入摩擦 `0.6/1.0`、地面摩擦 `0.8`、`multiply` combine 得到 sliding friction `0.48/0.8`；0.1 s 后位移误差分别约 `0.444 mm`、`0.659 mm`，高摩擦试验位移更小。该实验是 MuJoCo Warp 对 Coulomb 分析值的比较，不是 PhysX-vs-Warp 对照；它没有测量静摩擦 breakaway、恢复系数或 self-collision。

### 已执行验证

- 合并最新 `integration/training-semantics` 后，`conda run -n env_isaaclab env PYTHONPATH=. pytest -q tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/tracking/test_composable_entry.py tests/tracking/test_go2_logging.py tests/tracking/test_mujoco_warp_go2.py tests/tracking/test_public_task_metrics.py tests/tracking/test_public_task_semantics.py tests/tracking/test_warp_logging.py` — 58 passed, 7 skipped。跳过项是显式 CUDA/Warp 验收。
- 合并后再次执行 `conda run -n env_isaaclab env PYTHONPATH=. TRACKING_GPU_TESTS=1 pytest -q tests/tracking/test_mujoco_warp_go2.py::test_real_warp_applies_shared_physical_sample_per_environment_and_resamples_on_reset` — 1 passed。覆盖真实 Warp model 的 per-environment friction 写入/读回、未选择环境隔离、context 读回、不可表示输入拒绝和 reset 后重新采样。
- Warp sliding 原始证据已存在并已检查，本次没有重跑该实验。

### 待验收 / 未验证

- Isaac Lab/PhysX controlled sliding 与碰撞实验未运行；之前的 Isaac Kit 资源失败后按要求不重启。PhysX 形状属性接口测试未在真实 Isaac Kit 运行。
- 未通过公开 `cli.train` 入口验收材料采样、训练过程与跨进程恢复；Warp 已运行的是有限 adapter/composition 验收。
- 因此不能宣称两引擎物理效果已校准或该票完整验收。后续应在有资源的环境补齐 PhysX 原始对照与真实入口/恢复验收，再关闭票据。

## Comments

- Merger: clean `integration/training-semantics` HEAD `55fc17d` merged target `6bf79cb` without textual conflicts. The combined Isaac Lab randomizer retains the shared observation-noise ordering and disturbance reset path; the merge does not remove the existing shared metrics, RSI, prediction, or logging changes.
- Mapping objection / scope: the raw Warp experiment explicitly maps input friction `0.6` and `1.0` against ground friction `0.8` with `multiply` combine mode to sliding friction `0.48` and `0.8`. This follows the pairwise combine rule (`robot × ground`) before assigning MuJoCo's single sliding-friction field; it is a parameter mapping rationale, not evidence that PhysX and MuJoCo contact responses are equivalent. The recorded experiment compares Warp against Coulomb analytic displacement only.
- Unsupported semantics remain rejected: independent static/dynamic friction ranges, nonzero restitution, and randomized material with robot self-collision are refused at preflight; the adapter also guards unsupported independent friction/restitution values.
- CPU verification after merge: focused material, IsaacLab randomization, disturbance, preflight, logging, metrics, and Warp-adapter suite — 58 passed, 8 skipped in `env_isaaclab`; skipped tests require explicit GPU/Warp acceptance.
- Outstanding evidence gaps remain: no real Isaac Lab/PhysX controlled friction/collision run or Kit readback/reset check, and no public `cli.train` acceptance or cross-process checkpoint/restore test. Do not close this issue or claim cross-engine calibration until those checks are run.
