# 域随机化（DR）

> **本文于 2026-10-09 按当前代码重写**，替换 2026-09-08 版（旧版描述 `randomization=go2_sim2real`
> 的 C1–C4 迁移方案；其配置名 `go2_sim2real` / `randomization.level` / `levels.c1..c4` /
> `initial_state_level` / `delay_seconds` / `target_lowpass` / `motor_strength` 在当前代码中
> **全部 0 命中**，已失效）。旧文可在 git 历史中查阅。

## 真源（改 DR 只改这两处）

| 层 | 文件 |
| --- | --- |
| **取值**（范围/开关） | `configs/learning/dr/randomization/default.yaml` |
| **课程**（统一强度爬升与门槛） | `configs/learning/dr/curriculum/default.yaml` |
| 校验（每次组合配置都跑） | `rl_infra/config/randomization.py` → `validate_randomization` |
| 实现（写进仿真） | `rl_infra/backends/isaaclab/domain_randomization.py` → `DomainRandomization` |
| 课程机 | `rl_infra/curricula/unified.py` → `UnifiedCurriculum` |
| 调度接线 | `rl_infra/learning/rsl.py`（课程仅在 `capability.enabled` 时创建） |

挂载方式（见 `configs/experiment/default.yaml`）：

```yaml
- /learning/dr/randomization@randomization: default      # 取值
- /learning/dr/curriculum@randomization.capability: default  # 课程
```

当前可用的 experiment 只有 `default` 与 `loose_reward`；两者都用上面这套 DR。

## 一、当前满强度取值（逐字段）

| 类别 | 字段 | 满强度取值 / 行为 |
| --- | --- | --- |
| 接触 | `dynamics.static_friction` | `U(0.6, 1.0)` |
| 接触 | `dynamics.dynamic_friction` | `U(0.5, 0.9)` |
| 接触 | `dynamics.restitution` | `U(0.0, 0.2)` |
| 惯性 | `dynamics.mass_scale` | `U(0.9, 1.1)`，**逐连杆独立采样**（不是只改基座）；转动惯量按**同一因子**缩放 |
| 惯性 | `base_com_offset.x` | `±0.1 m`（仅前后）；`.y/.z` 必须为 `[0,0]`，否则校验直接报错 |
| 执行器 | `actuator.stiffness_scale` | `U(0.9, 1.1)` × 名义 Kp |
| 执行器 | `actuator.damping_scale` | `U(0.9, 1.1)` × 名义 Kd |
| 外扰 | `external_disturbance` | `base_impulsive_push`：每 `U(0, 10) s` 给基座**叠加**一个水平速度冲量，方向 `uniform_angle`，模长 `0.5 m/s × 强度`（叠加不覆盖；**不是持续力**） |
| 外扰 | `foot_force` | 足端外力 `0~20 N`、持续 `0.1 s`、间隔 `U(5, 10) s` |
| 观测 | `observation_noise` | 零均值高斯、**仅 Actor**，`std = 满级值 × 强度`：`torso_ang_vel_b 0.10 rad/s`、`torso_gravity_b 0.015`（≈0.86°）、`joint_pos 0.005 rad`（≈0.29°）、`joint_vel 0.25 rad/s` |

`last_action`、全部参考项、**整个 Critic** 都不加噪声；噪声项恰好且只能是上面四个（校验强制）。

## 二、默认行为（最容易误读的一点）

- `randomization.enabled: true`
- `randomization.capability.enabled: false`（课程**默认关闭**）
- 结果：`strength = initial_level × step_size` **仅在课程开启时**成立；课程关闭时
  **`strength = 1.0`，即所有扰动从第 0 步就按满强度施加，没有升温过程**。

要渐进加压，必须显式打开课程：

```yaml
randomization.capability.enabled: true
randomization.capability.initial_level: 0    # 0 级 = 无扰动起点
```

## 三、实现要点

- **采样时机**：每个环境 `reset` 时独立采样，只写回这些环境（`DomainRandomization.reset(ids)`）；
  另保留不可变的 `nominal` 缓存，**反复重置不累积漂移**。
- **材质**：预采样 **64 组**调色板（静态/动摩擦/恢复系数），按强度从仿真名义值向 palette 插值，
  避免长时间训练不断新建材质。
- **质量/惯量**：`masses`、`inertias` 同步按 `mass_scale` 缩放；physical 缓存与 PhysX 写入一致。
- **基座质心**：只改基座连杆质心的 x，不改位姿；实际偏移进 Critic。
- **PD**：逐环境写回 actuator 的 `stiffness/damping`，并同步进 Critic 特权观测。
- **观测噪声**：在 `actor_state()` 里 `state[name] + randn × 强度 × std`；强度为 0 或噪声关闭时**直接返回原状态**（零开销路径）。
- **重采样的粒度**：物理参数（质量/材质/质心/PD）在**环境重置时**更新，不会在一个 episode 中途突变。

## 四、Critic 特权观测（当前 9 项，与 `critic_state()` 逐项对齐）

| 名称 | 内容 |
| --- | --- |
| `dr_link_masses` | 各连杆实际质量（总向量，非汇总标量） |
| `dr_shape_materials` | 各碰撞形状的实际（静摩擦、动摩擦、恢复系数） |
| `dr_base_com_offset_b` | 基座质心相对名义值的偏移（机体系，m） |
| `dr_joint_stiffness` / `dr_joint_damping` | 各关节实际采样的 Kp / Kd（按 policy 关节序） |
| `dr_applied_base_delta_v_xy_w` | 本步实际施加的基座水平速度增量（世界系，m/s） |
| `dr_applied_foot_forces_w` | 当前足端外力（世界系，N） |
| `dr_observation_noise_std` | 当前实际噪声标准差（顺序 = `NOISE_ORDER`） |
| `dr_curriculum_strength` | 该环境当前课程强度 |

Actor **禁止**选择 `dr_*` 特权项（`observation_spec.validate_observation` 强制：
`Actor must not receive privileged observations`）。DR 关闭时：**质量/材质/Kp/Kd 仍填标称实际值**，
只有质心偏移、外扰增量、足端外力、噪声标准差、课程强度填零（见 `configs/learning/observation/default.yaml`）；
特权项一律不加观测噪声、不进 Actor。

## 五、统一课程（`capability`）

- 所有启用项**共享同一个难度**：`strength = level × step_size`。
- `num_levels: 20`、`step_size: 0.05`、`initial_level: 0` → 0~20 级对应 0%~100%。
- **强制**：`scheduler.allow_demotion: false` 且 `scheduler.reset_window_on_upgrade: true`
  （`UnifiedCurriculum` 对不满足直接报错，见 `rl_infra/curricula/unified.py`）。
- 升级门槛（三项**同时**满足）：
  - `passing.success_rate_min: 0.95`
  - 三项误差门槛各 `fraction_min: 0.95`：足端位置、基座位置、基座相对参考姿态
  - 门槛 = `task 终止阈值 × passing.termination_ratio(0.5)`
  - 统计窗口 `passing.window_iterations: 20`；窗口未满或无样本**不得升级**
- 各项随强度插值的方向不同：质量/PD 倍率从 **1** 向配置范围插值；质心/外力/速度从 **0** 增大；
  摩擦/恢复系数从**仿真名义值**向配置范围插值；观测噪声从 0 增大到满级 std。
- 外扰的**间隔与持续时间不随等级缩短**；0 级不施加外扰。
- 达到 20 级后保持 100%，不自动降级。

## 六、明确**没有**随机化的项（避免误读）

| 项 | 现状 |
| --- | --- |
| armature 转子惯量 | 只有**标称值**（`configs/environment/robot/go2_default.yaml`: hip/thigh `0.01`、calf `0.02` kg·m²），直接填入 actuator，不随机化 |
| 库仑摩擦 | 只有标称值：MuJoCo 侧 `joint_friction` `0.25/0.15/0.90` N·m；PhysX 侧 `joint_friction_coeff` `0.15/0.053/0.21`（无量纲），不随机化 |
| 黏性摩擦 | `viscous_friction: 0.0`（PhysX 侧同样 `viscous_friction=0.0`），不随机化 |
| 转速–力矩包络 | `actuator_kind: ideal_pd`（默认）→ **未启用**；`unitree_go2` 档已实现但无实验启用，也不随机化 |
| 执行延迟 | **全仓无实现**（`actuator.py` 里"命令延迟由环境 DR 命令缓冲处理"是过时注释，代码无该缓冲） |
| 初始 base 位姿 / 初始关节角扰动 | **无实现**（reset 走 RSI，直接取参考帧；旧文所述 `randomization.reset` / `initial_state_level` 已不存在） |

## 七、已知实现偏差（建议另开任务确认）

1. **摩擦有效值被"打折"**：地面名义摩擦 `sim.friction: 0.8` 且 `material_combine_mode: multiply`
   → 实际生效摩擦 = `0.8 × U(0.6, 1.0)` = **`U(0.48, 0.80)`**，比配置意图整体下移。
2. **回弹可能完全不生效**：地面材质**未设置** `restitution`（PhysX 默认 0），且
   `restitution_combine_mode: multiply` → 机器人回弹 `U(0, 0.2) × 0 = 0`。
3. **只随机化机器人自身材质**，地面固定不变（若"接触面"想指地面，需另加）。

## 八、验证

- 配置层：`config/runtime.py` 每次组合配置都会调用 `validate_randomization`（范围合法性、
  质心 y/z 必须为 0、噪声项恰好四项且属于 Actor、课程门槛必须等于终止阈值×比例）。
- 课程层：`tests/learning/test_unified_curriculum.py` 覆盖等级推进、门槛、恢复、升级重置。
- GPU 冒烟：`tests/integration/dr_smoke.py`（需 Isaac Lab + GPU，输出目录必须不存在）。
  ⚠️ 该脚本已在用新包名 `rl_infra.*`，但**命令行参数仍是旧名**
  （`randomization=go2_sim2real`、`randomization.initial_state_level`、`randomization.push_interval_s`）
  → 直接跑会失败，需先改成当前字段名。
- 产物：训练目录的 `resolved_config.yaml` 会落盘 DR 取值；`runtime.json` 的
  `observation.critic_terms` 会列出上面的 9 项 `dr_*`。

## 九、注意

- **改了 DR 就新开训练**：DR 取值随 `resolved_config.yaml` 落盘，续训/finetune 会读它做接口校验；
  不要指望在旧契约上 `full` 续训就能"继承"新 DR。
- 播放/验证默认关 DR：名义条件验证请用关闭 DR 的路径，不要用带 DR 的训练配置直接 play。
- `rl_infra/randomization/` 目前是**空占位**（只有 `__init__.py`），DR 代码迁移尚未落地；
  当前实现仍在 `rl_infra/backends/isaaclab/domain_randomization.py`。

## 十、其余 DR 文档现状（核实结论，均未随本次重写更新）

| 文档 | 日期 | 结论 |
| --- | --- | --- |
| `docs/Critic域随机化特权观测.md` | 09-14 | ✗ 描述 690 维 Actor、106 维新增、`dr_encoder_offset/dr_delay/dr_tau/dr_push_remaining/dr_push_bounds/dr_noise_amplitude` —— 与当前 12 关节 / 64 维 Actor / 9 项 `dr_*` 不符 |
| `docs/初始化扰动.md` | 09-07 | ✗ 所述 `randomization.reset.enabled` 在当前代码中不存在；初始姿态扰动未实现 |
| `docs/Boss-DR课程.md` | 09-08 | ✗ 所述 `experiment=jumping_jack_boss_dr_grouped`、`randomization/go2_sim2real.yaml`、四组独立升级课程均已不存在（现为统一单强度课程） |
