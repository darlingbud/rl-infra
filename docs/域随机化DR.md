# 域随机化（DR）

> **本文于 2026-10-10 更新**：DR **已无课程**，只有 `randomization.enabled` 开/关——启用即满强度，
> 没有强度爬升、没有升级门槛。2026-10-09 版描述的 `randomization.capability` 课程（统一 20 级、
> `UnifiedCurriculum`、`curriculum_events.jsonl`、`finetune_load_curriculum`）已整体删除。
> 更早的 2026-09-08 版（`randomization=go2_sim2real` 的 C1–C4 方案）同样失效；旧文可在 git 历史中查阅。

## 真源（改 DR 只改这两处）

| 层 | 文件 |
| --- | --- |
| **取值**（范围/开关） | `configs/learning/dr/randomization/default.yaml` |
| 校验（每次组合配置都跑） | `rl_infra/config/randomization.py` → `validate_randomization` |
| 实现（写进仿真） | `rl_infra/backends/isaaclab/domain_randomization.py` → `DomainRandomization` |

挂载方式（见 `configs/experiment/mimic.yaml`）：

```yaml
- /learning/dr/randomization@randomization: default      # 取值；只有 enabled 这一个开关
```

当前可用的 experiment 只有 `mimic` 与 `mimic_loose_reward`；两者都用上面这套 DR。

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
| 外扰 | `external_disturbance` | `base_impulsive_push`：每 `U(0, 10) s` 给基座**叠加**一个水平速度冲量，方向 `uniform_angle`，模长 `0.5 m/s`（启用即满强度；叠加不覆盖；**不是持续力**） |
| 外扰 | `foot_force` | 足端外力 `0~20 N`、持续 `0.1 s`、间隔 `U(5, 10) s` |
| 观测 | `observation_noise` | 零均值高斯、**仅 Actor**，`std` 取下列满强度值：`torso_ang_vel_b 0.10 rad/s`、`torso_gravity_b 0.015`（≈0.86°）、`joint_pos 0.005 rad`（≈0.29°）、`joint_vel 0.25 rad/s` |

`last_action`、全部参考项、**整个 Critic** 都不加噪声；噪声项恰好且只能是上面四个（校验强制）。

## 二、开/关语义（只有两态）

- `randomization.enabled: true` → 所有扰动**从第 0 步就按满强度施加**（`strength = 1.0`），没有升温过程。
- `randomization.enabled: false` → 完全不施加：不采样、不写物理、不加观测噪声，也不触发外扰与足端力
  （`DomainRandomization.reset/step` 直接返回；`dr_*` 特权观测填标称值/零）。

没有"弱→强"的中间态。要更弱或更强的扰动，直接改
`configs/learning/dr/randomization/default.yaml` 的取值区间；要名义条件就跑
`randomization.enabled=false`（播放与采集默认如此）。

## 三、实现要点

- **采样时机**：每个环境 `reset` 时独立采样，只写回这些环境（`DomainRandomization.reset(ids)`）；
  另保留不可变的 `nominal` 缓存，**反复重置不累积漂移**。
- **材质**：预采样 **64 组**调色板（静态/动摩擦/恢复系数），启用时从仿真名义值向 palette 插值采样，
  避免长时间训练不断新建材质。
- **质量/惯量**：`masses`、`inertias` 同步按 `mass_scale` 缩放；physical 缓存与 PhysX 写入一致。
- **基座质心**：只改基座连杆质心的 x，不改位姿；实际偏移进 Critic。
- **PD**：逐环境写回 actuator 的 `stiffness/damping`，并同步进 Critic 特权观测。
- **观测噪声**：在 `actor_state()` 里 `state[name] + randn × std`；DR 关闭或噪声关闭时**直接返回原状态**（零开销路径）。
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
| `dr_strength` | DR 强度：1 = 已启用（满强度），0 = 关闭 |

Actor **禁止**选择 `dr_*` 特权项（`observation_spec.validate_observation` 强制：
`Actor must not receive privileged observations`）。DR 关闭时：**质量/材质/Kp/Kd 仍填标称实际值**，
只有质心偏移、外扰增量、足端外力、噪声标准差、课程强度填零（见 `configs/learning/observation/mimic.yaml`）；
特权项一律不加观测噪声、不进 Actor。

## 五、明确**没有**随机化的项（避免误读）

| 项 | 现状 |
| --- | --- |
| armature 转子惯量 | 只有**标称值**（`configs/environment/robot/go2_default.yaml`: hip/thigh `0.01`、calf `0.02` kg·m²），直接填入 actuator，不随机化 |
| 库仑摩擦 | 只有标称值：MuJoCo 侧 `joint_friction` `0.25/0.15/0.90` N·m；PhysX 侧 `joint_friction_coeff` `0.15/0.053/0.21`（无量纲），不随机化 |
| 黏性摩擦 | `viscous_friction: 0.0`（PhysX 侧同样 `viscous_friction=0.0`），不随机化 |
| 转速–力矩包络 | `actuator_kind: ideal_pd`（默认）→ **未启用**；`unitree_go2` 档已实现但无实验启用，也不随机化 |
| 执行延迟 | **全仓无实现**（`actuator.py` 里"命令延迟由环境 DR 命令缓冲处理"是过时注释，代码无该缓冲） |
| 初始 base 位姿 / 初始关节角扰动 | **无实现**（reset 走 RSI，直接取参考帧；旧文所述 `randomization.reset` / `initial_state_level` 已不存在） |

## 六、已知实现偏差（建议另开任务确认）

1. **摩擦有效值被"打折"**：地面名义摩擦 `sim.friction: 0.8` 且 `material_combine_mode: multiply`
   → 实际生效摩擦 = `0.8 × U(0.6, 1.0)` = **`U(0.48, 0.80)`**，比配置意图整体下移。
2. **回弹可能完全不生效**：地面材质**未设置** `restitution`（PhysX 默认 0），且
   `restitution_combine_mode: multiply` → 机器人回弹 `U(0, 0.2) × 0 = 0`。
3. **只随机化机器人自身材质**，地面固定不变（若"接触面"想指地面，需另加）。

## 七、验证

- 配置层：`config/runtime.py` 每次组合配置都会调用 `validate_randomization`（范围合法性、
  质心 y/z 必须为 0、噪声项恰好四项且属于 Actor）。
- 物理契约层：`tests/learning/test_physics_dr_contract.py`（禁用零开销、部分重置、名义值回写、
  冲量模长、观测噪声 std）与 `tests/learning/test_foot_force.py`（足端力缓冲按世界系批写）。
- GPU 冒烟：`tests/integration/dr_smoke.py`（需 Isaac Lab + GPU，输出目录必须不存在）。
  ⚠️ 该脚本已在用新包名 `rl_infra.*`，但**命令行参数仍是旧名**
  （`randomization=go2_sim2real`、`randomization.initial_state_level`、`randomization.push_interval_s`）
  → 直接跑会失败，需先改成当前字段名。
- 产物：训练目录的 `resolved_config.yaml` 会落盘 DR 取值；`runtime.json` 的
  `observation.critic_terms` 会列出上面的 9 项 `dr_*`。

## 八、注意

- **2026-10-10 起 DR 无课程**：`randomization` 段结构变化会改变 `contract_sha256`，该日期之前保存的
  检查点**不能 full 续训**（只能 `weights_only` / `finetune`）；权重形状、观测维度与动力学语义均未变。

- **改了 DR 就新开训练**：DR 取值随 `resolved_config.yaml` 落盘，续训/finetune 会读它做接口校验；
  不要指望在旧契约上 `full` 续训就能"继承"新 DR。
- 播放/验证默认关 DR：名义条件验证请用关闭 DR 的路径，不要用带 DR 的训练配置直接 play。
- `rl_infra/randomization/` 目前是**空占位**（只有 `__init__.py`），DR 代码迁移尚未落地；
  当前实现仍在 `rl_infra/backends/isaaclab/domain_randomization.py`。

## 九、其余 DR 文档现状（核实结论，均未随本次重写更新）

| 文档 | 日期 | 结论 |
| --- | --- | --- |
| `docs/Critic域随机化特权观测.md` | 09-14 | ✗ 描述 690 维 Actor、106 维新增、`dr_encoder_offset/dr_delay/dr_tau/dr_push_remaining/dr_push_bounds/dr_noise_amplitude` —— 与当前 12 关节 / 64 维 Actor / 9 项 `dr_*` 不符 |
| `docs/初始化扰动.md` | 09-07 | ✗ 所述 `randomization.reset.enabled` 在当前代码中不存在；初始姿态扰动未实现 |
| `docs/Boss-DR课程.md` | — | **已删除**：课程机制于 2026-10-10 整体移除，该文档描述的旧课程方案随之作废（可在 git 历史中查阅） |
