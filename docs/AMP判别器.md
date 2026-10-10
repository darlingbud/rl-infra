# AMP 判别器（Adversarial Motion Priors）

> 2026-10-10。实现细节逐项对齐 MimicKit（`/home/donquiheto/work/MimicKit_fork`）。
> **当前状态：判别器与训练接线均已实现**（`rl_infra/amp/` + `rl_infra/learning/amp_ppo.py`），
> 31 项单测通过；环境侧（IsaacLab 逐帧写入 / reset 填充）需用 `tests/integration/amp_smoke.py`
> 在 GPU 机器上验收。mimic 未组合 `amp` 段，行为与契约逐位不变。

## 一、模块与 MimicKit 对应关系

| MimicKit | 本仓库 | 说明 |
| --- | --- | --- |
| `learning/amp_model.py::_build_disc` | `rl_infra/amp/discriminator.py` | 网络结构 + 初始化 |
| `learning/nets/fc_2layers_1024units.py` | 同上（`hidden_dims`） | `layer_sizes = [1024, 512]` |
| `envs/amp_env.py::compute_disc_obs` | `rl_infra/amp/features.py::compute_disc_obs` | 判别输入组装 |
| `envs/deepmimic_env.py::compute_tar_obs` | `features.py::compute_tar_obs` | 位置部分 |
| `envs/amp_env.py::compute_disc_vel_obs` | `features.py::compute_disc_vel_obs` | 速度部分 |
| `util/torch_util.py::quat_to_tan_norm` | `features.py::quat_to_tan_norm` | 6D 旋转特征 |
| `anim/kin_char_model.py::dof_to_rot`（hinge） | `features.py::joint_rotations` | 关节角 → 旋转四元数 |
| `envs/amp_env.py::fetch_disc_obs_demo` | `rl_infra/amp/expert.py` | 专家样本采样 |
| `learning/normalizer.py` | `rl_infra/amp/normalizer.py` | 判别输入归一化 |
| `learning/experience_buffer.py`（disc 用法） | `rl_infra/amp/replay.py` | replay buffer |
| `learning/amp_agent.py::_compute_disc_loss` | `rl_infra/amp/losses.py` | 损失 |
| `learning/amp_agent.py::_calc_disc_rewards` | `rl_infra/amp/reward.py` | 判别奖励 |
| `learning/amp_agent.py::_update_disc` | `rl_infra/amp/trainer.py` | 训练调度 |

## 二、网络与初始化

```
Linear(obs_dim → 1024) + ReLU → Linear(1024 → 512) + ReLU → Linear(512 → 1)
```

- 隐藏层：权重保持 PyTorch 默认（kaiming_uniform），**bias 显式置 0**
- logit 头：权重 `uniform(-1, 1)`，**bias 置 0**（MimicKit `init_output_scale = 1.0`）
- 激活：MimicKit `base_model` 固定 `torch.nn.ReLU`（go2 的 agent 配置未覆盖）
- 初始化复用 `rl_infra/policy/initialization.py::apply_init`，与 `network.init` 同一套约定

## 三、判别输入

过去 `num_obs_steps = 10` 帧（间隔一个控制步，50 Hz → 0.18 s 窗口），**时间升序**展平：

| 段 | 维度 | 内容 |
| --- | --- | --- |
| root 相对位置 | 3 | `global_obs=true` 时参考系取单位元 ⇒ 世界系绝对位置；高度用绝对 z |
| root 旋转 | 6 | `quat_to_tan_norm` = `[R·x̂, R·ẑ]` |
| 关节旋转 | 6×J = 72 | 关节角按各自轴（hip→x，thigh/calf→y）转四元数后取 6D |
| key body 相对位置 | 3×K = 12 | 足端相对本体 root |
| root 线速度 / 角速度 | 3 + 3 | 世界系 |
| dof_vel | J = 12 | |

Go2（J=12、K=4）→ **111 维/帧 → 1110 维判别输入**。四项开关（`num_obs_steps`、`global_obs`、
`root_height_obs`、`dof_vel_obs`）都在配置里，默认即 MimicKit 的 go2 环境配置。

## 四、损失与奖励

```
loss = 0.5·( BCE(agent_logit, 0) + BCE(demo_logit, 1) )
     + grad_penalty · 0.5·( mean‖∂demo_logit/∂obs‖² + mean‖∂agent_logit/∂obs‖² )
     + logit_reg · Σ W_logit²

disc_r = -log(max(1 - sigmoid(logit), 1e-4)) · reward_scale
reward = task_reward_weight · task_r + reward_weight · disc_r        # MimicKit AMP：0 · task_r + 1 · disc_r
```

指标：`disc_agent_acc`、`disc_demo_acc`、两者 logit 均值、`disc_grad_penalty`、`disc_logit_loss`。

## 五、训练方式

| 项 | 值（默认 = MimicKit go2 AMP） |
| --- | --- |
| 优化器 | `SGD(lr=2.5e-4, momentum=0.9, weight_decay=1e-4)`（MimicKit 的 SGD 固定 momentum 0.9） |
| batch | `batch_size(2) × num_envs`，步数 = `ceil(样本数 / batch) × epochs(2)` |
| replay | `buffer_size 200000`；写满后每轮随机再塞 `replay_samples(1000)` 条策略样本 |
| 专家样本 | 每轮与策略样本**等量**重采（MimicKit `_record_disc_demo_data`） |
| 判别输入归一化 | running mean/std，`clip=10`、`min_std=1e-4`，**每轮更新**（`samples=1e8` 恒大于样本数） |

## 六、测试

```bash
PYTHONPATH=. ~/miniconda3/envs/env_isaaclab/bin/python -m unittest discover -s tests/amp -p "test_*.py"
```

覆盖：判别输入维度与布局、6D 特征（含与 MimicKit xyzw 公式的**逐位等价**对照）、关节轴角、
网络结构与初始化、损失各项、奖励公式、归一化器、replay 环形语义、训练步与状态字典、
专家采样、以及**配置默认值与 MimicKit 数值的一致性**。

## 七、训练接线（已接）

| 环节 | 位置 | 说明 |
| --- | --- | --- |
| 环境侧判别输入 | `backends/isaaclab/joint_env.py` | 每步写入当前帧；`reset` 用参考轨迹过去 T 帧填充历史；产出该步判别输入 |
| 在线缓冲 | `rl_infra/amp/rollout.py` | 历史环形缓冲（逐环境时间线）+ rollout 逐帧累计 |
| 奖励注入 | `learning/amp_ppo.py::AMPPPO.compute_returns` | rollout 结束后、PPO 算 advantage 前改写 `storage.rewards` |
| 判别器训练 | `learning/amp_ppo.py::AMPPPO.update` | PPO 更新后按 MimicKit 调度训练判别器，指标并入 `loss_dict` 上报 |
| 装配 | `learning/rsl.py::_build_amp_runtime` | 训练器 + 专家采样器挂到 runner/alg；`register_algorithm` 注入算法类（rsl_rl 的 `eval(class_name)` 解析） |
| 检查点 | `ProjectRunner.save` / `restore` | `amp_state`（判别器+优化器+归一化器+replay）随检查点保存，`full` 恢复必须匹配 |
| 契约 | `learning/preflight.py` | `amp` 段**仅在 `amp.enabled` 时**纳入 `contract_sha256` → mimic 契约逐位不变 |
| 开关一致性 | `config/runtime.py` | `amp.enabled` ⇔ `task.name=amp`，不一致直接报错 |

**位置特征用环境局部世界系**：策略与专家两侧都减掉 `env origin`——MimicKit 的 `get_root_pos` 同样不含
环境偏移，否则判别器会靠原点偏移把真假样本分开。

### 仍需在 GPU 机器上验收

- `tests/integration/amp_smoke.py`：短跑若干轮，确认判别奖励/准确率随训练变化、无 NaN，
  且 `amp_state` 保存后能在 `full` 恢复继续。
- 环境侧逐帧写入与 reset 填充（`joint_env._update_amp_disc_obs` / `_fill_amp_disc_history`）
  不在单测覆盖内，靠该冒烟脚本验收。
- 专家库目前是单条 `motion.bundle`；要扩成多条轨迹库时，在 `_build_amp_runtime` 里传多条 `MotionClip` 即可。

## 八、与 MimicKit 的已知差异

1. **四元数约定**：MimicKit 用 xyzw，本仓库用 wxyz；语义逐位等价（有对照测试）。
2. `fc_2layers_1024units` 的名字与层数无关，实际是 `[1024, 512]`。
3. Go2 key body 顺序：MimicKit `["FR_foot","FL_foot","RR_foot","RL_foot"]`，本仓库
   `["FL_foot","FR_foot","RL_foot","RR_foot"]`（校验强制）；策略与专家两侧一致，仅特征列序不同。
4. 本仓库的奖励/观测一侧仍是 ZEST 跟踪奖励；AMP 只替换奖励来源（`reward_weight`/`task_reward_weight`）。
