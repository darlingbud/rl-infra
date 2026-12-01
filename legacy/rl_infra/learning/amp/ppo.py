"""AMP 的 PPO 接线：把判别奖励混进 rollout 奖励，并在 PPO 更新后训练判别器。

对应 MimicKit `mimickit/learning/amp_agent.py`：
- `_build_train_data`（记录 demo/replay、计算判别奖励并改写 `reward`）→ `_apply_amp_rewards`
- `_update_model` / `_update_disc`（PPO 之后跑判别器训练）→ `update`

接入点：RSL-RL 的 `OnPolicyRunner.learn()` 在 rollout 结束后、PPO `update()` 之前调用
`alg.compute_returns(obs)`，因此这里覆写 `compute_returns`（注入奖励）与 `update`（训练判别器），
**不需要修改 third_party/rsl_rl**。算法类通过 `register_algorithm` 注入 rsl_rl runner 模块命名空间，
供其 `eval(class_name)` 解析（见 `OnPolicyRunner._construct_algorithm`）。

rsl_rl 只在真实构建类时导入（需先经过 `rl_infra.learning.algorithm.rsl.load_rsl` 注入 sys.path），
因此本模块本身可被无 rsl_rl 的环境导入。
"""
import torch

_CLASSES = {}


def disc_log_metrics(metrics):
    """判别器指标 → 日志键：`disc_loss` → `Disc/loss`。

    组名即键的第一段前缀，因此判别器指标天然独立成 `Disc` 组，与训练损失（`Loss` 组）分开，
    日志档位可以按任务选择是否记录/打印。`rl_infra/learning/amp/losses.py` 仍保持 MimicKit 原始键名。
    """
    return {f'Disc/{key[len("disc_"):]}': value for key, value in metrics.items()}


def mix_amp_rewards(task_rewards, policy_obs, trainer, *, task_weight, disc_weight):
    """按 MimicKit `_compute_rewards` 混合任务奖励与判别奖励。

    `task_rewards` 形状 `(steps, B, 1)`、`policy_obs` 形状 `(steps*B, obs_dim)`；
    返回 `(mixed, disc)`，两者形状均为 `(steps, B, 1)`。
    """
    steps, num_envs = task_rewards.shape[0], task_rewards.shape[1]
    disc = trainer.reward(policy_obs.reshape(-1, policy_obs.shape[-1])).reshape(steps, num_envs, 1)
    return task_weight * task_rewards + disc_weight * disc, disc


def amp_ppo_class():
    """延迟构建 `AMPPPO`（首次调用时才导入 rsl_rl）。"""
    if 'AMPPPO' not in _CLASSES:
        from rsl_rl.algorithms import PPO

        class AMPPPO(PPO):
            amp_trainer = None
            amp_obs_source = None
            amp_expert = None
            _amp_batch = None

            def attach_amp(self, trainer, obs_source, expert):
                """注入判别器训练器、环境侧 rollout 缓冲与专家采样器。"""
                self.amp_trainer = trainer
                self.amp_obs_source = obs_source
                self.amp_expert = expert
                return self

            def compute_returns(self, obs):
                # rollout 已结束、PPO 尚未算 advantage：MimicKit 正是在这一步改写 reward。
                if self.amp_trainer is not None:
                    self._apply_amp_rewards()
                return super().compute_returns(obs)

            def update(self):
                info = super().update()
                if self.amp_trainer is not None and self._amp_batch is not None:
                    policy_obs, demo_obs = self._amp_batch
                    self._amp_batch = None
                    info = {**info, **disc_log_metrics(self.amp_trainer.update(
                        policy_obs, demo_obs, num_envs=self.storage.num_envs))}
                return info

            def _apply_amp_rewards(self):
                if self.amp_obs_source is None or self.amp_expert is None:
                    raise ValueError('AMP is enabled but the runtime was not attached')
                policy_obs = self.amp_obs_source.take(expected_steps=self.storage.num_transitions_per_env)
                flat = policy_obs.reshape(-1, policy_obs.shape[-1])
                demo_obs = self.amp_expert.sample(flat.shape[0])
                # MimicKit 顺序：记录 demo/replay 与归一化统计 → 再算判别奖励。
                self.amp_trainer.record(flat, demo_obs=demo_obs)
                config = self.amp_trainer.config
                mixed, _ = mix_amp_rewards(self.storage.rewards, policy_obs, self.amp_trainer,
                                           task_weight=float(config.task_reward_weight),
                                           disc_weight=float(config.reward_weight))
                self.storage.rewards.copy_(mixed)
                self._amp_batch = (flat, demo_obs)
                return self

        _CLASSES['AMPPPO'] = AMPPPO
    return _CLASSES['AMPPPO']


def register_algorithm(name='AmpPPO'):
    """把 `AMPPPO` 注册进 rsl_rl runner 模块，使 `eval(class_name)` 能解析到它。"""
    from rsl_rl.runners import on_policy_runner
    cls = amp_ppo_class()
    setattr(on_policy_runner, name, cls)
    return cls
