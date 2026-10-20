"""AMP（Adversarial Motion Priors）判别器：网络、判别输入、损失、奖励与训练。

实现细节对齐 MimicKit（`mimickit/learning/amp_model.py`、`amp_agent.py`、
`mimickit/envs/amp_env.py`），差异处在本包各模块 docstring 中标注。

四元数约定：本仓库 wxyz（MimicKit 为 xyzw），语义逐位对应。
"""
from rl_infra.learning.amp.discriminator import AMPDiscriminator
from rl_infra.learning.amp.features import compute_disc_obs, disc_obs_frame_dim
from rl_infra.learning.amp.losses import discriminator_loss
from rl_infra.learning.amp.normalizer import RunningNormalizer
from rl_infra.learning.amp.replay import ReplayBuffer
from rl_infra.learning.amp.reward import combined_reward, discriminator_reward

__all__ = ['AMPDiscriminator', 'RunningNormalizer', 'ReplayBuffer', 'compute_disc_obs',
           'disc_obs_frame_dim', 'discriminator_loss', 'discriminator_reward', 'combined_reward']
