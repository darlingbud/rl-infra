"""判别器损失，对齐 MimicKit `mimickit/learning/amp_agent.py::_compute_disc_loss`。

    loss = 0.5 * ( BCE(agent_logit, 0) + BCE(demo_logit, 1) )
         + grad_penalty * 0.5 * ( mean(Σ‖∂demo_logit/∂obs‖²) + mean(Σ‖∂agent_logit/∂obs‖²) )
         + logit_reg * Σ W_logit²                （仅当 logit_reg != 0）

指标（同名对齐 MimicKit 的 info 键）：
`disc_loss`、`disc_grad_penalty`、`disc_agent_acc`（logit<0 的比例）、`disc_demo_acc`（logit>0 的比例）、
`disc_agent_logit`、`disc_demo_logit`、`disc_logit_loss`（仅 logit_reg != 0 时）。
"""
import torch
from torch import nn


def _input_gradient(logit, obs):
    return torch.autograd.grad(logit, obs, grad_outputs=torch.ones_like(logit),
                               create_graph=True, retain_graph=True, only_inputs=True)[0]


def discriminator_loss(discriminator, *, agent_obs, demo_obs, grad_penalty=5.0, logit_reg=0.01,
                       normalize=None):
    """返回 `(loss, metrics)`；`normalize(obs)` 可选（判别输入归一化器）。"""
    if normalize is not None:
        agent_obs = normalize(agent_obs)
        demo_obs = normalize(demo_obs)
    # 梯度惩罚需要对输入求导，因此两个批次都要保留计算图。
    agent_obs = agent_obs.detach().requires_grad_(True)
    demo_obs = demo_obs.detach().requires_grad_(True)

    agent_logit = discriminator(agent_obs).squeeze(-1)
    demo_logit = discriminator(demo_obs).squeeze(-1)

    bce = nn.BCEWithLogitsLoss()
    loss = 0.5 * (bce(agent_logit, torch.zeros_like(agent_logit))
                  + bce(demo_logit, torch.ones_like(demo_logit)))

    demo_grad = _input_gradient(demo_logit, demo_obs)
    agent_grad = _input_gradient(agent_logit, agent_obs)
    penalty = 0.5 * (torch.sum(torch.square(demo_grad), dim=-1).mean()
                     + torch.sum(torch.square(agent_grad), dim=-1).mean())
    loss = loss + grad_penalty * penalty

    metrics = {
        'disc_loss': float(loss.detach()),
        'disc_grad_penalty': float(penalty.detach()),
        'disc_agent_acc': float(torch.mean((agent_logit < 0).to(torch.float32)).detach()),
        'disc_demo_acc': float(torch.mean((demo_logit > 0).to(torch.float32)).detach()),
        'disc_agent_logit': float(torch.mean(agent_logit).detach()),
        'disc_demo_logit': float(torch.mean(demo_logit).detach()),
    }
    if logit_reg != 0:
        logit_loss = discriminator.logit_weight_square()
        loss = loss + logit_reg * logit_loss
        metrics['disc_logit_loss'] = float(logit_loss.detach())
    return loss, metrics
