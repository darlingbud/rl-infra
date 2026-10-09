"""Actor 动作标准差的模式解析。

把配置里的写法（名称或数字）统一成三种模式之一：

    fixed / 0     固定标准差：等于 init_noise_std，不参与学习（探索幅度恒定）
    constant / 1  可学习，但所有动作共享同一个标量
    variable / 2  可学习，每个动作独立一个参数（默认，与历史行为一致）

训练侧的 log_std 参数形状与是否可学由 rsl_rl 的 ActorCritic 按这里返回的模式决定。
"""

MODES = ("fixed", "constant", "variable")
ALIASES = {"0": "fixed", "1": "constant", "2": "variable"}


def resolve_noise_std_mode(value) -> str:
    key = ALIASES.get(str(value).strip().lower(), str(value).strip().lower())
    if key not in MODES:
        raise ValueError(
            "noise_std_mode must be one of fixed/constant/variable (or 0/1/2), got %r" % (value,))
    return key


def log_std_size(mode: str, num_actions: int) -> int:
    """log_std 参数的宽度：共享标量模式为 1，其余为动作维度。"""
    return 1 if resolve_noise_std_mode(mode) == "constant" else int(num_actions)


def log_std_trainable(mode: str) -> bool:
    """只有 fixed 模式的标准差不参与学习。"""
    return resolve_noise_std_mode(mode) != "fixed"
