"""指标分组：组就是指标键的第一段前缀。

`Disc/loss` 属于 `Disc` 组、`Tracking/foot_position_rms_m` 属于 `Tracking` 组；
rsl_rl 原生 loss 键（`value_function` / `surrogate` / `entropy` 等）没有前缀，归入 `Loss` 组
（与基础 runner 的 `key if "/" in key else f"Loss/{key}"` 规则一致）。

因此"按任务选择日志项"只需要在配置里写组名（或 `all`），新增指标不需要维护映射表；
新前缀若没登记进 `GROUPS`，运行时会提示一次，避免指标悄悄不出现在任何档位里。

本模块不导入 torch：配置校验层（`rl_infra.config.experiment`）需要复用组清单。
"""

# 各组 = 本仓与 rsl_rl 可能发出的键前缀。新增指标前缀时补到这里。
GROUPS = (
    # 本仓（环境 / 训练诊断）
    'Assistance', 'Backend', 'Base', 'Control', 'Disc', 'Episode', 'FootAmplitude', 'Loss', 'Motion',
    'Odometry',
    'Randomization', 'Reference', 'Reset', 'Reward', 'RewardPercent', 'Sampling', 'Task', 'Termination', 'Tracking',
    # rsl_rl 基础 runner 自己的标量
    'PPO', 'Perf', 'Policy', 'Rnd', 'Train',
    # Go2 shared model-based runtime
    'WorldModel', 'Imagination', 'Replay', 'Normalization', 'Diagnostics', 'Evaluation',
)

ALL = 'all'

# 无前缀的损失键归入的组。
DEFAULT_GROUP = 'Loss'


def group_of(key):
    """指标键 → 组名。无前缀键（rsl_rl loss 键）归入 `Loss`。"""
    head, sep, _ = key.partition('/')
    return head if sep else DEFAULT_GROUP


def select(metrics, groups):
    """按组过滤指标；`groups` 含 `all` 时原样返回，`iteration` 这类非指标标量始终保留。"""
    if ALL in groups:
        return dict(metrics)
    wanted = set(groups)
    return {key: value for key, value in metrics.items() if '/' not in key or group_of(key) in wanted}


def keeps(tag, groups):
    """单个标量标签是否应写出（供 writer 过滤器使用）。"""
    return ALL in groups or '/' not in tag or group_of(tag) in set(groups)


def unknown_groups(metrics, groups=GROUPS):
    """出现但未登记进 `GROUPS` 的组名；非空即说明有新指标没进任何档位。"""
    known = set(groups)
    return sorted({group_of(key) for key in metrics if '/' in key and group_of(key) not in known})
