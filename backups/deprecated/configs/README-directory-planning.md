# 已归档：配置目录结构确认阶段说明

当前仅调整目录层级，**尚未更新 Hydra defaults、配置组 package、代码和测试引用**。
整体引用迁移尚未完成；RSI 已独立到 `learning/rsi`，对应代码已适配。
本地训练、播放预检查及依赖配置组合的工具暂不保证可用。
服务器现有独立快照和正在运行的训练不受此次本地整理影响。

## 目录结构

```text
configs/
├── config.yaml
├── README.md
├── experiment/                 # 仅 default.yaml，统一实验组合
├── environment/
│   ├── robot/                  # 模型与执行器
│   ├── motion/                 # 参考轨迹设置
│   ├── sim/                    # 仿真物理参数
│   └── task/                   # 任务、终止规则
├── learning/
│   ├── observation/
│   ├── action/
│   ├── reward/                 # 仅 default.yaml：ZEST + 足滑/接触力惩罚
│   ├── algorithm/
│   ├── network/
│   ├── train/
│   ├── rsi/                    # 参考起始帧采样
│   ├── dr/
│   │   ├── randomization/      # DR项目与范围
│   │   └── curriculum/         # default：统一升级，20 级，每级 5%
│   └── motion_curriculum/      # 重力等动作难度课程
├── validation/
│   ├── evaluation/
│   ├── deployment/
│   └── collection/
└── infrastructure/
    └── machine/                # 计算设备与运行路径
```

## 等目录确认后再处理

参考状态初始化配置统一放在 `learning/rsi/default.yaml`，组合为顶层 `rsi`：`start_mode`、`alpha`、
`base_temperature`、`uniform_floor_weight`，此层级的代码已适配。
采用逐帧 ZEST 风格 RSI，详见 `docs/adaptive_rsi.md`。
`bundle`、`required_profile`、`loop_mode`、`loop_stationary_s` 保持在 `motion` 外层。
RSI 负责选择参考起始帧；选帧后叠加的随机状态扰动仍属于 DR，不混入 RSI。
初始化扰动暂不实现，旧 `learning/initialization/` 已归档到
`backups/deprecated/configs/initialization/`，不再由当前实验引用。

- 更新 Hydra 配置组路径和 package，使最终配置字段、训练参数保持一致。
- 更新代码、测试、脚本和文档中的配置引用。
- 初始化扰动的具体参数目前仍有部分位于 DR 配置或实验覆盖中；本次仅移动初始化课程文件，未拆分参数。
- 内部字段仍保留原名，例如 `randomization.capability`、`curriculum`。
- 验证新旧配置解析结果一致，再恢复本地入口的可用性。

旧 `pipeline/` 和轨迹导入规则 `imports/` 已归档至
`backups/deprecated/configs/`，不再纳入当前配置层级。
