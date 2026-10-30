# 配置入口

从 `config.yaml → experiment/<名称>.yaml → 子配置 → 命令行覆盖` 组合并校验。
默认 Mimic 不自动选择轨迹；AMP 转向和强扰动站立分别使用 `amp_yaw_turn`、`mimic_stand_robust`。

新增 `supermimic_g1_reference` / `ppo_g1_reference` 共享配置与离线核心，
当前尚未开放物理训练入口；能力边界见 [实现进度](../docs/learning/supermimic-implementation.md)。

| 分类 | 内容 |
| --- | --- |
| `environment/` | robot、motion、sim、task |
| `learning/` | algorithm、network、observation、action、reward、initialization、DR、训练参数 |
| `validation/` | evaluation、deployment、collection |
| `infrastructure/` | machine、logging、服务器清单 |
| `experiment/` | 完整训练方案组合 |

参数语义及命令见 [学习指南](../docs/learning/README.md)，日志见 [基础设施指南](../docs/infrastructure/README.md)。
具体数值以 YAML 和检查点旁的冻结配置为准，不用旧文档或当前配置替换已训练接口。

单帧、仅历史、仅未来和历史＋未来输入分别保存在 observation group 与 Go2 Mimic 实验入口中；
默认 Mimic 保持 64D。G1 的轨迹编码器方案另存为 `reference_*` 预设。
维度、时间偏移与组合命令见 [观测预设](../docs/learning/observation-presets.md)。
