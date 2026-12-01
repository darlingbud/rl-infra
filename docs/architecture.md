# 当前代码地图

本页描述代码位置，不对架构合理性或实现质量作保证。入口分派与依赖关系应从链接的源码继续核对。

| 路径 | 当前职责与阅读起点 |
| --- | --- |
| [cli/train.py](../rl_infra/cli/train.py) | 将 Go2 参考跟踪交给 go2_shared 组合入口；保留隔离的 G1 tracking_shared source 与 ohmyamp 路线；其余支持项使用 RSL runner 和 Isaac Lab |
| [config/experiment.py](../rl_infra/config/experiment.py) | 实验配置组合、资源解析与快照 |
| [configs/](../configs/) | 实验配方及配置分组，experiment/ 是命令选择入口 |
| [environment/](../rl_infra/environment/) | robot、motion、task 的数据与行为实现 |
| [learning/](../rl_infra/learning/) | 算法、训练运行流程、观测、动作、奖励、初始化、随机化和指标 |
| [model/](../rl_infra/model/) | 模型实现 |
| [backends/](../rl_infra/backends/) | 各物理引擎及设备的适配实现 |
| [policy/](../rl_infra/policy/) | 策略描述与导出实现 |
| [validation/](../rl_infra/validation/) | 评估与记录实现；具体支持范围以所选入口检查为准 |
| [infrastructure/](../rl_infra/infrastructure/) | 工作台及训练数据、服务器相关工具 |
| [deployment_export/](../deployment_export/) | 动作包生成、官方 verifier 调用及归档 |
| [apps/training-console/](../apps/training-console/) | 独立 Python 工程，包含控制台后端、UI、契约与部署配置 |
| [tests/](../tests/) | 按领域组织的回归测试 |
| [third_party/](../third_party/) | 外部实现、协议与归属资料，不能当作本仓库自有模块重写 |

## 需要继续核对的架构问题

动作包的模型转换、参考读取和 runtime 描述构造集中在 export.py；冻结、校验、归档顺序还被控制台重试路径使用。后续重构需先确认这两个调用方的失败行为，再决定 module 的 seam。当前不新增 interface 或 adapter。

旧规格、阶段进度和验收说明已删除。需要调查历史时使用 Git 历史；历史结果不能直接推断当前版本能力。
