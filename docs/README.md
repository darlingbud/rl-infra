# 项目文档索引


## 阅读顺序

| 文档 | 内容 |
| --- | --- |
| [项目首页](../README.md) | 项目范围、环境要求、最短训练与验证链路 |
| [环境](environment/README.md) | 机器人资产、轨迹格式、导入与预览、任务语义 |
| [学习](learning/README.md) | 配置组合、Mimic / AMP、观测动作、RSI、恢复训练 |
| [SuperMimic 接入 Spec（草案）](learning/supermimic-integration-spec.md) | 统一 PPO / SuperMimic 的 Hydra 配置、代码边界、消融及迁移验收 |
| [SuperMimic 实现进度](learning/supermimic-implementation.md) | 已落地的配置与离线核心、测试及物理集成前置门槛 |
| [验证](validation/README.md) | 检查点导出、Isaac Lab / MuJoCo 验证与记录 |
| [PlotJuggler 数据查看](PlotJuggler数据查看.md) | Isaac / SDK / 实机 CSV 对比布局 |
| [基础设施](infrastructure/README.md) | Python 环境、服务器、日志口径、TensorBoard |
| [统一遥测日志规范](infrastructure/telemetry-spec.md) | 仿真/实机共用的会话、动作台账、单次执行与连续日志格式 |
| [网页工作台](infrastructure/workbench.md) | 本地训练看板、TensorBoard 嵌入和轨迹库 |
| [轨迹接入训练 Spec](infrastructure/mimic-training-pipeline-spec.md) | 一键下发 Mimic、日志、MuJoCo 视频和动作包交付设计 |
| [训练服务接入契约](infrastructure/mimic-training-integration-v1.md) | 双方分工、v1 API、产物回传及联调交付要求 |
| [对方训练接入交接包](../apps/training-console/handoff/README.md) | 当前已实现接口、独立 OpenAPI、Python 示例及轨迹样例 |
| [训练动画 Spec](infrastructure/mimic-epoch-preview-spec.md) | 按 epoch 回传姿态片段、自有网页循环播放及本地测试要求 |
| [部署包导出](../deployment_export/README.md) | 独立导出工具、协议支持范围和交付格式 |
| [测试](../tests/README.md) | 核心回归、离线控制测试、验收边界 |

## 代码地图

| 源码 | 职责 |
| --- | --- |
| `rl_infra/config/` | 配置组合、结构和跨字段校验 |
| `rl_infra/environment/robot/` | 资产、运动学、PD 增益、执行器公共计算 |
| `rl_infra/environment/motion/` | 轨迹读取、校验、采样、循环、生成与变换 |
| `rl_infra/environment/task/` | 任务指令、状态和终止条件 |
| `rl_infra/learning/` | 算法、AMP、观测、动作、网络、奖励、初始化、DR 和指标 |
| `rl_infra/validation/` | 仿真评估、单次实机、数据记录及离线核验 |
| `rl_infra/infrastructure/` | 服务器清单、日志、workbench 网页及训练数据读取 |
| `rl_infra/backends/` | Isaac Lab、MuJoCo 和 Unitree 平台适配 |
| `rl_infra/policy/` | 策略接口、确定性模型导出 |
| `rl_infra/cli/` | 命令行参数和入口；不另写一套训练算法 |
| `deployment_export/` | 独立离线部署包导出，不运行服务或机器人 |

配置不一定逐目录对应实现：没有独立实现就不建立空模块；DR 对 PhysX 的实际修改仍在后端。

## 当前支持边界

- Mimic 和 AMP 指令转向可以训练；MuJoCo 原生闭环及 Python 单次实机入口目前仅支持轨迹跟踪 Actor。
- 部署包导出器仅支持明确适配的 64 维无记忆 Mimic 子集，不代表 native runtime 的全部能力。
- 结构校验、模型数值对比、仿真通过、实机验收是不同阶段，不能相互代替。
- 不将局部测试通过写成收敛、动力学完全一致、硬实时或实机安全保证。

## 历史文档与本地备份

旧 `docs/` 和旧项目目录说明保存在 `backups/documentation/20261020-*/`，保留原相对路径。
每份备份包含 `SHA256SUMS`，可在备份根目录运行 `sha256sum -c SHA256SUMS` 核对内容。
论文和历史图片也在备份中，未直接删除；不要整目录覆盖回当前文档。
该目录被 Git 忽略，仅本机可恢复，不会随仓库分发，也不等于异地备份。
