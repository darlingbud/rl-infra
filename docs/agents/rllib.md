# RLlib 开发约定

## 参考实现

- 以 `pyproject.toml` 中固定的 Ray 版本为准；查阅对应 tag 的源码与文档，避免混用 master 或旧 API 栈。
- 开发前阅读对应版本的 `rllib/algorithms/ppo/`，沿用其文件组织、类名、配置方法和扩展方式。
- 上游规范用于指导 `rl_infra/` 中的 RLlib 接入代码；发生冲突时，以用户指令和本仓库约定为准。

参考入口：

- [Ray 贡献与代码规范](https://docs.ray.io/en/latest/ray-contribute/getting-involved.html)
- [RLlib 新 API 栈](https://docs.ray.io/en/latest/rllib/new-api-stack-migration-guide.html)
- [PPO 参考实现（当前固定版本）](https://github.com/ray-project/ray/tree/ray-2.60.1/rllib/algorithms/ppo)

## 组件职责

- CLI 加载 Hydra 实验配置，构建 Algorithm，并管理运行预算、保存时机和退出。
- 配置适配层将完整实验配置转换为 AlgorithmConfig；远程组件由 RLlib 在目标进程创建。
- Algorithm 拥有每轮训练时序：采样、数据存储、更新和权重发布。
- EnvRunner 拥有采样与交互数据提交；环境和任务组件封装后端差异及任务计算。
- RLModule 定义策略、价值网络和可选世界模型的前向计算。
- Learner 拥有损失、优化器和参数更新；学习端扩展遵循 LearnerGroup 的同步机制。
- PPO rollout 按策略版本和训练轮次消费；世界模型 replay 独立管理长期轨迹及序列边界。
- 保存恢复使用 RLlib 的组件状态与检查点扩展接口，覆盖自定义 replay、计数器及随机状态。

## 组织与实现

- PPO 复用官方实现；SuperMimic 放在 `algorithms/supermimic/`，按需提供 `supermimic.py`、`torch/supermimic_torch_learner.py`、`torch/supermimic_torch_rl_module.py` 和测试。
- 自定义采集组件放在 `env_runners/`，环境接入放在 `envs/`；共享任务计算与仿真实现保留在各自领域模块。
- 单卡先使用本地组件；组件的数据、状态和权重版本边界应支持后续远程运行。
- 同一 Algorithm 使用共同训练编排；后端选择发生在环境及适配对象构建处。
- 优先公开扩展接口。使用上游内部接口时，就近记录原因、版本依赖，并提供兼容性验证。
- Python 使用 Black 风格、PEP 8 导入顺序和 Google 风格 docstring；修改范围保持局部一致。
- 普通导入放在文件顶部；必须在仿真应用启动后导入的模块，就近说明初始化顺序约束。

## 完成条件

- 配置可构建所选组件；相关测试验证真实参数更新、保存恢复和策略导出重载，而非仅验证转发调用。
- 修改采集路径时检查批量 GPU 数据布局、设备迁移及终止/截断语义。
- 修改分布式更新时检查策略版本、全局统计和各 Learner 的一致更新步数。
- 报告已运行的验证与尚未验收的后端；单卡通过不代表多机通过。

## 接入证据与状态所有权

新增采集、episode 或编排职责前，按新项目 `docs/development-workflow.md` 完成固定版本最小接入实验与状态所有权记录；据此决定复用范围。审核第三方接口问题须使用项目固定环境复现。
