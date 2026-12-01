# 会话交接

更新：2026-12-01。

## 继续工作入口

新框架项目根目录为 `rllib_framework/`；根目录 `rl_infra/`、`legacy/` 和历史文档仅为参考。根 AGENTS.md 的“新实现目录”等描述尚未更新，不应据此把新代码写回旧目录。

先阅读本目录 `spec.md`、项目 README 与 `docs/contracts/trajectory.md`。轨迹契约唯一权威来源为后者，其他文件不得重复维护契约定义。

## 最新确认

任务指标由自定义 EnvRunner 批量汇总。配置传入采集端控制计算项；GPU 上先归约有效 transition 的总和和计数，再交给 RLlib MetricsLogger，经 result 输出 TensorBoard。跨批次/runner 按计数加权，不用逐环境逐步 CPU 标量回调。具体约束记录在 spec.md 末尾。此决定尚未实现。

## 已有实现与资产

- Hydra → 配置适配 → RLlib PPO Algorithm；无 MimicTrainer。
- 入口支持迭代预算、保存恢复、TensorBoard 与统一运行输出目录。
- 当前 TensorBoard 配置仅筛选 result 中的数值指标，不控制内部采集。
- `metrics/mimic_tracking.py`：九项误差，各自为 MimicTracking 静态方法；保留统一 errors 入口。
- 真实模型位于 assets/robots：Go2 Isaac Lab URDF、Go2 MuJoCo MJCF、G1 官方 URDF 变体及网格。G1 训练变体未选定，无预转换 USD。
- 深蹲与芭蕾步位于 assets/motions/go2，每条仅 motion.npz 和 motion.sha256。
- 用户已要求删除资产 manifest 运行时依赖、mimic.yaml 和整批资产加载/校验 Python 模块。只保留真实资产，实际需要时再设计接口，不恢复旧协议或提前迁移元数据。
- 轨迹契约规定 50 Hz；contact_state 可缺失。详细字段和数值约束只查契约。

## 环境与验证

使用父项目 `.venv-rllib/bin/python`，Ray 固定 2.60.1，editable 安装本项目。环境继承 env_isaaclab 的 system site-packages，不代表独立干净环境已验证。

已验证 CartPole CPU PPO 训练、独立进程恢复及真实参数更新、TensorBoard 事件读取和配置过滤。当前四项 mimic_tracking 测试通过。

新增 `scripts/check.py` 统一运行 Ruff、Black、pytest，并拒绝重复嵌套项目目录。已按 Ray 2.60.1 Python 规则配置 Black 22.10.0 / Ruff 0.8.4，本地检查通过；GitHub Actions 工作流已创建，尚未在线运行。

未实现或未验收：MimicEnv、自定义 EnvRunner、Isaac Lab 实例化、GPU 数据通路、轨迹播放、策略导出、SuperMimic、多机。

## Git 状态

- `4137050`：独立训练入口与跟踪指标初版。
- `d5ded60`：真实资产、轨迹契约、指标拆分。
- 本次 Ray 风格检查、CI、格式整理及本交接记录尚未提交。
- `.vscode/settings.json` 为用户修改，提交任务时继续排除。

## 后续协作约束

按用户当前要求推进，不把资产整理扩展成完整加载框架；契约先收敛再实现。不要迁移旧代码或元数据来替代当前需求。工具命令明确设置 cwd，路径不再重复添加项目目录前缀；修改失败不能以旧测试通过声称完成。
