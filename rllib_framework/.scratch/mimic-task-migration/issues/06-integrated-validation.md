# 06: 联合验收与条件允许的 Isaac Lab 检查

**What to build:** 联合验证全部任务行为，提供可复查的分项证据，并按实际条件检查真实后端接入。

**Blocked by:** 04, 05

Status: ready-for-human

- [x] 联合运行配置加载、轨迹采样、参考推进、奖励、失败、结束、重置与日志；检查 final observation 和 episode 边界一致性（任务状态为合成回放，仅属接口联合验证）。
- [x] 验证自适应采样反馈、末帧与时间上限重叠、独立槽位历史清理及日志完整性（合成状态；见联合验收报告）。
- [ ] 具备依赖、设备及后端接入时执行 Isaac Lab 真实短交互，记录形状、dtype、设备、采样计数及数据搬运位置。
- [x] 分别报告已实现、独立验证、真实集成验证及未验收项，并给出复现命令和实际结果。
- [x] 不以替身测试冒充 GPU 或真实后端通过，不要求 PPO 更新、收敛、完整恢复、导出或四种组合闭环。

联合验收记录：[integrated-validation.md](../integrated-validation.md)。

## Comments

2026-12-01：新增基于真实项目 Go2 NPZ 与 Isaac Lab URDF 名称的可复查接口联测。脚本显式注入 `motion.paths`，验证 50 Hz runner、失败奖励、独立 reset、完整时长 RSI 反馈、末帧与超时重叠，以及批量指标经 RLlib `MetricsLogger` 写入 TensorBoard。合成回放用 `synthetic` source 单独记录，不能解释为真实状态。项目专用环境全量检查 69 tests passed。虽可发现 IsaacLab/IsaacSim 包且 CUDA 可用，当前无 `omni` runtime 与 MimicEnv/backend adapter，真实短交互保持未验收；本票等待真实后端接入后再完成。
