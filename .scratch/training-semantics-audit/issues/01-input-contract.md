# 01: 共同奖励输入契约贯通四组合

**What to build:** 使用者选择明确的奖励物理量后，四组合经同一配置和能力检查进入共同奖励计算；先整理现有接口，不改变公式。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] 配置明确区分名义 PD 需求力矩与实际施加力矩等输入，声明单位、坐标、来源、时刻和有效性；旧配置映射跨后端同义。
- [ ] 真实及预测提供者分别声明能力；缺失输入在仿真构造前明确拒绝，不填零、不替换公式，不扩展世界模型。
- [ ] 同状态、参考、动作和上下文得到相同奖励分项与总值；复用现有共同任务接口和真实训练入口验证四组合接线。
- [ ] 接口整理保持原有合法配置行为，记录任务语义兼容性；实施前重新核对审计基线之后的变更。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

- 已添加版本化 `go2_reference_tracking_v1` 输入声明，覆盖单位、坐标/关节序、来源、采样时刻和有效性；保留旧 `computed` / `applied` 配置映射，分别解释为名义 PD 需求力矩与实际施加力矩。Warp 的名义需求力矩现在按限幅前 PD 方程提供，奖励公式未改。
- 公开训练 preflight 逐项检查后端真实输入，以及 SuperMimic 的预测输入；能力不足在 backend build 前拒绝。应用力矩只声明为真实物理转移输入，不允许想象阶段读取仿真缓存。输入契约纳入现有 reward 配置恢复身份。
- 测试：四种算法/后端组合公开 preflight、契约声明、输入缺失拒绝和既有公共任务测试均通过。全量 `pytest -q`：489 passed、11 skipped、11 subtests passed；另有 2 个部署包测试因 worktree 外的 `../lowlevel-runtime/contracts/action-package/v1/contract.json` 缺失而失败。`git diff --check` 通过。
- 尚未完成真实四组合训练入口/物理输入验收；本次未启动训练，也未把 preflight 或 mock 结果记作真实后端验收。需后续独立 bounded 运行与数值依据完成后再勾选相应验收项。
- 合并核验（2026-11-30）：在干净的 `integration/training-semantics` 上将 `9ef666d4da0fbbbad0daab7fdf4313e3c2dedfd5` 快进合入，无冲突。`git diff --check 2850088cc785a8cc2038fb8f20c29dc1f7fc000e..HEAD` 通过；`PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_reward_input_contract.py tests/tracking/test_composable_entry.py` 为 **26 passed**。未运行真实训练。
- 尚余验收（保持未勾选）：用同一状态、参考、动作和上下文验证共同任务在四组合上的奖励分项及总值一致；通过真实训练入口核验 Mimic PPO/SuperMimic × Isaac Lab/Warp 四组合的物理输入接线，并提供独立 bounded 运行的数值证据；核实合法旧配置兼容行为并记录语义兼容性，同时复核审计基线之后的变更。公开 preflight、单元测试或 mock 不能替代这些真实验收。
