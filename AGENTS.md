# 仓库工作约定

- 主智能体使用当前会话选择的模型。
- 实现子智能体使用 OpenCode 的 `opencode-go/gpt-6-luna`，推理强度 `medium`；难以解决的问题可以使用 Codex。
- 规划、实现与审核流程按所调用的 skill 执行。

## Agent skills

### Issue tracker

规格和任务使用本地 Markdown，位于 `.scratch/<feature>/`。见 `docs/agents/issue-tracker.md`。

### Triage labels

使用五个默认状态标签，通过 `Status:` 记录。见 `docs/agents/triage-labels.md`。

### Domain docs

单一上下文：根目录 `GLOSSARY.md` 与 `docs/adr/`。见 `docs/agents/domain.md`。

### RLlib

新增或修改 RLlib 接入、PPO/SuperMimic 算法、采集与学习组件，或将现有训练流程迁入 RLlib 时，先阅读 `docs/agents/rllib.md`，按其组件职责与参考实现组织代码。

### 重构边界

`rl_infra/` 是重新搭建的新实现；`legacy/rl_infra/` 是历史参考，不参与包发现。仅在当前任务需要时迁入配置解析、工具或装配代码，并同步调整引用和测试。旧 `tests/` 尚未迁移，不能作为新框架已经实现的证据。
