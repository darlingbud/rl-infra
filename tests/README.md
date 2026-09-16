# 测试布局

旧项目 `tests/` 保留原位置和执行方式。本工作区分类目录用于后续迁移：

- `config/`：配置组合与启动前校验。
- `policy/`：观测、历史、动作与导出一致性。
- `motions/`：轨迹格式与适配。
- `curricula/`：课程评估、升级和恢复。
- `learning/`：训练接入与恢复语义；算法内部测试继续放在 `third_party/rsl_rl/tests/`。
- `backends/`：各后端短运行与接口对比。
- `artifacts/`：Bundle、哈希与发布保留。
- `integration/`：迁移等价和端到端验证。

目录骨架不表示相关测试已经实现。
