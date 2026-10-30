# 测试与验收

在已配置训练依赖的环境、项目根目录运行：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

默认使用 importlib 模式，不收集 `manual/`。覆盖配置预检、动作/观测、策略契约与导出、
轨迹格式、网页工作台路由和本地日志读取，以及独立部署包的完整性和拒绝条件。导出测试使用小型合成 ONNX 模型；
需要 onnx/onnxruntime，缺失导致的跳过不能当成导出功能通过。

离线实机控制测试不连接机器人，但导入需要 Unitree SDK2 和 ONNX Runtime：

```bash
/home/donquiheto/miniconda3/envs/deploy/bin/python -m unittest tests.manual.test_onnx_real -q
```

`manual/test_unitree_joints.py` 另检查官方物理关节限位。
`learning/audit_*.py` 是显式调用的物理验收脚本，不随普通单测自动运行。
测试通过只证明所覆盖行为，不等于完整 GPU 训练、策略收敛或实机安全验收。
验证阶段划分见 [验证指南](../docs/validation/README.md)。

旧测试与旧文档备份是本地历史材料，不应自动恢复到默认测试发现路径。

Go2 / Isaac Lab 共享任务的有界 GPU smoke：

```bash
python tools/validation/go2_shared_smoke.py --tag my-go2-smoke
```

使用 Isaac Lab 环境的 Python；参数、输出与当前范围见 [Go2 说明](../docs/learning/go2-shared-isaaclab.md)。
