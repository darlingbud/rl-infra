# 核心回归测试

项目根目录运行：

```sh
.venv-tracking/bin/python -m pytest -q
```

默认覆盖严格配置、命名轨迹及关节映射、动作/观测/奖励、PPO 与 SuperMimic 更新、采样与终止、checkpoint 恢复、TorchScript/ONNX/CPU 评测、当前 v4 部署包完整性，以及基础日志/工作台行为。测试数据夹具在 `tests/support/`，不互相导入测试模块。

历史外部 checkout / 固定 LAFAN1 数据验收和旧物理审计脚本已移除；当前合成数据、仓库内轨迹、数值梯度和实际 CPU MuJoCo 回归保留。Go2 all54 数据保真及标准足端 FK 只运行一份，容差仍为1e-5m。

GPU 集成需在已配置 MuJoCo Warp/CUDA 的环境显式运行：

```sh
TRACKING_GPU_TESTS=1 python -m pytest -q tests/tracking/test_gpu_lifecycle.py tests/tracking/test_reference_residual.py
```

该组使用仓库内 G1/Go2 资产和临时输出，覆盖 FP32 eager 与 BF16 compile/graph 的训练、恢复和导出。不再依赖外部 HoloMotion checkout，也不会写固定日期的历史目录。未启用 GPU 的跳过不代表物理验收通过。

IsaacLab 两算法的有界训练/恢复/评测可显式运行 `python tools/validation/go2_shared_smoke.py --tag <唯一标记>`，使用当前公共任务配方。不会自动启动远程训练。

`tests/manual/` 不在默认收集范围，保留 Unitree SDK 离线动作与控制校验；需要 SDK/ONNX Runtime 环境。测试通过不等于策略收敛或实机验收。当前清理的变更范围见 [记录](../docs/learning/core-cleanup-20261104.md)。
