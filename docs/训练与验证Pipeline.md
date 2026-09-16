# 训练与验证 Pipeline

> 历史说明：配置已归档至 `backups/deprecated/configs/pipeline/`，不属于当前训练配置。
> 下列按名称执行的命令需先审核并恢复配置，不能直接用于当前任务。

`stepping_delivery` 将一次策略交付组织成同一条可恢复流水线：

1. Phase 1：无 DR 基线训练，PPO 使用 `1e-3` 自适应学习率。
2. Phase 2：从 Phase 1 checkpoint 精修，加入 DR 课程，使用全新的 optimizer 和固定 `1e-5` 学习率。
3. 导出：checkpoint 转换为带接口清单与一致性样本的策略包。
4. Isaac Lab：训练后端闭环验证。
5. MuJoCo 同源模型验证。
6. MuJoCo 异模型 Sim2Sim 验证。
7. SDK 仿真人工验收门禁。
8. 实机人工安全门禁。

共享的轨迹、动作尺度、控制频率、训练轮数和验证时长位于：

```text
backups/deprecated/configs/pipeline/stepping_delivery.yaml
```

先检查完整命令展开，不创建目录、不启动训练：

```bash
python -m sim2real.cli.pipeline stepping_delivery \
  --run-name stepping-delivery-01 \
  --dry-run
```

启动流水线：

```bash
python -m sim2real.cli.pipeline stepping_delivery \
  --run-name stepping-delivery-01
```

状态和每阶段日志保存在：

```text
runs/pipelines/stepping_delivery/stepping-delivery-01/
├── resolved_pipeline.yaml
├── pipeline_state.json
├── phase1.log
├── phase2.log
├── export.log
└── artifacts/
```

进程中断后继续：

```bash
python -m sim2real.cli.pipeline stepping_delivery \
  --run-name stepping-delivery-01 \
  --resume
```

SDK 和实机不会被自动执行。人工完成验证后，必须登记一个真实存在的结果文件：

```bash
python -m sim2real.cli.pipeline stepping_delivery \
  --run-name stepping-delivery-01 \
  --mark-complete sdk \
  --evidence outputs/sdktest/result.json
```

实机阶段采用相同方式登记。门禁只记录证据，不向机器人发送命令。
