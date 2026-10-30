# Go2 / Isaac Lab 本地 smoke 验收：2026-10-30

入口与配置说明：[Go2 共享训练](go2-shared-isaaclab.md)。
本机 Isaac Sim 5.1、Torch 2.7.0+cu128，使用原 `env_isaaclab` 环境。
使用仓库已有站立与 `dstudio_diagonal_foot_taps` 轨迹，没有新增下载数据依赖。

## 最终矩阵

复现命令：

```bash
/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python \
  tools/validation/go2_shared_smoke.py --tag 20261030-go2-verified
```

完整结果：`runs/go2-isaac-20261030-go2-verified/acceptance.json`。
四环境，每组训练 32 向量步/128 真实 transition；独立评测从片段首帧开始，
恢复后继续 16 向量步到累计 48 步。四组均完成 checkpoint、含归一化的 TorchScript
Actor 导出数值对齐、优化器/replay/RSI/RNG 恢复和继续更新。

| 算法 / 轨迹 | WM 更新 | Actor / Critic 更新 | WM 最终归一化误差 | 评测存活步 / 计划步 |
| --- | ---: | ---: | ---: | ---: |
| SuperMimic / stand | 25 | 23 / 23 | 0.8680 | 37 / 500 |
| SuperMimic / dynamic | 25 | 23 / 23 | 0.8985 | 31 / 96 |
| PPO / stand | 0 | 8 / 8 | — | 36 / 500 |
| PPO / dynamic | 0 | 8 / 8 | — | 29 / 96 |

所有 loss、梯度均有限，Actor 梯度非零。四次独立评测均因足端误差阈值提前结束；
每次的四个确定性试验均得到相同存活步数。评分分母保留全部计划片段，失败尾部为零。
**这里只验收短闭环，策略尚未学会动作，不能用这些数字比较算法最终优劣。**

真实/想象任务重构对原生 PhysX readout 的训练期最大误差：

- Actor：1.19e-7；Critic：2.35e-6。
- 奖励：4.03e-7；足端 FK：3.73e-7 m。
- 硬终止与 reset 前状态捕获逐步检查；PPO 不创建世界模型或 replay。

额外使用默认 Actor `[512,256,128]`、Critic `[512,512,256]`、世界模型
`[512,512,256]`、3 步模型窗口、8 步想象、128 批量，在动态轨迹上运行 32 向量步。
仅将环境数改为 4、总预算改为两轮、预热改为 8 步/2 个模型更新。
结果保存在 `runs/supermimic_go2/20261030-default-net-qualified/training_result.json`：
WM/Actor/Critic 更新 25/23/23，最终 WM 误差 1.0419，Actor 梯度 1.2925，
全部有限，checkpoint 和导出通过。随后恢复到累计 48 向量步，更新数为 41/39/39；
同时验证把归一化配置纳入恢复契约，参数变化会被拒绝。

## 离线回归与限制

`HOLOMOTION_SOURCE` 指向固定来源 checkout，执行 `tests/{tracking,config,learning,policy}`：
**216 passed、20 skipped**。包含 17 项新增 Go2 测试、来源独立 golden、窗口不跨 reset、
模型局部坐标不变性、模型冻结/Actor 反传、精确残差目标条件、超时 bootstrap、
PPO/SM 共用网络初值、拒绝未支持组合。
跳过项是显式 opt-in GPU / 真实 G1 数据测试，本次没有把跳过视为通过。
日志为 `runs/go2-isaac-smoke-20261030/final-regression.{log,xml}`。

首轮接入限定无 DR、无辅助 wrench、静态限幅 IdealPD、单帧 FP32；
来源 G1 的 CLI gate、长训练质量、平台服务 adapter 和真机部署验收仍独立保留。
PhysX 产生了 URDF 固定转子视觉引用警告；本次实际关节、足端几何、奖励与有限状态检查通过。
不据此宣称视觉资产引用已修复。
