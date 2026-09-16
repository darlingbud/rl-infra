# keyframe_kuabu 实验

新建关键帧跨步实验，使用独立配置组合：`experiment=keyframe_kuabu`。配置入口为 `configs/experiment/keyframe_kuabu.yaml`，输出目录为 `runs/keyframe_kuabu/<run>/`。

## 初始设置

| 项目 | 配置 |
|---|---|
| 任务 | 通用 `joint_tracking`，不包含踏步专用相位或接触奖励 |
| 机器人 | `go2_dual`，分别声明MuJoCo MJCF与Isaac Lab URDF共享资产 |
| 轨迹 | `motion/keyframe_kuabu.yaml`，v1 training包路径待指定 |
| 起始帧 | adaptive，按失败统计采样；`motion.loop_mode=repeat`，末帧继续，不重置机器人 |
| 初始化扰动 | 关节角 ±0.02 rad；几何检查拒绝采样，最多 5 次 |
| 观测 | stepping_mimic，4帧term-major历史，Actor336/Critic360维，running归一化 |
| 动作 | reference_residual，tanh，scale 0.5（最大残差约±0.5 rad），最终目标受资产限位约束 |
| 奖励 | `zest_kuabu_strict_feet`：足端固定单核sigma=1cm、权重4；关节位置权重3；新增关节速度权重0.5；共13项且乘控制dt |
| 动力学 DR / 课程 | 动力学 DR 关闭；初始化扰动课程为 500～2000 次 PPO 迭代线性递增 |
| 网络 / 算法 | Actor/Critic隐藏层512/256/128，ELU；PPO其余参数保持不变 |
| 恢复 | 默认none，从头训练 |

这些是可配置的实验初值，不是已验证的跨步训练参数。episode默认10秒。
当前实验显式覆盖为闭合循环；其他实验默认按数据包 manifest 执行，不从名称推断。

奖励公式与数据语义见[ZEST通用奖励](ZEST通用奖励.md)。Go2默认keybody为四个足端，轨迹必须提供其位置和姿态；仅含基座的最小训练参考不足以使用ZEST。无需已知接触标签，未知contact可以保留。

当前实验参数覆盖与世界系足端语义见[kuabu严格足端奖励](kuabu严格足端奖励.md)，共享ZEST配置保持不变。

当前代码支持非循环运动和整段原地闭合循环。若跨步循环带有跨周期平移/转向，现有后端会拒绝，需要先实现对应参考变换。
循环恢复及与旧训练的其他差异见[与原地踏步mimic对照](与原地踏步mimic对照.md)。

## 使用

```bash
# 查看并校验实验配置
sim2real-config experiment=keyframe_kuabu

# 选定新资产和新轨迹后预检，以下路径为占位示例
sim2real-train --preflight experiment=keyframe_kuabu \
  robot.asset_manifest=assets/robots/go2/NEW/asset_manifest.json \
  motion.bundle=assets/motions/keyframe_kuabu/training-v1

# GPU服务器短训练
sim2real-train --run-name smoke-001 experiment=keyframe_kuabu \
  robot.asset_manifest=assets/robots/go2/NEW/asset_manifest.json \
  motion.bundle=assets/motions/keyframe_kuabu/training-v1 \
  train.num_envs=16 train.iterations=2 train.save_interval=1
```

已配置MuJoCo与Isaac Lab两套模型，详见[双后端模型配置](双后端模型配置.md)。尚未绑定 training 轨迹，也未启动训练；source轨迹还需面向训练模型补全FK和验证。独立环境安装及轨迹准备见[最小训练链路](最小训练链路.md)。
## 随机参考帧初始化

默认同时启用安全关节角扰动，参数和几何检查限制见 [初始化扰动](初始化扰动.md)。

`motion.start_mode=adaptive`：每个环境在首次初始化及后续重置时按失败统计分布独立采样参考帧，
并恢复该帧的基座位姿、线/角速度、关节位置和速度。当前闭合循环在末帧后继续运行到失败或时间上限。
这是新启动训练的默认值；修改配置不会改变已运行进程。
