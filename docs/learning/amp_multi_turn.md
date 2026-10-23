# AMP 随机转身与静止

`experiment=amp_multi_turn` 对齐 `OhMyAMP_MultiTurn` 当前源码的训练行为，使用独立的
IsaacLab ManagerBased 环境和已安装的 RSL-RL 5.0.1。原有 `mimic`、
`mimic_stand_robust`、`amp_yaw_turn` 的配置、Direct 环境和仓库内 RSL-RL 3 分支保持原样。
统一的训练入口仅根据实验类型分派，不修改全局 Gym 注册，也不替换公共算法。

只迁入源工程必要的任务逻辑、AMP 特征和训练钩子。机器人复用仓库内同一份 Go2 URDF/网格；
判别器网络复用已有实现；通用奖励、观测、动作、重置和事件调度直接使用 IsaacLab。
参考状态预计算为一个约 164 KiB 的压缩文件，训练不依赖原工程或 `unitree_rl_lab` 的安装路径。

## 对齐的配置与执行语义

配置仍按 `environment / learning / infrastructure` 分组；本实验使用独立 profile，
不继承 `amp_yaw_turn` 的奖励、初始化或随机化。参数均在 YAML 中，可通过 Hydra 覆盖。

| 项目 | 与源实现一致的设置 |
| --- | --- |
| 仿真 | 0.005 s × decimation 4，控制频率 50 Hz，episode 12 s，环境间距 2.5 m |
| 机器人 | 原 URDF，胶囊替换，自碰撞，solver 8/4，软关节限位 0.9 |
| 执行器 | Unitree DelayedPD，Kp=25、Kd=0.5；X1=13.5、X2=30、Y1=20.2、Y2=23.4 的力矩转速包络 |
| 初始状态 | z=0.3442；hip/thigh/calf 为 0/0.78/-1.43；关节位置重置乘 0.95–1.05 |
| 动作 | 默认姿态偏移 + 0.25 × action；无额外 tanh 或目标限幅；每回合采样固定 0–2 控制步延迟 |
| Actor | 44 维：command、角速度、重力、相对关节位置/速度、实际延迟后的 last_action |
| Critic | 同一个带噪 policy 44 维块 + 特权信息 19 维，共 63 维；actor/critic 均无运行归一化 |
| 观测噪声 | 均匀噪声；角速度 ±0.1、重力 ±0.05、关节位置 ±0.005、关节速度 ±0.25 |
| 网络 | actor/critic 各 512/256/128、ELU；初始 std=0.5，每关节一个直接学习的 std 参数 |
| PPO | rollout 48，epochs 5，mini-batches 4，lr=3e-4 固定，gamma=0.99，lambda=0.95，clip=0.2，entropy=0.005，value coef=1，梯度上限 1 |
| AMP 输入 | 每帧 49 维，10 帧共 490 维；每帧自身 heading 坐标，保留 env-local root xyz；历史按旧到新排列 |
| 专家采样 | stand/m60/p60 权重 0.3/1/1，站立约 13%；离散结束帧，片段开始用首帧补齐，不跨片段 |
| 判别器 | 256/128 ReLU，Adam lr=3e-5、weight decay=1e-4，batch=4096，replay=65536，每步最多推入 128 个随机样本 |
| 风格奖励 | `4 * -log(clamp(1-sigmoid(D), min=1e-4))`；总奖励为 task + 0.2 × style |
| 判别器损失 | BCE + 20 × 双侧 gradient penalty；配置 logit_reg=0.2，保留源工程的梯度行为，见下文 |

任务奖励完整保留以下 14 项。权重交由原来的 RewardManager 统一乘控制周期 0.02，
不再手动换算或混入仓库其他实验的奖励。力矩、动作变化、关节速度等保留源实现的求和定义。

| 奖励项 | 权重 | 参数 |
| --- | ---: | --- |
| track_yaw | 3 | std=0.25 |
| track_yaw_rate | 3 | std=0.15 |
| reached | 8 | std=0.08 |
| overshoot | -1.5 | 只惩罚沿指令方向超转 |
| still_after_completion | -1.2 | completed 后的关节速度平方和 |
| success_bonus | 100 | 成功终止步 |
| lin_vel_z | -2 | |
| ang_vel_xy | -0.05 | |
| flat_orientation | -1 | |
| joint_acc | -2.5e-7 | |
| joint_torque | -1e-5 | applied torque 平方和 |
| action_rate | -0.05 | 延迟后动作的变化平方和 |
| joint_limit | -10 | 软关节限位 |
| undesired_contacts | -0.1 | 非足端接触，阈值 1 N |

启动随机化保持源顺序：材质 static 0.6–1.5/dynamic 0.5–1.3/restitution 0–0.2、
质量 0.9–1.1、独立惯量 0.6–1.4、base CoM x ±0.05、PD gains 0.9–1.1、
关节 damping 0–0.4/armature 0–0.02/friction coefficient 0–0.02。
这些物理参数每个环境只在启动时采样。速度 push 每 2–10 s 重设 xy 为 ±0.3 m/s；
躯干外力 burst 为 20–60 N、持续 0.2 s、间隔 4–8 s，以 0.1 s tick 调度。
根位置重置 xy ±0.03 m，初始速度为零。事件继续使用 ManagerBased 原本的执行时机。

转向指令包含共享方向的目标转角与 10–90°/s 速率。转角上限按 `min(360, 9*速率)` 度截断。
课程默认开启，累计全部环境的重置次数 N，按
`f = 0.5 + 0.5 * min(N/600000, 1)` 同时缩放转角上下界；速率范围保持不变。
累计 yaw 不环绕，沿正确方向转够才将参考速率归零。
误差 ≤4° 且 yaw 速率 ≤0.20 rad/s 持续 5 步后锁存 completed；
随后最近 50 步至少 90% 满足低 yaw 速率及关节速度范数 ≤1.5 rad/s，成功终止。

## 启动训练

在 IsaacLab Python 环境、仓库根目录执行。运行目录必须是新名字。

```bash
python -m rl_infra.cli.train --preflight experiment=amp_multi_turn

# 有预览窗口的长期训练；课程默认开启，这里显式写出
python -u -m rl_infra.cli.train --gui --run-name multiturn-source-v1 \
  experiment=amp_multi_turn \
  train.num_envs=1024 train.seed=42 \
  train.iterations=20000 train.iteration_mode=total \
  task.command.curriculum=true
```

源代码默认 4096 环境；上例按本机与源历史运行使用 1024。
环境数会影响每轮样本数与判别器更新次数：1024/2048/4096 环境分别为每轮 12/24/48 次，
不要把不同环境数的相同 iteration 当成相同训练量。
源工程使用随机初始 episode 时钟，本实验保持 `train.randomize_initial_episode_length=true`。

后台无窗口训练可使用：

```bash
mkdir -p outputs
nohup python -u -m rl_infra.cli.train --run-name multiturn-source-headless-v1 \
  experiment=amp_multi_turn train.num_envs=1024 train.seed=42 \
  train.iterations=20000 train.iteration_mode=total \
  task.command.curriculum=true \
  > outputs/multiturn-source-headless-v1.log 2>&1 < /dev/null &
echo $! > outputs/multiturn-source-headless-v1.pid
```

训练目录为 `runs/amp_multi_turn/<run>/`，包含配置及来源哈希、运行时版本、
实际观测维度、IsaacLab 环境/agent 配置、TensorBoard 和源格式检查点。
指标沿用源工程，例如 `Metrics/turn/completed`、`Metrics/turn/success`、
`Episode_Termination/task_success`、`Loss/style_reward_mean` 与 `Loss/disc_loss`。

```bash
tensorboard --logdir runs/amp_multi_turn --port 6006

# 小规模完整链路测试，不用于评估学习效果
python -m rl_infra.cli.train --run-name multiturn-source-smoke \
  experiment=amp_multi_turn train.num_envs=8 train.iterations=2

# 恢复源格式检查点；additional 表示再执行指定轮数
python -m rl_infra.cli.train --run-name multiturn-source-resume \
  experiment=amp_multi_turn train.num_envs=1024 \
  train.resume_mode=full train.checkpoint=/absolute/path/model_5000.pt \
  train.iteration_mode=additional train.iterations=1000
```

之前迁移版的 RSL-RL 3 检查点与此训练路径不兼容，应另起 run 从头训练；原文件仍保留。
当前接入范围是源训练及检查点恢复，仓库原有 export/play/MuJoCo 部署入口仍服务原有策略契约，
不能直接用于这个 RSL-RL 5 检查点。

## 复现边界

这里保留了会影响结果的源行为，而没有顺手修改算法：

- 原 `get_logit_weights()` 在 no_grad 中创建 view，logit_reg 项不向 head weight 传播梯度。
  本实验保留同样的数值与梯度；Adam 的 weight decay 仍生效。
- 源检查点保存 actor、critic、PPO optimizer、判别器及其 optimizer、判别器归一化；
  不保存课程重置计数、replay buffer、随机数或仿真状态。`full` 按这个源格式恢复，
  不代表逐步精确续跑；课程会随新环境重新开始。
- 完成锁存后，停止检查不再重新要求角度误差回到阈值内；成功与物理失败可能同时为真。
- 命令更新保持在奖励和终止计算之后；自动重置之后再更新 AMP 历史。没有改变这两个时序。
- 源历史 v3 从 `model_3400.pt` 继续训练，并不是相同 seed 的从零基线。
  当前从头训练可对齐当前代码，不能直接承诺复现其历史曲线或最终成功率。

RSL-RL、IsaacLab 与 IsaacLab RL 的版本固定在实验配置中。运行快照另外记录具体依赖版本。
升级依赖、修改环境数或 warm-start 路径后，需要重新验证。

## 数据重建与独立对照

`assets/motions/amp_multi_turn/motion.npz` 包含三个 299×49 float32 原始状态数组及名称顺序。
数据由源库直接生成，包含源 PKL 解码、差分速度与 FK 的结果，不经过本仓库的二次重算。
清单记录三份输入、源 Python 文件、原 URDF 和产物的 SHA-256；预检验证资产哈希与时间网格。

重建只需要显式提供原工程，输出目录应不存在：

```bash
python -m rl_infra.cli.prepare_multi_turn \
  --source /home/zdhuubng/AMPGo2/OhMyAMP_MultiTurn \
  --output /tmp/amp-multi-turn-reference
```

普通测试不依赖外部源工程或启动仿真：

```bash
python -m pytest -q tests/config tests/learning tests/motions
```

另提供两组直接与原工程比较的独立审计。必须在新的 IsaacLab Python 进程运行，
避免将 RSL-RL 3 与 5 混入同一解释器。GPU 对照两次捕获应串行执行。

```bash
python tests/manual/multi_turn_reference.py \
  --source /home/zdhuubng/AMPGo2/OhMyAMP_MultiTurn \
  --output outputs/amp-audit/reference.json

python tests/manual/multi_turn_environment.py source \
  --source /home/zdhuubng/AMPGo2/OhMyAMP_MultiTurn --output outputs/amp-audit/env
python tests/manual/multi_turn_environment.py merged \
  --source /home/zdhuubng/AMPGo2/OhMyAMP_MultiTurn --output outputs/amp-audit/env
python tests/manual/multi_turn_environment.py compare --output outputs/amp-audit/env
```

第一组核对原始数据、490 维特征、加权采样、归一化以及完整 PPO＋AMP 更新后的参数、
优化器和损失。第二组核对物理随机化、逐步观测/动作延迟/14 项奖励/AMP 历史，
并单独覆盖课程推进、跨圈累计、完成锁存和静止成功检查。短测通过不等于长期收敛已验证。
