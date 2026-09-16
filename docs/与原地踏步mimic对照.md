# 与原地踏步 mimic 的训练对照

核对对象是旧项目当前源码的 `go2_stepping`（以 phase1 为主），不是通用 `go2` 基类，
也不是某个历史服务器运行的配置快照。新项目不是旧训练实现的完整等价迁移。

## 本次恢复：随机起帧后持续循环

旧 `LoopingMotionCommand._update_command` 在末帧回到首帧，不重采样、不重置机器人。
仅失败或约 10 秒 episode 上限触发环境重置。新项目此前按源 manifest 的 `loop.mode=none`
在末帧截断，导致随机起帧时平均只执行剩余约 71 步，这是此前没有继承到的行为。

现在 `configs/motion/keyframe_kuabu.yaml` 设置 `loop_mode: repeat`，环境末帧后进入首帧，
保留机器人状态、上一动作、观测历史和 episode 计时器；不是拼接时把机器人传送回初始位置。
直到失败或约 10 秒上限才重置。任意起始帧都可跨过边界继续运行多个周期。
`loop_mode: manifest` 则恢复按数据包声明执行，旧配置快照缺少此字段时仍按 manifest 执行。
修改 YAML 不改变正在运行的服务器进程，旧导出策略的 play 也按旧快照保持原行为。

未修改 motion.npz 或源 manifest。训练预检的 `policy_interface.json.reference_loop` 记录有效循环和接缝诊断。
只允许闭合姿态循环：首尾各刚体位置差 <=5 mm、关节角/刚体姿态差 <=0.01 rad。
带位移或转向的不闭合轨迹不会直接循环，必须另外实现周期坐标变换。

### 当前侧步轨迹的边界

当前轨迹是跨出后回到原位，首尾基座位置相同；足端位置误差不到 0.1 mm，关节角最大差约 0.000296 rad。
但关节速度首尾最大分量差约 0.536 rad/s，足端速度也有跳变。
因此目前可以在姿态层面闭合，不代表速度连续或动态无冲击。没有擅自平滑或重算上游速度。

闭合循环若源文件含首尾重复边界帧，运行时不采样该末帧；141 个源样本的有效区间为
`[0, 140)`，周期为 140/50=2.8 秒。运行时从有效周期位姿重建关节和全部 body 速度，
轨迹文件保持只读。非重复闭合轨迹仍使用完整半开帧区间。
源时间戳从 0 到 2.8 秒，二者区别是额外保留末帧的一个控制间隔；没有默默丢弃末帧。

## 起帧、观测和隐藏层继续对齐

`keyframe_kuabu` 现在使用 `motion.start_mode=adaptive`、`observation=stepping_mimic` 和
`network=stepping_mimic`。Actor 输入 336 维，Critic 输入 360 维，均为4帧历史。
`motion_command` 中参考 q 和 dq 作为同一观测项保存历史；不能拆成两组历史后再拼接。
关节位置偏移逐关节列在 observation YAML，继承旧 Go2 默认站姿，默认关节速度为0。
上一名义目标在重置时置为该参考帧的限位后关节目标，不泄漏上一 episode。
名义目标采用新环境自己的动作限位结果；没有借此更改执行器或限位策略。

自适应采样使用 `floor(frame_count/fps)+1` 个分箱（当前为3），以失败发生帧计数，
每控制步用 `adaptive_alpha=0.001` 更新 EMA。失败统计更新前的历史分布用于该次重置采样。
每个采样桶严格对应一个参考帧；超时/轨迹结束不作为失败计数。权重为 EMA 加 `adaptive_uniform_ratio/bin_count`，
随后按原非因果核平滑，默认 kernel_size=1、lambda=0.8、uniform_ratio=0.1。
先按概率抽箱，再在箱内抽帧，沿用原实现的公式，起始帧不包含最终端点；循环仍会执行末帧。
`Sampling/max_bin_probability` 可用于观察是否开始偏向困难时间段。

观测和网络变化不兼容之前的264/276维检查点。需要新训练；原导出模型仍按自己的旧快照播放。
新配置不会热更新服务器上正在运行的训练。

## 当前对照及仍存在的差异

| 项目 | 原 go2_stepping | 新 keyframe_kuabu |
| --- | --- | --- |
| 随机起帧 | 按失败统计的自适应分箱采样，再在箱内随机 | 已继承 |
| Actor 观测 | 参考 q/dq、参考基座相对姿态（6D）、重力、角速度、相对默认值 q/dq、原始上一动作、上一名义关节目标 | 已继承这些项及顺序 |
| Critic 额外信息 | 参考基座位置/姿态误差和基座线速度 | 已继承 |
| 历史排列 | ObservationManager 按观测项保存/展开历史，再拼接（term-major） | 已改为term-major |
| Actor/Critic 隐藏层 | 512/256/128 | 已改为512/256/128 |
| 初始动作标准差 / 熵系数 | 1.0 / 0.005 | 0.5 / 0.01 |
| 动作 | tanh 残差，scale=0.5；runner 原始动作 clip=10 | tanh 残差，scale=0.5；已使用90%软限位，没有 runner 原始动作 clip |
| 归一化 / PPO | Actor、Critic 均归一化；24 步 rollout、10 epoch、4 minibatch | 同样开启归一化、24 步、10 epoch、4 minibatch |
| 执行器/物理 | Unitree Go2HV、自碰撞、8/4求解器、multiply材质 | 新训练已对齐，详见[mimic物理对齐](mimic物理对齐.md)；旧快照不替换 |
| 仿真 | dt=0.004、decimation=5 | 新训练已对齐dt=0.004、decimation=5；控制频率50Hz |
| 奖励 | 有支撑速度、摆动接触力、冲击、足端高度、滑动、落足位置等动作/接触相关项 | 按用户要求使用无接触标签的12项 ZEST 变体 |
| phase1 初始扰动 | 足端基座系 XY 半径5cm目标扰动，经IK得到关节角，足高保持参考 | ±0.02rad 关节扰动、碰撞拒绝采样；500～2000迭代课程 |
| phase3 DR | C1动力学、C2执行器幅值、C3时序、C4外扰感知 | 已迁移，可选 `randomization=go2_sim2real`；默认关闭，详见[DR说明](域随机化DR.md) |
| phase3 初始化 | 独立初始化强度、基座姿态和足端XY的IK扰动 | 已迁移独立 `initial_state_level`，增加IK可达/碰撞拒绝与安全回退，默认0 |
| 能力课程 | 能力评估、分组升级与恢复 | 尚未迁移；DR强度当前由配置指定 |
| 失败条件 | 基座接触、参考高度/重力z偏差、足端高度偏差 | 已恢复相同阈值和数学逻辑；足端不检查水平偏差 |

上述差异不能用“都是 mimic”忽略。观测项/历史排列/网络不同意味着旧权重不能直接作为新策略使用。
已恢复循环、自适应起帧、观测项/历史排列和隐藏层；ZEST 奖励、扰动课程、初始标准差、熵系数、仿真参数保持原新项目设置。

主要源码依据：

- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/go2_stepping/tracking_env_cfg.py`
- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/go2/tracking_env_cfg.py`
- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/mdp/commands.py`
- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/mdp/observations.py`
- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/agents/rsl_rl_ppo_cfg_stepping.py`
- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/agents/rsl_rl_ppo_cfg.py`
- `source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/go2_stepping/rewards_cfg.py`
