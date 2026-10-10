# mimic 执行器、物理配置及验证对齐

`keyframe_kuabu` 的新训练默认选 `robot=go2_mimic`、`sim=isaaclab_mimic`。
不修改旧项目、不热更新现有进程、不将旧导出策略静默换成新物理模型。
旧配置快照缺少新增字段时仍采用 IdealPD/硬限位的兼容默认值。
本次改变物理训练契约，新旧物理配置不能 full resume；旧检查点可按自己的快照验证。

## 已对齐

- Go2HV方向/转速力矩包络：同向20.2 N·m、反向23.4 N·m；13.5rad/s以上线性减小，30rad/s时为0。
- 显式PD仍为Kp=25、Kd=0.5；关节物理摩擦0.01。旧Go2HV额外Fs/Fd默认为0，不额外引入摩擦力矩。
- DR电机强度同时修改真实使用的Y1/Y2包络，不能只修改未参与剪裁的effort_limit字段。
- 动作目标使用90%软关节范围；初始化安全检查仍依据硬限位，避免把参考姿态强行裁剪。
- 自碰撞开启、求解器8/4次迭代、圆柱碰撞体转胶囊、最大解穿透速度1m/s。
- 刚体线/角阻尼0、最大线/角速度1000，重力开启。
- 摩擦及恢复系数combine mode为multiply，地面名义静/动摩擦0.8。
- 物理dt=0.004、decimation=5，控制频率仍50Hz；GPU刚体接触patch容量327680。

实现分别位于 `tasks/actuator.py`、`backends/isaaclab/actuator.py` 和对应robot/sim YAML。
没有导入旧 `unitree_rl_lab`。标准ZEST权重/核宽不改；关节限位惩罚使用实际软限位。
当前ZEST力矩惩罚仍按原配置的资产名义上限计算，不等同于动态包络饱和惩罚。

显式选择 `robot=go2_dual sim=isaaclab` 可保留此前新项目的IdealPD/硬限位物理配置。
这不是声称旧模型与新模型可以等价替换。

## 持续播放及足端幅度

策略play不再使用训练10秒超时；episode上限为1e9秒，实际播放时长由 `--duration` 决定。
失败仍自动重置，非循环轨迹仍在末帧结束；这些次数写入结果，不能隐藏失败。
如需检查1分钟漂移，使用 `./scripts/play.sh EXPORT_DIR --headless --duration 60`。

增加 `FootAmplitude/mean_relative_error`、`max_relative_error`、`actual_m`、`reference_m`。
默认世界系z轴，继承旧踏步幅度诊断；可通过 `evaluation.foot_amplitude_axes=[y,z]` 等选择关注轴。
每次真实重置后跳过一个参考周期，再按连续完整参考周期统计峰峰值。
这是有意改为“完整周期窗口”，而非旧版“episode剩余所有步”，以便持续play无需重置也能产生指标。
参考幅度>0.1mm时，误差为abs(实际幅度/参考幅度-1)；否则为实际幅度/0.1mm，避免静态参考除零。
不足完整窗口不输出该窗口指标，不将其伪装成0误差。指标不参与奖励，不自动触发课程升级。
`play_result.json.tracking_metrics` 保存跟随及幅度统计，训练日志使用同一实现。

## 尚未接入

DR 课程已移除（域随机化只有开/关，见 `docs/域随机化DR.md`）；动作难度课程仍是下一阶段。
实机部署SDK链路没有因物理对齐而自动完成。旧phase1固定5cm圆盘足端扰动仍未作为默认训练扰动。
