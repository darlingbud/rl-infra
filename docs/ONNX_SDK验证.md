# 新框架 ONNX + SDK 验证

入口：`bash scripts/onnxplay.sh EXPORT_DIRECTORY --duration 60`。
`--dry-run` 仅检查模型、资产哈希、ONNX/TorchScript 一致性与观测构建，不启动仿真或 DDS。

脚本自动将 TorchScript 导出为旁边的 `export_onnx`（不改写原导出），由 m2kdr
读取 Hydra 配置准备 runtime.json，再由 deploy 环境用 ONNX Runtime + unitree_sdk2py
接入原有编译版 Unitree MuJoCo。不是 Isaac Lab play，也不用于真机。
无需安装新依赖；仿真使用已有 Unitree MuJoCo 二进制及其原生 Go2 模型。

固定本机 lo、DDS domain 77，自动启动并在结束时关闭本次启动的仿真进程。
一次只运行一个验证实例。启动前关闭使用同一 domain 的其他控制器。
不因摔倒、姿态误差或跟随失败自动重置/终止；通信过期、无效数值、窗口关闭仍停止。
默认 3 秒平滑插值到首帧，再运行策略 30 秒。Ctrl+C 可以停止。

读取导出配置中的观测历史、未来参考、关节偏置、PD、残差幅度、软限位。
normalizer 已在 ONNX 内，外部不再归一化。
原始动作经 tanh 后叠加参考角，按关节名称转换为 SDK FR/FL/RR/RL 顺序。
启动时对齐参考朝向的 yaw，不移除参考倾斜。策略按训练控制 dt 运行，SDK 发布目标间隔 4ms。
只支持闭合 repeat 轨迹及不需要基座位置/线速度的 actor；不支持的配置会明确报错。
不能将未知基座位置/线速度假装成测量值供策略使用。

记录存放 `outputs/sdk/onnxplay_XXXXXXXX/`：runtime.json 保存模型与轨迹来源、哈希、PD；
sdk_metrics.csv 逐帧记录观测、原始动作、参考角、目标角、实际角/速度、关节 RMS、状态年龄和超时量。
CSV 是 SDK 闭环诊断，不等于训练奖励或世界坐标足端误差。

可通过环境变量指定现有程序：SIM2REAL_EXPORT_PYTHON、SIM2REAL_MUJOCO_PYTHON、
SIM2REAL_SDK_PYTHON、SIM2REAL_UNITREE_MUJOCO；默认环境分别为 env_isaaclab、m2kdr、deploy。

已用新开合跳 WBTO DR model_1200 完成 5 秒本机闭环冒烟测试；690 维输入、12 维输出，
Kp=40、Kd=0.5、scale=0.5。此测试证明通信和推理链路运行，不代表跟随效果达标或实机可部署。
