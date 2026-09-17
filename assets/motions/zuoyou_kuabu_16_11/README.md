# 左右跨步 16-11

来源：`/home/donquiheto/Downloads/左右跨步_16-11_mimic.npz`；原文件未修改。
以 human2go2 adapter、wxyz 四元数、50 Hz、preserve contacts 导入。
267 帧（含首尾重复姿态），时间跨度 5.32 s；当前 repeat 训练/播放器使用 266 个有效帧。
基座和关节姿态不作高度平移或动力学优化；按具名关节重排，使用当前 Isaac Lab Go2 URDF
计算足端位姿并从最终采样轨迹微分补全关节/刚体速度。
包保留完整源时间段（loop=none）；训练默认 repeat 时去掉重复终点并重新计算周期速度。
原四足接触标签按 FL/FR/RL/RR 保留，不重新推断。

结构、关节位置/速度限位、FK、训练 preflight、MuJoCo 全帧无窗口播放检查通过。
播放模型与训练 URDF 的足端位置差约 2 mm；未运行动力学跟踪或策略训练。

播放：`SIM2REAL_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python ./scripts/play_motion.sh zuoyou_kuabu_16_11`
