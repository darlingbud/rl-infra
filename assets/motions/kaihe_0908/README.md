# 开合0908

来源：/home/donquiheto/work/开合0908.npz；原件另存为本目录 source.npz，未覆盖原文件。
标准资产：motion.npz、motion_manifest.json、validation.json。

源文件为 GMR 风格，179 帧，59 Hz，首末帧时间跨度 178/59 秒（约 3.017 秒）。
按项目 tools/motion_gen/play_gmr_npz_mujoco.py 的约定解释源关节列：
FL、FR、RL、RR，每腿 hip/thigh/calf；root_rot 为 xyzw。
源文件没有关节名，此映射沿用项目约定，不是源文件自带的声明。

导入保留原时间轴，不擅自压缩为 50 Hz；转换为标准关节顺序和 wxyz 四元数。
使用现有训练 Go2 URDF 计算基座与四足 FK，从最终轨迹重新计算线速度、角速度和关节速度。
源 root_ang_vel 为 [179,4]，未将它误当作标准三维角速度使用。
源文件无接触标签，标准 contact_state 标为未知 -1，未自动推断为真实标签。
首尾关节最大差约 0.06615 rad，基座高度差约 3.46 mm；loop 声明为 none，未做首尾平滑。

结构、关节位置/速度限位、FK 和速度一致性检查通过；未做动力学跟随验证。
不能直接替换现有 50 Hz、需要接触标签的训练轨迹；训练前还需要明确重采样和接触处理。

播放：

```bash
SIM2REAL_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python ./scripts/play_motion.sh kaihe_0908 --hold 1
```
