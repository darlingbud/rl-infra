# 开合0908 WBTO 输入轨迹

来源：/home/donquiheto/work/sim-lab/v5/robot-keyframe-studio/outputs/kaihe0908_wbto_20260910/input.npz。
这是用户指定的 WBTO 输入，不是同目录的 开合0908_wbto_canonical.npz 优化结果。
source.npz 保留源文件，source_preparation.json 保留上游处理说明。

152 帧，50 Hz，时间跨度 3.02 秒。上游从 59 Hz 的 开合0908.npz 进行 PCHIP/SLERP 重采样及微小时间缩放。
接触标签为上游几何推断，导入保留；不是实测接触。
canonical 导入按源 joint_names 重排，使用训练 Go2 URDF 重算 FK，并从最终姿态重新计算速度。
因此标准 motion.npz 的端点速度不承诺保留上游人为置零值，原值可在 source.npz 中追溯。
首尾关节最大差约 0.06615 rad，loop=none，未做循环拼接或平滑。

格式、限位、FK、速度一致性及 MuJoCo 无窗口播放检查通过。未做动力学/策略跟随验证，未修改训练配置。

播放：

```bash
SIM2REAL_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python ./scripts/play_motion.sh kaihe0908_wbto_input --hold 1
```
