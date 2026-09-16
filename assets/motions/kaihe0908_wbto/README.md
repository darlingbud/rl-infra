# 开合0908 WBTO GMR 导出

来源：/home/donquiheto/work/sim-lab/v5/robot-keyframe-studio/outputs/kaihe0908_wbto_20260910/开合0908_wbto_gmr.npz。
原文件副本保留在 source.npz。与 kaihe0908_wbto_input 分开管理，不覆盖输入轨迹。

152 帧，50 Hz，首末帧跨度 3.02 秒。按项目旧 GMR 播放器约定解释无名称关节列：
FL/FR/RL/RR，每腿 hip/thigh/calf；源四元数 xyzw。导入为标准 SDK 关节顺序及 wxyz。
使用现有训练 Go2 URDF 重新计算 FK 和标准速度字段。
本 GMR 文件不包含接触标签，contact_state 标为未知 -1；没有借用输入轨迹的标签。
loop=none，未额外进行首尾闭合处理。

格式、关节位置/速度限位、FK、速度一致性与 MuJoCo 无窗口播放预检通过；未做动力学跟随验证。
训练配置未修改。用于需要接触标签的奖励前，应单独补齐并验证接触信息。

播放：

```bash
SIM2REAL_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python ./scripts/play_motion.sh kaihe0908_wbto --hold 1
```
