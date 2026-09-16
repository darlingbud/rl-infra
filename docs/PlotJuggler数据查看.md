# IsaacLab / SDK / 实机对比布局

当前默认三组布局：`outputs/plotjuggler/isaac_sdk_real_7100_01/isaac_sdk_real.xml`。
实机使用 `real_20260911T155242_333261/data` 的 model_7100，1095 帧，约 21.9 秒。
角度页三列依次为 Isaac、SDK、Real；曲线颜色仍为参考蓝、测量绿、目标橙、发送紫。
速度、力矩、误差叠加页：Isaac 蓝、SDK 橙、Real 紫。另有 Real timing and phase 页。
每组以第一次策略采样为零点；默认展示前 6 秒，可缩放至完整记录。Isaac reset 后相位可能不同。
三组布局共 9 页、82 图；下面的两组布局仍保留，可显式传路径打开。

```sh
/home/donquiheto/miniconda3/envs/deploy/bin/python tools/plotjuggler/prepare_plotjuggler.py \
  --real outputs/collection/real_20260911T155242_333261/data \
  --output outputs/plotjuggler/new_three_way
bash scripts/plotjuggler_compare.sh outputs/plotjuggler/new_three_way/isaac_sdk_real.xml
```

默认布局：outputs/plotjuggler/isaac_sdk_01/isaac_sdk.xml。
同目录包含用于查看的派生CSV及bundle.json。原始采集记录没有修改。

```sh
cd /home/donquiheto/work/sim2real/refactor
bash scripts/plotjuggler_compare.sh
```

加载布局时若询问是否加载关联数据文件，选择是；若出现CSV时间列选择，选择time_s。
不添加文件名前缀：列名已有Isaac/或SDK/前缀。
布局按本机PlotJuggler 3.17.2的XML及CSV插件配置生成。

## 标签页与颜色

- FL / FR / RL / RR Position：每条腿一个标签，三行分别是hip/thigh/calf；左Isaac、右SDK。
  蓝色参考、绿色测量、橙色策略目标、紫色实际提交的SDK命令。单位rad。
- Velocity：12关节，蓝色Isaac、橙色SDK，单位rad/s。
- Torque：Isaac applied_torque与SDK tau_est，单位Nm；这两者来源不同，不能直接当作实机力矩标定。
- Position error：measured_q-ref_q，保留符号，单位rad。两端均按策略采样记录计算，不插值。
- Timing and episodes：控制耗时/20ms预算、SDK发送间隔/目标周期、反馈年龄、回合与轨迹帧。

默认显示前6秒，可以缩放查看完整记录。初始Y范围不是数据截断，可自动缩放。
关节曲线通过metadata中的关节名称映射，不假定两个文件的索引顺序相同。

## 时间语义

Isaac使用仿真秒；SDK使用相对首个策略采样的主机秒，站立阶段为负时间。
保留每条原生样本，不降采样、不补帧、不做相位拉伸。
Isaac post_physics的目标被单独放到同一步动作开始时间，避免把目标晚画一个控制步。
动作后状态仍保留原仿真时间；timing根据step映射到对应control时间，而非用行号伪造时间。
这是动作起点对齐，不是两个实验的共同绝对时钟；Isaac发生reset后可能不再与SDK参考相位对齐。
查看Timing页的episode/frame判断，不应将该差异直接解释为机械域差异。

## 对其他采集生成布局

```sh
/home/donquiheto/miniconda3/envs/deploy/bin/python tools/plotjuggler/prepare_plotjuggler.py \
  --isaac /完整路径/isaac采集目录 \
  --sdk /完整路径/sdk采集目录/data \
  --output outputs/plotjuggler/new_comparison
bash scripts/plotjuggler_compare.sh outputs/plotjuggler/new_comparison/isaac_sdk.xml
```

输入需要新版采集器的raw/*.npy和metadata.json；输出目录必须不存在。
布局使用派生CSV绝对路径；移动整个目录后应重新生成布局。
生成器校验后端、关节名称、时间单调性以及每条布局曲线确实存在。
当前8个标签、66幅图、422条可用数据序列。不包含实机数据，也不会连接机器人。

验证边界：已完成文件/曲线/时间轴校验和本机PlotJuggler启动检查；未完成图形界面逐页视觉确认。
