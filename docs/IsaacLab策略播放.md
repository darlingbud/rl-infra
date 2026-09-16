# Isaac Lab 策略播放

`scripts/play.sh` 在 Isaac Lab 中运行导出的策略，物理仿真闭环控制机器人。
它与 `play_motion.sh` 的 MuJoCo 纯运动学参考播放不同。

在具备 Isaac Lab、可用 NVIDIA GPU 和显示环境的机器上，从 `refactor` 运行：

```sh
SIM2REAL_PYTHON=/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python \
  ./scripts/play.sh imports/legacy/side-step-strict-random-curriculum-env10240-10000/export_model_1200
```

模型参数可以是导出目录或其中的 `policy.pt`，不是原训练检查点。
目录中必须保留导出 manifest、配置快照、接口及 manifest 列出的文件；加载前校验哈希。
使用保存的训练配置，不用当前实验 YAML 静默替换策略设置。
模型及轨迹相对路径相对于本机 refactor 根目录解析，服务器快照中的绝对路径不会自动猜测替换。

默认 1 环境、首帧启动、无DR、初始化扰动和课程、无探索噪声。失败条件保留；取消训练的10秒超时，允许长时间持续验证。仅失败或非循环轨迹末帧自动重置；循环接缝不重置。
GUI 按控制步长尽量实时播放，直到关闭窗口；不加额外 1 秒停顿。可通过 Isaac Sim 时间线暂停/继续。
场景使用方向光（800）与穹顶环境光（200），并为本地地面设置灰色漫反射材质。
穹顶仅参与照明、不直接显示为背景，避免无纹理穹顶形成纯白背景；不依赖联网加载天空纹理。
播放时保留机器人分区绑定、白色标识和黑色部件，将源文件中偏白的橡胶和浅色外壳
覆盖为深灰/灰色，提升显示对比度（显示配色覆盖，并非恢复源颜色）。地面叠加
0.5 米间距、20 米宽的无碰撞网格。所有覆盖仅写入临时播放场景，不修改源 URDF/USD、
训练资产、地面碰撞、摩擦或策略控制。
策略内部完成归一化，训练环境负责历史观测、动作 tanh/scale/参考残差和关节限位。

## 参数

```sh
# 只检查模型和资源，不启动模拟器
./scripts/play.sh EXPORT_DIRECTORY --preflight

# 服务器无窗口短测，持续 5 秒仿真时间
./scripts/play.sh EXPORT_DIRECTORY --headless --duration 5

# 多环境、随机帧启动；此时仍不加初始化扰动
./scripts/play.sh EXPORT_DIRECTORY --num-envs 16 --start-mode random --headless --duration 10

# 显式换为兼容接口的另一条参考轨迹
./scripts/play.sh EXPORT_DIRECTORY --motion side_step_keyframe_opposite
```

`--device cuda:0` 指定设备。GUI 默认不限时，headless 默认 10 秒；`--duration 0` 表示不限时。
机器人资产必须与导出策略一致。默认轨迹校验训练时哈希；显式 `--motion` 可切换兼容轨迹，不代表策略已能泛化。
输出保存在 `outputs/isaaclab/<experiment>/play-<UTC时间>/`，包含播放配置、模型转换缓存和 `play_result.json`。
`runs/` 仅用于训练；显式传入 `--record-csv` 时，采集数据仍写入用户指定的目录。
失败输出 `play_error.json`。结果记录仿真步数、失败/截断计数和各环境奖励和的均值，不应视作动作完成率。
结果的 `tracking_metrics` 还保存实际足端误差和完整周期幅度诊断，详见[mimic物理对齐](mimic物理对齐.md)。

CPU 单元测试和资源预检不等于 GUI 或闭环物理验证；本机无可用 GPU 时需在服务器测试。
