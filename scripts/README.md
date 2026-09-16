# 操作入口

## 从服务器下载训练检查点

```bash
./scripts/download.sh 9 keyframe_kuabu
./scripts/download.sh 15 jumping_jack_boss
# 可选第三个参数：明确指定某次训练，而不是自动选最近创建的训练。
./scripts/download.sh 9 keyframe_kuabu side-step-mimic-physics-stagger-env10240-10000
# 指定检查点（必须同时指定训练名称）：
./scripts/download.sh 15 kaihetiao_wbto_dr_grouped kaihetiao-wbto-dr-grouped20-perframe-from4900-env10240-10000 --checkpoint model_1900.pt
```

服务器支持 `9`、`15` 及其 SSH 别名 `vm-48-9`、`vm-48-15`。
实验名是远端 `runs/` 下的目录名，不是轨迹名。省略训练名称时，按
`resolved_config.yaml` 修改时间选择最近创建且已有检查点的训练；再按编号选最新检查点。
远端固定读取 `/home/ubuntu/work/sim2real-v2-smoke/refactor/runs`。

本机固定保存到 `refactor/imports/server<编号>/<实验>/<训练名>/model_<编号>/`，
与启动脚本时的工作目录无关。下载检查点、`resolved_config.yaml`、
`policy_interface.json`，并生成来源及 SHA256 记录 `download_manifest.json`。
重复下载相同内容直接跳过，本地同名文件不同则报错，不覆盖；传输失败不会发布不完整目录。
最新检查点刚写入不足 5 秒会提示稍后重试，下载后校验 SHA256。

这是单向下载，不停止训练，不上传，不导出 `policy.pt`。需要导出时，将下载得到的
检查点路径传给 `./scripts/export.sh`。本机只需 Python 3、SSH、SCP，
不需要 Isaac Lab 或 GPU；可用 `SIM2REAL_PYTHON` 指定本机 Python。

## 远程 TensorBoard

```bash
./scripts/tensorboard.sh 9       # http://127.0.0.1:16009
./scripts/tensorboard.sh server1 # http://127.0.0.1:16001（也接受 1、sever1）
./scripts/tensorboard.sh 15      # http://127.0.0.1:16015
```

也接受 `vm-48-9`、`vm-48-15`。远端6006已监听时跳过启动，否则后台启动TensorBoard；
本地对应端口已监听时跳过映射，否则使用 `ssh -fN` 后台转发。脚本执行完直接返回，可以关闭终端。
重复执行不会主动终止已有服务；按当前最小规则仅判断端口是否监听，不核验已有进程身份或日志目录。
两端均只监听127.0.0.1，不向公网开放TensorBoard。

最小实现，不探测环境或做兼容性验证。固定使用 `/home/ubuntu/miniconda3/envs/env_isaaclab/bin/python`。
9服务器日志为 `/home/ubuntu/work/sim2real-v2-smoke/refactor/runs`；
15服务器日志默认配置为 `/home/ubuntu/work/sim2real/refactor/runs`（未远程验证）。
不自动安装依赖，不停止已有服务。远端新启动服务的日志位于 `/tmp/sim2real-tensorboard-6006.log`。

## 参考轨迹播放

已实现 `play_motion.sh <轨迹名>`：按 `assets/motions/<轨迹名>/` 加载，不带版本中间目录。
例如 `./scripts/play_motion.sh side_step_keyframe_opposite`；支持 `--paused`、`--speed 0.5`、
`--hold 0.2` 和 `--headless-check`。默认每轮末尾站立保持 0.2 秒；使用当前环境python，或设置 `SIM2REAL_PYTHON`。
详见[参考轨迹播放](../docs/参考轨迹播放.md)。

当前可用入口继续保留在旧项目的 `scripts/rsl_rl/`、`scripts/mimic/` 及已有脚本中；本目录仅用于重构后的新入口。

新架构规划提供 `install.sh`、`train.sh`、`resume.sh`、`fetch.sh`、`export.sh`、`evaluate.sh`、`deploy.sh`、`tensorboard.sh`、`release.sh`。
`play.sh EXPORT_DIRECTORY [--headless --duration 5]` 已实现 Isaac Lab 策略闭环播放，
默认单环境、首帧、无初始化扰动。详见[Isaac Lab策略播放](../docs/IsaacLab策略播放.md)。
`reward_visualize.sh experiment=kuabu_freebase_stepping` 在本机启动只读奖励设计网页；
网页调整不写入配置，Ctrl-C 停止服务。
`export.sh CHECKPOINT.pt [--output DIRECTORY]` 已实现：导出包含观测归一化的 TorchScript Actor。
输入检查点旁需有同一训练的配置快照和策略接口。详见[模型导出](../docs/模型导出.md)。
除上述已实现脚本外，其余统一入口尚未实现；接入时使用薄脚本调用 `src/sim2real/cli/`，完成验证后再替代旧入口。
# MuJoCo direct sim2sim

`./scripts/sim2sim.sh EXPORT_DIRECTORY [--headless --duration 30 --start-frame 0 --speed 1]`

Uses existing `env_isaaclab` only for ONNX export, and `m2kdr` for MuJoCo + ONNX Runtime.
No dependency installation or SDK communication. See `docs/MuJoCo直接策略验证.md`.
