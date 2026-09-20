# 操作入口

## 原生 Rerun 多服务器窗口（模型本地加载）

```bash
./scripts/rerun.sh 1 9
```

自动读取两台当前运行任务的 `--rerun-recording-id`，将本地Go2几何、材质和
显示布局写入 `outputs/rerun/local-models-*/` 下的静态 `.rrd`。
Viewer同时加载这些本地文件和服务器WebSocket位姿流，以相同recording ID合并。
模型不上传服务器，不重启训练；在原生窗口左侧切换记录，模型视图标题包含任务名。
旧接收端缓存可能仍含先前上传的几何，此脚本不清空远端缓存。
每台要求恰好一个已开启Rerun且显式命名的训练进程。支持 `1 9 15`。
本机默认使用env_isaaclab的Python，可用 `SIM2REAL_PYTHON` 指定。
复用现有SSH隧道；关闭Viewer只回收此脚本新建的隧道。

## 双服务器 Rerun 分屏

```bash
./scripts/rerun_compare.sh 1 9
# 不自动打开浏览器，只打印本地地址：
./scripts/rerun_compare.sh 1 9 --no-open
```

一个浏览器窗口左右嵌入两个独立 Rerun 视图，不是原生 Viewer 合并 recording。
在各侧选择对应的新任务 recording，点击实时播放；两侧时间轴独立。
沿用训练已发送的数据和已发布的模型材质，不会启动、停止或重启训练。
嵌入方式参考 [Rerun 官方说明](https://github.com/rerun-io/rerun/blob/main/docs/content/howto/integrations/embed-web.md)。

支持服务器 `1`、`9`、`15`，任选两个。需要远端 Rerun receiver 已启动，
HTTP监听19090、WebSocket监听19877，并且训练已开启Rerun。
脚本复用可连接的现有映射，缺少映射时建立SSH隧道；不会结束已有端口占用。
一侧网络不可达不会阻止另一侧显示，修复网络/映射后点击该侧“重连”。
`--no-tunnel` 只使用现有映射。本地端口：1号30090/30877，9号29090/29877，15号35090/35877。
请保持终端运行；Ctrl+C仅关闭本页服务及本次脚本创建的隧道。
如浏览器使用代理，请将localhost和127.0.0.1加入代理绕过列表。

## 从服务器下载训练检查点

```bash
./scripts/download.sh 9 keyframe_kuabu
./scripts/download.sh 15 jumping_jack_boss
# 可选第三个参数：明确指定某次训练，而不是自动选最近创建的训练。
./scripts/download.sh 9 keyframe_kuabu side-step-mimic-physics-stagger-env10240-10000
# 指定检查点（必须同时指定训练名称）：
./scripts/download.sh 15 kaihetiao_wbto_dr_grouped kaihetiao-wbto-dr-grouped20-perframe-from4900-env10240-10000 --checkpoint model_1900.pt
```

服务器支持 `1`、`2`、`9`、`15` 及其 SSH 别名 `server1`、`server2`、`vm-48-9`、`vm-48-15`。
实验名是远端 `runs/` 下的目录名，不是轨迹名。省略训练名称时，按
`resolved_config.yaml` 修改时间选择最近创建且已有检查点的训练；再按编号选最新检查点。
远端读取各用户的 `~/work/rl-infra/runs`（1/2 号为 xiaoyang，9/15 号为 ubuntu）。

### 按任务名播放本次导出的模型

`./scripts/play_task.sh <任务名> [play 参数]` 使用 Isaac Lab 播放上述 20260917 批次中对应任务的本地最新已导出检查点。
任务名支持 `kaihetiao_wbto`、`bst_cross_leg_wbto`、`zuoyou_kuabu_16_11`、`kaihe0915`、`yuandi_diandi_chazhen`。
默认使用本机 env_isaaclab，可用 `SIM2REAL_PYTHON` 覆盖；`--print-path` 只查看路径，不启动仿真。
默认不下载、不训练、不连接实机；可显式选择 SDK 或实机入口：

```bash
./scripts/play_task.sh kaihetiao_wbto --backend sdk --duration 50
./scripts/play_task.sh kaihetiao_wbto --backend real enp12s0 --dry-run
./scripts/play_task.sh kaihetiao_wbto --backend real enp12s0 --execute --duration 50 --velocity-filter-alpha 0.5 --joint-speed-mode stop
```

`--backend` 必须紧接任务名，默认 `isaaclab`。剩余参数分别透传给 `play.sh`、
`onnxplay.sh`、`onnxreal.sh`。SDK 使用本机 MuJoCo，不连接实机；实机仍需
`--execute` 和交互输入 `MOVE`，保留原脚本的站立插值与安全检查。
三种入口读取同一个导出模型，不覆盖其 PD 参数。实机测试前确认吊装、急停和网卡。

本机固定保存到 `rl-infra/imports/server<编号>/<实验>/<训练名>/model_<编号>/`，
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
./scripts/tensorboard.sh 2       # http://127.0.0.1:16002（也接受 server2、sever2）
./scripts/tensorboard.sh 15      # http://127.0.0.1:16015
```

也接受 `vm-48-9`、`vm-48-15`。远端6006已监听时跳过启动，否则后台启动TensorBoard；
本地对应端口已监听时跳过映射，否则使用 `ssh -fN` 后台转发。脚本执行完直接返回，可以关闭终端。
重复执行不会主动终止已有服务；按当前最小规则仅判断端口是否监听，不核验已有进程身份或日志目录。
两端均只监听127.0.0.1，不向公网开放TensorBoard。

最小实现，不探测环境或做兼容性验证。固定使用 `/home/ubuntu/miniconda3/envs/env_isaaclab/bin/python`。
1 号服务器日志为 `/home/xiaoyang/work/rl-infra/runs`；
9、15 号服务器日志为 `/home/ubuntu/work/rl-infra/runs`（15 号尚未验证部署）。
若远端 6006 上已运行读取旧目录的 TensorBoard，复用不会切换目录，需要先重启该 TensorBoard。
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
