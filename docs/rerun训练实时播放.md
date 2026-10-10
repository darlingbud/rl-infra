# 训练时实时查看一个环境

训练入口已有 Rerun SDK 传输开关，默认关闭。指定 `--rerun-url` 才创建观察器；
默认只传输 env_0，显示实际/参考骨架、足端、动作与终止标记，不另开评估 rollout。

## 本地查看本地训练

先开启接收窗口（本机已安装 Rerun 0.22.1）：

```bash
/home/donquiheto/miniconda3/envs/env_isaaclab/bin/rerun --bind 127.0.0.1 --port 9876 --memory-limit 1GB --drop-at-latency 500ms
```

在原训练命令后添加：

```text
--rerun-url 127.0.0.1:9876 --rerun-envs 1 --rerun-every 5
```

例如给新的训练命令增加传输参数（会启动训练，仅在确定要训练时执行）：

```bash
cd /home/donquiheto/work/rl-infra
PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m rl_infra.cli.train \
  --rerun-url 127.0.0.1:9876 --rerun-envs 1 --rerun-every 5 \
  motion.bundle=assets/motions/yuandi_diandi_chazhen learning/observation@observation=mimic_history10_future10
```

## 本地查看服务器训练

本地开启上述接收窗口，再用反向 SSH 隧道把服务器端口转到本地窗口，例如 1 号：

```bash
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:9876:127.0.0.1:9876 server1
```

保持隧道终端打开。在服务器原训练命令中添加同样三个 Rerun 参数。
这是实时流，不会自动给已经启动且未开启观察器的训练补装采集；不要为看画面擅自重启任务。

每 5 个控制步采集一次，对应 50Hz 仿真的 10Hz 采样；墙钟传输速率随训练吞吐变化。
窗口时间轴选择跟随最新数据，不保证按真实时间 1 倍速播放，也不会为了显示而暂停训练。
只把所选环境状态搬到 CPU，仍有少量同步和序列化开销；卡顿可增大 `--rerun-every`。
当前画面是骨架而非机器人网格，foot_error 曲线为世界坐标误差，不等于训练的局部足端误差指标。
