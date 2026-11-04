# 公共 SuperMimic：芭蕾步与向前跳

2026-11-04 20:40（Asia/Shanghai）从头启动两个训练，采用公共控制、标准足端与 physical_tracking_v1 契约。每台服务器独占一项训练；使用独立源码快照，不改动旧任务的源码、日志或模型。

| 项目 | 芭蕾步 | 向前跳 |
| --- | --- | --- |
| 服务器 | server2 | server3 |
| action_id | dstudio_ballet_steps | dstudio_jump_forward |
| 完整片段 | 244 帧 / 4.88 s | 81 帧 / 1.62 s |
| 配方 | supermimic_go2_ballet_steps | supermimic_go2_jump_forward |
| systemd 用户服务 | rlinfra-public-ballet-steps-20261104t124033z.service | rlinfra-public-jump-forward-20261104t124036z.service |
| 初始 PID | 1839237 | 1110251 |
| 独立目录 | /home/xiaoyang/work/rl-infra-public-ballet_steps-20261104-4ad9ac2 | /home/xiaoyang/work/rl-infra-public-jump_forward-20261104-4ad9ac2 |

采用已有默认的 SuperMimic/Go2 MuJoCo Warp 学习配方：4096 环境，BF16，torch.compile，CUDA graph；世界模型/策略等网络、初始化、随机化、预热与更新调度保持配方值。预算为 7200 秒训练时钟（评测时间另外统计），checkpoint 间隔900秒、保留最近3个，评测间隔1800秒。前500个逻辑世界模型事件为 world-only 阶段；每个事件包含10个世界模型 optimizer batch。此阶段 actor 为0属于预期，不代表完整策略训练已经验收。

源码提交 `4ad9ac2924fdfca314a500a915dbb50be03fe0ec`；归档 SHA-256 `d8d8533fcdfc1555d9295c88ff5560242b23a958cf2db6b9fa88d8e79fbf9636`。两个新增 manifest 只选择对应完整片段，保留原数据与每个文件的哈希。两项本地及远端资源预检通过；启动观察与完整命令见 [启动记录](validation/public-ballet-jump-launch-20261104.json)。启动记录是当时的观察，最终质量与完成状态应读取各自输出目录。

独立目录下的 `training.log` 保存启动/编译/错误输出，`training-launch.json` 保存启动命令和服务名。训练输出在各自 `runs/<配方>/<run_name>/`：`metrics.jsonl`、TensorBoard、`checkpoints/`、`evaluation/` 以及结束时的 `training_result.json` 或失败时的 `training_error.json`。任务由 systemd 托管，SSH 断开后继续运行。

查看状态与日志：

```sh
ssh server2 'systemctl --user status rlinfra-public-ballet-steps-20261104t124033z.service --no-pager'
ssh server3 'systemctl --user status rlinfra-public-jump-forward-20261104t124036z.service --no-pager'
ssh server2 'tail -n 20 /home/xiaoyang/work/rl-infra-public-ballet_steps-20261104-4ad9ac2/training.log'
ssh server3 'tail -n 20 /home/xiaoyang/work/rl-infra-public-jump_forward-20261104-4ad9ac2/training.log'
```
