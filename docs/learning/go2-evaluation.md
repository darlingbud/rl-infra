# Go2 checkpoint 并行评估

`supermimic_go2`、`ppo_go2_shared` 及两者 expert54 配置共用此功能。
训练进程默认启动一个独立 watcher；评估使用独立 Isaac Lab 进程、RNG 和物理世界。
同卡运行会争用算力，评估不会修改训练网络、采样器或探索设置。

配置入口：`configs/validation/evaluation/go2_shared.yaml`：

```yaml
num_envs: 1                  # 每条轨迹的重复试验数，总环境数 = 轨迹数 × 此值
parallel:
  enabled: true
  every_n_checkpoints: 1     # 每 N 个保存间隔评估一次，最终 checkpoint 也评估
  poll_interval_s: 30.0
  seed: 1000045
```

例如 `train.save_interval=50`、`every_n_checkpoints=2`，评估第100、200、300…迭代。
更改评估设置不改变学习/任务 checkpoint 契约。已运行训练的原始快照保持不变，
手动 watcher 的实际选项另外写入 `evaluations/watcher_status.json`。

## 评估协议

- 使用 run 的 `resolved_config.yaml`，不重新组合当前默认配方；检查 checkpoint 契约与轨迹哈希。
- 全部轨迹各从首帧开始。执行确定性 Actor，不加动作噪声，关闭 DR。
- 每条轨迹独立结束。失败后的剩余部分为零，不允许自动重置的下一回合重新贡献得分。
- 非闭合轨迹 N 个样本对应 N−1 个控制转移；闭合轨迹包括最后到首帧的闭合转移。
  全程长度由轨迹定义，不受训练10秒回合上限截断。
- 单轨迹 `normalized_return = sum(reward) / (planned_steps * max_step_reward)`。
  分母始终是完整轨迹长度。当前 Go2 奖励上限为0.23；上限从实际奖励配置推导。
  负奖励保留，不将分数裁成0。机器人/奖励不同，不能直接把数值与论文 G1 得分比较。
- 总分先平均同轨迹重复试验，再对轨迹等权平均；另报按帧加权的分数。

## 调度与输出

只发现 `checkpoint_<数字>.pt`，忽略写入中的 `checkpoint.tmp`。
原训练通过原子 rename 完成保存；watcher 对选中的 checkpoint 建立硬链接，
训练的保留策略即使删除原路径也不影响当前评估。评估结束后释放链接。

每个 run 只允许一个 watcher/评估子进程，文件锁在子进程中保持有效。
若积压多个 checkpoint，只评估最新符合间隔的一个，跳过列表写入状态文件。
评估失败会单独记录，继续等待后续 checkpoint；不会仅根据退出码0报告成功。
重新启动 watcher 会跳过已经成功或失败的迭代。
训练结束、报错或传入的训练 PID 退出后，处理最新待评估项并退出。

输出：

- `evaluations/checkpoint_<迭代>/evaluation_result.json`：每条轨迹、每次试验、聚合指标及物理对齐误差。
- 同目录 `metrics.jsonl`；错误时为 `evaluation_error.json`。
- `evaluations/checkpoint_<迭代>.log`：独立评估的控制台输出。
- `evaluations/watcher_status.json` / `watcher.log`：后台调度状态及日志。
- 评估事件写入训练 run 原有 `tensorboard/`，使用独立 `.evaluation` 事件文件。
  横轴是所评估 checkpoint 的真实向量控制步，不是评估完成时的训练进度。

主要 TensorBoard 标签：

- `Evaluation/normalized_return`、`normalized_return_frame_weighted`
- `Evaluation/failure_fraction`、`completion_fraction`、`failed_clips`
- `Evaluation/per_clip/<轨迹名>/normalized_return`（同路径还有失败/完成比例）
- `Evaluation/tracking_score_with_failure_tail`、`reward_per_planned_step`

## 手动接入已有 run

```bash
python -m rl_infra.learning.runtime.go2.watch --run runs/supermimic_go2_expert54/RUN \
  --training-pid TRAIN_PID --every-n-checkpoints 1
```

训练已经结束的 run 可省略 PID；其完成/错误文件作为退出依据。
仅评估当前最新 checkpoint：

```bash
python -m rl_infra.learning.runtime.go2.watch --run runs/supermimic_go2_expert54/RUN --once
```

独立指定一个 checkpoint，并将事件发布到训练 TensorBoard：

```bash
python -m rl_infra.learning.runtime.go2.evaluate --run runs/supermimic_go2_expert54/RUN \
  --checkpoint runs/supermimic_go2_expert54/RUN/checkpoint_50.pt \
  --output runs/supermimic_go2_expert54/RUN/manual-evaluation-50 --all-clips --publish
```

输出目录必须不存在。旧的单轨迹入口 `--clip-index` 仍可用，`--num-envs` 表示该轨迹的重复数。
