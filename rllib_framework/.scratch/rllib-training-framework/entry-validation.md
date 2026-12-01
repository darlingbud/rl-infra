# 最小入口验证

2026-12-01，使用仓库现有 .venv-rllib（Ray 2.60.1）editable 安装本子项目，无新增依赖安装。

- CartPole CPU、本地 EnvRunner/Learner 完成一轮 PPO，保存 final 检查点。
- 独立进程恢复后追加一轮，RLlib training_iteration 从 1 增至 2；定期保存和最终保存均成功。
- 比较两次 learner RLModule 检查点：参数确实变化。
- Python 编译检查通过。

未验收：Isaac Lab、GPU 数据路径、多机与策略导出。配置文件当前随源码使用，支持 editable 安装，尚未提供 wheel 内置配置。

恢复后变化参数张量：12/14；最大绝对变化：0.00015154853463172913。
