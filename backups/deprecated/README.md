# 废弃文件备份

2026-09-16：以下配置退出当前配置目录，仅保留作历史参考。

- `configs/experiment/mimic.yaml`、`zest.yaml`：统一前的两个实验入口。
  当前仅保留 `configs/experiment/default.yaml`，引用统一 reward、DR、RSI 和课程。
  终止规则暂沿用 `environment/task/mimic.yaml`，未在此次合并中改动。

- `configs/initialization/`：旧初始化扰动及其独立课程配置（`disabled.yaml`、
  `reset_noise.yaml`），原目录为 `configs/learning/initialization/`。
  暂不实现初始化扰动，当前实验已移除该配置组引用；RSI 保留不变。

- `configs/reward/`：归档其余九份奖励配置，并保留整理时的 `zest.yaml` 副本，
  便于查阅旧继承关系。当前唯一奖励为 `configs/learning/reward/default.yaml`，
  内容是 ZEST 通用奖励加两项足端接触惩罚；mimic/zest 实验都引用它。

- `configs/pipeline/`：旧踏步训练、导出、验证流程模板。
- `configs/imports/`：Boss-11-3 轨迹的历史导入规则。
- `configs/network/`：原 `actor_critic_mlp.yaml` 和 `stepping_mimic.yaml`；当前合并为 `configs/learning/network/default.yaml`，保持原 mimic 网络参数。
- `configs/experiment/`：按具体轨迹/阶段命名的历史实验；当前仅保留通用 `mimic` 和 `zest`。
- `configs/task/`：整理前的六份任务配置；当前仅保留完整的 `mimic.yaml` 和 `zest.yaml`。
- `configs/sim/`：合并前的 `isaaclab.yaml` 和 `isaaclab_mimic.yaml`。
  当前完整配置为 `configs/environment/sim/isaaclab.yaml`，保留 mimic 参数。
- `configs/robot/`：合并前的 `go2_dual.yaml`、`go2_mimic.yaml` 和早期 `go2_keyframe_mjcf.yaml`。
  当前完整机器人配置为 `configs/environment/robot/go2.yaml`，实验旧引用暂未更新。

原位置分别为项目根目录下的 `configs/pipeline/` 和 `configs/imports/`。
当前 `configs/machine/` 保留不变。没有删除任何配置，也没有修改服务器任务。
旧 pipeline 不再可按配置名直接启动；若确需恢复，先审核模板并显式恢复配置，
不要将本备份目录当作当前实验配置搜索路径。
