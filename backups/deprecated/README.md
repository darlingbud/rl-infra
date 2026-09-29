# 废弃文件备份

2026-09-23：`sim2sim`（MuJoCo 直连策略验证）退出当前链路，标记为**不可用**。

- `scripts/sim2sim.sh` → `backups/deprecated/scripts/sim2sim.sh`：归档脚本默认拒绝运行，
  仅在显式设置 `SIM2REAL_ALLOW_DEPRECATED_SIM2SIM=1` 时放行，用作文史对照。
- `docs/MuJoCo直接策略验证.md` → `backups/deprecated/docs/MuJoCo直接策略验证.md`：
  该文档描述的就是这个入口，随入口一起归档。

归档原因：该入口的 MuJoCo 物理栈与训练（Isaac Lab）和实机（Unitree SDK + 官方
unitree_mujoco）都不等价，不能用于判断策略是否可上真机。已核实：

1. 物理参数不同：`--dynamics-model native` 关节阻尼 2.0、frictionloss 0.2，训练同源模型两者
   均为 0；地面摩擦 native 1.0、同源 0.8、训练 `sim.friction` 0.8、官方仿真器 1.0。
2. 物理步长曾直接取训练 dt（0.004 s），接触求解欠采样。改为 0.002 s 后同源模型不再失稳，
   但 native 仍在约 6.3 s 摔倒（0.004 s 时约 6.3 s，两档一致，说明其失稳来自自身被动参数）。
3. 同一策略、同一时间窗实测：SDK 链路 `joint_rms≈0.03–0.05 rad`；本入口 0.10–0.27 rad。
4. `result.json` 的 `status` 只表示"跑满时长或窗口被关"，不代表策略合格，容易被误读为验收结论。

替代入口：`scripts/onnxplay.sh`（SDK 仿真，与实机同链路）、`scripts/onnxreal.sh`（真机）、
`scripts/play_motion.sh`（参考轨迹运动学播放）。

仍然在用、**不要一起删除**的部分：`src/sim2real/cli/sim2sim.py` 的 `prepare()` 被
`sim2real.cli.sdk_validate` 与 `sim2real.collection.sdk` 复用，负责导出哈希、接口与轨迹一致性
检查；归档的是 MuJoCo 直连验证入口（`scripts/sim2sim.sh`）与其滚动回放 CLI，不是这个校验函数。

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
