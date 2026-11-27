# Issue 08 — 四组合最终验收

**结果：completed。** 四组合在清理后的同一源码指纹上完成真实短 rollout、独立 CLI 全量恢复、参数更新检查、TorchScript/ONNX 数值对照，以及官方动作包 verifier。此次只更新 08 与验收证据；未提交或推送。

## 源码锁定与运行

- Git HEAD：`96fe2740423b9d0924853b392c6ad0ded09f89b9`；工作树源码/配置/资产 SHA-256 指纹：`d34f7320ca06f8d2caecc1dc43982121bcbcb6822d883806edf77531bbe410aa`（512 个文件明细见 [source-manifest.json](source-manifest.json)）。该指纹包含未提交源码与配置，不只依赖 HEAD。
- 本地 RTX 4060 Laptop、CUDA 可用；Torch 2.7.0+cu128、Isaac Lab 0.47.2、MuJoCo 3.11.0、MuJoCo Warp 3.11.0、Warp 1.16.0。每组用 2 env × 2 控制步；SuperMimic 显式降低 warmup/window/batch 以做 bounded acceptance，不代表收敛/质量验收。
- 每组首进程完成 4 个真实 transition；另起独立 CLI 进程从 iteration 1 full-restore 到 iteration 2，累计 8 transition。
- 首次动作包导出发现 Warp runner 丢弃 preflight 中的 motion hash 元数据；修正为保留并合并 preflight policy metadata 后，四组合及恢复进程全部按最终指纹重跑。

## 四组合结果

| 算法 × 后端 | 首轮真实采样 / updates | 恢复后累计 updates | checkpoint 可训练参数变化¹ | 重载 / 官方 verifier |
|---|---:|---:|---|---|
| ppo × isaaclab | 4; W/A/C 0/1/1 | W/A/C 0/2/2 | actor 6/6, critic 6/6 | TorchScript `0`; verifier **passed** |
| ppo × mujoco_warp | 4; W/A/C 0/1/1 | W/A/C 0/2/2 | actor 6/6, critic 6/6 | TorchScript `0`; verifier **passed** |
| supermimic × isaaclab | 4; W/A/C 2/2/2 | W/A/C 4/4/4 | actor 6/6, critic 6/6, world 10/10 | TorchScript `0`; verifier **passed** |
| supermimic × mujoco_warp | 4; W/A/C 2/2/2 | W/A/C 4/4/4 | actor 6/6, critic 6/6, world 10/10 | TorchScript `0`; verifier **passed** |

¹ 对比 iteration 1 与独立恢复后 iteration 2 checkpoint 的可训练网络张量；SuperMimic 的 world/actor/critic 均逐张量变化，PPO actor/critic 均逐张量变化。首轮日志同时记录到非零梯度范数和 update 计数。完整差值在 [checkpoint-comparison.json](checkpoint-comparison.json)。

四个动作包均从真实训练导出的 actor 生成 ONNX 并通过指定官方 `motion_policy_check` 与 `contracts/action-package/v1`；ONNX Runtime 相对 TorchScript（SDK joint order）的最大误差为 `5.72e-6`–`7.63e-6`。每个 verifier 均 `status=passed`、无 errors。验证记录：[package-verification.json](package-verification.json)、[onnx-parity.json](onnx-parity.json)。Verifier 对 `from_frame`/`to_frame` 各报告一个非致命 unknown-field warning。

## 回归与限制

- 全仓：**441 passed, 9 skipped, 11 subtests passed**；跳过项单列，未算作通过。开启 CUDA Warp 门控的任务/布局定向回归：**59 passed**，覆盖命名状态、坐标/关节、yaw/xy、reset/终止、真实与预测任务路径及历史/未来布局。详情见 [test-evidence.json](test-evidence.json)。
- 修复了测试兼容性而非训练逻辑：MuJoCo 3.11 未在顶层提供 `mujoco.Renderer`，mock 安装改为 `raising=False`；预导入 NumPy testing 避免全局 subprocess mock 影响延迟导入。真实 classic Renderer 因缺 `glfw` 仍不可用；不声称视频渲染已验证。
- Isaac Lab 输出存在 USD visual prim 引用警告，但物理仿真、训练和恢复均实际完成。短运行不代表收敛、策略质量或实机验收。

完整机器/源码信息与汇总：[environment.json](environment.json)、[acceptance.json](acceptance.json)。四组 CLI 命令、过程日志及其哈希见 [cli-runs.json](cli-runs.json)。
