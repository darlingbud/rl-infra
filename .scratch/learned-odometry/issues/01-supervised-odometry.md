# 01: 真实仿真中的监督里程计

**What to build:** 配置启用后，在现有 SuperMimic 参考跟踪训练采样中，以本体观测历史和上一动作预测二维水平速度，使用 yaw 真值转换并积分为动作相对位移。仅用真实仿真状态监督速度和累计位移，记录估计误差；本票策略仍使用真值位置误差。

**Blocked by:** None (can start immediately)。

**Status:** claimed

- [x] 通过现有训练入口显式启用该能力；关闭时保留原训练行为，不支持的学习路线或后端组合在启动前明确拒绝。
- [x] 固定历史窗口与 MLP、学习率、监督权重、反传长度均可配置，兼容默认值及其依据记录在实验配置中；沿用现有动作数据和策略初始化方式。
- [x] 估计器输入不包含参考轨迹、特权位置或依赖估计器的跟踪误差；标签仅来自真实仿真状态。
- [x] 速度输出位于当前机器人水平朝向系，使用真实 yaw 转换；速度区间、姿态、上一动作、积分步长与监督位置时间对齐。
- [x] 动作起点重置对应环境历史与积分；异步环境重置不影响其他环境，跨训练片段保留累计积分数值且不以真值校正。
- [ ] 速度与累计位移损失分别记录并加权训练，有限序列边界截断梯度；真实仿真短采样可完成估计器参数更新。
- [x] 以已知直线与转向轨迹、异步重置和片段切分验证坐标、时间对齐、累计位移与监督行为，优先通过现有任务及训练边界测试。

## Comments

- Verification: `PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_supervised_odometry.py tests/tracking/test_factory.py tests/tracking/test_resume.py tests/tracking/test_composable_entry.py` — 36 passed.
- Full suite: 446 passed, 9 skipped; 2 unrelated deployment-export tests fail because the sibling `lowlevel-runtime/contracts/action-package/v1/contract.json` is absent.
- The real MuJoCo Warp sampling acceptance remains unverified: the available environment has MuJoCo / MuJoCo-Warp 3.11.0 and `warp-lang` 1.16.0, while the runner requires 3.16.0 / 1.18.0 respectively. CPU tests verify physical-transition supervision, parameter updates, trajectory integration, asynchronous resets, and truncated sequences; this does not replace the required qualified simulator smoke run.
