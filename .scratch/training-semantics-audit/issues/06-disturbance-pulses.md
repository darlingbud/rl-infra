# 06: 速度冲量与力／力矩脉冲

**What to build:** 共同采样和调度将速度冲量、足端力和基座力矩脉冲施加到两后端。

**Blocked by:** 04: 质量、惯量、质心和增益随机化

**Status:** ready-for-human

- [x] 共同定义方向、幅值、坐标、间隔和持续时间；速度冲量用 m/s，力用 N，力矩用 N·m。
- [ ] 相同样本及调度序列在真实后端验证方向、量级、持续时间和施加对象，不重复施加或跨回合残留。
- [ ] 逐项声明支持并前置拒绝无法施加项；记录显式映射及误差，不使用隐藏补偿。
- [ ] 真实入口验证配置生效，并在独立恢复和新回合重置后验证调度按声明继续。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Implementation evidence

- `rl_infra/learning/dr/disturbance.py` defines one shared per-environment scheduler for world-frame XY additive velocity impulses (m/s), one-foot world-frame force pulses (N), and world-frame base torque pulses (N·m). Force and torque durations use control steps rounded up; reset clears only selected environments and resamples their intervals.
- Isaac Lab now consumes the common schedule; MuJoCo Warp applies XY `qvel` deltas and the same sampled wrench through `xfrc_applied` at configured foot/base bodies. Both preflights declare these three capabilities individually; unsupported selected items remain rejected. These are direct SI/world-frame mappings with no conversion or compensation; real readback error remains unmeasured.
- `configs/task/randomization/default.yaml` now exposes the base-torque defaults and documents direction, frame, unit, interval, and duration semantics.
- CPU evidence: `tests/learning/test_disturbance_pulses.py` covers SI magnitudes, pulse lifetime, per-environment reset isolation, and reproducible scheduling; `tests/tracking/test_composable_entry.py` covers per-backend preflight. The opt-in Warp acceptance test is in `tests/tracking/test_mujoco_warp_go2.py`.

### Pending acceptance criteria

- Run the opt-in Warp test on the real MuJoCo Warp backend and add/perform equivalent Isaac Lab/PhysX acceptance; verify applied direction, magnitude, target body, duration, absence of duplicate application, and no cross-episode residual from backend-observed behavior.
- Exercise the public training entry with configured disturbances, then save/restore in an independent process and verify the declared fresh-episode schedule continues after restore/reset.
- Record real-backend readback/physical evidence and mapping error/tolerances. No Isaac Kit or GPU acceptance run was launched for this implementation.
