# 部署包 SDK 验证（指令驱动 / 非模仿）

`scripts/sdk_deploy.sh` → `rl_infra.cli.sdk_deploy`：给**推理时没有参考轨迹**的部署包做 SDK 仿真验证。
动作是绝对关节位置目标（`action.kind = joint_position`）、观测里只有本体状态 + 用户指令的那类策略。

模仿回放（有参考轨迹、动作是残差）继续用 `scripts/onnxplay.sh` → `rl_infra.cli.sdk_validate`。

## 分工

| | `onnxplay.sh`（sdk_validate） | `sdk_deploy.sh`（sdk_deploy） |
| --- | --- | --- |
| 参考轨迹 | 必需，播放 motion bundle | **不需要** |
| 观测来源 | 我们的 `observation` 项集 | 包内 `deploy.yaml` 的 `obs.layout` |
| 动作语义 | `reference_residual` | `joint_position`（绝对位置）或 `joint_velocity`（关节速度） |
| 判定 | 对参考的 `joint_rms` | 指令跟踪（速度/朝向）+ 姿态 + 生存 |

## 用法

```bash
cd ~/work/rl-infra
PKG=/path/to/deploy_package          # 含 deploy.yaml + policy.onnx

bash scripts/sdk_deploy.sh $PKG                                    # 离线预检（不起仿真）
bash scripts/sdk_deploy.sh $PKG --simulate --plan "0.0:4,0.1:8,0.2:8,0.3:8"
bash scripts/sdk_deploy.sh $PKG --simulate --plan "0.2:10,0.3:10:30" --duration 20
```

- `--plan` 是**指令计划**：`speed:seconds[:dir_deg]`，逗号分隔。方向是世界系绝对朝向（与训练一致），
  运行时会按实测 heading 换算成 yaw 系单位向量填进 `obs[133:137]`。
- `--kp/--kd` 覆盖全部关节增益（对照实验用；覆盖值另存 `runtime_pd_override.json`，原始 `runtime.json` 不动）。
- **键盘速度输入**（仿真时默认启用）：`w/s` 调速（±0.05 m/s）、`a/d` 转向（±10°）、`空格` 停车、`r` 方向归零、`q` 提前结束。
  非 TTY（重定向或后台运行）会自动降级为 `--plan` 的脚本指令；`--no-keyboard` 可显式关闭。
- **速度箭头窗口**（仿真时默认启用）：独立进程弹一个窗口，蓝箭头=命令速度矢量、绿箭头=实测速度矢量，
  两者都画在"机头朝上"的机体系里；`--arrow-scale` 调矢量长度，`--no-arrow` 关闭。
  窗口是只读显示，与真机/SDK 链路无关，关掉窗口不影响运行。
- 其余参数（`--stand-time` / `--stand-hold` / `--joint-speed-mode` / `--duration`…）原样透传给 `sdk_validate run`。
- 本入口默认 `--stand-pose clip`（站立交接目标取包内 `init_pose` 的 nominal 站姿）与 `--rl-ramp 0`
  （绝对位置动作不能走残差斜坡）。

## 产物（`outputs/sdk/deploy_sdk_XXXXXXXX/`）

| 文件 | 内容 |
| --- | --- |
| `runtime.json` | 由 `deploy.yaml` 生成的运行契约（含 obs 布局、指令接口、PD、限位、文件哈希、URDF 哈希） |
| `sdk_metrics.csv` | 逐控制步：`obs_0..obs_{N-1}`、`action_*`、`target_q_*`、`measured_q_*`、`state_age_s`、`overrun_s` |
| `command_metrics.csv` | 逐控制步的指令跟踪：指令速度/方向、实测 heading、yaw 系速度、沿指令方向速度与误差 |
| `command_summary.json` | 分阶段汇总：实测速度、速度误差、末段朝向误差、高度范围、关节限位越界次数 |
| `shadow_state.json` / `shadow_states.csv` | base 位置与姿态（来自 `rt/sportmodestate`） |

控制台会直接打出分阶段汇总，例如：

```
[deploy] 指令跟踪汇总（360 控制步 / 12.0 s）
  指令 0.10 m/s @    0.0° → 实测 0.09 m/s（误差 -0.01）| 末段朝向误差   +1.2° | 高度均值 0.271
```

## 契约要求（与 `docs/部署包最小要求与建议.md` 一致）

`prepare` 会逐条校验，不合格直接报错：

1. `obs.layout` 索引连续、`size` 与范围一致、求和等于 `obs.dim`；
2. `joint_order` 12 个不重复关节；`joint_limits` / `init_pose` 12 维且 `init_pose` 在限位内；
3. `control.mode` / `action.kind` 成对匹配，只支持两种：
   - 位置：`joint_position_target` + `joint_position` → `target = clip(raw, joint_limits)`；
   - 速度：`joint_velocity_target` + `joint_velocity` → 输出即关节速度目标（rad/s），
     下发改到 `LowCmd.motor_cmd[i].dq`，**不做关节限位裁剪**（kp 通常应为 0、kd 取包内值）；
     站立/交接相位仍然用位置模式，只有 RL 相位切速度。
4. `policy.onnx` 输入 `[1, obs.dim]`、输出 `[1,12]`，且与包内 `deploy.yaml` / `README.md` 的哈希一致；
5. 足端 FK 需要 URDF：默认用仓库 `assets/robots/go2/isaaclab/urdf/go2_description.urdf`，可用 `--urdf` 覆盖。

## 观测项的组装规则（当前实现）

| `obs.layout` 里的名字 | 本入口如何得到 |
| --- | --- |
| `root_height` | `rt/sportmodestate.position[2]` |
| `root_rot_tan_norm` | base 四元数去掉 yaw 后的旋转，`[R·[1,0,0], R·[0,0,1]]` |
| `root_lin_vel` / `root_ang_vel` | `sportmodestate.velocity` / IMU 陀螺，旋到 yaw 系 |
| `<LEG>_<part>_rot_tan_norm` | 该关节按 URDF 轴 + 关节角构造旋转后取 `tan/norm` |
| `<LEG>_foot_CONST` | 常量 `[1,0,0,0,0,1]`（fixed 关节的恒等旋转特征） |
| `joint_velocities` | 关节角速度（顺序 = `joint_order`） |
| `foot_positions_rel_root` | URDF 前向运动学（base 系）→ yaw 系，腿序由 `--foot-order` 指定（默认 `FR FL RR RL`） |
| `tar_dir_local` / `tar_speed` / `face_dir_local` | 由 `--plan` 的世界系指令 + 实测 heading 换算 |

未实现的项会直接报错而不是静默填零 —— 宁可失败也不要喂错分布。

## 尚未做 / 边界

- **只做 SDK 仿真**：不建真机链路；上机前还需处理站姿交接差值、`base_lin_vel` 的状态估计、
  真机 PD 标定（包内是仿真值）。
- **只验证了 Go2 12 自由度 + 4 个 fixed 足端关节**这一种布局；换机器人要补 `foot_order` 与 URDF。
- **`--plan` 为脚本化指令**，没有随机方向/速度采样（训练里是 4–7 s 随机换向）；需要按训练分布压测时再加。

## 后续统一（路线）

本入口的字段（`obs.layout` / `command` / `control` / `action`）就是打算与训练侧共用的那套：
把训练任务的观测规格写进同一份配置后，训练、导出、SDK 验证可以读同一个来源，
`deploy.yaml` 只是它的一种导出形态；届时 `sdk_deploy` 不需要再为每个包单独适配。
