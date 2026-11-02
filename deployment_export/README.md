# 部署包导出

独立于训练和实机控制循环的离线交付工具。最初由 runtime 导出示例适配，现对齐
`lowlevel-runtime` 提交 `1f44641` 的 package.v4 / motion.v3 / runtime.v2 帧区间与默认值约定，
已适配本仓库当前模块布局；运行时不导入服务仓库、ROS2、Unitree SDK 或 MuJoCo。
这是 rl-infra 的导出适配器，不是适配任意训练框架的通用转换器。

改动说明、前端默认值规则、完整真实示例与最新 runtime 版本对应关系见
[Go2 RL 动作包导出改动说明与交付规范](../docs/infrastructure/go2-export-v4-20261102.md)。

源模型与 ONNX 的样本一致性检查与 MuJoCo 验证共用
`rl_infra.policy.parity`：`rtol=1e-4, atol=1e-4`。
仅放宽 float32 数值比较的绝对容差；非有限值、形状错误、哈希错误和动作验收规则不变。

```text
deployment_export/
├── __main__.py              # python -m deployment_export
├── export_rl_infra_v2.py    # 训练契约到部署协议的映射
└── package_helpers.py       # motion 内嵌清单、SHA256、ZIP 校验
```

## 使用

在项目根目录运行，输入为已完成 ONNX 导出的模型目录。输入必须包含清单覆盖的
`policy.onnx`、`resolved_config.yaml`、`policy_interface.json`、`parity_samples.npz`，
并能访问与训练摘要一致的机器人和轨迹资产。依赖 NumPy、ONNX Runtime、OmegaConf 及本仓库代码；
可在安装项目时选择 `.[package-export]`。

```bash
python -m deployment_export /path/to/export_onnx \
  --project-root /path/to/rl-infra \
  --output releases/my_action/v1 \
  --action-id my_action \
  --action-version v1 \
  --display-name 我的动作
```

也可使用安装后的命令 `rl-infra-export-package`，参数完全相同。
当前项目中可用带上述依赖的 `env_isaaclab` Python。输出目录、ZIP 和 SHA256 文件不得已存在。
符合静止站立条件时，显式添加 `--static-standby`，不得把普通运动包直接标记为站立包。

## 支持边界

- 仅无记忆 64 维 Mimic Actor、单输入/输出 float32 ONNX；不是 AMP 转向导出器。
- 观测项和排列须与标准 64 维契约一致，不支持历史/未来窗口、额外动作裁剪和多轨迹接续。
- 普通动作须为训练有效参考的一次性片段，并启用轨迹末尾终止；不将循环训练偷偷改成一次播放。
- 使用训练的有效参考数组，保留生成、末尾停顿、采样偏移、动作缩放、PD 和软关节目标限位。
- 执行时长须处于最终参考采样点到帧覆盖终点之间，不擅自截断/延长训练时长。
- 静止站立须每帧姿态相同、参考速度为零、训练不按轨迹末尾终止；导出为 continuous + hold 时钟。

配置不在支持范围时明确拒绝，不修改训练快照、模型或原始轨迹。

## 输出与验证

```text
releases/my_action/
├── v1/
│   ├── motion.json          # motion.v3：对外身份、参数声明和 runtime.json 摘要
│   ├── runtime.json         # runtime.v2：内部身份、执行规则、观测、动作、PD、参考
│   ├── policy.onnx
│   └── assets/*.npy         # 部署参考及具名前端参考扩展
├── my_action-v1.go2pkg.zip  # ZIP 内部为 my_action/v1/...
└── my_action-v1.go2pkg.zip.sha256
```

导出前验证输入清单、训练契约、资产摘要、模型 IO，并用训练导出的样本实际运行 ONNX 对比；
`source_model_parity=passed` 仅表示本次源模型样本对比通过。
新包使用 `go2.policy.package.v4`，不生成 manifest.json；motion.json 的 files 仅覆盖
runtime.json 的大小和 SHA256，不覆盖 motion.json 自身、ONNX、NPY 或验证资源。
`motion_sha256` 是 motion.json 原始字节的摘要，不能独立绑定模型和轨迹；
完整交付内容使用 `archive_sha256` / ZIP 的 .sha256 绑定。ZIP 回读校验 CRC、motion.json
及 runtime.json 摘要，不提供签名信任链。模型和轨迹有效性仍须由 native 加载和独立验收确认。
旧 v2/v3 包保留完整性读取与归档兼容，自动任务重试可复用已生成的旧包，不自动迁移或覆盖旧制品；
这不代表新 runtime 能执行旧普通动作。新版普通动作加载器要求 runtime.v2，站立槽位有旧格式兼容例外。
部署端须先使用支持新协议的实现；不能只升级接口包或复制协议文档。

普通动作 policy_type=mimic，motion.reference 从实际参考数组生成 fps 和 frame_count=N。
motion.parameters 声明四个可选参数，均为 required=false、has_default=true：

| 参数 | ROS 类型 | 默认值 | 内部绑定 |
| --- | --- | --- | --- |
| start | INTEGER (2)，帧 | 0 | reference.playback.start_frame |
| end | INTEGER (2)，帧 | N | reference.playback.end_frame |
| duration | DOUBLE (3)，秒 | 0.0 | execution.duration_s |
| loop | INTEGER (2)，次数 | 1 | reference.playback.repeat_count |

前端/上层从 default_value 补齐完整请求，再发送给 runtime；runtime 不读取 motion.json 或补默认值。
区间为 [start,end)，须满足 0 <= start < end <= N；end=N 不能作为数组下标。
duration=0 自动采用所选片段时长×loop；正值须至少覆盖一次片段，不改变播放速度。
loop 至少为 1，循环接缝不自动平滑。独立数值范围随声明导出，组合约束由上层与 runtime 检查。
execution.kind=finite、end_condition=reference_or_duration；绑定的槽位不同时写入内部固定值。
默认请求仍为全轨迹播放一次。旧版固定秒数包不会被自动修改，需使用新 action_version 重新导出。

站立包不写 policy_type，execution 使用 continuous/none、duration_s=0，保留显式 hold 和 startup_pose。
两类包都在 runtime.identity 写入与 motion.identity 一致的 action_id/action_version/role；
execution 不再放入 motion.json。AMP 仅有协议设计，当前导出器和目标加载器不提供 AMP 执行能力。

导出器尚不生成部署协议中的 `validation/model.npz` 或 `validation/runtime.npz`。
输出报告中的 package model parity、C++ runtime parity、仿真和实机均为 `not_run`；
源模型通过不代表部署观测/目标与训练数值一致，更不代表实机安全。
完整协议以 `lowlevel-runtime/contracts/SPEC.md` 和 native 加载器为准。交付后仍需在 runtime 环境执行：

```bash
ros2 run motion_runtime motion_policy_check /absolute/package_root my_action v1 \
  --int=start=0 --int=end=813 --param=duration=0 --int=loop=1
# 站立包追加 --standby
```

上例 end=813 应替换为本包 motion.json 声明的默认帧数。站立包无需这四项参数。
新版 motion_policy_check 检查 runtime.json、模型和资产能否加载，不自动执行包内 parity 样本。
旧加载器的旧包检查行为不代表新版兼容性。离线加载通过不等于数值 parity、MuJoCo 或实机验收通过。

本仓库的 Python `onnxreal` 仍读取它自己的单次验证格式，不能直接加载这里的部署包。
服务代码没有迁回本仓库；不依赖运行时读取另一个仓库。协议 Schema 的固定测试快照见
tests/deployment_export/schemas/，不将快照作为第二份协议来源。
