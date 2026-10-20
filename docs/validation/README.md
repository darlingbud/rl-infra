# 导出与验证

## 检查点 → TorchScript → ONNX

导出读取检查点旁的训练快照，不用当前实验配置替换已训练的观测、动作或归一化。
需要 `resolved_config.yaml`、`policy_interface.json` 和有效检查点状态；已有输出拒绝覆盖。

```bash
python -m rl_infra.cli.export /path/model_6999.pt --output /path/export
python -m rl_infra.cli.export_onnx /path/export --output /path/export_onnx
```

TorchScript 导出在 CPU 执行，不启动 Isaac Lab；ONNX 转换需要安装 ONNX。
ONNX 目录含模型、解析配置、策略接口、`parity_samples.npz` 和 `export_manifest.json`。
启动验证时检查哈希并用样本核对实际 ONNX 推理，不能通过修改接口 JSON 强行加载不兼容模型。

## Isaac Lab 策略播放

在配置好的 Isaac Lab 环境中：

```bash
python -m rl_infra.cli.play /path/export --preflight
python -m rl_infra.cli.play /path/export --headless --duration 10
```

这里执行真实 Actor 推理，不是纯参考播放。`--motion` 只能选择训练契约中存在的参考。
若要记录单环境数据，使用 `--record-csv outputs/collection/my_play`；采集模式要求单环境、首帧开始、
使用保存的参考，不接受同时覆盖轨迹。采集运行遵循播放入口设置的名义条件，具体以输出 metadata 为准。

## MuJoCo sim2sim

```bash
SIM2REAL_MUJOCO_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python \
bash scripts/sim2sim.sh /path/export_onnx --headless --duration 10
```

去掉 `--headless` 可显示窗口，`--show-reference` 显示参考幽灵。
`--dynamics-model training` 使用训练 URDF 同源惯量模型；它仍是 MuJoCo，不能保证等价于 PhysX。
控制周期取模型训练契约，物理子步使用 MuJoCo 适配器的接触精度限制。

默认结果在 `outputs/sim2sim/<实验名>-<时间>/`，包含 `metrics.csv` 和 `result.json`。
超出训练阈值会记录到结果，当前默认不因此提前终止；`status=completed` 只表示跑完。
应查看失败项、足端/关节误差、力矩饱和及阈值超限比例，不能仅凭退出码判断效果。

此入口支持轨迹跟踪 Actor，不支持 AMP 指令转向。`--loop-mode` 等显示/回放覆盖不修改训练模型，
但结果不能再当成原训练契约下的严格验证。

## 单次实机入口

```bash
# 完全离线：不建立 DDS，不发送命令
bash scripts/onnxreal.sh /path/export_onnx eth0 --dry-run
```

`eth0` 是示例，实际接口须由操作者确认。脚本先准备本次 `runtime.json` 和 `runtime_reference.npz`，
再启动 Unitree 控制器；结果目录为 `outputs/real/onnxreal_<随机标识>/`。
如果输入不是 ONNX，脚本会先调用训练环境完成转换。

| 环境变量 | 用途 |
| --- | --- |
| `SIM2REAL_EXPORT_PYTHON` | 必要时转换 ONNX，默认 env_isaaclab |
| `SIM2REAL_MUJOCO_PYTHON` | 模型检查和运行参数准备，默认 m2kdr |
| `SIM2REAL_SDK_PYTHON` | 单次 Unitree 执行器，默认 deploy |

以上默认解释器位于 `~/miniconda3/envs/`，其他机器须覆盖，不能假定环境名称相同。
不带 `--execute` 的默认模式会建立通信并做只读预检，但不发布 LowCmd；它不同于完全离线的 `--dry-run`。
真实运动需要显式 `--execute` 并输入 `MOVE`。执行前核对目标机器人、有线接口、吊装/隔离测试区域和急停。
异常、Ctrl+C 和正常结束均由会话负责阻尼收尾；这不是经过完整实机验收的安全保证。

当前默认 LowCmd 目标频率为 500 Hz、RL 残差渐入 0.5 秒。
状态超时、方向偏差和重复 deadline miss 等安全处理以 `onnx_real --help` 及控制器代码为准，
不能把历史服务中的“全部警告”设置推断为当前单次入口的默认行为。

实现位置：`validation/deployment/onnx.py` 管策略循环，`backends/unitree/session.py` 管通信和接管。
准备阶段仍复用 MuJoCo 验证模块的模型检查，观测组装复用 MuJoCo 目录内的 NumPy 实现；
实际执行阶段不运行 MuJoCo、Isaac Lab 或 PPO 训练器。

## 数据记录与离线核验

单次实机记录为运行目录中的 `real_metrics.csv`，含观测/动作、参考/目标/实测关节数据及循环时效性字段。
字段定义见 `validation/deployment/onnx.py` 的 `REAL_TIMING_FIELDS`，不要套用旧 SDK 采集列名。
长尾延迟应结合最大 LowCmd 间隔、状态年龄、GC、上下文切换和缺页记录分析，不能只看平均耗时。

Isaac Lab 采集使用 `validation/collection/` 的预分配内存记录器，结束时保存 raw 数组并转 CSV。
SIGKILL、崩溃或断电会丢失尚未落盘的 RAM 数据。校验入口：

```bash
python -m rl_infra.validation.collection.check outputs/collection/my_play
python -m rl_infra.validation.collection.verify outputs/collection/my_play \
  --model /path/export --project-root .
```

离线重放校验只支持它已适配的记录/策略契约，不是对任意 AMP、实机 CSV 或第三方部署包的通用验收。

## 服务部署交付

[deployment_export/](../../deployment_export/README.md) 生成服务接受的 `go2.policy.package.v2`，
只覆盖已适配的 64 维无记忆 Mimic 子集。它不包含常驻服务，也不上传安装或执行真实动作。
Python `onnxreal` 的 runtime 文件与该协议不是同一种格式。
文件完整性、源模型数值、native runtime 数值、动力学效果和实机验收必须分别记录。
