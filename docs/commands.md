# 配置与运行入口

从仓库根目录执行。以下命令形状由当前参数解析代码核对；路径占位符必须替换，执行环境须自行配置。

## 配置与训练

[配置入口](../rl_infra/cli/config.py) 支持 Hydra overrides、资源检查和快照：

```sh
python -m rl_infra.cli.config experiment=mimic_stand_robust
python -m rl_infra.cli.config --check-resources experiment=mimic_stand_robust
```

配置组合不启动训练，也不证明训练就绪。[训练入口](../rl_infra/cli/train.py) 的预检由所选 runtime 执行：

```sh
python -m rl_infra.cli.train --preflight experiment=mimic_stand_robust
python -m rl_infra.cli.train experiment=mimic_stand_robust
```

第二条会实际启动训练。可选实验见 [configs/experiment/](../configs/experiment/)，资源、设备及恢复条件必须按所选配方核对。Go2 参考跟踪训练只通过共享组合入口运行；旧 RSL/`tracking_shared` Go2 路线已退役，旧双输入检查点不能恢复或导出。

## 策略导出

[检查点入口](../rl_infra/cli/export.py) 与 [ONNX 转换入口](../rl_infra/cli/export_onnx.py) 是两步：

```sh
python -m rl_infra.cli.export /path/model.pt --output /path/export
python -m rl_infra.cli.export_onnx /path/export --output /path/onnx
```

ONNX 转换读取 TorchScript export_manifest.json 并核对清单摘要。不要把策略目录直接视为可交付动作包；动作包另走 [deployment_export](../deployment_export/README.md)。

## 本地工作台与其他工具

```sh
python -m rl_infra.cli.webapp pages
python -m rl_infra.cli.webapp serve --no-open
```

[工作台入口](../rl_infra/cli/webapp.py) 读取 configs/infrastructure/webapp.yaml，并支持 host、port 和页面选择。它与 apps/training-console 是不同入口。

其他已注册命令及依赖以 [pyproject.toml](../pyproject.toml) 的 project.scripts 为索引；用对应命令的 --help 查看当前参数。scripts/ 中的 shell 入口还包含解释器选择逻辑，运行前应检查脚本及本机环境。

## Go2 参数化观测配方

`experiment=ppo_go2_shared_offsets` 与 `experiment=supermimic_go2_offsets` 使用同一组显式观测项，分别选择 PPO 与 SuperMimic。基于 `go2_shared` 的配置还可独立覆盖观测项及顺序、稀疏历史/未来窗口和未来参考字段。指定 `motion.bundle` 后执行预检或训练。观测布局变化会改变策略契约；旧双输入策略不做自动转换，需新建训练。

yaw 为 yaw(conjugate(actual_quaternion) × reference_quaternion) 的 sin/cos，各在 [-1,1]；不是直接相减两个欧拉 yaw。xy 为实际位置减参考位置，再旋入当前参考的投影航向系，单位米，不裁剪。仿真位姿作为干净输入；runtime 使用起点对齐的里程计位置和测量姿态，里程计属于估计值，不能当作独立真值。缺少有效位置时不能静默填零。

tracking_shared 仅保留未迁移的 G1 source 实现；Go2 训练使用 `go2_shared` 公共组合入口。此处不代表 GPU 四组合或实机验收已完成。
