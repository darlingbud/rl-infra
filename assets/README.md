# 资产与轨迹

模型与轨迹分开管理。同一模型版本只在 robots 下保存一份，多个轨迹共享。

- `robots/<robot>/<version>/`：机器人文件与资产清单，记录关节、坐标、执行器参数、后端映射和哈希。
- `motions/`：冻结的训练轨迹及来源清单，记录格式版本、时间、单位、关节顺序和处理流程。

## 当前 keyframe 资产

MuJoCo当前共享模型：`robots/go2/b56123ea2bf0-grounded/asset_manifest.json`，格式为 MJCF，已修正 Home 接地高度。
Isaac Lab共享模型：`robots/go2/isaaclab-urdf-9d22e9df/asset_manifest.json`，格式为URDF，运行时转USD。
`configs/robot/go2_dual.yaml` 分别通过 `robot.models.mujoco.asset_manifest` 和
`robot.models.isaaclab.asset_manifest` 声明路径；`keyframe_kuabu` 默认选择此配置。
`robot.asset_manifest` 为训练模型路径别名。路径相对于 refactor 根目录解析。

当前轨迹为 `motions/side_step_keyframe/` 和
`motions/side_step_keyframe_opposite/`，均匹配上述接地修正版共享模型。
一个名称对应一个轨迹包，不使用版本中间目录；manifest里的revision仅保留来源记录，不参与路径选择。
一键播放脚本、播放文档及测试已切换到新版本。新导出包暂保留独立 asset 快照用于溯源；
运行时模型路径仍由配置提供，校验必须核对模型身份和哈希。
播放器只读取当前assets中的具名轨迹，不寻找、恢复或自动选择旧轨迹。

此前对旧版本的资产分离保持模型文件、motion.npz 和 provenance 原样，仅移除轨迹清单的旧内嵌模型路径，更新清单校验值。
镜像轨迹的 parent 哈希仍指向生成时的原始父清单（保存在其 provenance 中），不改写历史来源。
原清单、原报告以及重复模型副本移入被 Git 忽略的 `imports/asset-separation-20260907/`，可恢复。
provenance 中源码所用旧路径属于冻结的历史记录，不是当前运行配置。

MuJoCo模型已实际加载验证，Isaac Lab URDF已静态检查、实际GPU加载待验证。
当前两条轨迹为严格 50 Hz、141 帧、2.8 秒的 source 包；仍需跨模型一致性检查、FK 和速度补全及完整验收，不能仅凭均匀频率作为 training 包。
本次不绑定默认训练轨迹，也不修改原项目资产。
