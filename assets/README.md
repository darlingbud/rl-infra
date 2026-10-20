# 机器人与参考轨迹

`robots/` 保存机器人资产和清单，`motions/` 保存具名参考轨迹包。
实际训练模型和 MuJoCo 模型路径来自 `configs/environment/robot/`，不要从旧实验名推断模型版本。
各资产原有许可证、模型 README 和 CHANGELOG 保持原样。

轨迹采用 `motion.npz` + `motion_manifest.json`，通过名称映射关节和 body，校验机器人身份与摘要。
训练输入固定 50 Hz；source 与 training 档位不等价。
当前包含舞蹈、step 转向、熊猫步和 10 秒站立等参考，不自动绑定默认训练动作。

导入、格式和预览见 [环境指南](../docs/environment/README.md)。
训练资产与带哈希的历史产物不因文档重写而修改。
