# 导出与交付产物

保存正式导出的模型或部署包，和训练目录、临时验证结果分离。
检查点 → TorchScript → ONNX 见 [验证指南](../docs/validation/README.md)。
`go2.policy.package.v2` 由独立 [deployment_export/](../deployment_export/README.md) 生成。

交付版本应使用全新目录；哈希、来源配置及数值验证状态一起保留。
本仓库不上传安装或启动远端服务，交付文件存在不代表 native、仿真或实机验收已通过。
产物默认被 Git 忽略，本 README 保留。
