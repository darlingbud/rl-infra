# 上游包接口文档

- `INTERFACE.md`：`go2.policy.package.v4` / `go2.policy.runtime.v3` 接口说明
- `examples/runtime-mimic.json`：单输入 64 维示例
- `examples/runtime-supermimic.json`：双输入示例
- `examples/motion.json`：动作元数据与完整性清单示例

适用对象：动作控制台、低层 runtime、部署与验收工具。

关键约束：

1. 包边界一律 SDK 关节顺序，模型内部顺序由 `joint_reorder` 和 ONNX 输出置换处理
2. `reference.playback` 对 mimic 包必填
3. 参考数组必须 C 顺序 little-endian float32
4. `motion.files` 登记除 `motion.json` 外的全部文件
