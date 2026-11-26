# 动作包导出

唯一协议权威是目标 runtime 仓库的 `contracts/action-package/v1/`，包括
`contract.json` 引用的 Schema 和语义文件。本目录不维护协议副本。
旧 package.v2/v3/v4 导出入口已删除，不提供兼容导出或旧包复用。

统一入口：

```sh
python -m deployment_export SOURCE \
  --project-root /path/to/rl-infra \
  --output releases/walk/1.0 \
  --action-id walk --action-version 1.0 \
  --contract-dir /path/to/lowlevel-runtime/contracts/action-package/v1 \
  --verifier /path/to/current-build/motion_policy_check
```

安装后的 `rl-infra-export-package` 使用相同入口。工作台 worker 配置必须提供
`package_contract_dir` 和 `package_verifier`，重试也必须重新通过官方校验。
使用原生 `motion_policy_check`，而非会强制替换 contract-dir 的发行包 launcher。

当前导出 finite_duration：支持标准 64 维 Mimic 和 tracking_two_input_v1
SuperMimic 输入。生成 motion.json、runtime.json、policy.onnx、reference.npz。
motion 使用 go2.action-package.motion.v1；runtime 的内部 schema 名称仍是
 go2.policy.runtime.v3。六个参考数组合并为数值 NPZ，完整文件清单覆盖 runtime、模型和参考。
AMP/unbounded_duration 导出尚未实现；旧 static-standby 选项已移除。

导出器显式提交 start/end/duration/loop 默认值给官方 CPU verifier，读取契约声明的
目标与能力。只有官方返回 status=passed 才生成 ZIP 与 SHA256 文件；失败保留目录
供排查，不生成成功交付物。校验包含真实参考加载和一次 CPU 推理，不代表闭环质量。
输出目录必须不存在。现存归档不会迁移或覆盖。

测试需要设置对应 runtime 仓库并构建其 verifier。测试不复制协议 Schema，也不以
Python 自建规则替代官方合格性检查。库存/ZIP 校验仅检查交付字节完整性。
