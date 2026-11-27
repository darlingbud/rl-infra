# 动作包导出

依据：[export.py](export.py)、[validation.py](validation.py)、[package_helpers.py](package_helpers.py)。

```sh
python -m deployment_export /path/source \
  --project-root /path/rl-infra \
  --output /path/releases/walk/1.0 \
  --action-id walk --action-version 1.0 \
  --contract-dir /path/runtime/contracts/action-package/v1 \
  --verifier /path/build/motion_policy_check
```

源码读取策略描述、resolved_config.yaml、模型和参考数据；output 必须不存在。
当前实现区分 tracking_two_input_v1 双输入与 Mimic 路径。未知格式未在所有分支提前拒绝，不能据此宣称兼容任意策略。

生成 motion.json、runtime.json、policy.onnx、reference.npz。motion schema 为 go2.action-package.motion.v1，runtime 内部 schema 为 go2.policy.runtime.v3。

流程为写入资源、冻结清单、调用外部 verifier、归档。validation.py 要求 contract_id=go2.action-package、version=1.0.0，并将契约目标、能力和 motion 参数默认值传给 verifier。仅返回码成功且 JSON status=passed 后继续归档。失败可能留下输出目录，重新执行需选择新目录或先人工处理失败产物。

协议权威是调用时指定的 runtime 契约目录。本文不复制字段规范，不将官方校验解释为闭环或实机验收。导出依赖也会随源模型格式变化，不能仅凭安装 package-export 依赖组推断所有转换路径可运行。

首次导出与控制台重试共用 [publication.py](publication.py)。重试重新执行官方校验，且要求 ZIP 的完整路径集合、motion.json 和每项资源字节均与冻结目录一致；仅摘要和 CRC 正确不足以复用。重试不自动修复已完成但不一致的交付物。
