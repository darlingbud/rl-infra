# 训练算法依赖

`rsl_rl/` 是本项目维护的 RSL-RL fork，加载器检查 `rsl_rl_ad_v1`、版本 `3.0.1+ad.v1`
和实际导入路径，避免误用环境中的其他同名包。
原始许可证及依赖内部说明保留，不随项目文档归档删除。

项目集成在 `rl_infra/learning/algorithm/rsl.py`，AMP 接线在 `rl_infra/learning/amp/ppo.py`。
不要通过修改导入路径绕过版本检查。训练与依赖环境边界见 [基础设施指南](../docs/infrastructure/README.md)。

## 动作包 runtime 子模块

`lowlevel-runtime/` 是官方 Git submodule，固定到主仓库记录的提交。
动作包契约从 `lowlevel-runtime/contracts/action-package/v1/` 读取，校验器从同一提交构建。

首次克隆：

```sh
git clone --recurse-submodules <rl-infra-url>
```

已有 checkout 补齐或切换版本后同步：

```sh
git submodule update --init --recursive
```

构建 CPU 校验器（ONNX Runtime 路径需包含 include/ 和 lib/）：

```sh
cmake -S third_party/lowlevel-runtime/native/src/motion_runtime -B build/runtime-verifier \
  -DMOTION_RUNTIME_CORE_ONLY=ON -DBUILD_TESTING=ON \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build/runtime-verifier -j2
ctest --test-dir build/runtime-verifier --output-on-failure
```

导出时传入 `--contract-dir third_party/lowlevel-runtime/contracts/action-package/v1`
和 `--verifier build/runtime-verifier/motion_policy_check`。
完整独立发行包构建脚本见子模块 `native/src/motion_runtime/standalone/`。

更新时先在子模块 checkout 明确提交，完成构建和导出回归，再在 rl-infra 中
`git add third_party/lowlevel-runtime` 并提交引用变化。不要自动追踪远端最新提交。
私有仓库的首次下载需要 Codeup SSH 访问权限。
