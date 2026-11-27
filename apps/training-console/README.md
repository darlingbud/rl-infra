# 独立训练控制台

本目录是独立 Python 工程；[server/pyproject.toml](server/pyproject.toml) 注册 training-console 命令。
[run.sh](run.sh) 将 server/src 加入 PYTHONPATH，并使用 TRAINING_CONSOLE_PYTHON（默认 python3）运行 training_console serve。

```sh
bash apps/training-console/run.sh --help
```

- [后端源码](server/src/training_console/)
- [后端测试](server/tests/)
- [HTTP 契约文件](contracts/openapi.yaml)
- [动画片段 Schema](contracts/epoch-clip.schema.json)
- [配置](config/)
- [部署实现](deploy/)
- [UI](ui/)

上述契约文件保留为工程输入；本轮未重新验证其与实现一致性，不继承旧交接文档的联调结论。部署参数以实现和实际配置核对，不从已删除的历史说明恢复操作命令。
