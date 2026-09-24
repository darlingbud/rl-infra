# 本地导入目录

| 目录 | 内容 |
| --- | --- |
| `server1/` | 1 号服务器下载的训练模型与配置。 |
| `server2/` | 2 号服务器下载的训练模型与配置。 |
| `server3/` | 3 号服务器下载的训练模型与配置。 |

服务器下载布局：`server<编号>/<实验>/<任务>/<检查点>/`。
检查点目录包含训练权重、解析配置和策略接口；其下可生成 `export/`、
`export_onnx/` 等导出目录。下载使用 `scripts/download.sh`，不会自动导出。

正式轨迹与机器人模型位于项目 `assets/`。
历史配置、运行记录中的原路径作为溯源信息保留，不批量改写带校验的导出包。

2026-09-24 整理：删除 `legacy/`、`server9/`、`server15/`（合计约 3.1 GB），
只保留 `server1/`~`server3/`。原因：9 号 / 15 号服务器已下线，其 28 个
ONNX 导出包不再维护。连带移除了硬编码 `server15/` 路径的
`scripts/temporary_real_dq_filter.sh` 与 `tools/diagnostics/diagnose_obs_jitter.py`。
2026-09-16 曾把直接位于 `imports/` 下的 12 个历史目录移入 `legacy/`，本次一并删除。
