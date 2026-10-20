# 本地下载与导入

保存服务器下载的检查点、训练快照及上游待处理数据，不作为正式轨迹资产目录。
下载通过 `scripts/download.sh`，具体服务器与目录以 `configs/infrastructure/servers.yaml` 为准。
使用前核对 `resolved_config.yaml`、`policy_interface.json` 和检查点的一致性。

不在文档固定服务器目录清单；模型路径由操作者显式选择，不自动导出或部署。
正式轨迹在 `assets/motions/`，交付物在 `releases/`。数据默认被 Git 忽略，本 README 保留。
