# 正式提交时的轨迹资产入库部署记录

2026-10-26 已部署常驻网关 server2。仅覆盖 `control.py`、`settings.py` 并新增 `motion_assets.py`；基于已部署的 inline 版本，不包含尚待 GPU 验收的 episode 采集改动，不重启 worker。

- 上一版本：`~/.local/share/rl-infra/training-console/releases/9a5f150-inline-cd8033ccf4e6`
- 当前版本：`~/.local/share/rl-infra/training-console/releases/9a5f150-inline-assets-58b958cfa016`
- 文件摘要：当前版本根目录的 `motion-assets-deployment.json`
- 发布前 SQLite 备份：`~/.local/share/rl-infra/training-console/backups/motion-assets-1792987771/control.sqlite3`
- 配置无需修改；默认入库到 `/home/xiaoyang/work/rl-infra/assets/motions/imported/`。服务用户有写权限。

预检不入库；新正式任务先发布完整标准 bundle，再创建队列记录。任务响应新增 `motion_asset`，历史任务返回 null。不同来源、动作、版本及冻结摘要生成不同资产 ID，已存在但损坏的资产阻止任务创建。完整协议见 `../handoff/README.md` 的“正式提交时的轨迹资产入库”。资产文件不自动提交 Git。

验证：

- 70 项后端测试通过，涵盖预检隔离、真实标准 bundle 转换和入库、版本隔离、重复提交、损坏输入、磁盘写入失败后重试、路径与符号链接拒绝。
- 2 项交接 HTTP 测试通过；真实 URL/inline 输入转换后正式提交、资产引用 OpenAPI 校验及原有任务/日志/产物交付链路均在临时网关验证，不使用 GPU。
- 服务器上使用实际发布模块、真实标准 bundle 在临时目录完成预检不入库→正式创建任务→逐字节校验→幂等重试验收；临时目录已清理。
- 公网 HTTPS：带集成凭证服务器列表 200（2 个节点均在线），既有 jumping 任务详情 200、stage=done、motion_asset=null；无凭证 401。
- 正式资产库没有写入验收样例，没有新增真实训练任务。

回滚：将 `current` 原子切回上一版本后仅重启 `training-console-gateway.service`。此改动不新增数据库表，旧代码忽略预检 JSON 中新增的引用字段；已经入库的资产目录保留。
