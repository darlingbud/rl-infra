# 本地网页工作台

工作台在本仓库维护，运动服务和 OTA 没有迁回。后端为标准库 HTTP 服务，配置依赖 PyYAML，
前端图表使用本地 vendored uPlot，无 CDN、无需 Node 构建。可选依赖为 `.[workbench]`。

## 启动与停止

在项目根目录运行：

```bash
bash scripts/webapp.sh serve --no-open
# http://127.0.0.1:8360/#training

bash scripts/webapp.sh pages
# 只启用轨迹库时：
bash scripts/webapp.sh serve --pages motions --page motions --no-open
```

可用 `--port` 换端口；不加 `--no-open` 会尝试打开浏览器。
在运行服务的终端按 Ctrl+C 停止。安装后也可用 `rl-infra-webapp` 或 `python -m rl_infra.cli.webapp`。
若当前 Python 没有 PyYAML，脚本会按 `select_python.sh` 选择可用解释器；
可设置 `SIM2REAL_SERVERS_PYTHON` 显式指定。不要依赖已迁出的 `train_logs.sh`。

默认只监听 `127.0.0.1`，没有用户认证，不应直接暴露到公网或不可信网络。
POST 接口拒绝显式跨站来源，但这不替代网络隔离或身份认证。

## 三个页面

| 页面 | 功能与影响 |
| --- | --- |
| 训练 | 通过 SSH 只读拉取配置和 JSONL 指标，支持多服务器曲线、搜索、分组、收藏和对比 |
| TensorBoard | 检查本地隧道并嵌入原生页面；默认不自动启动，点击“启动并连接”才调用已有脚本 |
| 轨迹 | 扫描 `assets/motions`，筛选与播放已有 MP4；生成预览会调用本地 MuJoCo，不控制机器人 |

训练页的 running/stale/done 是根据日志更新时间和完成文件推断，不是远端进程健康保证。
当前默认展示 server2、server3 的 latest run，可在看板配置中改为准确实验/run 或 local。
TensorBoard 页面点击启动会创建/复用远端 TensorBoard 和 SSH 隧道，但不启动训练。

## 配置与缓存

- `configs/infrastructure/webapp.yaml`：监听地址、端口、页面顺序、默认页和模块选项。
- `configs/infrastructure/dashboard.yaml`：训练来源、刷新间隔、图表点数、指标组及缓存。
- `configs/infrastructure/servers.yaml`：唯一服务器清单，不在工作台重复保存 IP 或密钥。

这些配置由工作台单独读取，不参与 Hydra 实验组合，不更改 PPO/AMP 配置和检查点。
训练页在后台增量刷新，不因 SSH 暂时不通阻塞首屏；错误显示在对应来源中。
默认训练缓存为 `outputs/workbench/training/`，默认每 10 秒刷新，`groups: [auto]`
使用该 run 快照中的控制台指标清单。原始训练日志不会被网页修改。

轨迹视频缓存为 `outputs/web_preview/`。渲染解释器由工作台配置的 `player` 或
`SIM2REAL_PYTHON` 指定，默认退回本机 `~/miniconda3/envs/m2kdr/bin/python`，需具备 MuJoCo 与视频依赖。
轨迹渲染是运动学预览，不等于策略的 sim2sim 验证。缓存目录不会在启动时自动清空。

## 代码位置与扩展

```text
rl_infra/infrastructure/workbench/
├── app.py             # 页面壳、路由和本地 HTTP
├── modules/           # training、tensorboard、motions
├── training/          # 日志来源、增量缓存、曲线和状态
└── static/            # 样式、uPlot 和许可证
```

CLI 为 `rl_infra/cli/webapp.py`，脚本为 `scripts/webapp.sh`。
模块按配置加载；增加模块需实现现有接口并登记，不把设备控制或训练算法放进 HTTP 服务。
本轮恢复复用了原工作台界面和功能，并非重新设计 UI。
