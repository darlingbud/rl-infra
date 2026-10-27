# 节点并发任务配置与部署

2026-10-26 增加独立 worker 槽位，网关将同一节点的并发任务上限与空闲显存共同用于任务准入。每个任务独立保存 assignment、日志、进程、租约及重启恢复记录；claim 按槽位幂等，重复响应不能重复启动任务。默认保留旧节点单任务行为。

配置位于每台服务器 `~/.config/rl-infra/training-console/worker.json`：

```json
{
  "max_concurrent_jobs": 3,
  "require_idle_gpu": false,
  "minimum_free_memory_mb": 16000,
  "startup_grace_s": 60
}
```

以上是需要修改/增加的字段，保留已有 repository_root、train_python、post_python、gpu_index 等部署设置。配置文件更改需在无平台活动任务时重启 worker。页面可以在 worker 公布的容量范围内调整生效上限，调整记录保存在网关 SQLite metadata；降低上限只停止领取新任务，不终止超出新上限的存量任务。执行槽位占用涵盖训练、导出、校验、打包和上传，等待动作端导入回执不占槽位。

当 `require_idle_gpu=false` 时，其他程序占用 GPU 也允许领取，但每次新增前至少需要 16000 MiB 空闲显存。这是启动前门槛，不是启动后的显存保留额度；同一个节点每轮最多启动一个任务，两次启动至少间隔 60 秒。多个训练进程共享显存和计算资源，任务显存峰值和训练吞吐仍取决于动作与训练配置。

## 页面与 API

服务器页面显示执行数/上限、整卡显存，管理员可选择上限。任务详情显示 `gpu_memory_used_mb`，单位 MiB，来自当前训练/后处理 GPU 进程采样；无采样或心跳过期时为 null，不把它当峰值预算。

`POST /api/integrations/v1/servers/{server_id}/concurrency`，管理员请求 `{"max_concurrent_jobs":3}`；集成凭证不可修改（403）。上限超过 worker 配置容量返回 422。服务器列表字段为 `max_concurrent_jobs`、`active_execution_count`，资源采样在 `capabilities.gpu_memory`。整卡显存包含外部程序，但任务列表仍只包含本接口任务。

## 本次发布

两台服务器发布目录均为 `~/.local/share/rl-infra/training-console/releases/concurrency-3-20261026`。每个发布目录内 `concurrency-deployment.json` 记录原版本与文件摘要，只覆盖并发相关模块与服务器页面，未发布尚待 GPU 验收的 episode 采集逻辑。

- server2 原版本：`9a5f150-inline-assets-58b958cfa016`；备份目录 `~/.local/share/rl-infra/training-console/backups/concurrency-1792999484`，包含 worker 配置和发布前 SQLite。
- server3 原版本：`9a5f150`；备份目录 `~/.local/share/rl-infra/training-console/backups/concurrency-1792999537`，包含 worker 配置。
- server2 已重启并启用 3 槽位。
- server3 当前仍运行旧 worker，保留已有训练，不强制重启。配置和新版本已就绪，临时处于 draining，完成当前完整任务后自动切换并恢复原调度状态。

server3 自动切换是本次发布的一次性服务，不是周期任务：

- server3：`systemctl --user status training-console-concurrency-idle-upgrade.service`，等待 `worker/active-assignment*.json` 全部清除，再重启训练 worker。
- server2：`systemctl --user status training-console-concurrency-activate-server3.service`，等待 server3 公布 3 槽位能力并在线，再恢复之前的调度状态。协调记录位于 `~/.local/share/rl-infra/training-console/concurrency-server3-activation.json`。
- 若管理员在等待期间主动改变 server3 调度状态，协调服务退出，不覆盖管理员的新选择。
- 若整机重启或一次性服务失败，新配置仍保留；检查 worker 能力已为 3 后，在管理员页面恢复节点“启用”。不要为刷新配置强行重启仍在训练的 worker。

## 验证记录

- 79 项后端测试通过，包括三个槽位同时领取、重复领取幂等、容量下调、重启隔离、任务显存采样、执行线程与磁盘记录隔离、完成报告重试、管理员 HTTP 权限等。
- 2 项交接 HTTP 测试通过；11 项前端测试通过，服务器页面 JS 语法检查通过。
- 真实公网 API：服务器列表 200；管理员保持 server2 上限为 3 返回 200，集成凭证尝试修改返回 403。
- server2 已同时执行现有排队中的三个真实任务：`a74a61d0-1af8-4bc4-abab-6947d46ddbbc`、`1e1ec37f-e88b-4784-a150-396f07102080`、`47d86015-39d4-49ca-8891-d0486e07f5ca`，均处于 training，分别占槽位 0/1/2。
- 一次当前采样显存分别为 5515、5409、5397 MiB，整卡空闲 13977 MiB；这些是实时样本，不是峰值或固定承诺。没有创建额外的验收训练任务。
- server3 原任务 `bf7355fd-b7e2-4080-b604-643586319306` 升级期间继续训练，进度仍在增长。

回滚时先停止一次性协调服务，再将 current 切回原版本并恢复备份 worker 配置；已有活动训练期间不要重启 worker。新增 executions.slot_id 列向后兼容旧读取，但旧代码执行无列名 INSERT 时不兼容，因此回滚网关 execution.py 时需保留本版带显式列名的 INSERT 写法，或在维护窗口迁移回旧表；不可直接切旧网关造成后续领取失败。
