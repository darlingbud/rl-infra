# 内联上传上线记录

日期：2026-10-26。只升级 server2 网关的轨迹接收模块；worker、训练进程及 episode 采集器未升级。

## 发布与回退

- 旧发布目录：`/home/xiaoyang/.local/share/rl-infra/training-console/releases/9a5f150`。
- 新发布目录：`/home/xiaoyang/.local/share/rl-infra/training-console/releases/9a5f150-inline-cd8033ccf4e6`。
- 基于旧发布完整复制，仅替换 `apps/training-console/server/src/training_console/adapters/motions.py`。
- 新模块 SHA256：`cd8033ccf4e6fdf8d1e02ba2da23a56cd103d943f8c779a2db182f4c25762260`。
- 发布目录含 deployment-manifest.json，记录旧版本、覆盖文件摘要及 episode_observer_changed=false。
- 切换 current 符号链接后仅重启 `training-console-gateway.service`，保留原 HTTPS 代理与内网 worker 链路。
- 更改前控制数据库与旧发布路径记录位于 deployment-backups 下本次 `*-inline-intake` 子目录，未修改数据库 schema、凭据或下载白名单。

回退时原子将 current 指回旧发布目录，再重启网关。不要用恢复控制数据库的方式回退代码，以免覆盖真实任务状态。server3 无需跟随这次网关补丁升级；它仍领取预检转换后的标准冻结 bundle。

## 验收记录

本地后端 64 项测试通过；隔离 HTTP 联调 2 项通过，覆盖 URL 和内联两种传输的真实 CPU 转换、任务创建与幂等，以及模拟 worker 产物交付/回执。新增用例验证无出站 HTTP、空/null/非法 base64、声明及实际字节预算、摘要错误、无 URL 回退和失败输入清理。

生产环境从公网 HTTPS 上传交接包小型样例，仅预检：

| 格式 | HTTP | 结果 | preview_id |
| --- | --- | --- | --- |
| keyframe_studio_npz_v1 | 201 | compatible=true | 89c0d92f-e61b-4922-b2f2-fefbffd357a9 |
| rl_infra_motion_bundle_zip_v1 | 201 | compatible=true | 2c86bce3-e7db-4449-a70c-a91117ad2d35 |

两个请求均同时带一个未加白且不可用的 URL，内联优先成功；非法 base64 和错误 SHA256 均返回 422，无 URL 回退。保持默认 Go2、4096 环境、7000 轮、seed 42。

生产任务总数测试前后均为 1；未因预检验收创建新的正式训练，未下载真实视频、模型或训练片段。完整真实 GPU 训练与对方真实附件导入未因本次补丁重新跑一遍，不能将隔离模拟全链路测试写成真实生产训练交付验收。

请求规则及交付材料见 [v1.3 内联上传对接](../handoff/inline-upload.md)。
