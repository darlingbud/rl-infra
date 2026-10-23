# 公网 IP HTTPS 入口

2026-10-23 已部署并验证：`https://82.157.24.47`，API 前缀仍为 `/api/integrations/v1`。不需要域名，使用 Let's Encrypt 公网 IP shortlived 证书。浏览器与后端保持正常证书校验，不使用 `curl -k`。

## 部署结构

```text
公网 TCP 82.157.24.47:443
  → DNAT 172.21.32.10:443
  → Caddy 2.11.7 TLS / 自动申请与续期
  → HTTP 172.21.32.10:8370
```

HTTP 80 不参与验证、不新增重定向监听；证书只用 TLS-ALPN-01 验证公网 443。保留原 SSH 22。443 需允许 CA 的验证流量，否则续期会失败；CA 验证来源不是一个固定可维护 IP 列表。不要将证书私钥或 ACME 账户文件提交 Git。

| 项目 | server2 路径 |
| --- | --- |
| 代理二进制 | `/usr/local/bin/rl-infra-caddy` |
| 代理配置 | `/etc/rl-infra/training-console/https.Caddyfile` |
| 系统服务 | `/etc/systemd/system/rl-infra-training-https.service` |
| 证书与 ACME 持久状态 | `/var/lib/rl-infra-training-https/`（0700） |
| 网关配置 | `/home/xiaoyang/.config/rl-infra/training-console/gateway.json` |
| 更新前配置及数据库备份 | `/home/xiaoyang/.local/share/rl-infra/training-console/deployment-backups/20261023T071218Z-public-https/` |

官方 Linux amd64 发行包按其 SHA512 清单验证后安装。系统服务用 xiaoyang 用户运行，只授予 CAP_NET_BIND_SERVICE；开启开机启动和失败重启，Caddy 在后台管理续期，不另写 cron，不安装到训练 Python 环境。

网关的 public_url 设为 `https://82.157.24.47`，allowed_hosts 增加该公网 IP，保留 172.21.32.10、localhost、127.0.0.1。网关、worker 和训练任务依旧使用现有内网链路；公网代理拒绝 `/api/worker/*` 和 `/api/local/*`，节点登记与执行不向公网开放。API 与网页鉴权不变，分别使用独立 Integration Token 和管理员会话。

本次只重启网关加载 origin/Host 配置，数据库已备份；没有切换应用发布目录、重启 worker 或 GPU 子进程。此入口部署不包含评审 #19 的 episode 采集器，当前运行任务仍使用旧采集器。

## 验证记录与边界

- 从公网以系统信任库验证证书链、IP SAN，未绕过 TLS 校验。
- `/api/session` 返回 200，对外地址为 HTTPS。
- 无凭据 `/api/integrations/v1/servers` 返回 401；带真实集成凭据可查询两个在线节点与现有任务状态。
- 公网 worker/local 路径返回 404。
- POST 创建任务先以不存在的 preview_id 验证错误路径；随后使用原 jumping 的 preview_id 和完全相同的 Idempotency-Key，在公网得到 202、deduplicated=true 并返回原 job_id，确认实际提交链路可用，没有新增正式训练。
- 真实训练 GLB、姿态片段与产物没有做公网下载验证：自动审批以具体数据传输未明确授权为由拦截了该项测试。不能将上述结果写成产物下载端到端验收。
- 原轨迹源 `http://10.10.10.64:5175/` 从 server2 仍连接超时，白名单仍仅有 `10.10.10.64`。对方需给出最终可达的文件下载 URL，按实际资源主机配置白名单；公网入口不解决云服务器反向访问办公室内网的问题。

## 运维

```bash
sudo systemctl status rl-infra-training-https.service
sudo journalctl -u rl-infra-training-https.service --since '1 hour ago'
/usr/local/bin/rl-infra-caddy validate --config /etc/rl-infra/training-console/https.Caddyfile --adapter caddyfile
```

自动续期需要该服务持续运行、证书状态目录持久保存、出站 ACME HTTPS 与入站验证 443 可达。短期证书约 160 小时，不得当作普通 90 天证书手工维护。更改代理配置后仅重启本 HTTPS 服务；更改网关 public_url/allowed_hosts 后才重启网关，不使用重启 worker 代替。

回退时停止 HTTPS 服务并从上述备份恢复 gateway.json，再重启网关；原内网监听和 SSH 隧道仍可使用。不要回滚控制数据库来撤销地址修改，避免覆盖运行中任务进度。

官方依据：[Caddy TLS/ACME 配置](https://caddyserver.com/docs/caddyfile/directives/tls)、[Let's Encrypt IP 证书](https://letsencrypt.org/2026/01/15/6day-and-ip-general-availability)。
