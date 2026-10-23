# Mimic 训练服务对方接入契约 v1

> 对外实际交接入口为 [2026-10-23 接入交接包](../../apps/training-console/handoff/README.md)，包含当前实现的 OpenAPI、可运行客户端与两种输入样例。下文保留设计约定，部分能力尚未实现（如 SSE、匿名签名下载和细粒度来源权限）；不要直接把本文作为上线接口清单，冲突以交接包为准。

状态：执行链路已实现并通过短迭代真实 GPU 冒烟。提供认证、预检/转换、冻结配置、幂等入队、动态 worker、训练日志、真实 epoch、自动导出、MuJoCo 视频、动作包及回调/导入确认。当前尚未配置对方回调接收地址，默认 7000 轮完整质量验收、SSE 和指标曲线未完成；以应用 README 和 OpenAPI 标明的实际接口为准。

对方在现有轨迹页面增加下发训练与结果展示。我们提供配置预览、训练任务 API、训练详情页、日志、自动校验和动作包。对方无需管理训练机器或实现训练日志页面。

## 1 双方职责

| 交付项 | 我们负责 | 对方负责 |
| --- | --- | --- |
| 轨迹输入 | 下载、摘要及格式校验 | 输出不可变版本的标准训练 bundle 或约定 NPZ，提供下载地址 |
| 训练入口 | 返回默认配置清单并接受任务 | 展示“下发训练”和确认弹窗，由后端代理调用 |
| 执行 | 排队、训练、导出、录像、校验和打包 | 轮询并显示阶段摘要 |
| 前端详情 | 任务列表、配置、日志、曲线、结果及运维操作 | 用返回的 `detail_url` 跳转 |
| 产物 | 发布视频、报告和包，投递回调 | 拉取产物、校验并保存到原动作版本 |
| 集成材料 | OpenAPI、示例客户端、模拟接收端、联调清单 | 按契约接入并提供部署参数 |

## 2 连接与标识

API 基础地址为 `{training_base_url}/api/integrations/v1`。服务间请求使用 `Authorization: Bearer <integration_token>`，凭据绑定 `source_id`；请求正文不能覆盖该身份。跨服务部署使用 HTTPS 或已有受保护内网链路。

动作身份为 `(source_id, action_id)`，轨迹身份再加 `trajectory_revision`。外部 ID 为区分大小写的非空字符串，最多 128 字符；路径参数需 URL 编码。动作包使用服务生成的安全 `package_action_id`，与来源及外部动作主键建立持久映射；`action_version` 对一个训练 attempt 稳定，新训练 attempt 必须生成新版本，不直接把外部 ID 拼接为文件路径。

| 标识 | 生命周期 |
| --- | --- |
| `job_id` | 一次用户下发的任务 UUID，重试不变 |
| `attempt_id` | 一次训练尝试 UUID，首次下发即分配；仅重新执行训练时更换 |
| `run_id` | 本次训练日志与检查点目录标识，与 attempt 一一对应 |
| `stage_attempt` | 某阶段执行次数，后处理重试只增加此计数 |
| `delivery_id` | 一组不可变待回传产物的批次 UUID，产物集合或摘要变化时更换 |
| `event_id` | 该批次的通知 UUID，重复投递时不变 |

任务级 `revision` 跨 attempt 和阶段重试持续递增，不重置。所有回执与写操作必须引用对应 attempt 或交付批次，避免旧请求操作新训练。

时间戳使用 UTC RFC 3339，页面按用户时区显示；摘要为 64 字符小写 SHA256 十六进制；JSON 字段采用 snake_case。新可选字段允许向后兼容增加，破坏性变更使用 v2。

部署时交换控制台 API 地址、控制台 UI 地址、集成凭据、回调地址、独立回调凭据及允许下载的资产源。控制台作为 `apps/training-console/` 独立应用交付，与原训练工作台分开启动。回调地址按来源配置，不能由单次任务指定。浏览器不接触服务间凭据；控制台通过部署时配置的统一登录或服务端会话授权访问，`detail_url` 不携带长期 token。

常驻网关部署目标为 `172.21.32.10`，gateway_url 在部署配置中设置；正式使用的协议、端口及可达域名以部署验证结果为准。UI、任务 API、动画、轨迹输入及产物下载均经该网关访问，返回给对方的 URL 不包含临时 worker 地址。训练节点动态注册、增减或更换 IP 不要求对方改配置。本地模式只监听回环地址；网关模式需显式配置监听、Host 白名单和独立凭据。当前尚未在该网关上线。

## 3 轨迹与配置预览

`POST /actions/{action_id}/training-preview`

```json
{
  "display_name": "示例动作",
  "trajectory_revision": "rev_0003",
  "trajectory": {
    "format": "rl_infra_motion_bundle_zip_v1",
    "download_url": "https://trajectory.example/assets/rev_0003.zip",
    "sha256": "<64位小写十六进制摘要>",
    "size_bytes": 123456
  },
  "template_id": "mimic_action_delivery_v1"
}
```

ZIP 根目录直接包含 rl-infra 可读取的 bundle，不嵌套额外目录。内部文件和清单遵循本仓库训练轨迹格式，必须满足 `training` profile、Go2、50 Hz；实现交付时附最小有效样例包。SHA256 针对原始 ZIP 字节，`size_bytes` 为原始文件大小。解压拒绝绝对路径、目录穿越和符号链接，并设置可配置大小上限。

也支持 `trajectory.format=keyframe_studio_npz_v1`，下载文件为 NPZ：`qpos[T,19]` 包含根位置、wxyz 四元数及 12 个关节，另含 `time` 或 `fps`、`dof_names` 或 `joint_names`。网关调用既有 keyframe-studio 适配器重采样至 50 Hz 并计算运动学；有 contacts 则保留，没有则明确标为 unknown。并非任意 NPZ 自动兼容，对方真实文件仍须联调确认。预览结果同时返回 `input_id`、原文件 `trajectory_sha256`、转换后 `bundle_sha256` 和 `conversion`，任务绑定冻结输入。

下载地址供训练服务访问。若资产需要授权，由部署配置注入固定来源的下载凭据，不在正文中传密码或任意请求头。预览时下载并校验、暂存冻结资产，因此临时下载地址在预览完成后失效不影响已提交任务。更改 ZIP 内容必须创建新 revision；同一 revision 出现不同摘要返回 `409 TRAJECTORY_REVISION_CONFLICT`。已接纳 job 使用服务保存的冻结资产，不要求再次访问生成端。

预览仅执行 CPU 侧下载、格式、配置和导出兼容检查，不启动 Isaac Lab 或分配 GPU。下载时间和大小受部署限制，超时明确返回可重试错误；相同输入可复用内容缓存。任务开始前另做执行机环境预检，配置预览成功不代表 GPU 或驱动已验证。

成功返回 `201`：

```json
{
  "preview_id": "<uuid>",
  "expires_at": "2026-10-22T09:00:00Z",
  "action_id": "action_123",
  "trajectory_revision": "rev_0003",
  "trajectory_sha256": "<摘要>",
  "template_version": "1",
  "config_hash": "<摘要>",
  "compatible": true,
  "summary": {
    "robot": "go2", "num_envs": 4096, "iterations": 7000,
    "seed": 42, "playback_mode": "once",
    "validation_backend": "mujoco_native"
  },
  "resolved_config": {},
  "notices": ["采用单次动作训练，轨迹末尾终止"]
}
```

`resolved_config` 实际返回完整配置，上例空对象仅省略内容。预览有效期为 30 分钟，返回的 `expires_at` 为准。输入不兼容返回 `422` 和字段级错误，不创建可提交预览。默认配置使用 `motion.loop_mode=manifest`，普通动作要求轨迹清单 `loop.mode=none` 并在轨迹末尾终止；弹窗展示实际语义。循环轨迹预检拒绝，不自动改成单次播放。

## 4 创建与查询任务

`POST /actions/{action_id}/training-jobs`，必须提供 `Idempotency-Key` 请求头；正文为 `{"preview_id":"<uuid>"}`。只接受默认模板冻结的配置，不接受前端任意覆盖。

返回 `202`，包含 `job_id`、`attempt_id`、`action_id`、`trajectory_revision`、`package_action_id`、`action_version`、`status`、`stage`、`revision`、`detail_url` 和 `preview_url`。相同幂等键与相同请求重放返回原任务；同键不同请求返回 `409 IDEMPOTENCY_CONFLICT`。键作用域为来源、完整操作路径与 HTTP 方法，至少保留到对应任务记录被删除。先查询幂等记录再校验预览有效期。同一动作与轨迹已有活动任务时返回已有任务及 `deduplicated=true`，不重复启动；活动范围包含 recovering、canceling 和等待导入状态。

过期预览返回 `409 PREVIEW_EXPIRED`；模板或资产不匹配返回 `409 PREVIEW_STALE`。重新训练已完成任务需新预览和新幂等键。

`GET /training-jobs/{job_id}` 返回完整快照，基础字段如下：

```json
{
  "job_id": "<uuid>", "attempt_id": "<训练尝试uuid>", "action_id": "action_123",
  "package_action_id": "<安全包动作ID>",
  "trajectory_revision": "rev_0003", "action_version": "<任务产物版本>",
  "status": "running", "stage": "training", "revision": 12,
  "progress": {"iteration": 199, "completed_iterations": 200, "total_iterations": 7000},
  "validation_status": "pending",
  "delivery_status": "pending",
  "detail_url": "https://training.example/#training-jobs/<uuid>",
  "preview_url": "https://training.example/#training-jobs/<uuid>/preview",
  "created_at": "2026-10-22T08:00:00Z",
  "updated_at": "2026-10-22T08:10:00Z",
  "heartbeat_at": "2026-10-22T08:09:59Z",
  "artifacts": [], "error": null
}
```

`status` 为 `queued/running/recovering/canceling/succeeded/validation_failed/failed/canceled`。`stage` 为 `queued/preflight/training/exporting/validating/packaging/uploading/done`。`validation_status` 为 `pending/passed/failed`；`delivery_status` 为 `pending/awaiting_import/imported/failed`。`iteration` 是训练器原始编号，未开始时为 null；百分比用 `completed_iterations/total_iterations`，不能把 0 基编号当完成次数。

| 条件 | 对外状态 |
| --- | --- |
| 等待 GPU | status=queued，stage=queued |
| 实际执行某阶段 | status=running，stage=对应阶段 |
| 等对方导入及确认 | status=running，stage=uploading，delivery_status=awaiting_import |
| 质量通过且附件确认完成 | status=succeeded，stage=done |
| 质量未通过且诊断附件确认完成 | status=validation_failed，stage=done；packaging 标记 skipped |
| 阶段执行或交付超时失败 | status=failed，stage 保留失败阶段，error 给出原因 |
| 取消确认完成 | status=canceled，stage 保留取消时的阶段 |

质量判定先于回传，页面可立即显示 validation_status=failed，即使任务仍在 uploading。录像失败属于阶段执行失败，不把已知模型质量结果清零。终态由 status 判断，不能根据迭代数推断；历史阶段结论和失败原因始终保留。

快照 `revision` 随可见状态变更严格递增；对方丢弃更旧的快照。页面打开时建议每 5 秒轮询一次，终态停止；网络错误指数退避至最多 60 秒，不能把请求失败显示为训练失败。用户发起重试后重置页面终态标志并恢复轮询；页面重新打开也需重新读取快照。

历史列表为 `GET /actions/{action_id}/training-jobs?cursor=...&limit=20`，返回 `items` 和 `next_cursor`，可按 `trajectory_revision` 筛选。`limit` 上限 100。

### 4.1 服务器与任务总览

新增 `GET /servers`，仅汇总通过本服务正式创建 API 接纳的 job。服务器条目读取网关持久化的动态 worker 注册表，在线状态来自 worker 心跳，不通过静态 SSH 别名、进程或 run 目录建立任务。响应包含 `gateway`、`registered_server_count`、`schedulable_server_count`、`servers`、`global_counts`、`unassigned_counts`、`retired_counts` 和 `as_of`。registered_server_count 统计未退役的训练节点，schedulable_server_count 统计已启用、执行器启用、非 draining 且心跳有效的节点；固定网关不自动计入训练节点。retired_counts 仅汇总未在 servers 中返回的退役节点任务，include_retired=true 返回全部节点时该项为零，避免重复计数。

每个服务器条目包含稳定 `server_id`、`display_name`、`worker_status=online/offline/unknown`、`scheduling_status=enabled/draining/disabled/retired`、`heartbeat_at`、`capabilities`、`counts` 和 `training_running`。默认包含所有非退役节点；可通过 include_retired=true 查询退役历史。退役节点的任务仍归原节点，global_counts 汇总权限范围内全部 job，未展示的退役节点计数需以 retired_counts 单列，避免总数对不上。counts 包含 total 和全部任务 status 的独立数量；training_running 是 running 中 stage=training 的子集。无任务时计数为 0；尚未完成任务数据库接入的原型应明确标注功能未实现，不能伪造实时统计。

新增 `GET /training-jobs?server_id=...&status=...&stage=...&cursor=...&limit=20`，返回 items 和 next_cursor，复用正式任务快照结构。任务快照增加 `training_server_id`，未分配时为 null；按当前 attempt 归属筛选。所有 counts 与任务列表均限定为当前凭据所属来源，不能泄露其他来源任务。

重试按 job_id 计数，不按进程、run 或 attempt 累加；重新训练迁移服务器后，当前 job 汇总归新服务器。未分配任务只计入 unassigned_counts，不同时进入各服务器队列。本地模拟动画会话、手工 SSH 训练及原生历史 run 不在此接口范围内。

## 5 产物接收协议

产物完成后，我们 POST 到配置的对方回调地址。请求头包含独立 Bearer 回调凭据和 `X-Event-Id`。首期必须处理事件 `training.artifacts_ready`；任务状态摘要通过查询接口获取。

```json
{
  "schema_version": "1",
  "event_id": "<uuid>", "event_type": "training.artifacts_ready",
  "source_id": "trajectory-board", "job_id": "<uuid>",
  "attempt_id": "<训练尝试uuid>", "delivery_id": "<产物批次uuid>",
  "action_id": "action_123", "trajectory_revision": "rev_0003",
  "action_version": "<任务产物版本>", "revision": 30,
  "validation_status": "passed", "intended_status": "succeeded",
  "artifacts": [{
    "artifact_id": "<uuid>", "kind": "sim2sim_video",
    "filename": "sim2sim.mp4", "content_type": "video/mp4",
    "size_bytes": 123456, "sha256": "<摘要>",
    "download_url": "https://training.example/artifacts/<临时签名地址>",
    "expires_at": "2026-10-23T08:00:00Z"
  }]
}
```

产物 `kind` 为 `sim2sim_video/validation_report/validation_steps/action_package/action_package_sha256/resolved_config/policy_interface/job_summary/log_archive/metrics`。成功交付必须包含全部种类；校验失败只提供已生成的诊断产物，`intended_status=validation_failed`，不包含动作包。

上述回调示例只展示一个 artifact 的字段结构，成功回调实际必须列出完整集合。每批产物冻结后不可改写；`job_summary` 记录计算阶段结果和 intended_status，而不是尚未发生的最终回执。`log_archive` 与 metrics 是发布批次时的快照，带截止序号；之后的上传和确认日志继续在任务日志 API 中保存，避免为了补齐日志不断改写摘要和回传自身。

对方先持久化事件，再返回 `202 {"event_id":"...","accepted":true}`；此响应仅表示接收，不表示附件导入完成。重复事件返回同一接收结果。对方后台按 `artifact_id` 拉取、校验大小和摘要，保存到指定动作及轨迹版本，不能将临时下载地址直接当作永久附件。

导入完成后，对方调用我们的 `POST /training-jobs/{job_id}/delivery-ack`：

```json
{
  "event_id": "<uuid>",
  "attempt_id": "<训练尝试uuid>", "delivery_id": "<产物批次uuid>",
  "artifacts": [{"artifact_id":"<uuid>","sha256":"<摘要>","attachment_id":"<对方附件ID>"}]
}
```

正文需列出该事件全部产物。确认事务校验来源、attempt、delivery、事件、产物、摘要和动作版本后返回 `200`；重复相同确认仍返回成功，内容冲突返回 `409`。只有当前有效批次可改变任务状态；已替代或已取消批次返回 `409 DELIVERY_SUPERSEDED`。确认成功后设置 `delivery_status=imported`，按 `intended_status` 进入最终状态。上传阶段因“等待对方导入”停留时，训练已完成状态仍可见。

回调至少一次投递，初次失败后按 10 秒、30 秒、2 分钟、10 分钟、30 分钟最多重试 5 次；同一事件 ID 不变。接收成功后等待导入，从收到 202 起 30 分钟未确认则交付失败，允许仅重试交付。下载地址默认有效 24 小时；对方可通过 `GET /training-jobs/{job_id}/artifacts?attempt_id=...` 获取新地址，更新地址不改变产物 ID 和摘要。

只重试上传或通知时复用原 attempt、delivery、事件和产物 ID；手动重试后重新计时。因超时失败后的迟到确认可完成仍有效的同一批次，但在任务取消或批次被替代后不能改变当前状态。重跑导出、校验或打包导致产物变化时分配新 delivery 和事件；重跑训练还需新 attempt 和动作版本。对方将迟到旧批次保存在所属历史记录，不将其覆盖为当前结果。

训练或导出执行失败不要求附件回传才能进入 `failed`；日志由本项目留存可查。产物和日志首期不自动清理，清理策略另行制定。

## 6 详情页与运维 API

对方直接打开 `detail_url` 查看日志、配置、指标和结果。独立控制台实现主 spec 中的 `logs/events/metrics/artifacts/retry/cancel` 接口及页面，不要求对方实现 SSE 消费。

训练详情页另提供按 epoch 循环播放的自有机器人动画，不依赖 Rerun。对方首期使用任务快照返回的 `preview_url` 打开该页，无须自己实现播放器。动画数据接口先经本地测试验证后再发布；当前拟定的帧结构、切换规则和读取接口见[训练动画 Spec](mimic-epoch-preview-spec.md)，尚未作为已验证接口交付。

`POST /training-jobs/{job_id}/cancel` 接受 `{"expected_attempt_id":"<uuid>"}`；`POST /training-jobs/{job_id}/retry` 接受 `{"stage":"uploading","expected_attempt_id":"<uuid>"}` 等失败阶段。两者使用独立 `Idempotency-Key`，返回 `202` 和最新快照；attempt 不匹配返回 `409 ATTEMPT_CHANGED`。任务已终结的取消请求幂等返回当前状态，首次取消尚未执行完成时显示 canceling。

重试只针对 failed 的执行阶段。质量结论为 validation_failed 时，不能通过交付重试将它改成通过；改变模型需用户重新训练。后处理失败允许重跑原阶段，输入复用已核验的上游产物；该阶段之后的结果失效。只重试上传不重跑计算。重新训练需用户明确发起且从头训练，生成新 attempt、run 和动作版本；修改配置或轨迹必须新建 job。若已有同一来源、动作、轨迹版本的其他活动任务，重试返回 `409 ACTIVE_JOB_EXISTS`。

正式部署应由我们提供本项目登录和服务端会话能力，或在已验证的统一认证反向代理后运行；现有无认证只读工作台不能直接承载远程训练与重试权限。对方后端需先校验用户对动作的访问权，再使用集成凭据调用 API。此项是我们部署交付的一部分，不依赖对方新增训练机器权限。

worker 注册、心跳、领取任务及阶段数据上传属于网关内部协议，使用独立 worker 身份；对方集成凭据和浏览器会话不能注册节点或冒充 worker。注册凭据由管理员提供。当前 agent 在首个请求前生成并以 0600 权限持久化稳定 server_id 和专用 worker_token；首次使用独立 enrollment 凭据注册，后续以节点凭据和新的 boot_id 重新握手。首个注册响应丢失后可用同一身份安全重试。内部接口随 worker 实现交付，不复用公开动画原型的无认证本地测试入口。

统一错误结构为 `{"error":{"code":"...","stage":"preflight","message":"...","retryable":false,"fields":[]},"request_id":"..."}`。`401/403` 表示凭据或权限问题，跨来源任务返回 `404`，`409` 为版本或状态冲突，`422` 为输入不支持，`429/503` 可按 `Retry-After` 重试。队列已成功接纳但 GPU 暂不可用时返回正常排队状态。

## 7 联调交付清单

我们在实现验收后交付：版本固定的 OpenAPI 文件、示例服务端代理调用、最小训练 bundle、典型任务快照、成功与校验失败回调样例、模拟回调接收端及控制台跳转说明。OpenAPI 是字段类型和必填约束的机器可读依据，出现差异必须修正后再发布。

对方只需配置地址与凭据，完成按钮及配置弹窗、状态轮询、详情页跳转、回调接收和附件导入。双方验证重复提交、下载地址刷新、新旧轨迹版本隔离、重复回调、导入失败重试和正常交付，不要求对方先改动内部动作模型或公开私有训练接口。
