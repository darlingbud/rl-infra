# 轨迹平台接入 Mimic 训练服务：交接包 v1.5

交付日期：2026-10-26。v1.5 为交接材料版本，训练 REST API 仍为 `/api/integrations/v1`。提交、查询、日志、产物与回执接口保持不变；新增 episode 动画协议已完成代码及自动化测试，但尚未部署、未完成真实 GPU 验收，当前运行任务仍是旧 rollout。与历史设计稿冲突时，以本文及各接口的部署说明为准。面向对方后端与前端开发人员，不需要安装 Isaac Lab 或操作训练服务器。

## 交接内容

| 文件 | 用途 |
| --- | --- |
| `openapi.json` | 对方使用的接口子集，可导入 Apifox / Postman / Swagger Editor |
| `inline-upload.md` | 新增内联上传的完整约定、歧义处理、限额及联调步骤 |
| `examples/make_inline_request.py` | 从本地轨迹生成 base64 请求，不自动提交训练 |
| `animation.md` | 动画接口、订阅和读取示例，以及 rollout → episode 的兼容与上线说明 |
| `epoch-clip.schema.json` | 动画片段结构；新增 episode 元数据，同时兼容旧 rollout |
| `examples/client.py` | Python 3.10+ 标准库客户端与命令行；预览、提交、查询、日志、下载、回执 |
| `examples/callback_receiver.py` | 可选回调接收示例：独立鉴权、持久保存事件、幂等接收 |
| `examples/fixtures/` | 两种真实格式输入样例、对应请求 JSON 和 SHA256SUMS |
| `examples/test_client.py` | 客户端对真实网关代码的隔离 HTTP 验证；在本仓库运行 |
| `build.py` | 生成可转交 ZIP，附全部文件的 SHA256SUMS，不打包缓存或运行数据 |

本包不含任何真实凭据，不会自动提交或启动训练。CLI 的 `submit` 才会创建正式训练任务；默认任务是 4096 环境、7000 轮，请先约定联调窗口。

## 1. 双方确认连接参数

| 参数 | 当前值 / 交接方式 |
| --- | --- |
| `TRAINING_BASE_URL` | 公网入口 `https://82.157.24.47`，已部署并验证可信 IP 证书；内部转发仍为 `http://172.21.32.10:8370` |
| `TRAINING_INTEGRATION_TOKEN` | 我方单独安全交付，供对方后端调用；不要放进网页、仓库或聊天示例 |
| `source_id` | 当前部署为 `trajectory-board`，由凭据绑定；请求不能覆盖 |
| URL 方式轨迹主机 | 当前允许 `10.10.10.64`；变更需配置白名单。内联上传不使用该白名单 |
| 回调地址与回调凭据 | 可选，对方提供接收地址，双方配置独立凭据；当前尚未配置，可先轮询交付事件 |

**URL 下载方式的网络限制：** 此前从网关访问 `http://10.10.10.64:5175/` 超时。URL 方式需验证对方调用网关、网关下载轨迹、对方下载产物三个方向；内联方式省去“网关下载轨迹”这一段连接。公网 HTTPS 入口已接通，证书链与鉴权查询通过实测；轨迹源反向下载仍未接通。v1.3 支持看板直接内联上传，因此无需打通这条反向网络也可预检；只有使用 download_url 时仍受此限制。固定网关负责转发调度，对方无需连接动态训练节点。`127.0.0.1:8370` 是本地原型地址，`127.0.0.1:8372` 是开发者临时隧道，都不能当作交接地址。

请求头：`Authorization: Bearer <integration_token>`；POST 再带 `Content-Type: application/json`。创建任务、取消、重试需要 `Idempotency-Key`。请求和响应 JSON 使用 UTF-8。示例客户端不跟随重定向，使用系统证书校验。

浏览器由对方自己的后端代理请求；服务没有跨域 CORS 接入流程。`detail_url` 可跳转我方详情页，但需要我方管理员会话；集成凭据不是网页登录凭据。对方展示视频建议先保存到自己的附件服务，再用附件地址播放。

## 2. 接入流程与页面约定

1. 轨迹生成后，固定 `action_id`、不可变 `trajectory_revision` 和原文件 SHA256，采用内联 data_base64，或提供可从网关直接下载的最终 URL。
2. 点击“下发训练”时，后端调用 `training-preview`。我方接收或下载、转换、校验并返回默认配置；前端展示 `summary`、`notices`，可展开 `resolved_config`。
3. 用户确认后，仅用 `preview_id` 创建任务。保存返回的 `job_id`、`attempt_id`、`action_version` 和原动作版本映射；前端显示任务阶段和训练进度。
4. 约每 5 秒查询详情与增量日志。对方不需要自己实现训练机管理。
5. 收到回调，或轮询到 `delivery-event` 后，下载事件中的**全部**产物，校验字节数和 SHA256，保存为原动作、原轨迹版本的附件。
6. 用真实附件 ID 提交 `delivery-ack`。只有校验通过且附件导入确认完成，任务才进入 `succeeded`。

`action_id` 和 `trajectory_revision` 建议统一为 UUID 或 `[A-Za-z0-9_-]`，1～128 字符；大小写敏感，不用 `/`、`\\` 或空白。不要把动作名称当主键。同一动作同一轨迹版本换了文件内容会冲突，应生成新版本。训练过程中动作更新，不得把旧任务结果覆盖到新轨迹版本。

新生成的动作部署包采用 `go2.policy.package.v4`：`motion.json`（motion.v3）内嵌
`runtime.json` 的大小和 SHA256，不再提供独立 `manifest.json`。模型、NPY 和参考轨迹
不参与此元数据摘要；上层应继续用产物事件中的整个 ZIP SHA256 校验下载内容。
`runtime.json` 使用 runtime.v2，包含内部身份、policy_type、执行规则和显式参数绑定。
当前训练导出为固定全轨迹、播放一次，parameters=[]，无动态启动参数；执行值在内部固定。
部署端必须使用支持新协议的 runtime。历史已交付 v2/v3 包不自动转换，任务重试可复用旧包；
动作包格式升级不改变训练 API、产物文件名、动作 ID 或版本的语义。

## 3. 轨迹输入与 manifest

两种格式任选一种，转换在我方网关 CPU 预检阶段完成，对方无需适配训练张量或做 FK。

**A. `keyframe_studio_npz_v1`（对方已有 Keyframe Studio 导出时优先）**

NPZ 必须使用数值/字符串数组，不能含 pickle/object 数组。字段为：

| 字段 | 形状与含义 |
| --- | --- |
| `qpos` | `[T,19]`：世界坐标基座位置 XYZ（米）+ 基座四元数 **wxyz** + 12 个关节角（弧度） |
| `dof_names` | `[12]` 字符串，对应 `qpos[:,7:]` 的列；使用样例中的 `*_joint` 名称，按名称重排 |
| `time` 或 `fps` | `[T]` 秒时间轴，或标量采样率；至少一个，数据必须与真实采样一致 |
| `contacts` | 可选，`[T,4]`，按 FL/FR/RL/RR 足端顺序，-1 未知、0 不接触、1 接触；没有接触标签就省略，不要补成全 0 |

坐标系为右手、Z 向上；机体 X 前、Y 左、Z 上；姿态表示 local-to-world。转换器重采样为 50 Hz，保留显式接触标签，否则标记未知。只有 `joint_names` 而没有 `dof_names` 的上游文件须调整导出字段；网关当前不接受额外字段映射参数。

**B. `rl_infra_motion_bundle_zip_v1`（已经输出标准训练轨迹时）**

ZIP 根目录只放 `motion_manifest.json`、`motion.npz`，可附 `validation.json`，不加外层目录。manifest 是轨迹的“数据说明书”：声明机器人资产版本、坐标、采样率、关节/机体数组、循环方式及数据摘要，不是训练超参数。要求 Go2、training profile、50 Hz、`loop.mode=none`，并通过我方资产与数组一致性检查。样例提供完整文件，不建议从简化 JSON 手写一个 manifest。

两种格式都支持 `trajectory.data_base64` 内联（原始文件最多 16 MiB）或 `trajectory.download_url` 下载（最多 256 MiB），不接收 multipart。存在 data_base64 字段时优先内联，忽略 URL；非法内联不回退下载。大小与 SHA256 校验解码后的原文件。解压总大小仍不超过 512 MiB。URL 方式仍需最终 HTTP(S) 地址及主机白名单，不支持跳转、自定义鉴权头或 URL 内 user/password，可使用预签名查询参数。详见 [内联上传约定](inline-upload.md)。

默认模板固定为 `mimic_action_delivery_v1`，当前默认 Go2、4096 环境、7000 轮、seed=42；以本次预览 `summary` 为准。没有 `repeat` 参数：单次轨迹训练，到轨迹末尾重置 episode 及状态。`resolved_config` 是冻结的完整训练配置，只读展示，提交时不能覆盖。

## 4. 调用示例

在本包根目录运行；环境变量通过你们的秘密管理注入。下面只设置地址，不设置真实 token：

```bash
export TRAINING_BASE_URL='https://82.157.24.47'
python3 examples/client.py servers
```

若使用内联上传，先按 [内联示例](inline-upload.md) 生成请求，直接复用下方 preview/submit 流程，无需可下载 URL。若使用原 URL 方式，把 `examples/fixtures/preview-keyframe.json` 的 `trajectory.download_url` 换成你们发布的样例 NPZ 最终下载地址，保存为 `preview-request.json`。SHA256 和 size_bytes 只对应随包原始文件；重新导出或压缩后必须重新计算。

```bash
python3 examples/client.py preview action_demo_001 preview-request.json > preview.json
```

返回 201，包含 `preview_id`、30 分钟有效期 `expires_at`、`compatible`、`summary`、`resolved_config`、`config_hash`、`conversion`、代码及资产摘要。原输入摘要为 `trajectory_sha256`；转换后摘要位于 **`conversion.training_bundle_sha256`**，不是顶层 `bundle_sha256`。

确认展示后提交（会排队真实训练）：

```bash
python3 examples/client.py submit action_demo_001 preview.json --key action-demo-001-click-001 > job.json
```

返回 202。同一次点击遇到超时，使用**相同 key 和相同 preview_id**重试；不要每次自动生成新 key。相同 key 不同请求返回 409。过期预览需重新预检并使用新 key。后续命令中的 `<job_id>` 替换为 `job.json` 的真实值：

```bash
python3 examples/client.py status <job_id>
python3 examples/client.py logs <job_id> --cursor 0
python3 examples/client.py event <job_id> > event.json
python3 examples/client.py download event.json --out downloaded
```

`event` 在尚未冻结产物时返回 409 `DELIVERY_NOT_READY`，此时继续轮询。`download` 逐个校验产物，并在输出目录保存 `event.json`、`attachments.template.json`。把已校验文件导入你们的附件系统，填写模板中的真实 `attachment_id`，另存 `attachments.json`，然后：

```bash
python3 examples/client.py ack downloaded/event.json attachments.json
```

客户端拒绝空或未替换的示例附件 ID。不要下载后就虚构附件 ID 回执。示例不会自动 ack，也不会自动把质量失败改为成功。

等价 HTTP 请求：

```http
POST /api/integrations/v1/actions/action_demo_001/training-jobs HTTP/1.1
Authorization: Bearer <integration_token>
Content-Type: application/json
Idempotency-Key: action-demo-001-click-001

{"preview_id":"<preview_id>"}
```

## 5. 查询、日志、状态和结果

路径均在 `/api/integrations/v1` 下，完整请求字段见 OpenAPI。

| 方法与路径 | 用途 |
| --- | --- |
| POST `/actions/{action_id}/training-preview` | 内联接收或 URL 下载、转换、冻结默认配置，201 |
| POST `/actions/{action_id}/training-jobs` | 幂等提交，202 |
| GET `/training-jobs/{job_id}` | 配置、状态、阶段、进度、产物与交付状态 |
| GET `/training-jobs` | 任务列表；支持 server_id/status/stage/limit/cursor |
| GET `/actions/{action_id}/training-jobs` | 动作历史；支持 limit/cursor |
| GET `/servers` | 节点列表及本来源通过接口提交的任务统计 |
| GET `/training-jobs/{job_id}/logs` | 增量日志，cursor 默认 0，limit 默认 200，最大 1000 |
| GET `/training-jobs/{job_id}/artifacts` | 已上传产物列表，可能尚未完整 |
| GET `/training-jobs/{job_id}/delivery-event` | 冻结后的完整交付事件 |
| GET `/training-jobs/{job_id}/artifacts/{artifact_id}` | 带 Bearer 下载二进制文件，支持单段 Range |
| POST `/training-jobs/{job_id}/delivery-ack` | 附件持久导入后回执 |
| POST `/training-jobs/{job_id}/cancel` | 带 expected_attempt_id 与幂等 key 取消，202 |
| POST `/training-jobs/{job_id}/retry` | 失败后处理/交付重试，带 stage、expected_attempt_id 与幂等 key，202 |

列表返回 `{items,next_cursor}`，next_cursor 为 null 时结束，limit 1～100。日志返回 `{items:[{seq,stage,text}],next_cursor,has_more}`；保存返回的整数 cursor，has_more=true 时继续读取，然后按需轮询。当前没有 SSE 日志或独立实时指标接口；`metrics.jsonl` 随交付产物提供。

| 字段 | 值与判断 |
| --- | --- |
| `status` | queued / running / recovering / canceling / succeeded / validation_failed / failed / canceled |
| `stage` | queued / preflight / training / exporting / validating / packaging / uploading / done |
| `validation_status` | pending / passed / failed |
| `delivery_status` | pending / awaiting_import / imported / failed |
| `progress` | iteration、completed_iterations、total_iterations，未开始时部分值可为 null |

训练与产物处理结束后 `stage=done`；质量通过但未导入时仍 `status=running, delivery_status=awaiting_import`；质量失败时可已是 `status=validation_failed`，但仍需导入诊断附件。**不能看到 done 或 validation_failed 就停止处理交付。** 最终成功是 `status=succeeded` 且 `delivery_status=imported`；质量失败导入后仍是 validation_failed，不提供可发布动作包。

质量通过的产物包含 `action.go2pkg.zip` 与摘要文件、`sim2sim.mp4`、`result.json`、`steps.csv`、`resolved_config.json`、`policy_interface.json`、`job_summary.json`、`training.log`、`metrics.jsonl`。质量失败只交付诊断产物；不能把有视频理解为校验通过。以交付事件的实际列表为准，全部导入后再 ack。下载 URL 需 Bearer，当前不提供匿名签名 URL 或 expires_at。

重试只支持导出/校验/打包/上传等失败后处理，并保留原 attempt 与节点；不能用 retry 重跑 training。交付失败后的 retry 可用 `stage=uploading` 重投同一事件。重新训练需重新预览和提交。recovering 表示执行所有权待恢复，不能自行重复提交来代替恢复。

错误 JSON 为 `{"error":{"code":"...","message":"...","fields":[]}}`。常见情况：401 凭据错误；403 权限/来源限制；404 任务不存在或不属于该来源；409 幂等、轨迹版本、预览过期或交付身份冲突；422 输入/轨迹转换/回执清单错误；429 转换并发忙，可退避重试。不要将所有 409 自动重试；记录 code 并按业务处理。

## 6. 可选回调与回执

推荐先完成轮询闭环，再启用回调。启用后我方向固定接收 URL 发 POST，携带独立 `Authorization: Bearer <callback_token>` 与 `X-Event-Id`。这不是调用训练 API 的 integration token。

事件包含 `schema_version="1"`、`event_type="training.artifacts_ready"`、`event_id`、`delivery_id`、`source_id`、`job_id`、`attempt_id`、`action_id`、`trajectory_revision`、`action_version`、`revision`、`validation_status`、`intended_status` 和 `artifacts`。每个产物包含 artifact_id、name、filename、kind、size_bytes、sha256、content_type、download_url；结构见 OpenAPI。

对方先持久化事件并按 event_id 去重，再返回 **202** `{"event_id":"<同一ID>","accepted":true}`。接收成功不等于附件导入；异步下载保存后仍需 delivery-ack。网关最多投递 6 次，退避 10/30/120/600/1800 秒；接收后 30 分钟未收到导入回执将标记交付失败，可显式重试。重复事件不得生成重复附件。未配置回调时不启动这个超时，仍可轮询导入。

运行可选持久 inbox 示例（先注入 `TRAINING_CALLBACK_TOKEN`）：

```bash
python3 examples/callback_receiver.py --host 127.0.0.1 --port 8380 --data-dir callback-inbox
```

示例仅保存事件，不代替你们的附件业务。需要由反向代理/内网部署提供网关可达地址；处理已保存事件可复用上述 download/ack 流程。不要把本地示例直接作为已完成的生产接收服务。

## 7. 联调验收

- 三个方向网络互通，错误 token 返回 401，正确 token 可查 servers。
- 两种样例至少接通一种；摘要错误/不可达 URL 显示明确错误，不创建训练。
- 展示默认配置，确认后单次提交；重复同 key 返回同一 job。
- 页面绑定原动作版本，显示排队/训练/日志与进度，任务统计只计接口任务。
- 使用约定的短训练验收任务验证视频、报告、包；质量失败验证诊断附件导入。
- 下载校验、真实附件绑定、ack、重复事件与重复 ack 都验证；成功后刷新页面仍能看到附件。

平台已经完成短迭代真实 GPU 训练、导出、MuJoCo 视频及上传冒烟；默认 7000 轮训练的收敛与动作质量尚未完成完整验收。这不影响对方先开发 API 接入，但不能把接口联通视作训练质量验收。

## 8. 示例验证与重新打包（我方维护）

2026-10-23，示例已对真实服务代码运行隔离 HTTP 联调：两种轨迹下载/转换、鉴权、幂等提交、增量日志、事件冻结、8 个诊断产物下载校验、拒绝外域下载 URL、拒绝摘要错误、导入回执与重复回执、回调持久化/去重/冲突。测试中的 worker 产物为明确标识的合成字节，只用于接口验证，不是视频或模型质量验收。

在仓库根目录运行测试，使用已安装 numpy、hydra-core、onnx 等转换依赖和 jsonschema 的 Python 环境，不需要 GPU。`TRAINING_CONSOLE_CONVERSION_PYTHON` 设置为该解释器绝对路径：

```bash
PYTHONPATH=apps/training-console/server/src:apps/training-console/handoff/examples \
  "$TRAINING_CONSOLE_CONVERSION_PYTHON" -m unittest discover \
  -s apps/training-console/handoff/examples -p 'test_*.py' -v
python3 apps/training-console/handoff/build.py --out outputs/training-console/mimic-training-handoff-v1.zip
```

对方直接使用 CLI 只需 Python 3.10+ 标准库，无需上述测试和转换依赖。解压交接包后可在包根目录运行 `sha256sum -c SHA256SUMS` 核对所有交接文件。

## 9. 训练动画语义更新（2026-10-23）

新版动画采集单位为完整 episode，从真实 RSI 初始化到失败、轨迹结束或超时，跨 rollout 连续采集。旧任务仍使用旧版短 rollout，不自动重启。片段协议保留 epoch_preview.v1，新增 clip_kind=episode 和 episode 元数据；epoch 是结束训练迭代，rollout_steps 是实际 episode 步数。当前新版已通过边界自动化测试，GPU 实测和吞吐验收待完成。任务提交与交付接口不变。

对方只跳转我方动画页时，无需实现动画协议；自己渲染时请使用 [动画接入说明](animation.md)，完整导入本包所有文件，不单独移动 OpenAPI，以保留相邻 JSON Schema 引用。旧交接包的训练接入仍可用；后续统一转交 v1.3。

## 10. 公网入口更新（v1.2）

对方后端使用 `https://82.157.24.47` 及原 Integration Token，无需 SSH 隧道或域名，保持正常证书校验。443 DNAT、可信 IP 证书、自动续期和反向代理均已部署；公网查询和鉴权通过实测，worker/local 路径不对外提供。公网创建接口使用原 jumping 任务及相同幂等键返回 202、deduplicated=true，确认提交链路且未新增训练；真实产物公网下载尚未验证。网关到原轨迹源 10.10.10.64:5175 仍超时，对方须提供可从网关直接下载的文件地址；仅有公网训练入口还不足以完成轨迹预检。episode 新采集器的未部署状态不变。

## 11. 内联上传更新（v1.3，2026-10-26）

training-preview 新增 trajectory.data_base64，支持最多 16 MiB 原始文件。存在该字段时忽略 download_url，不进行出站下载；非法值不回退 URL。SHA256、字节数、格式转换和后续任务接口不变。原 URL 模式仍可用。详见 inline-upload.md 及 examples/make_inline_request.py，示例 fixtures/preview-inline-keyframe.json 可直接用于预检。episode 采集器仍未部署，本次只更新轨迹接收模块。

2026-10-26 已上线并从公网实测：两种格式内联均返回 201、compatible=true，非法编码及错误 SHA256 返回 422；未创建新正式训练。

## 正式提交时的轨迹资产入库（v1.4）

URL 与 `data_base64` 上传均采用同一规则：预检仅冻结输入，**不写入轨迹资产库**；正式提交创建新任务时，先将已转换且冻结的标准 bundle 写入常驻网关（server2）的 `assets/motions/imported/<asset_id>/`，成功后任务才进入队列。入库失败返回 HTTP 503 / `MOTION_ASSET_ARCHIVE_FAILED`，不创建新任务，可使用原请求及幂等键重试。提交请求仍只传 `preview_id`，对方无需修改请求格式。

任务创建、详情及列表的任务对象新增 `motion_asset`：

```json
{"asset_id":"api-<64位SHA256>","relative_path":"imported/api-<64位SHA256>","bundle_sha256":"<冻结标准bundle摘要>","source_sha256":"<原始上传文件摘要>"}
```

`relative_path` 相对网关仓库的 `assets/motions`，不是 HTTP 下载地址；`bundle_sha256` 等于 `conversion.training_bundle_sha256`。目录包含 `motion_manifest.json`、`motion.npz`、可选 `validation.json`，以及记录来源、动作 ID、版本、原始和转换后摘要的 `origin.json`。训练仍读取原冻结输入，配置和摘要不会因入库改变。现有历史任务不补录，字段为 `null`。

资产 ID 由来源、动作 ID、轨迹版本、原始摘要与冻结标准 bundle 摘要共同生成，不直接拼接外部动作名。同一冻结内容可复用；不同版本不覆盖。Keyframe 转换的 manifest 含冻结输入版本，因此对同一原始文件重新预检，可能生成不同的 bundle 摘要。相同幂等键或已有活动任务的重复提交直接返回已有任务及其资产，不为未使用的预检另行入库。

资产集中保存在 server2，不自动复制到其他节点仓库或本地电脑，也不自动 Git 提交。服务账号需具备该目录写权限，可通过内部配置 `motion_assets_dir` 指定绝对路径（对方无需配置）。文件先在同一文件系统临时目录完成校验再原子发布，已存在但损坏的资产会阻止入库，避免静默覆盖。文件系统与 SQLite 不是跨系统事务；极端崩溃可能留下完整但尚无任务引用的资产，重试会校验并复用它。

## 节点并发和显存（v1.5）

每个节点可配置独立并发上限；任务提交请求不变，节点按队列顺序领取。服务器查询新增 `max_concurrent_jobs`（生效上限）与 `active_execution_count`（占用槽位的完整训练/后处理任务数），不同于仍在等待动作端导入的运行状态总数。`capabilities.max_concurrent_jobs` 是 worker 提供的最大槽位数；旧 worker 默认 1。`capabilities.gpu_memory` 包含 `total_mb`、`used_mb`、`free_mb` 及本平台任务显存采样 `tasks`。显存单位是 MiB，整卡占用也包括平台之外的程序；任务列表仍只统计本 API 创建的任务。

任务详情新增 `gpu_memory_used_mb`：当前训练/后处理进程显存，不是峰值；启动、切阶段、没有 GPU 进程或心跳过期时可为 null。不同动作、并行环境数、启动阶段的消耗可能不同，不能据一次采样承诺固定预算。

管理员页面可调 1～worker 最大槽位数。内部管理接口 `POST /api/integrations/v1/servers/{server_id}/concurrency`，请求 `{"max_concurrent_jobs":3}`，仅管理员凭证可用；对方集成凭证返回 403。降低上限不终止已有任务，而是等待占用降到上限以下再领取。

部署配置示例：`max_concurrent_jobs=3`、`require_idle_gpu=false`、`minimum_free_memory_mb=16000`、`startup_grace_s=60`。上限不是固定同时启动数，剩余显存不足时排队；每轮最多启动一个，启动之间至少间隔 60 秒，避免用同一个空闲显存采样同时启动多个模拟器。显存准入是保守门槛，并非硬性显存隔离，任务峰值仍可能超出预估。多个任务共享 GPU 算力，单任务速度会受影响。

## Checkpoint 默认策略（2026-10-27 更新）

新预检默认 `resolved_config.train.save_interval=500`、`resolved_config.train.keep_last_checkpoints=5`。每 500 轮保存一次，保留本次训练最近 5 份标准编号 checkpoint（含最终模型）；完整写入成功后才淘汰旧文件。接口请求、产物交付规则和 API 前缀不变。已有预检和已启动训练保持各自冻结/启动配置，不改写历史任务的配置摘要。
