# 训练动画接入与 episode 协议（交接包 v1.1）

日期：2026-10-23。训练任务提交、默认配置预览、进度、日志、产物与回执接口没有变更。首期推荐对方直接跳转任务 `preview_url` 到我方动画页面，需要我方管理员网页登录；对方后端集成 Token 不用于浏览器登录。

**部署状态：** 以下读取/订阅路径已存在。episode 数据扩展已通过自动化测试，代码位于评审 #19，尚未部署且真实 GPU 回传/吞吐验收待完成。现有 jumping 任务仍回传 rollout。不要把这份材料的更新理解为线上采集模式已经切换。上线后也应按每个 clip 的 clip_kind 判断，不能假设历史任务已转换。

## 1. 对方需要改什么

| 使用方式 | 对方改动 |
| --- | --- |
| 只提交训练、查进度日志、导入产物 | 无需改接口或请求字段 |
| 跳转我方动画页 | 无需实现新播放器，继续使用 preview_url；页面鉴权方式不变 |
| 在自己的页面渲染姿态 JSON | 支持 clip_kind=episode、episode 元数据与可变时长，不再固定 24 步/0.48 秒 |

后端代理所有 Bearer 调用。不要将 Integration Token 下发到前端。网关不提供跨域 CORS 流程；下载 GLB 与 clip 也需要相同身份。浏览器可从对方后端获得经过授权代理的姿态和模型数据。

## 2. 订阅及读取示例

设定最终可达地址和真实 job_id，Integration Token 通过秘密管理注入环境：

```bash
export TRAINING_BASE_URL='http://172.21.32.10:8370'
export JOB_ID='<真实job_id>'
```

开始观看时创建租约：

```bash
curl --fail-with-body --silent --show-error \
  -X POST "$TRAINING_BASE_URL/api/integrations/v1/training-jobs/$JOB_ID/preview/subscriptions" \
  -H "Authorization: Bearer $TRAINING_INTEGRATION_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

返回 `subscription_id` 和 `expires_at`。30 秒有效，每 10 秒续租；停止观看就停止续租：

```bash
export SUBSCRIPTION_ID='<返回的subscription_id>'
curl --fail-with-body --silent --show-error \
  -X POST "$TRAINING_BASE_URL/api/integrations/v1/training-jobs/$JOB_ID/preview/subscriptions/$SUBSCRIPTION_ID/renew" \
  -H "Authorization: Bearer $TRAINING_INTEGRATION_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

约每 2 秒读取 latest，可携带上一次 ETag 做 If-None-Match，304 时不重复下载，但仍需续租：

```bash
curl --fail-with-body --silent --show-error \
  "$TRAINING_BASE_URL/api/integrations/v1/training-jobs/$JOB_ID/preview/latest" \
  -H "Authorization: Bearer $TRAINING_INTEGRATION_TOKEN"
```

`latest=null` 表示尚无片段，新版可能正在等下一次 RSI 或本 episode 结束；这不表示训练未运行。训练进度查任务详情。

非空 latest 包含 clip_id、attempt_id、epoch、sha256、frame_count、duration_s、download_url。download_url 是网关相对路径：先确认属于同一网关和该 job 的 clip 读取路径，再从配置的 TRAINING_BASE_URL 下载；禁止把 Token 发往未经校验的外部 URL。

```bash
export CLIP_PATH='<latest.download_url，以/api/integrations/v1/开头>'
curl --fail-with-body --silent --show-error \
  "$TRAINING_BASE_URL$CLIP_PATH" \
  -H "Authorization: Bearer $TRAINING_INTEGRATION_TOKEN" -o clip.json
sha256sum clip.json
```

先按原始字节与 latest.sha256 比对，再解析并检查 job_id、attempt_id、clip_id、epoch 一致。结构见同包 `epoch-clip.schema.json`；连杆、采样间隔与跨字段约束仍须按下节检查。

GLB 模型及连杆顺序描述：GET `/api/integrations/v1/preview-assets/go2-schematic-v1`；模型 URL、SHA256 和坐标以返回为准。模型只是网页简化连杆模型，不是 MuJoCo 校验视频。

## 3. 新旧数据判定

协议名仍是 `schema_version="epoch_preview.v1"`，路径保持不变：

- 缺少 clip_kind 或等于 rollout：旧版固定采样窗口，只能标为 rollout。
- clip_kind=episode：一个真实完整 episode，从 RSI 初始化到 reset 前终止，不含下一次 reset。
- 未识别的 clip_kind 或 schema_version：拒绝新片段，保留上一次有效缓存，提示升级。

episode 可以跨多个训练 iteration，时长可能短于或长于 0.48 秒；失败的短 episode 也要显示为失败，不补帧伪造整段动作。它来自训练实际执行，可能跨策略更新，不是固定模型的评估。

新增 episode 元数据示例（仅说明字段，非完整可播放 JSON）：

```json
{
  "clip_kind": "episode",
  "epoch": 16,
  "rollout_steps": 150,
  "sample_dt_s": 0.02,
  "duration_s": 3.0,
  "reset_frame_indices": [],
  "episode": {
    "episode_id": "episode-example",
    "sequence": 4,
    "complete": true,
    "start_iteration": 10,
    "end_iteration": 16,
    "rsi_start_frame": 400,
    "reference_end_frame": 550,
    "end_reason": "failure",
    "termination_reasons": ["example_failure_reason"],
    "terminated": true,
    "truncated": false
  }
}
```

`epoch` 是结束所在的零起始训练迭代，用于排序，不是 episode 序号；`rollout_steps` 为兼容保留名字，实际表示该 episode 的控制步数，不再等于训练 steps_per_env。片段应有 151 帧，所有 frame.episode_id 都等于上面的 episode_id，t_s 从 0 连续到 3.0。

`end_reason` 为 failure / motion_end / timeout。terminated 对应训练环境 failed，truncated 对应 timeout（也包括到达轨迹末尾），至少一个为 true；这里 truncated 不表示动画被人为截断。失败优先：同时命中失败和超时时仍写 failure。

校验上限保持 32 MiB JSON、最多 3000 帧、2999 控制步、60 秒。完整 episode 必须 episode.complete=true、reset_frame_indices=[]、所有帧同一身份、N+1 帧、duration_s=N×sample_dt_s、end_iteration=epoch。不要把不完整片段或多次 reset 拼接成一个 episode。

## 4. 缓存播放

首次完整下载并校验后从 0 播放。没有新片段时无限循环当前 episode；新片段就绪后在当前周期结束时切换，待切换槽仅保留最新有效片段。按实际 duration_s 播放，不能固定 0.48 秒。episode 首尾接缝直接跳转，不补物理运动。

暂停播放不停止接收；job/attempt 改变时清空缓存，旧响应不能覆盖新数据。流关闭后仍允许播放最后缓存。latest.training_epoch 仅是最近回传片段的结束迭代，不能代替任务接口中的实时进度。
