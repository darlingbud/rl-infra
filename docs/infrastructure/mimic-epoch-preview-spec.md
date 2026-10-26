# 按真实 episode 回传训练动画 Spec

2026-10-23 更新：用户明确要求回传 episode，而不是 PPO rollout。新版采集与协议已实现，覆盖跨迭代、终止前状态和 reset 隔离的自动化测试；完整 episode 的真实 GPU 回传及吞吐开销仍待验收。此前 GPU 冒烟的 25 帧 / 0.48 秒结果属于旧版 rollout，不能作为新版验收证据。已运行的旧训练进程不会热切换采集器，也不自动重启。

## 1. 回传单位

一个 clip 对应一个固定训练环境的真实完整 episode：从 RSI 初始化后的初始状态开始，跨多个 rollout 连续采集，到失败、轨迹末尾或超时终止为止。终止帧必须在仿真自动 reset 之前采集，不含下一次 RSI 的初始状态。N 个实际控制步保存 N+1 帧，不丢中间步，不把多个 episode 拼接。

rollout 是 PPO 每轮收集的固定步数，当前 24 步 × 0.02 秒 = 0.48 秒；episode 的长度由实际起点和结束条件决定，不为动画修改训练参数。RSI 从动作中途开始时，只回传从该起点到终止的实际长度，不补前半段。失败的短 episode 也是真实完整 episode，明确标记失败原因，不能伪造为整段动作成功。

episode 可以跨策略更新，展示的是训练中的实际过程，不是固定检查点的确定性评估。最终 MuJoCo 校验视频仍按主 spec 单独生成。

## 2. 采集边界

采集代码放在 `apps/training-console/server/src/training_console/adapters/epoch_observer.py`，沿用 `EpochObserver` 类名以兼容入口。通过现有可选 `collection_observer.post_physics` 在 reward 后、自动 reset 前读取实际 link 位姿；保留并转发已有 observer。包装 `_reset_idx` 只标记开始，等 reset 后的仿真 forward/update 完成，在下一次控制步前读取新 episode 初始状态，不在 reset 内读取尚未刷新的连杆缓存。

- 默认观察 env 0，只在有观看租约时采集。
- 打开页面时若 episode 已进行一半，等待下一次真实 reset，不发布尾段冒充完整 episode。
- rollout / PPO iteration 结束不会清空未完成 episode 的帧。
- 失败、轨迹结束或超时才产生候选完整 clip，并记录实际终止 flags 和原因。
- 在训练迭代结束时发布最近一个已完成 episode；同一迭代多个 episode 完成时只保留最新完整一个。
- 已完成采集后至少间隔 2 秒才开始下一次采集，并等待实际 reset，不在 episode 中途恢复。
- 观看租约失效、训练退出、异常或超过预算时丢弃未完成数据；网页保留旧完整缓存。

没有网络、HTTP、相机、RTX 渲染或视频编码进入 GPU 训练进程。采样只读取一个环境的实际状态，不增加仿真步、不改变 RSI、episode 时限或优化参数。GPU→CPU 拷贝和 JSON 序列化仍有开销，不能宣称零影响；吞吐影响需要实测。

## 3. 协议兼容

现有路径、`epoch_preview.v1`、`epoch.json` 文件名和历史字段保留，避免破坏缓存及播放器：

| 字段 | 新版含义 |
| --- | --- |
| `clip_kind` | 新训练片段为 `episode`；缺省或 `rollout` 是旧版采样窗口，仍可读取但页面不能称完整 episode |
| `epoch` | episode 结束所在的训练 iteration，零起始，作为片段排序键；不是 episode 序号或 PPO minibatch epoch |
| `rollout_steps` | 为兼容保留名字，值为本 episode 的实际控制步数，不是 `steps_per_env` |
| `duration_s` | 实际控制步数 × sample_dt_s，首帧为 0，末帧为真实终止时刻 |
| `frames` | 同一 episode 的 N+1 个实际姿态，按步长连续记录；四元数 xyzw，右手 Z-up，米 |
| `reset_frame_indices` | 新 episode clip 必须为空；旧 rollout 仍可含 reset 标记 |
| `episode.episode_id` | 与所有 frames[].episode_id 相同，不能跨 reset 拼接 |
| `episode.sequence` | 当前观察器采集的 episode 序号，不等于全局环境 episode 次数 |
| `episode.complete` | 必须为 true，未结束不能发布 |
| `episode.start_iteration/end_iteration` | 起止训练 iteration，end_iteration 等于 epoch |
| `episode.rsi_start_frame/reference_end_frame` | RSI 起始参考帧和终止时的参考帧 |
| `episode.end_reason` | failure / motion_end / timeout，失败优先 |
| `episode.termination_reasons` | 实际终止原因名称列表 |
| `episode.terminated/truncated` | 训练环境实际 failed / timeout flags；轨迹末尾属于 timeout 路径，不表示人为裁剪数据 |

其余身份、资产、来源、连杆、SHA256 规则保持不变，正式上传仍需当前 worker 的 job/attempt/lease 所有权。详细结构见 [JSON Schema](../../apps/training-console/contracts/epoch-clip.schema.json)。服务端和浏览器均拒绝不完整、非终止、身份混合的 episode。

资源预算保持 32 MiB JSON、最多 3000 帧、2999 控制步、最长 60 秒。超预算丢弃，不能截断后声称完整 episode。当前 jumping 最大约 19.56 秒，正常在预算内。部署前需确认其他任务的 episode 上限适配预算。

## 4. 网页与播放

正式动画页显示“训练 episode 回放”、当前播放 episode 序号、RSI 起始参考帧、结束原因、起止训练迭代、时长、步数和接收年龄。latest 接口的 training_epoch 是最近成功发布片段的结束迭代，页面写“最近回传结束迭代”；实时训练进度仍查任务详情，不能把动画缓存当实时训练迭代。

新片段必须完整下载、校验 schema 和 SHA256 后再进入待切换槽。没有新片段时无限循环旧缓存，新 episode 在旧片段播放周期结束时切换；用户也可立即“播放最新片段”。暂停播放不停止接收。多个新片段到达时只保留最新待切换数据。

帧内位置线性插值、四元数最短路径插值；episode 首尾循环接缝不插值，不修改实际轨迹来闭合。新 episode 不含内部 reset；旧 rollout 的 reset 仍直接跳转并标记。旧任务片段明确标为“旧 rollout”，不能误标为新版 episode。

job/attempt 更换时清空当前与待切换缓存；旧请求迟到不能覆盖新任务。断网保留当前缓存并显示年龄，恢复后直接下载最新完整片段。训练结束后允许继续播放最后片段；流关闭后取得最后片段再停止动画轮询。

## 5. 服务与租约

网关为固定 `172.21.32.10`，worker 主动上传，浏览器不连接动态节点。路径保留：

- GET `/api/integrations/v1/training-jobs/{job_id}/preview/latest`：latest 描述与 ETag。
- GET `/api/integrations/v1/training-jobs/{job_id}/attempts/{attempt_id}/preview/clips/{clip_id}`：完整 JSON。
- POST `/api/integrations/v1/training-jobs/{job_id}/preview/subscriptions`：创建观看租约。
- POST `/api/integrations/v1/training-jobs/{job_id}/preview/subscriptions/{subscription_id}/renew`：续租。
- 正式发布通过 `/api/worker/v1/clip`，不允许集成方伪造 training 来源。

租约 30 秒，页面每 10 秒续租；worker 接收聚合后的观看开关，不每步请求网络。无订阅默认停止新采集，保留最近缓存。worker 维护有界最新完整文件；网关按现有迭代键保存最近片段，不累积全部训练数据。上传失败不阻塞 GPU 训练进程。

本地模拟发布器和 `fixtures/epoch-24.json` 保留作旧协议兼容测试，标为 simulation，不是完整真实 episode，也不作为新语义的验收证据。

## 6. 验收

- 在 episode 中途打开观看，等待下一次 RSI 后才开始，不发布已有尾段。
- episode 跨多个 iteration，起始帧与全部控制步保留，不在 rollout 边界切断。
- 终止帧是 reset 前实际状态，下一次 RSI 的位置不混入，所有帧 episode_id 一致。
- 正常结束、失败和超时均能发布，原因与 flags 一致；失败不伪装成完整动作成功。
- 观看停止、训练中断或预算溢出时不发布半段，不替换已有有效缓存。
- 一个迭代多段结束只发布最新完整一段；重复/旧迭代、旧 attempt 不能覆盖新数据。
- 浏览器长片段循环、边界切换、暂停、乱序、摘要错误与旧 rollout 兼容均通过。
- 在 GPU 上验证一段跨 iteration 的真实 episode，再测关闭采样、采样无上传、完整回传的吞吐；目标下降不超过 5%，目前未验收。
- 当前旧任务不自动重启；需新任务或用户明确同意后的训练恢复过程才能加载新观察器。
