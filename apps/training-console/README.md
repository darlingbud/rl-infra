# Training Console

独立应用位于 `apps/training-console/`，不把网页、节点管理和回传依赖放进现有训练核心。

对方接入请使用 [交接包与调用示例](handoff/README.md) 和 [对外 OpenAPI](handoff/openapi.json)，其中只包含当前已实现的合作方接口。内部 worker / 管理接口仍见 `contracts/openapi.yaml`。

公网接入入口已部署为 `https://82.157.24.47`，通过 IP 可信证书和自动续期的 Caddy 代理转发原内网网关；无需本机 SSH 隧道。配置、验收范围及轨迹源仍不可达的边界见 [公网 HTTPS 运维说明](deploy/public-https.md)。

当前实现：

- 真实训练按完整 episode 回传：从 RSI 初始化到 reset 前终止，跨 rollout 连续采集；N 步保存 N+1 帧，旧片段循环，新片段在周期边界切换。旧 rollout 和本地模拟协议兼容保留。
- 固定网关模式、管理员会话和独立集成凭据。
- 动态 worker 注册、心跳、重启身份隔离、排空、停用和退役。
- 服务器列表与正式 API 任务统计，不扫描 SSH 进程或历史 run，模拟动画不计入任务。
- 轨迹内联上传（data_base64，最多 16 MiB）或 URL 下载、摘要校验、标准 bundle 预检与 Keyframe Studio NPZ 转换，冻结默认配置。
- 幂等创建正式任务、持久化排队、服务器筛选及任务配置详情。

执行器可通过网关 `executor_enabled=true` 和 worker 的 `--executor-config` 显式启用。已接通单 GPU 任务领取、冻结输入下载、原生 Mimic 训练、日志/进度、真实 epoch、TorchScript/ONNX 导出、MuJoCo 离屏录像、质量判定及动作包上传。质量失败只发布诊断产物，等待动作服务按交付事件导入并确认；未配置对方 callback_url 时保留 awaiting_import，不宣称附件已关联。

2026-10-23 在 server3 完成 32 环境、2 轮真实 GPU 冒烟：检查点、ONNX、完整 25 帧 epoch、1280×720/30fps 视频、完整视频解码及网关上传均通过。模型质量未通过，未作为成功交付；同一真实 ONNX 的独立打包格式测试通过源模型数值对比和 ZIP 回读。默认 4096 环境/7000 轮及模型质量尚未完成完整验收。

## 本地动画与服务器页面

运行服务与页面只需要 Python 3.10+，无第三方运行依赖，无需 Isaac Lab、Rerun、Node 或前端构建。仓库根目录运行：

```bash
bash apps/training-console/run.sh
```

打开[本地控制台](http://127.0.0.1:8370/)，顶部切换“动画测试”和“服务器与任务”。本地模式仅监听回环地址，无鉴权；不能对外暴露。

```bash
bash apps/training-console/run.sh --port 8371 --data-dir /tmp/training-console-demo
```

默认分别使用 outputs/training-console/local/ 和 outputs/training-console/gateway/。旧版原型位于 outputs/training-console/ 的缓存不自动迁移，原文件保留。SQLite 保存原始片段字节及 latest 指针；控制数据库独立保存正式 job、节点和会话。两种模式拒绝共用同一控制数据库，模拟会话不会进入正式任务表。

TRAINING_CONSOLE_PYTHON 可指定服务解释器。脚本会自行定位应用目录，不激活或修改训练环境。运行时保留整个 training-console 目录；独立 wheel 打包 UI 资源尚未支持。

## 固定网关配置

网关部署目标为 172.21.32.10，其余节点可动态增减。网关已部署于该机器；部署配置和秘密文件位于源码目录之外。public_url、监听地址和可达性由部署配置管理。

复制示例，按环境修改配置；本地配置和身份文件均被忽略，不提交凭据：

```bash
cp apps/training-console/config/gateway.example.json apps/training-console/config/gateway.local.json
export TRAINING_CONSOLE_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export TRAINING_CONSOLE_INTEGRATION_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export TRAINING_CONSOLE_ENROLLMENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
bash apps/training-console/run.sh --config apps/training-console/config/gateway.local.json
```

三种凭据必须不同且至少 32 字符，分别供管理员、轨迹服务和首次节点登记使用。应通过部署环境的秘密配置持久管理，不每次重启重新生成；示例仅演示生成方式。节点独立凭据在注册时建立，网关只保存其摘要。

示例 gateway 模式只监听内网 172.21.32.10:8370，只接受 allowed_hosts 中的 Host，请将网关置于受保护内网或 HTTPS 反向代理后。使用反向代理时可将 host 改为 127.0.0.1，public_url 设为真实 HTTPS origin。网关模式启动前强制检查凭据，禁用所有 /api/local/ 动画模拟入口。

浏览器用管理员凭据登录，服务生成 HttpOnly、SameSite=Strict 会话，不把凭据存进 localStorage；public_url 为 HTTPS 时会话带 Secure。轨迹服务使用集成 Bearer 调用 /api/integrations/v1/，不能管理节点调度设置。worker 使用单独的 /api/worker/v1/ 协议。

## 动态节点加入

在每台训练机设置首次注册凭据，然后运行独立 agent。该命令不需要训练框架依赖：

```bash
PYTHONPATH=apps/training-console/server/src python3 -m training_console worker \
  --gateway-url http://172.21.32.10:8370 --name server2 \
  --state-dir /persistent/training-console-worker
```

首次使用 TRAINING_CONSOLE_ENROLLMENT_TOKEN，可用 --enrollment-token-env 修改变量名。server_id 和节点秘密在发出首次注册前已保存到 worker-identity.json，文件权限 0600；因此首次响应丢失后重试不会重复登记。之后使用独立节点凭据，换 IP、重启仍使用相同 state-dir；不要复制一份身份给两台机器。

每次启动生成新 boot_id，网关拒绝旧实例的心跳。默认每 10 秒心跳，30 秒失联标离线。管理员可排空、停用或退役节点；退役不删除任务历史。active API job 未处理完不能退役。未提供 executor-config 时 agent 仅登记。执行器启动时检查训练和后处理环境，默认要求 GPU 无其他计算进程且至少空闲 16000 MiB；只用 GPU 资源信息判断是否能领取，不将外部进程加入任务统计。登记在线但 GPU 忙碌的节点不会领取新任务。

使用 --once 可完成一次注册与心跳检查后退出。网关中断时 agent 重试心跳，不创建另一个身份。SQLite 文件始终位于网关本机，不与 worker 通过网络文件系统共享。

## 正式轨迹预览与任务队列

需在网关配置中设置以下参数后才能接纳训练输入：

- repository_root：已有 rl-infra checkout 的绝对路径。
- converter_python：带 NumPy、Hydra/OmegaConf 和现有轨迹处理依赖的 CPU 转换解释器。
- allowed_asset_hosts：明确允许下载的轨迹主机名/IP；默认空，不接受任意 URL。重定向被拒绝，需提供最终允许地址。

API 进程自身不导入训练库，转换在限时子进程中完成，最多并行两份预览。源文件限制 256 MiB、解压数据限制 512 MiB；拒绝 ZIP 路径穿越、链接、重复文件、object 数组、畸形 NPY shape 和大小伪装。不启动 Isaac Lab 或分配 GPU。

POST /api/integrations/v1/actions/{action_id}/training-preview 接收轨迹 revision、默认模板和下载描述。支持：

- rl_infra_motion_bundle_zip_v1：ZIP 根目录包含 motion_manifest.json 与 motion.npz，要求 50 Hz、training profile、单次轨迹及正确机器人资产。
- keyframe_studio_npz_v1：NPZ 包含 qpos[T,19]、time 或 fps、dof_names 或 joint_names。格式约定为 XYZ 位置＋wxyz 四元数＋具名 12 关节弧度；重采样为 50 Hz，按训练资产排序并补齐运动学、速度。已有 contacts 保留，缺失时显式标记未知，不静默推断或重新定时。

转换复用 rl_infra.cli.prepare_motion 对应的现有 prepare_npz 能力。原文件、转换后 bundle、原始/结果摘要、转换版本、代码 revision 和配置摘要一起保存。原始轨迹版本不能在相同 revision 下更换内容。这里只验证已声明的源格式，没有证明对方尚未提供的任意导出文件兼容。

配置预览成功后，使用 Idempotency-Key 调用 POST .../actions/{action_id}/training-jobs，正文仅为 preview_id。同一动作和轨迹版本最多一个活动 job，重复请求返回原任务。job_id 计数，不按 attempt、进程或 run 重复计数。未分配任务计入全局队列，各服务器仅计当前 attempt 所属任务；退役历史单列，来源之间隔离。

接口、请求和节点协议详见 [OpenAPI](contracts/openapi.yaml)，完整设计见[主 Spec](../../docs/infrastructure/mimic-training-pipeline-spec.md)。启用执行器后正式任务返回真实动画 preview_url；观看租约有效时等待下一次 RSI，采样一个环境从初始化到终止的完整 episode，跨 rollout 不截断，数据经 worker 租约认证回传。模拟动画仍只在本地模式使用。

新版 episode 采集已通过自动化边界测试，真实 GPU episode 回传和吞吐仍待验收；旧任务不会自动加载新观察器，不会自动重启。详见[动画 Spec](../../docs/infrastructure/mimic-epoch-preview-spec.md)。

## 动画测试（旧 rollout 协议兼容）

使用简化 Go2 GLB，仅用于协议与播放器验证，不代表动力学或策略效果。渲染器只支持应用提供的受控 GLB 结构。

发布完整 epoch，默认 24 步保存 25 帧、时长 0.48 秒；改为 100 或 250 步时完整时长为 2 或 5 秒。停止发布后无限循环旧片段；暂停播放时仍缓存最新 epoch，恢复后到周期边界再切换。提供自动发布、重复上传、旧内容拒绝、片段重置、关闭流和新 attempt 测试。

导入 fixtures/epoch-24.json 会重绑当前 job/attempt 和输入 epoch，标为 recording，保留 original_source/original_epoch；该 fixture 来自模拟器，不是实际训练录制。环境重置和片段接缝直接跳转，不插值为物理移动。

```bash
PYTHONPATH=apps/training-console/server/src python3 -m training_console demo \
  --epoch 10 --steps 24 --count 3 --interval 3 --save /tmp/last-epoch.json
```

本地上传接口仅接受 simulation 和 recording。模拟发布可在无观看订阅时运行；未来真实采样必须遵循观看租约。动画协议见 [epoch schema](contracts/epoch-clip.schema.json) 和[动画 Spec](../../docs/infrastructure/mimic-epoch-preview-spec.md)。

## 测试

```bash
PYTHONPATH=apps/training-console/server/src python3 -m unittest discover \
  -s apps/training-console/server/tests -v
npm test --prefix apps/training-console/ui
```

播放器测试需要 Node 18+，页面自身无需 Node。HTTP 测试需允许回环端口。真实 CPU 转换测试默认跳过；通过 TRAINING_CONSOLE_CONVERSION_PYTHON 指向已有转换环境可启用，测试只使用仓库测试轨迹、临时目录和回环下载服务，不训练：

```bash
TRAINING_CONSOLE_CONVERSION_PYTHON=/path/to/converter/python \
  PYTHONPATH=apps/training-console/server/src python3 -m unittest discover \
  -s apps/training-console/server/tests -v
```

覆盖完整缓存、原始 JSON 摘要、持久化、并发与幂等、attempt 隔离、cookie/Bearer 权限、节点身份与凭据、首次注册响应丢失、心跳失联、退役统计、正式任务去重，以及两种源格式的 CPU 转换。真实训练吞吐下降不超过 5% 仍是待验证目标，本版本没有该实测结果。

## 真实执行器与持久运行

网关显式设置 executor_enabled=true。worker 使用独立配置，运行：

```bash
PYTHONPATH=apps/training-console/server/src python3 -m training_console worker \
  --gateway-url http://172.21.32.10:8370 --name server3 \
  --state-dir /home/xiaoyang/.local/share/rl-infra/training-console/worker \
  --executor-config apps/training-console/config/worker.example.json
```

由 systemd 用户服务托管，Restart=on-failure、KillMode=control-group，开启用户 linger 后可在退出 SSH 后继续运行。生产配置和 enrollment 环境文件权限设为 0600。同一用户同一 GPU 还使用文件锁，避免重复 agent。API 不接受外部 shell 命令、任意 Hydra 覆盖或解释器路径。

轨迹时长模板：episode_length_s=T/50，覆盖 T 帧；校验时长=(T-1)/50。短动作不保留 10 秒下限，因为动作包导出器要求 episode horizon 与有效参考帧覆盖一致。motion.loop_mode=manifest、清单 none、末尾重置不变。

每个任务有租约、boot_id 和 attempt_id；网关断线时继续本地训练，日志保留在 events.jsonl 并重试上传。失联任务进入 recovering，不自动分配第二份。节点重启后检查旧子进程是否已停止，确认后标记失败以便显式重试。失败的导出/校验/打包/上传可在原节点重试，复用完整检查点、已验证导出和不可变产物；训练阶段失败的重新训练入口尚未提供，需要重新下发。当前不迁移只有原节点本地保存的后处理任务。

GET /training-jobs/{job_id}/logs 支持整数 cursor，页面每 5 秒轮询。取消等待进程组停止后确认 canceled。实时日志 SSE 和指标曲线仍未实现；指标快照可作为产物下载。

真实 GPU 冒烟命令见 server/tests/smoke_gpu.py，必须显式指定 --output 新目录、--root、--train-python、--post-python；它启动隔离临时网关并固定使用 32 环境/2 轮，不修改生产模板和正式任务库。

## 动作端交付

配置 callback_url 和独立 callback_token_env 后，网关以持久化事件回调对方。仅接受 202、匹配 event_id 和 accepted=true 为接收成功，之后等待 delivery-ack。事件不变，失败按 10/30/120/600/1800 秒退避，最多六次投递；接收后 30 分钟未确认标记交付失败。未配置回调时不向任何动作页面写入。

GET .../delivery-event 提供不可变事件，GET .../artifacts 和 .../artifacts/{artifact_id} 使用集成或浏览器鉴权。对方回执必须列出该事件全部产物的 ID、摘要及对方 attachment_id；重复相同回执幂等，旧 attempt 和冲突回执拒绝。详情页展示“训练完成待导入”和最终质量，不把计算结束当成动作附件已关联。

## 环境配置与验收

server2、server3 的训练环境沿用已有 env_isaaclab（Python 3.11、PyTorch 2.7.0+cu128、Isaac Lab 0.47.2），不通过普通 pip 清单重装 Isaac Sim/CUDA。

两台服务器新增完全独立的运行环境：`/home/xiaoyang/.local/share/rl-infra/training-console/runtime-env`，不继承训练环境 site-packages。它统一提供 CPU 轨迹转换、ONNX Runtime、MuJoCo EGL、H.264 编解码和动作包导出。server2 的 converter_python、server3 的 post_python 已切换至该环境；原 post-env 和配置备份保留。

主依赖见 [runtime-requirements.txt](deploy/runtime-requirements.txt)，完整传递依赖和 wheel SHA256 见 [runtime-requirements.lock](deploy/runtime-requirements.lock)。锁文件针对 Python 3.11 / Linux x86_64；离线 wheelhouse 保存在两台机器的 `~/.cache/rl-infra/training-console/runtime-wheels/`，必须与锁文件一起保存。ANTLR 的纯 Python wheel 已在准备阶段构建，不依赖服务器在线拉取构建工具；重新构建 wheel 需要同步更新锁中的 SHA256。

```bash
python3 apps/training-console/deploy/setup_runtime.py \
  --base-python /home/xiaoyang/miniconda3/envs/env_isaaclab/bin/python \
  --prefix /home/xiaoyang/.local/share/rl-infra/training-console/runtime-env \
  --wheelhouse /home/xiaoyang/.cache/rl-infra/training-console/runtime-wheels
```

使用 [check_environment.py](deploy/check_environment.py) 指定 --root、--app-root、--train-python、--runtime-python、--output 新目录，可检查训练 CUDA/RSL fork、原生 ONNX 导出、跨环境数值对比、独立环境隔离、EGL 渲染、H.264 编码和解码，以及两种约定轨迹格式的 CPU 处理。它不启动 Isaac Sim 或训练任务，也不验证对方尚未提供的任意 NPZ 文件。

服务器验收记录位于 `~/.local/share/rl-infra/training-console/environment-reports/20261023-complete/environment.json`，目录同时保存依赖 freeze、转换记录、编码测试视频和探针模型。server3 另用此前真实训练导出的策略验证新环境中的完整 MuJoCo 录像，报告位于 `environment-reports/20261023-isolated/native-policy-validation/`。模型质量判定与环境是否可用分开记录。

内联上传约定和调用示例见 [v1.3 交接说明](handoff/inline-upload.md)。字段存在时优先内联，错误不回退；URL 模式继续检查下载白名单。此接收能力与新版 episode 采集器的部署独立。

## Checkpoint 保存与淘汰

默认训练配置采用 `train.save_interval=500`、`train.keep_last_checkpoints=5`；原生 Mimic/AMP 和独立 multi-turn 入口均启用滚动保留。每 500 个训练迭代保存一次，训练结束额外保存最终 checkpoint。正常完成 7000 轮 Mimic 后保留 `model_5000.pt`、`model_5500.pt`、`model_6000.pt`、`model_6500.pt` 和 `model_6999.pt`。

每次先在同一文件系统的临时目录写完整文件并同步，再原子替换目标，最后按迭代编号淘汰同一次训练的旧 `model_<数字>.pt`。写入或发布失败不会提前删除旧文件。`best.pt`、手工命名文件、符号链接及其他训练目录不参与淘汰。此规则只在新保存成功时执行，不是针对所有历史模型的批量清理。

2026-10-27 已将配置和训练侧源码补丁同步到 server2/server3，没有重启 worker 或正在训练的进程。后续新预检使用 500/5；已冻结预检保持原 `save_interval`，不会改写配置或摘要，新启动的训练若缺少保留字段则采用 schema 默认值 5。已经运行的训练继续使用原先加载的代码和保存间隔。

服务器保留仓库 HEAD 以兼容旧预检的代码版本校验；此次训练侧补丁的文件前后 SHA256、策略及更新范围记录在 `~/.local/share/rl-infra/maintenance/checkpoint-policy-20261027/manifest.json`，仓库修改对 `git status` 可见。更新 core 源码无需切换网关发布版本；已有训练的 checkpoint 未被批量裁剪。

## sim2sim 参考影子关节映射修复（2026-10-27）

发现参考影子沿用 MuJoCo manifest 的 FL/FR/RL/RR 顺序，而轨迹/策略接口可能是 FR/FL/RR/RL：实体已按名称重排，影子未重排，导致左右腿参考角互换、髋关节看似反向。现在影子携带显式关节名，并按轨迹名称赋值；重复或缺失关节名直接拒绝。底座与关节均采样同一 t+dt 参考时刻。

平台录制器原先拦截 `mj_step`，在物理子步中截帧，可能捕获尚未更新的影子。现在使用验证器的 `frame_callback`，仅在完整控制步、正向运动学和参考影子更新完成后录制；不再替换 MuJoCo 全局积分函数。实体关节控制/力矩映射保持原逻辑。

回归覆盖 12 关节的三种排列、不同左右腿角度、实体和影子连杆正向运动学一致性、非法关节名拒绝、同一时刻采样及平台编码回调，含真实 CPU MuJoCo 五个控制步；本次没有使用真实策略重新验收模型质量。两台服务器已同步训练侧和当前发布目录的录制适配器，无需重启 worker。文件前后摘要及更新范围保存在 `~/.local/share/rl-infra/maintenance/sim2sim-ghost-fix-20261027/manifest.json`。旧视频和导入到动作平台的附件不自动改写，需要重新生成后才能看到修正。

## 部署包 v3 导出同步（2026-10-27）

历史记录；后续本地导出格式已升级，当前行为见下方 v4 说明，不表示训练服务器已同步。

训练完成后的 package_entry 继续调用仓库内 deployment_export，新生成的包采用
motion.v2 / package.v3：清单合入 motion.json，仅记录 runtime.json 的大小及 SHA256，
不再生成 manifest.json。源 ONNX 清单、资产摘要、训练样本推理对比和训练语义检查保持不变。
新包的 native 加载检查不自动执行 parity；具体边界见 [导出说明](../../deployment_export/README.md)。

motion_sha256 只标识元数据，不绑定 ONNX/NPY 内容；交付、下载及上层导入继续使用整个 ZIP
的 SHA256。已生成 v2 制品可在任务重试时复用，不自动重打包、重新上传或覆盖历史制品。
服务器采用限定文件同步并保留 HEAD，避免破坏冻结预检的 code_revision 校验；无需重启
worker 或训练进程。部署端需支持 package.v3，旧版 runtime 不支持新包。

## 部署包 v4 导出同步（2026-10-29）

本地 deployment_export 对齐 lowlevel-runtime/test 的 5ed1958：package.v4、motion.v3、runtime.v2。
motion.json 面向上层与离线工具；执行身份、策略类型、结束条件和参数绑定进入 runtime.json。
源模型样本推理、训练语义、资产摘要和全轨迹时长检查保持不变。

此处为 10 月 29 日历史行为。11 月 2 日导出器已对齐 1f44641 的帧区间与默认值约定：
普通动作声明 start=0、end=实际帧数 N、duration=0.0 秒、loop=1，以及各自类型、单位、范围与绑定；
motion.reference 提供实际 fps/frame_count。前端/上层读取声明补齐参数后发送完整 Goal，runtime 不补默认。
区间为 [start,end)，默认仍全轨迹播放一次；不再导出旧 start_s/end_s 固定槽位。
站立包仍为 continuous、显式 hold，无播放参数，不写 policy_type。
当前不导出 AMP。历史 v2/v3 包只保留工具读取/重试兼容，不宣称可被新普通动作加载器执行。

服务器部署状态以各机 maintenance 备份与验收记录为准；同步导出器不要求重启服务，也不批量重导历史动作包。已有任务重试继续复用校验通过的旧制品；
如需改为新协议，使用新的输出目录和动作版本重新导出，不覆盖已经交付的不可变制品。
