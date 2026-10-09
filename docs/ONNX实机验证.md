# 新框架 ONNX 实机验证

入口 `scripts/onnxreal.sh EXPORT_DIRECTORY ROBOT_INTERFACE`。这是与 onnxplay.sh 分开的实机入口。
低层接管流程（DDS 接收、运动模式释放、交互确认、站立与阻尼收尾）原先复用外部
`rl_infra/deploy/` 的 `go2_stepping_real.py` / `go2_stepping_sdk.py`；现已**逐字内化**到本仓
`rl_infra/backends/unitree/`（`joints.py` 关节序与限位、`session.py` 接管会话），
**不再依赖任何外部仓库**，也不再需要 `SIM2REAL_LEGACY_DEPLOY_DIR`。内化时只丢掉旧树里
336 维策略专属的部分（obs 契约、track/deploy.yaml 加载、只服务于旧入口的 `--diagnose-*`）。

## 启动模式

- `--dry-run`：模型离线检查，不初始化 DDS、不访问机器人。
- 无 `--execute`：订阅状态，检查电压、温度、姿态、速度和通信；不下发 LowCmd，不释放运动服务。
- `--execute`：预检后还需交互输入 MOVE 才开始运动。
- `--execute --stand-only`：仅完成站立和轨迹首帧过渡/保持，不执行 RL，随后阻尼退出。

默认执行顺序继承旧版：释放运动服务（可能 StandDown）→ 阻尼 4 秒 → 从实测姿态 smoothstep
插值 8 秒到官方站姿 → 保持 1 秒 → 插值 2 秒到轨迹首帧 → 保持 3 秒 → RL 5 秒 → 阻尼退出。
起立和保持 Kp=60、Kd=5；RL 完全读取导出配置（model_1200 为 Kp=40、Kd=0.5、scale=0.5）。
不在实机脚本中修改网络、normalizer 或参考速度，关节映射按新导出的 joint_names 计算。

真实下发限位是训练软限位与旧实机限位的交集；可能与仿真目标不同，CSV 同时记录 target_q 和 sent_q。
记录在 outputs/real/onnxreal_XXXXXXXX/，runtime.json 保存导出来源，real_metrics.csv 记录 RL 数据。
仅站立时没有 RL CSV；不表示没有执行站立。

## Actor 速度滤波

RL 主循环默认关闭滤波（`--velocity-filter-alpha 1.0`）：Actor 的关节速度观测直接使用原始 `dq`，
与 SDK/仿真路径和训练观测保持一致。
如需启用旧的因果 EMA（`filtered[t] = α*measured[t] + (1-α)*filtered[t-1]`，每次 RL 起始用首个实测样本初始化），
可在 `onnxreal.sh` 后追加 `--velocity-filter-alpha 0.5`（数值越小越平滑但延迟越大）。
该滤波只作用于 Actor 的 `joint_vel_rel` 观测，原始 `dq` 仍用于超速检查、日志和 PD 阻尼，不改变底层安全与动力学。
采集入口同样使用该参数，并在 control 记录中保存 `actor_filtered_dq`（关闭滤波时等于原始测量值）。

## 保护与验证范围

与旧版不同，新入口在状态超过 0.1 秒未更新时锁存阻尼，停止继续 RL；不会无限保持有刚度的目标等待断流恢复。
实机保留姿态误差 0.55 rad 停止保护、低电压/高温检查和控制周期超时检查。
运行期关节速度超过 18 rad/s 默认仅报警，不自动停止，由操作者判断；接管前的静止速度预检仍保留。
实机数据采集入口也采用该默认行为。
MuJoCo 直连入口（原 `scripts/sim2sim.sh`，其"不因失败终止"设置）已于 2026-09-23 归档、不可用，
见 `backups/deprecated/README.md`；该行为不延伸至真机。退出阻尼会让机器人下沉，必须使用防跌保护并准备独立急停。
默认参数并非针对所有实机验证过的安全保证；确认网卡和机器人身份、场地清空且有人持急停后才输入 MOVE。

本入口已通过 model_1200 离线模型检查和模拟对象测试（只读无写、确认拒绝、站立顺序、断流阻尼），
未由助手执行真机运动，也未验证新模型实机稳定性。
