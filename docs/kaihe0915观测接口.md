# kaihe0915 观测接口

实验 `kaihe0915_feet_only` 继承 `zuoyou_kuabu_feet_only`，覆盖轨迹和
`observation=position_preview_feet_dr`，奖励现覆盖为 `mimic_reward`。
实验名沿用历史名称，已不再是 feet-only 奖励。旧实验、旧导出接口保持不变。

## 当前奖励

采用 Go2 TWIST 的 15 项结构，关键身体为四足；每足位置先减各自基座位置，
再去除各自 yaw（不是完整 base 姿态旋转）。保留旧足端核宽度：
`exp(-sum(error_xyz^2)/0.1^2)`，对应 TWIST `scale=100`，所有足/坐标维度求和。
足端位置权重采用 TWIST 的 2.0；关节位置 0.6、基座位姿 0.6；
关节速度跟随权重由 0.2 降至 0.1，基座速度跟随由 1.0 降至 0.5。
其他核参数也按 `zuoyou_kuabu_wbto_dr_privileged` 换算；关节误差权重均为 1。
接触力按模型质量适配，足滑/腾空项按双足到四足归一化，详见 [TWIST Go2 适配](twist_go2_adaptation.md)。不包含独立足端速度跟随、
存活奖励或旧 feet-only 的摆动足无接触奖励。控制 dt 仍为 0.02 秒，仅乘一次。
奖励理论上界为 `(2+0.6+0.1+0.6+0.5)*0.02=0.076`（惩罚全为零时）。
DR、观测、动作接口保持不变。终止现采用 Go2 适配的 TWIST 条件，参考末帧正常重置。
足端课程指标改为 heading 局部坐标（门槛仍为 2 cm）；世界误差另记
`Tracking/foot_world_position_rms_m`。按 TWIST 原版，足端失败检测使用完整本体坐标，
与奖励的 heading 坐标有意区分。

## 观测维度

| 共有项 | 维度 |
| --- | ---: |
| 当前参考关节位置 | 12 |
| 未来参考关节位置：1–10、15、20、25、30、35 帧 | 180 |
| 参考基座相对姿态 | 6 |
| 当前四足相对基座位置 | 12 |
| 当前四足相对基座速度 | 12 |
| 原有本体/动作历史（54 × 10） | 540 |
| Actor 合计 | 762 |

Critic 额外保留基座相对位置 3 维、基座线速度历史 30 维和 DR 特权信息
120 维，总计 915 维。Actor 不包含 DR 特权信息。
其中新增足端世界坐标外力 12 维、剩余施力时间 1 维、下次触发倒计时 1 维。

本实验关闭参考基座相对姿态表示和投影重力噪声，保留的满级 C4 观测均匀噪声为：
基座角速度 ±0.025 rad/s，关节位置 ±0.005 rad，关节速度 ±0.1 rad/s。
实际幅度继续乘以 C4 等级；关闭噪声不删除对应观测项，不改变观测维度。
基座 x/y 速度推扰改为各 ±0.1 m/s（设置速度，不是叠加），每 5–10 秒触发。
足端外力满级大小 0–20 N，三维随机方向，每次随机选一足，在 foot 刚体质心施力，
持续 0.1 秒；每环境独立每 5–10 秒触发，力大小随 C3 缩放。重置清除该环境外力。
基座速度推扰同属 C3；编码器固定偏置 ±0.01 rad 移至 C4，与逐步采样的观测噪声一起缩放。
通过 `encoder_group=c4`、`external_force_group=c3` 配置，仅改变本实验的分组。
不增加重力随机化。上述改动仅在此新实验开启，旧实验不变。
动作延迟已关闭：`actuator.delay_seconds=[0,0]`，所有 C3 等级均立即采用当前目标。
保留 Critic 的延迟字段（恒为 0）以保持观测维度不变；C3 分组及其他 DR 项未删除。

参考输入不含关节速度，但本体实测关节速度及其历史仍保留。偏移量以参考帧为单位，
并非毫秒。未来索引超出运行轨迹时截断到最后一帧，即使 episode 循环也不从头取未来帧。
这不改变 episode 本身的循环逻辑。

足端顺序固定为 FL、FR、RL、RR，每足 xyz，单位 m、m/s。足端均为 URDF 的
foot link 原点。使用训练 URDF 的名义几何进行 FK；速度为基座坐标下位置的导数
`J(q) dq`，不包含基座的平移或旋转速度。不是世界速度简单旋转至基座坐标系。
因此部署不需要世界定位或基座线速度估计。

训练 Actor 从加噪/编码器偏置后的 q、dq 计算；Critic 从干净 q、dq 计算。
部署复用 NumPy 实现；若真机启用关节速度滤波，足端速度也使用同一滤波后的 dq。
足端新项仅输入当前帧，不加入历史。SDK runtime 记录并校验 FK 所用 URDF 的哈希。

新维度与旧检查点不兼容，应从头训练，不能直接恢复旧 Actor/Critic 权重。
轨迹已预处理为 50 Hz，与继承控制周期 20 ms 一致；168 帧，末帧时间 3.34 s，
循环周期 3.36 s。接触标签按训练 URDF 球形碰撞面高度/速度滞回推断，不是真实测量标签。
源文件时长 197/59 s 微调到 3.34 s，基座全程统一抬高 5.1 mm，消除足底穿地。
所有速度由最终轨迹重新微分。168 个起帧均通过当前训练配置的地面/自碰撞预检。
动力学跟踪尚未验证，训练未启动。

首尾并非完全闭合：最大关节角差 0.05745 rad，最大足端位置差 0.01741 m。
本次没有自动添加动作过渡段，也不声称循环边界光滑。

复现预处理（输出目录必须不存在）：

```bash
PYTHONPATH=src /home/donquiheto/miniconda3/envs/m2kdr/bin/python -m sim2real.cli.prepare_motion \
  /home/donquiheto/Downloads/开合0915.npz --output /tmp/kaihe0915-prepared \
  --asset assets/robots/go2/isaaclab/asset_manifest.json \
  --adapter gmr --quaternion-order wxyz --fps 50 --time-grid retime \
  --motion-id kaihe0915 --loop repeat --contacts infer --contact-geometry collision_spheres \
  --base-height-offset 0.0051 \
  --joint-names FL_hip_joint,FL_thigh_joint,FL_calf_joint,FR_hip_joint,FR_thigh_joint,FR_calf_joint,RL_hip_joint,RL_thigh_joint,RL_calf_joint,RR_hip_joint,RR_thigh_joint,RR_calf_joint
```
