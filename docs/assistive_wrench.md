# 基座辅助 wrench

来源：[ZEST 补充材料 S6](https://arxiv.org/html/2602.00401v1#A6)。
配置 `configs/learning/wrench/default.yaml`，顶层 `assistive_wrench`。
默认 `enabled: false`；不开启时不创建控制器、不计算辅助加速度/惯量/合力。
这不是DR，独立于DR开关与DR升级课程；不改策略动作或电机PD。

## 难度与时序

必须使用adaptive RSI。reset先选起始帧，再查其bin的失败EMA：
`beta=clip(1-(1-f_bin)/eta,0,beta_max)`，默认eta=0.8，beta_max=0.6。
beta在整个episode固定，即使其他环境更新同一个bin也不变化。
每个50Hz控制步重算名义wrench并乘beta，5个物理子步沿用该值。
reset清除该环境残余力/力矩，再为新episode确定beta。

RSI的initial_failure仍默认为0，因此初始beta为0；统计困难程度上升后辅助才可能增加。
不自动设置初始最大辅助，不强制单调退火；退化后后续episode可重新获得辅助。

启用参数：`assistive_wrench.enabled=true`。若要主动修改初始难度，可另外指定
`rsi.initial_failure=1.0`（对应beta=0.6），此操作不是默认行为。

## 公式及坐标

所有速度、加速度、力和力矩在世界系表达。R是当前基座link到世界的旋转。
`e_R=Log(R_ref R^T)`，采用四元数最短路径rotation-log，非欧拉角相减。
`I_W=R I_B R^T`。

```
F = M * (a_ref + kp_linear*(p_ref-p) + kd_linear*(v_ref-v) - g)
T = I_W*(alpha_ref + kp_angular*e_R + kd_angular*(omega_ref-omega))
    + omega × (I_W*omega) - r_base_com × (M*g)
F_applied = beta * F
T_link = beta * T
```

默认平移增益0/10，旋转增益200/10。
- M：PhysX加载后、首次DR前的所有刚体名义质量之和。
- I_B：名义基座刚体关于自身COM的惯量，PhysX返回的link/actor轴表达；不把整机质量误当基座质量，也不自行替换为整机等效惯量。
- r_base_com：按各link当前位姿、名义COM偏移和名义质量计算整机COM相对base link原点的位置。
  名义质量和惯量不随DR重抽，保持固定；COM方向随当前构型变化。
- a_ref与alpha_ref：初始化时对世界系参考线/角速度作中心差分缓存。
  循环轨迹首尾循环差分，非循环端点单边差分，单帧为零。
  与动作/奖励使用同一t+dt参考采样时间；不改动源轨迹资产。

力矩先以base link原点为基准计算。PhysX默认在基座刚体COM施力，故使用实际COM偏移转换：
`T_COM = T_link - (p_bodyCOM-p_baseLink) × F_applied`。
实际COM包括DR偏移；此处不能误用整机COM偏移。
通过世界系外部wrench接口施加在base刚体，不写电机关节力矩。

## 外力、观测、日志和验证

辅助与足端DR外力由同一次接口调用写入，防止零辅助误关闭其他外力。
现有DR基座速度冲击不变。没有引入额外力/力矩裁剪或隐藏滤波。

已支持可选Critic项（Actor禁止使用），默认不改变现有维度：
- `assistive_force`：3维，乘beta后的世界系辅助力，N。
- `assistive_torque`：3维，乘beta后的世界系辅助力矩，关于base link原点，N·m。
- `assistive_wrench_scale`：1维，当前episode的beta。

启用辅助训练时建议将这三项加入所用observation配置的critic_terms。
若观测选择了这些项但辅助关闭，返回真实零辅助值；不是DR外力或接触反力。
Isaac播放/采集强制关闭辅助，SDK/真机不实现该训练辅助。开启辅助的配置会纳入完整恢复契约hash。

日志开启时输出`Assistance/beta`、`Assistance/force_norm_n`和`Assistance/torque_norm_nm`；
诊断关闭时不计算这些日志归约。辅助数学计算不依赖日志开关。

测试：`tests/learning/test_assistive_wrench.py`；本机短测脚本
`PYTHONPATH=src python tests/learning/audit_assistive_wrench.py`，16环境、32控制步，不训练PPO。
结果保存到`outputs/acceptance/assistive_wrench/result.json`。
2026-09-20实测通过，质量16.087 kg；验证有限输出、非零辅助和足端DR合并写入。
该短测不证明策略收敛或实机可部署；未更改服务器任务。
