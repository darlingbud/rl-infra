# G1 官方原始模型

当前只完成官方模型下载、版本固定和 URDF 结构/网格依赖检查，**尚未实现 G1 训练环境**。
没有改动 Go2 资产、训练配置或正在运行的 Go2 任务。

```text
g1/
├── README.md
└── upstream/unitree_ros/
    ├── LICENSE
    ├── source.json              # 提交、文件 SHA256、URDF 变体和结构检查结果
    └── g1_description/          # 官方原样 URDF、MJCF、网格和硬件版本说明
```

来源：https://github.com/unitreerobotics/unitree_ros ，提交
`5994d4faef0a9cadd3287f8de0199a67eeb2a259`，仅检出 `robots/g1_description`。
保留上游相对目录和文件内容；此处没有嵌套 Git 仓库。
原始 Git 克隆在忽略目录 `outputs/sources/unitree_ros-20261022/`。

官方 Unitree RL Lab 的 URDF 路线要求 Isaac Sim >= 5.0；本机检测为 5.1.0.0，
Isaac Lab 0.47.2。此检查仅读取安装版本，不代表已经完成 Isaac 导入或物理验证。
参考：https://github.com/unitreerobotics/unitree_rl_lab#installation

上游提供 23/29 自由度、锁腰、带手及多个 `mode_machine` 变体，还包含 G1+ 模型。
具体状态及硬件差异以 `upstream/unitree_ros/g1_description/README.md` 为准。
尚未选定训练变体；不要只按文件名“29dof”猜测实际关节数或电机参数，
应结合实际硬件 mode_machine、是否锁腰、手/颈配置确认。
下一阶段才建立本仓库训练资产契约和机器人配置，并验证双足接触、初始化、观测、动作及奖励。
