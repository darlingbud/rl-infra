# 机器人模型资产

本目录保存真实模型和网格文件，不使用指向旧项目的符号链接。

```text
robots/
├── go2/
│   ├── isaaclab/          # URDF、meshes、LICENSE、source.json
│   └── mujoco/            # MJCF、网格、许可证、source.json
└── g1/
    └── isaaclab/
        └── upstream/unitree_ros/
            ├── LICENSE
            ├── source.json
            └── g1_description/  # 官方 URDF 变体及其网格，保留原布局
```

Go2 Isaac Lab 入口：`go2/isaaclab/urdf/go2_description.urdf`，沿用已固定的训练模型快照。
Go2 MuJoCo 入口：`go2/mujoco/model/scene.xml`，保持 MJCF include 与网格相对路径。
Go2 原 manifest 已简化为仅记录身份与来源的 `source.json`；不维护重复的关节、限位或文件哈希清单。保留许可证，不修改模型字节。`source.json` 不参与运行时加载。G1 的上游来源记录原样保留。

G1 来自已下载的官方 unitreerobotics/unitree_ros 快照，提交
`5994d4faef0a9cadd3287f8de0199a67eeb2a259`，来源与文件校验记录见 `source.json`。
保留全部已下载变体，尚未选定训练变体。Isaac Lab 使用 URDF 导入路线；这里没有预转换 USD，也未完成仿真实例化验收。上游附带的 MJCF 原样保留，不代表本项目已支持 G1 MuJoCo。

深蹲与芭蕾步轨迹已迁入本项目 `assets/motions/go2/`。
