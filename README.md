# RL Infra

## 当前重构状态

训练优先，唯一实验入口为 `configs/experiment/default.yaml`，参考轨迹固定 50 Hz。
已通过当前训练/配置回归、本地 GPU 短训练及课程升级/恢复测试，但尚未完成整体验收。
已恢复 Unitree 的固定关节合并方式，加载质量回归 16.087 kg，四足保留；视觉引用警告和完整物理/播放验收仍需继续检查。
SDK、实机及完整跨后端采集验证暂缓。下方脚本表是功能目录，不代表每条链路已通过新契约验收。

当前说明：[训练入口](docs/最小训练链路.md)、[配置](configs/README.md)、
[奖励与分数](docs/当前奖励配置与分数解释.md)、[终止条件](docs/终止条件.md)、[RSI](docs/adaptive_rsi.md)、[日志](docs/训练日志.md)、
[部署包最小要求](docs/部署包最小要求与建议.md)、[实施记录与待办](docs/refactor_execution_status.md)。历史方案见 `backups/deprecated/`；
尚未迁移的历史专题文档不作为当前训练参数来源，以实际配置和上述当前说明为准。

## 项目目录



### 代码、配置与资产

| 目录 | 说明 |
| --- | --- |
| `src/` | 核心 Python 源码，包名为 `sim2real`。包含训练、观测、动作、奖励、终止条件、域随机化、课程、仿真后端、模型导出与部署等实现。 |
| `configs/` | Hydra 配置。组织实验、机器人、轨迹、奖励、任务终止条件、课程、网络和训练参数等；具体实验入口位于 `configs/experiment/`。 |
| `scripts/` | 命令行辅助脚本。提供模型下载与导出、参考轨迹播放、策略播放、SDK 仿真验证、真机测试和日志查看等入口。 |
| `assets/` | 静态资产。`assets/motions/` 管理参考轨迹，`assets/robots/` 单独管理机器人模型。 |
| `third_party/` | 项目维护的第三方依赖，例如修改过的 `rsl_rl`。 |
| `tests/` | 自动化测试，覆盖配置、轨迹、学习算法、奖励、接口和模型导出等逻辑。 |
| `docs/` | 设计与使用文档，包括轨迹格式、观测接口、奖励适配和训练验证说明。 |
| `tools/` | 独立辅助工具，按 `reward_visualizer/`、`plotjuggler/`、`diagnostics/`、`server_management/` 分类，详见 [工具说明](tools/README.md)。 |

### 模型、日志与运行产物

Go2 模型按用途存放在 `assets/robots/go2/` 下：

- `mujoco/`：原始 MuJoCo MJCF 模型。
- `mujoco_grounded/`：地面适配的 MuJoCo 模型。
- `isaaclab/`：Isaac Lab 使用的 URDF 资产。
- `mujoco_training/`：由训练 URDF 转换的同源 MuJoCo 模型，用于动力学对齐验证。

模型哈希保留在各自的 `asset_manifest.json` 中，不作为目录名。
当前加载器不再映射历史目录别名；旧导出保留原样，不自动迁移为新契约。

| 目录 | 说明 |
| --- | --- |
| `runs/` | 本机训练运行目录，保存配置快照、日志和检查点。远程训练产物仍在对应服务器上。 |
| `imports/` | 下载或导入的资产与模型。`server1/`~`server3/` 按实验、任务和检查点保存服务器模型及导出文件。 |
| `outputs/` | 工具及验证产生的数据。`isaaclab/` 保存 Isaac Lab 策略播放结果、配置与缓存，和 `sdk/`、`real/` 平级；其他子目录保存诊断、可视化等产物。 |
| `releases/` | 发布或交付用的产物目录，与训练过程文件分开管理。 |
| `backups/` | 备份数据，例如从服务器下载的训练日志备份。 |
| `build/` | Python 打包生成的构建产物，不作为主要源码维护。 |

### 根目录文件与隐藏目录

| 名称 | 说明 |
| --- | --- |
| `README.md` | 项目说明入口，即本文档。 |
| `pyproject.toml` | Python 包元数据、依赖和工具配置。 |
| `.gitignore` | Git 忽略规则，用于区分需要版本管理的文件与本地产物。 |
| `.git/` | Git 仓库元数据。 |
| `.pytest_cache/` | pytest 测试缓存，不是项目源码。 |

日常工作主要使用：`configs/` 修改实验参数，`src/` 修改实现，`scripts/` 执行任务，`assets/` 管理轨迹和机器人模型。

## SH 脚本说明

以下脚本位于 `scripts/`，建议在项目根目录执行。该目录只维护 `.sh` 入口；
正式命令的 Python 实现位于 `src/sim2real/cli/`，独立辅助工具位于 `tools/`。

### 模型下载与导出

| 脚本 | 功能 |
| --- | --- |
| `download.sh` | 从指定服务器下载实验检查点及配置到本地 `imports/server<编号>/`。支持 1、2、9、15 号服务器；只下载，不自动导出。 |
| `export.sh` | 将本地训练检查点导出为 TorchScript 策略包，包含观测归一化、配置与接口信息，供后续验证使用。 |

### 轨迹播放与策略验证

| 脚本 | 功能 |
| --- | --- |
| `play_motion.sh` | 按轨迹名称，用 MuJoCo 播放参考轨迹；不需要训练模型，支持暂停、调速和循环播放。 |
| `play.sh` | 用 Isaac Lab 闭环执行导出的策略；默认打开可视化窗口，结果保存在 `outputs/isaaclab/`。 |
| ~~`sim2sim.sh`~~ | **已归档，不可用**（2026-09-23）：MuJoCo 直连验证的物理栈与训练/实机链路不等价，不能用于判断策略能否上真机。脚本在 `backups/deprecated/scripts/sim2sim.sh`，默认拒绝运行。详见 `backups/deprecated/README.md`；用 `onnxplay.sh`（SDK 仿真）或 `onnxreal.sh`（真机）代替。 |
| `onnxplay.sh` | 使用 ONNX 策略，经 Unitree SDK 连接本地 MuJoCo 仿真；记录保存在 `outputs/sdk/`，不连接真机。 |
| `onnxreal.sh` | 使用 ONNX 策略经 Unitree SDK 进行真机验证；记录保存在 `outputs/real/`，执行运动需要显式授权和交互确认。 |

### 专门数据采集

| 脚本 | 功能 |
| --- | --- |
| `collect_isaaclab.sh` | 在 Isaac Lab 中执行策略并采集统一格式数据。 |
| `collect_sdk.sh` | 在本地 SDK＋MuJoCo 验证中采集统一格式数据，不连接真机。 |
| `collect_real.sh` | 采集真机执行数据；默认不执行真实运动，需提供执行参数、网卡并交互确认。 |

采集脚本可指定输出目录；默认会创建 `outputs/collection/`。
删除历史采集目录不会禁用采集功能，后续执行时仍会重新创建。

### 日志与可视化工具

| 脚本 | 功能 |
| --- | --- |
| `tensorboard.sh` | 按服务器编号启动或复用远端 TensorBoard，并建立到本机的 SSH 端口映射。 |
| `plotjuggler_onnx.sh` | 打开真机 CSV；可同时指定 SDK CSV，生成便于对比的 PlotJuggler 数据与布局。 |
| `plotjuggler_compare.sh` | 使用已有 PlotJuggler 布局打开多来源数据对比；默认依赖历史布局文件，可传入其他布局路径。 |
| `reward_visualize.sh` | 启动奖励可视化网页，读取 Hydra 实验配置，交互查看奖励；不修改训练配置。 |

注意区分：`play_motion.sh` 播放参考轨迹，其他策略验证入口执行训练模型。
真机入口不能当作普通仿真脚本执行；运行前须核对模型、网卡、PD 参数与现场安全条件。
