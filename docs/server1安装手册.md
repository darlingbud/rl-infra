# server1 Sim2Real 安装手册

本文档记录 `server1` 上 `sim2real/refactor` 项目的实际安装过程。当前项目信息以 `refactor/` 为准；本文只收录已经在目标服务器执行并验证通过的命令，后续环境安装按阶段追加。

## 1. 服务器基线

验证日期：2026-09-10

| 项目 | 实际值 |
|---|---|
| SSH 别名 | `server1` |
| 用户 | `xiaoyang` |
| 系统 | Ubuntu 22.04, x86_64 |
| Shell | Bash |
| 仓库目录 | `/home/xiaoyang/work/sim2real` |
| 当前项目目录 | `/home/xiaoyang/work/sim2real/refactor` |
| GPU | NVIDIA RTX PRO 5000 Blackwell, 48935 MiB |
| NVIDIA 驱动 | 580.126.20 |

连接和进入项目：

```bash
ssh server1
cd ~/work/sim2real/refactor
```

## 2. 安装 Miniconda

### 2.1 安装结果

| 项目 | 实际值 |
|---|---|
| 安装目录 | `/home/xiaoyang/miniconda3` |
| Conda | 26.7.1 |
| Base Python | 3.14.7 |
| 自动激活 base | 关闭 |

Base Python 只属于 Conda 自身。后续为 Isaac Sim / Isaac Lab 创建独立的 Python 3.11 环境，不直接在 base 中安装项目依赖。

### 2.2 已验证的安装命令

在 `server1` 上执行：

```bash
installer=/tmp/Miniconda3-latest-Linux-x86_64.sh
index=/tmp/miniconda-index.html

curl -fL --retry 3 --connect-timeout 15 \
  https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
  -o "$installer"

curl -fL --retry 3 --connect-timeout 15 \
  https://repo.anaconda.com/miniconda/ \
  -o "$index"

sha256sum "$installer"
grep -A4 -B1 -F 'Miniconda3-latest-Linux-x86_64.sh' "$index"
```

本次官方索引公布的 SHA-256 与本地计算结果均为：

```text
e8b25b92b262499141c5bd57a98d3c008024185fa951494b9cd9b6d94e72338b
```

确认两者一致后安装：

```bash
expected=e8b25b92b262499141c5bd57a98d3c008024185fa951494b9cd9b6d94e72338b
actual=$(sha256sum "$installer" | awk '{print $1}')
test "$actual" = "$expected"

bash "$installer" -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
"$HOME/miniconda3/bin/conda" config --set auto_activate_base false

rm -f "$installer" "$index"
```

`latest` 指向的版本会变化。以后重新安装时必须再次从官方索引读取并核对当时公布的哈希，不能沿用本文记录的旧哈希。

### 2.3 已验证的检查命令

直接检查安装：

```bash
~/miniconda3/bin/conda --version
~/miniconda3/bin/python --version
```

本次输出：

```text
conda 26.7.1
Python 3.14.7
```

重新登录服务器，或执行 `source ~/.bashrc`，再检查 Shell 初始化：

```bash
conda --version
conda info --base
conda config --show auto_activate_base
```

本次输出：

```text
conda 26.7.1
/home/xiaoyang/miniconda3
auto_activate: False
```

至此 Miniconda 阶段完成。

## 3. 固定版本组合

当前 `refactor/sim2real-v2` 分支采用以下版本：

| 组件 | 固定版本 |
|---|---|
| Python | 3.11 |
| Isaac Sim | 5.1.0 |
| Isaac Lab | 2.3.0，Git tag `v2.3.0` |
| PyTorch | 2.7.0，CUDA 12.8 wheel |
| torchvision | 0.22.0，CUDA 12.8 wheel |

版本依据：

- 当前项目的 `refactor/pyproject.toml` 要求 Python >=3.10、Torch >=2.6。
- Isaac Lab v2.3.0 官方发布说明明确该版本基于 Isaac Sim 5.1。
- Isaac Lab v2.3.0 官方 pip 安装页要求 Isaac Sim 5.x 使用 Python 3.11，并给出上述 Isaac Sim、PyTorch 和 torchvision 固定版本。
- 上述官方组合满足当前项目约束。

官方参考：

- <https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0>
- <https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html>

## 4. 创建 Isaac Lab Conda 环境

### 4.1 已验证的创建命令

显式使用 conda-forge，并通过 `--override-channels` 避免访问需要单独接受服务条款的默认频道：

```bash
~/miniconda3/bin/conda create -y -n env_isaaclab \
  --override-channels -c conda-forge \
  python=3.11
```

### 4.2 已验证的检查命令

```bash
~/miniconda3/bin/conda run -n env_isaaclab python --version
~/miniconda3/bin/conda run -n env_isaaclab python -m pip --version
~/miniconda3/bin/conda env list
```

本次输出：

```text
Python 3.11.16
pip 26.2.1 from /home/xiaoyang/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/pip (python 3.11)
env_isaaclab /home/xiaoyang/miniconda3/envs/env_isaaclab
```

交互登录后激活：

```bash
conda activate env_isaaclab
```

至此项目 Conda 环境创建完成。

## 5. 安装 PyTorch CUDA 12.8

激活环境后，执行 Isaac Lab v2.3.0 官方指定的 wheel 安装命令：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
python -m pip install -U torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

已验证：

```bash
python - <<'PY'
import torch, torchvision
print(torch.__version__)
print(torchvision.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
PY
```

本次输出摘要：

```text
2.7.0+cu128
0.22.0+cu128
12.8
True
NVIDIA RTX PRO 5000 Blackwell
```

## 6. 安装 Isaac Sim 5.1.0

Isaac Sim 包仍从 NVIDIA 官方 PyPI 索引获取；通用 Python 依赖使用清华镜像加速：

```bash
python -m pip install "isaacsim[all,extscache]==5.1.0" \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://pypi.nvidia.com
python -m pip install wheel==0.42.0
python -m pip check
```

已验证输出摘要：

```text
isaacsim=5.1.0.0
wheel=0.42.0
packaging=23.0
No broken requirements found.
```

`wheel==0.42.0` 与 Isaac Sim 固定的 `packaging==23.0` 相容。首次启动仿真器会显示 NVIDIA EULA，必须由用户本人阅读并决定是否接受。本次 EULA 已由用户在交互式 SSH 会话中本人处理，后续无界面启动已验证不再出现该提示。

## 7. 安装 Isaac Lab v2.3.0

### 7.1 获取官方标签源码

由于服务器直连 GitHub 速度过低，本次在本地管理机下载 GitHub 官方 `v2.3.0` 标签归档，校验后传输到服务器：

```bash
mkdir -p ~/.cache/codex-deploy
curl -fL --retry 3 --connect-timeout 20 \
  -o ~/.cache/codex-deploy/IsaacLab-v2.3.0.tar.gz \
  https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/refs/tags/v2.3.0
sha256sum ~/.cache/codex-deploy/IsaacLab-v2.3.0.tar.gz
scp ~/.cache/codex-deploy/IsaacLab-v2.3.0.tar.gz \
  server1:/home/xiaoyang/work/IsaacLab-v2.3.0.tar.gz
```

本次归档 SHA-256：

```text
bc989537d90452108bfc12423856cebfa98e3a494b892c4d9081a994cc3b063a
```

在 `server1` 上校验、解压并检查版本：

```bash
cd ~/work
echo 'bc989537d90452108bfc12423856cebfa98e3a494b892c4d9081a994cc3b063a  IsaacLab-v2.3.0.tar.gz' \
  | sha256sum -c -
tar -xzf IsaacLab-v2.3.0.tar.gz
mv IsaacLab-2.3.0 IsaacLab
rm -f IsaacLab-v2.3.0.tar.gz
cat IsaacLab/VERSION
```

验证输出为 `2.3.0`。

### 7.2 安装扩展和兼容依赖

当前日期的最新间接依赖与 Isaac Sim 5.1.0 的严格固定项有冲突。以下版本组合已在本服务器实际安装并通过 `pip check`：

```bash
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install setuptools==80.9.0
python -m pip install --no-build-isolation flatdict==4.0.1
python -m pip install \
  ipython==8.37.0 psutil==5.9.8 \
  transformers==4.57.1 onnx==1.18.0 \
  click==8.1.7 typing_extensions==4.12.2

cd ~/work/IsaacLab
python -m pip install \
  -e source/isaaclab \
  -e source/isaaclab_rl \
  -e source/isaaclab_tasks \
  -e source/isaaclab_assets \
  -e source/isaaclab_mimic
python -m pip check
```

本次输出摘要：

```text
IsaacLab VERSION=2.3.0
isaaclab=0.47.2
isaaclab_rl=0.4.4
isaaclab_tasks=0.11.6
isaaclab_assets=0.2.3
isaaclab_mimic=1.0.15
No broken requirements found.
```

## 8. 安装 sim2real/refactor

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
cd ~/work/sim2real/refactor
python -m pip install -e '.[train,mujoco]'
python -m pip check
```

已验证：

```text
sim2real=0.1.0
module=/home/xiaoyang/work/sim2real/refactor/src/sim2real/__init__.py
mujoco=3.13.0
No broken requirements found.
```

## 9. 项目 CPU 测试和训练预检

```bash
cd ~/work/sim2real/refactor
PYTHONPATH=src python -B -m unittest discover -s tests/config -v
PYTHONPATH=src python -B -m unittest discover -s tests/motions -v
PYTHONPATH=src python -B -m unittest discover -s tests/learning -v
```

本次验证结果：

```text
tests/config:   Ran 22 tests - OK
tests/motions:  Ran 50 tests - OK
tests/learning: Ran 91 tests - OK
```

用仓库内实际资产和轨迹执行不启动仿真器的预检：

```bash
sim2real-train --preflight \
  experiment=jumping_jack_boss \
  train.num_envs=16
```

输出摘要：

```text
status=preflight_passed
simulation_verified=false
RSL fork=rsl_rl_ad_v1, version=3.0.1+ad.v1
asset/reference FK check=passed
reset reference check=passed, frames=91
```

## 10. Isaac Sim 动态库路径和启动验证

Ubuntu 22.04 的系统 `libstdc++` 不含 Conda 环境 ICU 需要的 `CXXABI_1.3.15`。已在该 Conda 环境固化两个钩子：

- `~/miniconda3/envs/env_isaaclab/etc/conda/activate.d/sim2real-isaacsim.sh`
- `~/miniconda3/envs/env_isaaclab/etc/conda/deactivate.d/sim2real-isaacsim.sh`

激活钩子保存原路径，并把 `$CONDA_PREFIX/lib` 放在动态库搜索路径最前：

```bash
export _SIM2REAL_PREV_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```

退出钩子恢复激活前的值：

```bash
if [[ -n "${_SIM2REAL_PREV_LD_LIBRARY_PATH+x}" ]]; then
    export LD_LIBRARY_PATH="${_SIM2REAL_PREV_LD_LIBRARY_PATH}"
    unset _SIM2REAL_PREV_LD_LIBRARY_PATH
fi
```

钩子已通过以下激活、退出和无界面启动流程验证：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
python -c 'from isaacsim import SimulationApp; app=SimulationApp({"headless": True}); app.close()'
conda deactivate
```

验证摘要：

```text
GPU=NVIDIA RTX PRO 5000 Blackwell
Simulation App Startup Complete
Simulation App Shutting Down
Kit [Error] count=0
CXXABI error count=0
Conda deactivate restored the previous LD_LIBRARY_PATH
```

## 11. 最小 GPU smoke test

使用已通过预检的真实 `jumping_jack_boss` 资产与轨迹，执行 16 环境、2 迭代训练：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd ~/work/sim2real/refactor
sim2real-train --run-name server1-smoke-v1 \
  experiment=jumping_jack_boss \
  train.num_envs=16 \
  train.iterations=2 \
  train.save_interval=1
```

命令退出码为 0，产物目录为 `runs/jumping_jack_boss/server1-smoke-v1/`。已验证：

```text
training_result.status=completed
training_result.completed_iterations=2
training_result.checkpoint=model_1.pt
model_0.pt=7.9 MiB
model_1.pt=7.9 MiB
TensorBoard event file=20006 bytes
metrics.jsonl contains iteration 0 and iteration 1
RSL fork=rsl_rl_ad_v1, version=3.0.1+ad.v1
```

两轮 smoke test 只验证环境、GPU 物理、PPO 更新、日志和 checkpoint 链路能完整运行，不代表策略已收敛。
