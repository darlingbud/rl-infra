# 公开 G1 LAFAN1 数据与真实片段短闭环：2026-10-30 补充

数据不需要用户另行提供。来源文档已指定公开的
[lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)，
本轮已自行下载并验证固定修订 `ce1572906efe6157840e8474d5a0d7aa87481e74`。

## 下载与格式

- 原始数据：`imports/supermimic-lafan1/source/g1/`，40 个 30 Hz G1 CSV，约 87 MiB。
- 按源 converter 的线性 XYZ/关节插值与四元数 SLERP，转换为 50 Hz，保持完整片段。
- 转换结果：`imports/supermimic-lafan1/hdf5/manifest.json` 与 `motions.h5`。
- 共 441,140 帧，2.45056 小时；每片段计划转移数为 5,108–13,655。
- `dataset_provenance.json` 保存数据仓库修订、40 个文件哈希、converter 哈希与许可出处。
- 原始 README / LICENSE 保留在本地 imports；动作数据许可与代码许可分开记录，不重新分发数据。
- 这是来源基线的训练数据集，不是未见动作测试集。

生产转换入口（输出目录必须为空）：

```bash
.venv-tracking/bin/python -m rl_infra.environment.motion.prepare_reference_lafan1 \
  --source imports/supermimic-lafan1/source/g1 \
  --output imports/supermimic-lafan1/hdf5-new
```

## 独立数值验收

40 个实际 CSV 的转换数组与原 HoloMotion converter **逐值相等**。
完整 HDF5 由本项目 reader 与原 MotionLib / Hdf5RootDofDataset 独立读取后比较。

| 比较量 | 最大绝对误差 |
| --- | ---: |
| 关节位置 / 速度 | 0 / 0 |
| Root 位置 | 9.54e-7 m |
| Root 旋转矩阵 | 8.34e-7 |
| Root 线 / 角速度 | 4.77e-5 / 2.60e-5 |
| FK 刚体位置 / 旋转 | 1.91e-6 / 8.34e-7 |
| FK 刚体线 / 角速度 | 5.32e-5 / 2.63e-5 |

小误差来自归一化和差分的 FP32 算术顺序；测试保留实测误差，不宣称读取路径逐位一致。
机器人模型仍使用来源 G1 URDF 加显式指定的源仓库 holoretarget 网格，差异见此前报告。

证据：`runs/tracking-lafan1-20261030/real_data_golden.json`、`golden.log`、`golden.xml`。

## 实际 GPU 短闭环

两算法选择全部 40 个真实片段作为 motion library，环境数 2、网络宽度 16、FP32 eager。
仅执行有界集成验证，没有启动收敛训练。

| 算法 | 向量步 / 真实转移 | WM 优化器步 | 策略优化器步 | 独立评测 |
| --- | ---: | ---: | ---: | --- |
| SuperMimic | 12 / 24 | 4 | 4 | 40 个片段，全部提前硬终止 |
| PPO | 16 / 32 | 0 | 8 | 40 个片段，全部提前硬终止 |

两运行的状态/容量检查、checkpoint 保存与推理导出通过；无物理容量溢出。
独立评测按每片段完整计划转移数计分，不能把提前失败看作完成全长跟踪。
平均归一化得分约为 SuperMimic 0.001854 / PPO 0.001852；这不是有效性能比较。
每算法仅数次更新，不能证明收敛或动作跟踪能力。

产物：

- `runs/tracking-lafan1-20261030/supermimic-real/`
- `runs/tracking-lafan1-20261030/ppo-real/`
- 各目录有实际 checkpoint、TensorBoard、逐次指标、评测、源码/输入哈希及 TorchScript。
- `validation_summary.json` 汇总结果；已重新核对两组源码、输入与 checkpoint 哈希。

## 测试命令与结果

```bash
# 来源 converter / reader 的全数据 golden，不要求 GPU
TRACKING_REAL_LAFAN1=1 \
HOLOMOTION_SOURCE=/home/donquiheto/Zotero/supermimic/HoloMotion \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-tracking/bin/python -m pytest tests/tracking/test_real_lafan1.py \
  -k original_reader -q -p no:cacheprovider

# 已执行的 GPU 命令；再次运行须选择新的 TRACKING_REAL_OUTPUT
TRACKING_REAL_LAFAN1=1 TRACKING_REAL_OUTPUT=runs/tracking-lafan1-new \
HOLOMOTION_SOURCE=/home/donquiheto/Zotero/supermimic/HoloMotion \
WARP_CACHE_PATH="$PWD/runs/tracking-validation-20261030/warp-cache" \
TORCHINDUCTOR_CACHE_DIR="$PWD/runs/tracking-validation-20261030/torch-cache" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-tracking/bin/python -m pytest tests/tracking/test_real_lafan1.py \
  -k bounded_gpu -q -p no:cacheprovider
```

- 实际全数据 golden：1 passed，14.91 s。
- 实际 GPU 短训练/评测：2 passed，12.25 s。
- 新 converter 单元测试：5 passed。
- 含新测试的 CPU / 来源 / 旧核心回归：213 passed，20 skipped，23.81 s。
  20 项 skip 为 17 项另行验收过的合成 GPU 测试及本轮另行执行的 3 项真实数据测试。

日志与 JUnit 均在 `runs/tracking-lafan1-20261030/`。

## 剩余范围

“没有轨迹数据”不再是阻碍。整体任务仍未完成：PhysX 兼容环境与后端、Go2、平台 adapter、
默认大规模配置和训练质量等仍需后续实施/验收；此前 CLI gate 保留。
未启动长训练、未操作实机、未修改现有环境、未提交或同步服务器。
