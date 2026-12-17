# GPU CIM 四区域全波形反演

本分支复现 umi 上的 50 Hz、单炮、三检双分量合成反演。GPU CIM/AHC 解四个区域速度增量的 12 自旋子问题，CUDA FEM 计算正演、切线、离散伴随和非线性候选波形。初始四区均为 3000 m/s，最多更新 20 步。程序在新的输出目录重新计算全部波形，完成后逐步统计首次达到四区最大误差 7.5 m/s 的时间。

## CIM 模拟器与回归测试

[四区域优化器中的 cimsim](CMAME/validated_four_region_20261204/CMAME_four_region_small_convergence_20261202/cim_outer_optimizer/cimsim) 是本分支的模拟器源码。独立入口 `CIM/cimsim` 使用相对符号链接，单独运行时请保留仓库目录结构和符号链接。用 `reproduce.py` 生成的运行目录包含实际源码和 [GPU 算例清单](CMAME/validated_four_region_20261204/gpu_case_manifest.json)，可独立运行。逐步结果中的 `cim_encoding.cim_simulator_commit` 取自该清单。

在仓库根目录执行以下命令。完整 GPU 回归环境为 RTX PRO 5000、PyTorch 2.8.0+cu128、Triton 3.4.0 和 CuPy 13.6.0。部分大规模稀疏投影、CAC 和多流测试有设备与依赖要求，请检查跳过数量。四区域 FWI 使用带外场的 12 自旋 AHC，未使用千自旋专用的稀疏投影或并发求解路径。

```bash
(cd CIM && python3 -m unittest discover -s tests -v)
```

本次集成在上述设备上通过 68 项 CUDA 求解器测试和 3 项打包检查。使用下文优化版的 20 步归档波形、各步扰动、搜索上下界和原种子重新构造 QUBO，逐步重放 CIM。全部位串和速度增量与原记录完全一致，双精度复评能量的相对差异均不超过 1e-12。重放复用了波形。另用打包后的程序无缓存完成首步更新，目标函数为 0.00022413639122975394，模型更新获接受并通过独立审计。下文 20 步端到端计时仅对应原标注的两个版本。

## 运行

使用有 NVIDIA GPU 的 Linux 主机，准备 GNU Make、g++、GNU patch、sha256sum、Python 3、NumPy、启用 CUDA 的 PyTorch，以及包含 nvcc 和 cuBLAS 的 CUDA Toolkit。确保 nvcc 在 PATH 中，构建时用 `-arch=native` 选择当前可见的 GPU。原实验环境为 GCC 12.2、NumPy 2.4.6、PyTorch 2.13.0+cu126、Triton 3.7.1 和 NVIDIA A100 40 GB。先在已分配的 GPU 环境中运行：

```bash
cd CMAME/validated_four_region_20261204
python3 run_gpu_fwi.py ./gpu-check --check-only
python3 run_gpu_fwi.py ./gpu-run
```

在 umi 上可沿用原实验 Python 环境，先执行 `export PYTHONPATH=/home/wanwb/zzt/fwi_cim_python_deps_20261205`。其他机器使用本机的 CUDA PyTorch 环境。两次命令分别使用未存在的目录。第一条运行 4 项 QUBO/CUDA 检查，并在正式网格上执行初始模型的正演和伴随。第二条独立构建并启动完整无缓存 FWI。入口设置 CPU 数学库单线程并显式请求 CUDA，默认使用第一个可见设备。首次种子 20261204，随后逐步递增，AHC 为 500 时间步、批量 32。

## 验证 FEM

`--check-only` 使用归档 CPU 初始模型作为参照。六个速度通道逐一比较，另比较四区梯度向量和目标函数。每项相对 L2 误差须小于 1e-8，初始、正演和伴随的真实相对残差须不超过 1.01e-11。误差写入 `gpu_environment.json` 的 `fem_check`，原始波形和逐单元梯度保存在 `initial/`。正式反演使用同一驱动，独立计算各步波形。

在上述工作目录内运行完整测试。它还会在 37 × 23 网格上用同一编译环境构建 CPU 和 CUDA 驱动，检查切线、三组伴随梯度、方向导数及重复正演。

```bash
python3 CMAME_four_region_small_convergence_20261202/cim_outer_optimizer/test_fem_cuda.py
```

CUDA 以 FP64 执行 Newmark 时间推进、ADE-PML、Jacobi 预条件 BiCGSTAB、接收器采样及伴随梯度的时间累加。每次求解都用实际矩阵重新计算残差。CPU 负责网格和矩阵装配、转置构造、震源序列、初始状态检查、单元与区域汇总、外层控制及文件审计。跨时间步的波场、稀疏矩阵和伴随所需的散度历史保存在显存中。

构建时在生成的副本上应用 `fem_cuda/driver.patch` 和 `fem_cuda/assembly.patch`。原始 CPU 源码和冻结输入保持不变。运行目录内的 `c2_small_driver.cpu` 可用于对照，单独运行 `reproduce.py` 仍默认构建 CPU FEM。

## PRO 5000 端到端复测

[20 步计时与精度记录](CMAME/validated_four_region_20261204/CUDA_FEM_PERFORMANCE.json) 对比 `5cb375c` 和 `b4fdaa2`。CPU 按 P1 节点邻域直接装配，保留显式零和原始单元累加顺序。GPU 共享系数字节相同的矩阵行，并按原列顺序计算双精度乘积。在共享节点的同一张 RTX PRO 5000 上，两版顺序执行，端到端时间从 109 分 40 秒降到 35 分 08 秒，提速 3.12 倍。120 份波形、20 份逐单元梯度和 20 份审计文件在两版之间逐字节一致。两版均在第 5 步首次达标，均在第 20 步用完更新预算。

同卡计时从 `run_cim_recovery.py` 无缓存启动至退出，含初始化、装配、CIM 选步、波场计算、结果写盘和逐步审计，不含编译与运行前检查。两版均从节点本地加载程序，写入同一共享文件系统下的新目录。复测时在每个对应版本的算例目录运行以下命令，分别设置新的绝对路径 `BUILD`、`OUT` 并选定相同的 GPU。

```bash
export CIM_DEVICE=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 reproduce.py "$BUILD" --build-only --cuda-fem
time python3 "$BUILD/CMAME_four_region_small_convergence_20261202/cim_outer_optimizer/run_cim_recovery.py" "$OUT" --max-updates 20
```

各步累计时间取审计文件写入时间与启动时间之差。`ordered_sha256_digest` 按步号递增，逐步拼接按子目录名排序的六个 `prediction/seismograms.csv` 和 `baseline/cell_gradients.csv` 的小写十六进制 SHA256，再对无分隔符的拼接文本计算 SHA256。另一张同型号卡独立执行优化版用时 41 分 28 秒。共享负载和存储延迟会影响计时，每组只测了一次。

## 初版验收记录

[CUDA_FEM_CHECKS.json](CMAME/validated_four_region_20261204/CUDA_FEM_CHECKS.json) 记录共享 RTX PRO 5000 上的正式网格对照和一次无缓存更新。两次构建分别记录二进制哈希。此次验收覆盖初始模型与首轮更新，尚未复验 A100 的多轮轨迹。

## 查看结果

运行进度见 `gpu-run/cim_recovery/progress.json`，每步核验见 `audit_XX.json`。终态见 `gpu-run/gpu_score.json` 的 `first_gate`、`gpu_elapsed_s` 和 `gpu_outcome`。计时从编译和设备检查完成后开始。逐区精度用于事后评分。提前按数值收敛停止与达到 20 步预算分别记录。每次 FEM 调用在 `metrics.json` 记录 `fem_backend`，CIM 设备记录在各步 `cim_encoding.cim_device`，二进制哈希和显卡信息见 `gpu_environment.json`。原恢复控制器汇总的 optimizer 字段固定写作 CPU，属旧标签。

原 A100 轨迹第 5 步首次达标，最大误差约 4.15 m/s。构建、库和 GPU 的差异可能改变选步与时间。运行入口核对冻结输入哈希并记录本次 FEM 二进制是否与 umi 原版相同。求解器源自 cim-simulator 的 b1024ac，源码、算例、观测和原停止协议均在仓库内。
