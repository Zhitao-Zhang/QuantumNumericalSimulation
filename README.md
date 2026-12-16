# GPU CIM 四区域全波形反演

本分支复现 umi 上的 50 Hz、单炮、三检双分量合成反演。GPU CIM/AHC 解四个区域速度增量的 12 自旋子问题，CUDA FEM 计算正演、切线、离散伴随和非线性候选波形。初始四区均为 3000 m/s，最多更新 20 步。程序在新的输出目录重新计算全部波形，完成后逐步统计首次达到四区最大误差 7.5 m/s 的时间。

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

构建时只对生成的驱动副本应用 `fem_cuda/driver.patch`。原始 CPU 源码和冻结输入保持不变。运行目录内的 `c2_small_driver.cpu` 可用于对照，单独运行 `reproduce.py` 仍默认构建 CPU FEM。

## 本次验收记录

[CUDA_FEM_CHECKS.json](CMAME/validated_four_region_20261204/CUDA_FEM_CHECKS.json) 记录共享 RTX PRO 5000 上的正式网格对照和一次无缓存更新。两次构建分别记录二进制哈希。此次验收覆盖初始模型与首轮更新，尚未复验 A100 的多轮轨迹。

## 查看结果

运行进度见 `gpu-run/cim_recovery/progress.json`，每步核验见 `audit_XX.json`。终态见 `gpu-run/gpu_score.json` 的 `first_gate`、`gpu_elapsed_s` 和 `gpu_outcome`。计时从编译和设备检查完成后开始。逐区精度用于事后评分。提前按数值收敛停止与达到 20 步预算分别记录。每次 FEM 调用在 `metrics.json` 记录 `fem_backend`，CIM 设备记录在各步 `cim_encoding.cim_device`，二进制哈希和显卡信息见 `gpu_environment.json`。原恢复控制器汇总的 optimizer 字段固定写作 CPU，属旧标签。

原 A100 轨迹第 5 步首次达标，最大误差约 4.15 m/s。构建、库和 GPU 的差异可能改变选步与时间。运行入口核对冻结输入哈希并记录本次 FEM 二进制是否与 umi 原版相同。求解器源自 cim-simulator 的 b1024ac，源码、算例、观测和原停止协议均在仓库内。
