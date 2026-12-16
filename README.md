# GPU CIM 四区域全波形反演

本分支复现 umi 上的 50 Hz、单炮、三检双分量合成反演。GPU CIM/AHC 解四个区域速度增量的 12 自旋子问题，CPU FEM 做正演、伴随和非线性候选检验。初始四区均为 3000 m/s，最多更新 20 步。程序在新的输出目录重新计算全部波形，完成后逐步统计首次达到四区最大误差 7.5 m/s 的时间。

## 0.1% 停止条件版本

三种四区域反演统一采用相邻已接受步的目标函数相对降幅小于 0.1% 时停止。独立可运行副本、固定观测、源码和回放审计见 [CMAME/validated_four_region_stop_0p1pct_20261216](CMAME/validated_four_region_stop_0p1pct_20261216/README.md)。该目录下的 run_fwi.py 会在首次启动时编译 FEM。

## 运行

使用有 NVIDIA GPU 的 Linux 主机，准备 GNU Make、g++、sha256sum、Python 3.11、NumPy 和启用 CUDA 的 PyTorch。原实验环境为 GCC 12.2、NumPy 2.4.6、PyTorch 2.13.0+cu126、Triton 3.7.1 和 NVIDIA A100 40 GB。先在已分配的 GPU 环境中运行：

```bash
cd CMAME/validated_four_region_20261204
python3 run_gpu_fwi.py ./gpu-check --check-only
python3 run_gpu_fwi.py ./gpu-run
```

在 umi 上可沿用原实验 Python 环境，先执行 `export PYTHONPATH=/home/wanwb/zzt/fwi_cim_python_deps_20261205`。其他机器使用本机的 CUDA PyTorch 环境。两次命令分别使用未存在的目录。第一条编译 FEM 并执行 4 项 QUBO/CUDA 检查。第二条独立构建并启动完整无缓存 FWI。入口设置 CPU 数学库单线程并显式请求 CUDA，默认使用第一个可见设备。首次种子 20261204，随后逐步递增，AHC 为 500 时间步、批量 32。

## 查看结果

运行进度见 `gpu-run/cim_recovery/progress.json`，每步核验见 `audit_XX.json`。终态见 `gpu-run/gpu_score.json` 的 `first_gate`、`gpu_elapsed_s` 和 `gpu_outcome`。计时从编译和设备检查完成后开始。逐区精度用于事后评分。提前按数值收敛停止与达到 20 步预算分别记录。GPU 身份可在各步 `cim_encoding.cim_device` 和 `gpu_environment.json` 查证。原恢复控制器汇总的 optimizer 字段固定写作 CPU，属旧标签。

原 A100 轨迹第 5 步首次达标，最大误差约 4.15 m/s。构建、库和 GPU 的差异可能改变选步与时间。运行入口核对冻结输入哈希并记录本次 FEM 二进制是否与 umi 原版相同。求解器源自 cim-simulator 的 b1024ac，源码、算例、观测和原停止协议均在仓库内。
