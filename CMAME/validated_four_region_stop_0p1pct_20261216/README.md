# 三种四区域反演的 0.1% 相对降幅停止条件

对于通过 Armijo 和波形验收的更新，从初始模型到第一次接受更新起，计算 (J_previous − J_accepted) / J_previous。严格小于 0.001 时停止，等于 0.001 时继续。上一步目标使用实际值，无分母下限。当前算例接受的更新必须严格下降，因此比较时上一步目标为正。各次判断写入 stopping_XX.json。7.5 m/s 用于事后参数精度评分。三个入口均保留 20 步预算和原 Armijo 回溯设置。

在本目录运行以下命令，为各组使用独立的新输出目录。首次运行会自动编译 FEM。umi 可沿用原 Python 环境 `export PYTHONPATH=/home/wanwb/zzt/fwi_cim_python_deps_20261205`。GPU 组需要 CUDA PyTorch。
```bash
python3 run_fwi.py bfgs bfgs-run
python3 run_fwi.py cim-cpu cpu-run
python3 run_fwi.py cim-gpu gpu-run
```

本地和 umi 的阈值与小目标值测试通过。umi 重新编译的 FEM SHA256 为 11730f7e84f3ebb4b9a05634755d3c679ccd284f8cfc9d6a7b43e541b4193252，与历史算例相同。CPU 和 A100 各通过四项 QUBO 测试。远端用历史波形和梯度回放三个实际控制器，全部走到 20 步预算。最小相邻目标降幅为 BFGS 15.5749%、CPU CIM 42.6968%、GPU CIM 60.6047%。回放未重新传播或测量墙钟时间。结果见 replay_summary.json。

判据来源为 [Kan 等（2025），第 3.1 节](https://doi.org/10.1029/2025JB031254)。本次只移植相邻目标降幅判据，本算例继续使用原归一化波形失配。
