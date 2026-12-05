# 四区域 FWI 的 CIM 精度验证版本

本目录保存固定 50 Hz、正确背景、同网格合成观测下的八步验证结果。CIM/AHC 在 CPU 上计算速度更新。首次满足四区各自 7.5 m/s 误差门槛的是 CIM 第 5 步、BFGS 第 11 步。八步截点用于回放已接受的更新，完整反演的停止条件和端到端计时仍待验证。[同算例报告](同算例验证.md)

从上一级 `cim_outer_optimizer` 目录使用已安装 NumPy 和 PyTorch 的 Python 运行以下命令。回放使用仓库内的合成观测、保存的预测波形和每次模型更新，结果写入新建的临时目录。

```sh
out=$(mktemp -d)
python3 test_cim_qubo.py
python3 run_cim_recovery.py "$out/replay" --max-updates 8 --reuse-step first_cim_step_v4 --reuse-step second_cim_step --reuse-step cim_recovery_20261204/update_03 --reuse-step validation_8_updates_20261205/update_04 --reuse-step validation_8_updates_20261205/update_05 --reuse-step validation_8_updates_20261205/update_06 --reuse-step validation_8_updates_20261205/update_07 --reuse-step validation_8_updates_20261205/update_08
cat "$out/replay/summary.json"
```

八步回放应得到 `accepted_updates=8`、`per_region_7_5_m_s_gate_passed=true`、最大速度误差约 1.95016 m/s。该命令指定了八步预算，回放停止原因为 `update_budget_exhausted`。从零重新计算的入口是算例根目录的 `reproduce.py`。

`comparison.json` 保存 CIM 与 BFGS 逐步模型、波形指标和审计哈希。`seed_tests.json` 保存固定灵敏度下每步 8 个种子的局部 QUBO 检验。第 1–3 步数据随上一个提交发布，本目录补充第 4–8 步。可在本目录用 `sha256sum -c SHA256SUMS` 核验发布文件。
