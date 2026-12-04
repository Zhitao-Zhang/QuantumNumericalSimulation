# 四区域 FWI 的 CIM 外层优化器原型

该目录在独立副本中，将四区域合成反演的外层 BFGS 候选更新替换为 CIM 模拟器产生的二进制增量。弹性波传播、离散伴随和每个时间步求解线性系统的 BiCGSTAB 保持原样。目前已完成两次连续的 CIM 更新，并通过各自的完整 FEM 波形与 Armijo 验收。多步停止条件和 7.5 m/s 逐区参数恢复门尚未通过或尚未完成。

这里的 CIM 是仓库 `CIM/cimsim` 中 AHC 的 PyTorch 数值模拟，实际运行在 CPU 上。它把当前波形残差和四个单参数有限差分灵敏度组成的局部二次目标映射为 QUBO。每个区域用 3 个二进制变量表示一个 8 级、范围为 ±0.025 的速度增量。CIM 选择离散候选后，完整弹性 FEM 正演重新计算目标函数，只有满足速度范围、步长范围和 Armijo 下降条件才接受。

## 实测首步

起点为四块 Vp 均为 3000 m/s。基线归一化波形目标为 6.544808×10⁻⁴。CIM 从局部 QUBO 选出四块 theta 均增加 0.0178571，即每块 Vp 增加约 53.57 m/s。完整正演复算目标为 2.957042×10⁻⁴，Armijo 通过，最大真实线性残差为 9.9973×10⁻¹²。四个单参数正演有限差分得到的目标梯度与基线伴随梯度相对差为 0.2954%，通过本原型设定的 1% 梯度交叉核验。

同一 QUBO 的 4096 个离散组合可直接枚举，精确局部最优对应四个区域都取 +0.025，CIM 找到的 +0.0178571 更新不是离散 QUBO 全局最优。精确非线性 FEM 目标确认该 CIM 更新仍有充分下降。第二步从首步模型继续，theta 增量为 (−0.0035714, +0.0107143, +0.025, +0.025)，目标降至 8.445081×10⁻⁵，Armijo 通过，最大真实线性残差为 9.9953×10⁻¹²。两步累计目标下降 87.1%。原 BFGS 首步目标为 2.526348×10⁻⁴，比 CIM 首步低约 17.05%。四参数规模很小，枚举可作为基线，CIM 此处验证从波形目标构造 QUBO 并通过真实正演验收的接口，当前结果还没有显示 CIM 优于 BFGS。

## 编码变更和保留的失败诊断

第一版使用 36 自旋 one-hot 表示，CIM 返回的 65 个候选均不满足 one-hot 约束。投影得到的候选使完整 FEM 目标从 6.5448×10⁻⁴ 上升到 8.8151×10⁻⁴，因此被拒绝。失败结果保存在 `first_cim_step_v3/summary.json`。

改为 12 自旋直接二进制编码后，候选满足 ±0.025 更新约束并通过精确波形目标和 Armijo。一次早期切线 API 调用返回 `breakdown_tt`，该诊断记录保存在 `first_cim_step_v2/tangent_0.log`。最终原型使用 4 次单参数正演有限差分构造 QUBO，没有修改正演或线性求解核心。

## 文件与复核

- `cim_fwi_step.py` 是单次 CIM 更新入口。
- `audit_real_step.py` 从保存的观测、基线、灵敏度和首步候选波形独立重算目标、Armijo、线性残差、梯度差和 CIM 种子复现。
- `audit_sequential_cim_step.py` 从第二步的保存波形重建被控制器脚本错误中断的汇总，并独立检查 CIM 候选、目标和 Armijo。
- `test_cim_qubo.py` 有 4 项测试，检查 QUBO 到 Ising 的能量等价、波形二次模型一致性、更新约束及 CIM 随机种子的确定性。
- `first_cim_step_v4/summary.json` 和 `first_cim_step_v4/audit_real_step.json` 保存首步审计。
- `second_cim_step/summary.json` 和 `second_cim_step/audit.json` 保存第二步结果。
- `first_cim_step_v3/summary.json` 留存 one-hot 版本的失败。
- `first_cim_step_v2/tangent_0.log` 留存切线传播错误。
- 完整成功基线和新生成的反演观测保存在两个 `CMAME_four_region_small_*` 子目录中。外层成功基线仍可在 `CMAME_four_region_small_convergence_20261202/output/summary.json` 查看。

运行 Python 3、NumPy、PyTorch 后核查映射和独立审计：

```bash
python3 test_cim_qubo.py
python3 audit_real_step.py
python3 audit_sequential_cim_step.py
```

复跑首步会重新执行 4 次完整网格有限差分正演和 1 次候选正演，约需一小时，本机实测 CPU。已保存的基线伴随结果可复用。完整算法仍需实现多次 CIM 更新接续，再按原收敛条件和逐区 7.5 m/s 门槛验收。
