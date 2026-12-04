# 四区域 FWI 的 CIM 外层优化器原型

该目录在独立副本中，将四区域合成反演的外层 BFGS 候选更新替换为 CIM 模拟器产生的二进制增量。弹性波传播、离散伴随和每个时间步求解线性系统的 BiCGSTAB 保持原样。本地完整 FEM 已接受三次连续的 CIM 更新。

## 运行四区域反演

在本目录运行以下命令。输出目录须为新目录。

    python3 reproduce.py 新输出目录 --optimizer cim

CIM 为默认外层优化器。使用 --optimizer bfgs 可复现原对照，--build-only 单独编译，--max-updates 设置 CIM 更新预算，默认 20。程序使用原始观测，从四区 3000 m/s 起步。需要 NumPy、PyTorch 和 C++ 编译环境。AHC 在 CPU 上模拟相干伊辛机，四区模型使用 12 个自旋。

每次用四次正演有限差分构建波形线性化，CIM 选择速度增量，再用 FEM 验证波形目标与 Armijo 条件。正式入口允许局部离散增量随残差缩小，并限制在参数箱内。达到原停止条件、耗尽预算或拒绝候选时记录原因。在循环结束后用合成真值评分。早期控制器曾用真值评分提前停止。修正后的控制器已用保存的波形回放前三步，每次更新均通过。

## 实测三步

归一化目标从 6.544808e-4 依次降至 2.957042e-4、8.445081e-5 和 5.694327e-6。第三步结束时四个区域相对真值的有符号误差依次为 +15.00、−23.57、+2.14、−36.43 m/s。第三区满足 7.5 m/s，四区联合验收尚未通过。三步后 BFGS 的目标为 4.413874e-6。两条轨迹均基于同一同网格合成数据。

三步的完整波形回放摘要保存在 replay_three_checked/summary.json。本地和 umi 的四项 CIM/QUBO 工程测试通过。umi 使用独立 Python 依赖目录补齐了 typing_extensions，完整 FEM 三步来自本地 CPU。

## 实测首步

起点为四块 Vp 均为 3000 m/s。基线归一化波形目标为 6.544808×10⁻⁴。CIM 从局部 QUBO 选出四块 theta 均增加 0.0178571，即每块 Vp 增加约 53.57 m/s。完整正演复算目标为 2.957042×10⁻⁴，Armijo 通过，最大真实线性残差为 9.9973×10⁻¹²。四个单参数正演有限差分得到的目标梯度与基线伴随梯度相对差为 0.2954%，通过本原型设定的 1% 梯度交叉核验。

同一 QUBO 的 4096 个离散组合可直接枚举，精确局部最优对应四个区域都取 +0.025，CIM 找到的 +0.0178571 更新不是离散 QUBO 全局最优。精确非线性 FEM 目标确认该 CIM 更新仍有充分下降。第二步从首步模型继续，theta 增量为 (−0.0035714, +0.0107143, +0.025, +0.025)，目标降至 8.445081×10⁻⁵，Armijo 通过，最大真实线性残差为 9.9953×10⁻¹²。两步累计目标下降 87.1%。原 BFGS 首步目标为 2.526348×10⁻⁴，比 CIM 首步低约 17.05%。四参数规模很小，枚举可作为基线，CIM 此处验证从波形目标构造 QUBO 并通过真实正演验收的接口，当前结果还没有显示 CIM 优于 BFGS。

## 编码变更和保留的失败诊断

第一版使用 36 自旋 one-hot 表示，CIM 返回的 65 个候选均不满足 one-hot 约束。投影得到的候选使完整 FEM 目标从 6.5448×10⁻⁴ 上升到 8.8151×10⁻⁴，因此被拒绝。失败结果保存在 `first_cim_step_v3/summary.json`。

改为 12 自旋直接二进制编码后，候选满足 ±0.025 更新约束并通过精确波形目标和 Armijo。一次早期切线 API 调用返回 `breakdown_tt`，该诊断记录保存在 `first_cim_step_v2/tangent_0.log`。最终原型使用 4 次单参数正演有限差分构造 QUBO，没有修改正演或线性求解核心。

## 文件与复核

- `cim_fwi_step.py` 是单次 CIM 更新入口。
- `run_cim_recovery.py` 从背景模型运行，也支持按顺序回放已审计的步骤，按最多 20 次更新运行 CIM 外层优化，并逐步重算完整波形目标、Armijo 条件、参数边界及线性残差。输出使用新目录，进度写入 `progress.json`，最终状态写入 `summary.json`。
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
python3 -m py_compile run_cim_recovery.py cim_fwi_step.py
```

一次未缓存的更新需要基线、四个区域有限差分和候选共 6 次 FEM 调用。已审计的首步使用了预存基线和灵敏度，657.6 秒不能代表未缓存整步耗时。当前第三步实测基线约 24 分钟，单个有限差分正演约 10–11 分钟，完整更新预计需数十分钟。本机 CPU 运行。模拟 CIM 的 QUBO 求解本身约 2.3 秒。接续实验复用了已有前两步，后续每步重新评估这 6 次 FEM 调用。完整恢复尚未通过，需查看 `summary.json` 中状态和逐区 7.5 m/s 门槛，不能仅凭目标下降宣称参数恢复成功。
