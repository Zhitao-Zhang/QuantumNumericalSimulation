/* =============================================================================
 *  config.h   —  位移二阶格式（SESSION 7 起，方案 B）
 *  ---------------------------------------------------------------------------
 *  【重大变更】丢弃速度–应力一阶 collocated 格式，改成**位移二阶格式**：
 *
 *      ρ ∂²u/∂t² = ∇·σ(u) + f,      σ = C : ε(u),   ε = ½(∇u + ∇uᵀ)
 *
 *  离散后（P1 三角，标准刚度阵）：
 *
 *      M ü + C u̇ + K u = f
 *          M = ∫ ρ N_i N_j        （consistent mass，2 dof/node）
 *          K = ∫ Bᵀ D B           （标准刚度阵，连中心节点 → 无奇偶解耦）
 *          C = 吸收层的质量比例阻尼（Rayleigh mass-proportional，仅边界层非零）
 *
 *  时间推进：Newmark 平均加速度（β=1/4, γ=1/2，无条件稳定、二阶、无人工阻尼），
 *      每步解  A a^{n+1} = b，A = M + γ·dt·C + β·dt²·K（与时间无关，装配一次）。
 *      保留 ILinearSolver / BiCGSTAB / CIM 落位口不变。
 *
 *  为什么换：velocity-stress 5 场全 collocated 在同一节点 → 一阶导等效 2Δx
 *  中心差分 → 奇偶解耦 + 各向异性频散 → 波前菱形（已用 diag_*.py 确诊）。
 *  位移格式里梯度以 ∫∇N·∇N 出现（连中心节点），各向异性天然小，波前是圆。
 *
 *  ---------------------------------------------------------------------------
 *  未知向量 q 的 2 块布局（按块偏移顺序）
 *  ---------------------------------------------------------------------------
 *      0 : ux   (Nnodes)     水平位移
 *      1 : uz   (Nnodes)     垂直位移
 *
 *  可通过编译宏覆盖：
 *    -DNZ=200 -DNX=200 -DNT=4100
 *    -DDX_VAL=10.0 -DDZ_VAL=10.0 -DDT_VAL=1.0e-4
 *    -DF0_HZ=30.0 -DNBH=40
 *    -DNABSDEF=30           吸收层厚度（cells）；设为 0 关闭吸收层
 *    -DRC_ABS=1.0e-3        吸收层目标残余
 * ===========================================================================*/
#ifndef FEM_CONFIG_H
#define FEM_CONFIG_H

#include <cmath>

#ifdef USE_Q1_MESH
#error "USE_Q1_MESH is not supported by the verified P1 assembler/acquisition path"
#endif

// ----------------------------------------------------------------------------
// 1. 网格与时间参数
// ----------------------------------------------------------------------------
#ifndef NZ
#define NZ 200
#endif
#ifndef NX
#define NX 200
#endif
#ifndef NT
#define NT 4100
#endif
#ifndef DX_VAL
#define DX_VAL 10.0
#endif
#ifndef DZ_VAL
#define DZ_VAL 10.0
#endif
#ifndef DT_VAL
#define DT_VAL 1.0e-4
#endif

namespace femcfg {

constexpr int    Nx    = NX;
constexpr int    Nz    = NZ;
constexpr int    Ntime = NT;
constexpr double dx    = DX_VAL;
constexpr double dz    = DZ_VAL;
constexpr double dt    = DT_VAL;

static_assert(Nx >= 2 && Nz >= 2, "FEM grid requires at least 2x2 nodes");
static_assert(Ntime >= 2, "time record requires t=0 plus at least one Newmark step");
static_assert(dx > 0.0 && dz > 0.0, "FEM grid spacing must be positive");
static_assert(dt > 0.0, "time step must be positive");

constexpr int NcellX  = Nx - 1;
constexpr int NcellZ  = Nz - 1;
constexpr int Ncells  = NcellX * NcellZ;
constexpr int Ntri    = Ncells * 2;
constexpr int Nnodes  = Nx * Nz;

// 2 个位移场 = 2 个块
constexpr int NfieldsPerNode = 2;
constexpr int Ntot           = Nnodes * NfieldsPerNode;

// 块偏移
constexpr int off_ux = 0 * Nnodes;
constexpr int off_uz = 1 * Nnodes;

// ----------------------------------------------------------------------------
// 2. 介质参数（固体背景 + 中间高速层，与 FDM 一致）
// ----------------------------------------------------------------------------
#ifndef NBH
#define NBH 40
#endif
constexpr int NBH_val = NBH;
constexpr int borehole_iz_lo = 100;
constexpr int borehole_iz_hi = 120;

constexpr double Vp1  = 5000.0;
constexpr double Vs1  = 3300.0;
constexpr double rho1 = 2450.0;

constexpr double Vp2  = 6000.0;
constexpr double Vs2  = 3400.0;
constexpr double rho2 = 2770.0;

// ----------------------------------------------------------------------------
// 3. 数学常数（声源参数已移到运行时 acquisition 配置）
// ----------------------------------------------------------------------------
constexpr double PI = 3.14159265358979323846;

// ----------------------------------------------------------------------------
// 4. Newmark 时间积分参数（平均加速度：无条件稳定、二阶、无人工阻尼）
// ----------------------------------------------------------------------------
#ifndef NEWMARK_BETA
#define NEWMARK_BETA 0.25
#endif
#ifndef NEWMARK_GAMMA
#define NEWMARK_GAMMA 0.5
#endif
constexpr double nm_beta  = NEWMARK_BETA;
constexpr double nm_gamma = NEWMARK_GAMMA;

// 混合质量系数 α：M = (1-α)·consistent + α·lumped，抗 P1 频散尾。
//   α=0 纯 consistent；理论最优抵消 P1 主导频散约 α=0.5（1/3-2/3 规则）。
#ifndef MASS_BLEND
#define MASS_BLEND 0.5
#endif
constexpr double mass_blend = MASS_BLEND;
static_assert(mass_blend >= 0.0 && mass_blend <= 1.0,
              "MASS_BLEND must lie in [0,1]");

// ----------------------------------------------------------------------------
// 5. Standard unsplit displacement ADE-PML (no complex-frequency shift).
//   s_alpha = 1+d_alpha/p; transform BOTH gradients and the volume Jacobian.
//   M*u_tt + C*u_t + (K+P)*u + F_memory = F_src,
//   C = integral rho*(dx+dz)*Na*Nb, P = integral rho*dx*dz*Na*Nb.
//   Local gradient memories obey r_x'+dx*r_x=(dz-dx)*u_,x (and x<->z).
//   CN and Newmark are coupled consistently: the current memory contribution
//   is condensed into K_eff=K+P+K_corr and A once; history force is subtracted
//   on the RHS.  No explicit-predictor approximation is used for the memory.
//   NABS=0 -> C=P=K_corr=memory=0.  At dx=dz, memory stays exactly zero.
//
//   d_α 剖面：多项式（二次）分级，d0 由目标反射系数 RC 反推（Collino-Tsogka）。
// ----------------------------------------------------------------------------
#ifndef NABSDEF
#define NABSDEF 40
#endif
#ifndef RC_ABS
#define RC_ABS 1.0e-7
#endif

constexpr int    NABS    = NABSDEF;                // PML 厚度（cells）
constexpr double RC_abs  = RC_ABS;                 // 目标理论反射系数
constexpr double V0_abs  = Vp1;                    // 参考速度（背景 P 波）
constexpr double DAx     = (double)NABS * dx;      // PML 物理厚度 x
constexpr double DAz     = (double)NABS * dz;

static_assert(NABS >= 0, "NABSDEF must be nonnegative");
static_assert(NABS == 0 || NABS < NcellX,
              "side PML thickness must be smaller than the x cell count");
static_assert(NABS == 0 || NABS < NcellZ,
              "PML thickness must be smaller than the z cell count");
static_assert(RC_abs > 0.0 && RC_abs < 1.0, "RC_ABS must lie in (0,1)");
static_assert(V0_abs > 0.0, "PML reference velocity must be positive");

// d0 = -(p+1)·V0·ln(RC)/(2·L)，p=2（二次剖面），标准 PML 取值。
inline double compute_d0_x() { return (NABS > 0) ? (-3.0 * V0_abs * std::log(RC_abs) / (2.0 * DAx)) : 0.0; }
inline double compute_d0_z() { return (NABS > 0) ? (-3.0 * V0_abs * std::log(RC_abs) / (2.0 * DAz)) : 0.0; }

constexpr double xleft_a  = (double)NABS            * dx;
constexpr double xright_a = (double)(Nx - 1 - NABS) * dx;
constexpr double zleft_a  = (double)NABS            * dz;
constexpr double zright_a = (double)(Nz - 1 - NABS) * dz;

// 方向性阻尼曲线（PML 核心）：x 方向只看 x 坐标，z 方向只看 z 坐标。
inline double dampx_at(double x)
{
    if (NABS <= 0) return 0.0;
    const double d0 = compute_d0_x();
    if (x < xleft_a)  return d0 * std::pow((xleft_a  - x) / DAx, 2);
    if (x > xright_a) return d0 * std::pow((x - xright_a) / DAx, 2);
    return 0.0;
}
inline double dampz_at(double z, bool absorb_top = true)
{
    if (NABS <= 0) return 0.0;
    const double d0 = compute_d0_z();
    if (absorb_top && z < zleft_a)
        return d0 * std::pow((zleft_a - z) / DAz, 2);
    if (z > zright_a) return d0 * std::pow((z - zright_a) / DAz, 2);
    return 0.0;
}

// ----------------------------------------------------------------------------
// 6. BiCGSTAB 求解器缺省参数
// ----------------------------------------------------------------------------
#ifndef BICG_MAX_IT
#define BICG_MAX_IT 5000
#endif
#ifndef BICG_TOL
#define BICG_TOL 1.0e-9
#endif
constexpr int    bicg_max_it = BICG_MAX_IT;
constexpr double bicg_tol    = BICG_TOL;
static_assert(bicg_max_it > 0, "BICG_MAX_IT must be positive");
static_assert(bicg_tol > 0.0, "BICG_TOL must be positive");

// ----------------------------------------------------------------------------
// 7. 输出控制
// ----------------------------------------------------------------------------
#ifndef SNAP_STRIDE
#define SNAP_STRIDE 50
#endif
constexpr int snap_stride = SNAP_STRIDE;
static_assert(snap_stride > 0, "SNAP_STRIDE must be positive");

// ----------------------------------------------------------------------------
// 8. 常用索引
// ----------------------------------------------------------------------------
inline int node_id(int ix, int iz) { return ix + iz * Nx; }
inline int dof_ux (int ix, int iz) { return off_ux + node_id(ix, iz); }
inline int dof_uz (int ix, int iz) { return off_uz + node_id(ix, iz); }
inline int cell_id(int icx, int icz) { return icx + icz * NcellX; }

} // namespace femcfg

#endif // FEM_CONFIG_H
