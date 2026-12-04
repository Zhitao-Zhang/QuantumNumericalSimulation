/* =============================================================================
 *  assembler.h   —  位移二阶格式装配层（方案 B / SESSION 7）
 *  ---------------------------------------------------------------------------
 *  从「位移二阶弹性波弱形式 + P1 三角单元」得到
 *
 *      M ü + C u̇ + K u = f
 *
 *  以及 Newmark 平均加速度的有效系统
 *
 *      A a^{n+1} = b,     A = M + γ·dt·C + β·dt²·K   （时间无关，装配一次）
 *
 *  未知向量 2 * Nnodes 个自由度：块布局 [ux; uz]（见 config.h）。
 *
 *  单元量（P1 三角，B 与 D 在单元内常数）：
 *      ε = [εxx, εzz, γxz]ᵀ = B u_e,   B(3×6)，每节点列 [dNx,0; 0,dNz; dNz,dNx]
 *      D = [[λ+2μ, λ,    0 ],
 *           [λ,    λ+2μ, 0 ],
 *           [0,    0,    μ ]]                （平面应变各向同性）
 *      Ke = |A_e| · Bᵀ D B                   （6×6 单元刚度）
 *      Me = ρ_e · ∫ N_i N_j                  （consistent，块对角 ux/uz 各一份）
 *      Ce = d_e · Me                         （质量比例阻尼，d_e = 单元平均阻尼）
 *
 *  声源：各向同性矩张量（爆炸源），等效节点力 F_a = M0(t)·∇N_a，
 *      对源节点邻接的所有三角求和（自平衡、圆对称）。
 * ===========================================================================*/
#ifndef FEM_ASSEMBLER_H
#define FEM_ASSEMBLER_H

#include <vector>

#include "config.h"
#include "material.h"
#include "mesh.h"
#include "sparse_matrix.h"

namespace femasm {

// Standard (unshifted, kappa=1) displacement ADE-PML.  The four memory
// scalars per element are filtered displacement gradients, not nodal forces.
struct PmlCoefficients {
    double dx = 0.0, dz = 0.0;
    double ax = 1.0, az = 1.0; // homogeneous Crank--Nicolson factors
    double bx = 0.0, bz = 0.0; // gradient couplings
};

PmlCoefficients pml_coefficients(double dx, double dz, double dt);

struct PmlElement {
    int nodes[3];
    double grad_x[3], grad_z[3];
    double area;
    double longitudinal, shear;
    PmlCoefficients coeff;
};

struct ElastSystem {
    // Fixed for one model, rebuilt for each evaluate().
    // A = M + gamma*dt*C + beta*dt^2*K_eff. General PML blocks need not
    // define an SPD quadratic; no CIM backend is claimed by this interface.
    femla::SparseMatrixCSR A;
    femla::SparseMatrixCSR M;      // Full mixed mass; includes off-diagonal entries.

    // ---- 每步 RHS 需要的矩阵（不进 CIM，只做 SpMV 组 b） ----
    // K_eff = K + P + K_corr; K_corr is the statically condensed CN memory
    // contribution.  It must be used both in A and the Newmark predictor RHS.
    femla::SparseMatrixCSR K_eff;
    femla::SparseMatrixCSR C;      // PML 阻尼 ∫ρ(d_x+d_z)NN（对称，仅 PML 区非零）
    femla::SparseMatrixCSR K_xx;   // pure Bx^T D Bx block; diagnostics only
    femla::SparseMatrixCSR K_zz;   // pure Bz^T D Bz block; diagnostics only
    std::vector<PmlElement> pml_elements;
    int Ntot = 0;

    double beta = femcfg::nm_beta;
    double gamma = femcfg::nm_gamma;
    double dt = femcfg::dt;
    bool top_free_surface = false;

    // ---- PML 节点级剖面（方向性） ----
    std::vector<double> dampx_ix;  // d_x(ix·dx)，size Nx
    std::vector<double> dampz_iz;  // d_z(iz·dz)，size Nz
    std::vector<double> Ex_ix;     // exp(-d_x·dt)，size Nx
    std::vector<double> Ez_iz;     // exp(-d_z·dt)，size Nz
    std::vector<double> facx_ix;   // (1-Ex)/d_x（d→0 取 dt），size Nx
    std::vector<double> facz_iz;   // (1-Ez)/d_z（d→0 取 dt），size Nz
    int    pml_nodes = 0;
    double damp_max = 0.0;

};

// 装配 A / K_eff / C / K_xx / K_zz + PML 剖面。
void build_system(const femmesh::Mesh &mesh,
                  const femmat::Material &mat,
                  double dt,
                  bool top_free_surface,
                  ElastSystem &out,
                  bool verbose = true);

// CN preparation: input the OLD displacement u^n (not the predictor).
// Each directional memory vector has 2*pml_elements.size() entries, one per
// displacement component.  Replace memory r^n by a*r^n+b*grad(u^n), and
// assemble its internal force H^n, to be SUBTRACTED from the predictor RHS.
// After solving, call pml_commit_state once to add b*grad(u^{n+1}).
void pml_update_force(const ElastSystem &sys,
                      const std::vector<double> &u_old,
                      std::vector<double> &psi_xx,
                      std::vector<double> &psi_zz,
                      std::vector<double> &Fpsi_out);

void pml_commit_state(const ElastSystem &sys,
                      const std::vector<double> &u_new,
                      std::vector<double> &psi_x,
                      std::vector<double> &psi_z);

// 由运行时声源空间模板组装本步等效节点力。
void assemble_source_force(const std::vector<int> &source_dofs,
                           const std::vector<double> &source_coefficients,
                           double source_value,
                           std::vector<double> &F_out);

// 从位移场恢复节点应力（面积加权投影），用于与 FDM 快照对照。
//   sxx, szz, sxz 各大小 Nnodes。
void recover_nodal_stress(const femmesh::Mesh &mesh,
                          const femmat::Material &mat,
                          const std::vector<double> &u,
                          std::vector<double> &sxx,
                          std::vector<double> &szz,
                          std::vector<double> &sxz);

} // namespace femasm

#endif // FEM_ASSEMBLER_H
