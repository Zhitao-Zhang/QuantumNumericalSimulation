/* =============================================================================
 *  assembler.cpp   —  位移二阶格式装配（方案 B / SESSION 7）
 *  ---------------------------------------------------------------------------
 *  Standard unshifted displacement ADE-PML, local gradient memories.
 *  With sx=1+dx/p and sz=1+dz/p, the transformed weak-form stiffness is
 *    (sz/sx) Bx^T D Bx + (sx/sz) Bz^T D Bz + Bx^T D Bz + Bz^T D Bx.
 *  The mass term gives M*u_tt + C*u_t + P*u.  CN memory terms are statically
 *  condensed into A = M + gamma*dt*C + beta*dt^2*(K+P+K_corr).
 *  Reference: Assi & Cobbold, doi:10.1177/1081286515569266, Eq. (18).
 *
 *  为什么这样能根治菱形：K = ∫ Bᵀ D B 里梯度以 ∫∇N·∇N 出现，是连中心节点的
 *  正规二阶差分（不像 velocity-stress collocated 那样跳中心 → 2Δx 各向异性）。
 * ===========================================================================*/
#include "assembler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <ctime>

namespace femasm {

using femcfg::Nx;
using femcfg::Nz;
using femcfg::Nnodes;
using femcfg::Ntot;
using femcfg::off_ux;
using femcfg::off_uz;
using femcfg::dx;
using femcfg::dz;
using femcfg::NABS;

using femla::RowMap;

PmlCoefficients pml_coefficients(double damp_x, double damp_z, double dt)
{
    if (!std::isfinite(damp_x) || !std::isfinite(damp_z) ||
        !std::isfinite(dt) || damp_x < 0.0 || damp_z < 0.0 || dt <= 0.0)
        throw std::invalid_argument("PML coefficients require finite d>=0 and dt>0");
    PmlCoefficients c;
    c.dx = damp_x;
    c.dz = damp_z;
    c.ax = (2.0 - dt*damp_x) / (2.0 + dt*damp_x);
    c.az = (2.0 - dt*damp_z) / (2.0 + dt*damp_z);
    c.bx = dt*(damp_z-damp_x) / (2.0 + dt*damp_x);
    c.bz = dt*(damp_x-damp_z) / (2.0 + dt*damp_z);
    return c;
}

// 局部 dof (顶点 a ∈ {0,1,2}, 分量 comp ∈ {0=ux,1=uz}) → 全局 dof
static inline int gdof(int gnode, int comp)
{
    return (comp == 0 ? off_ux : off_uz) + gnode;
}

// -----------------------------------------------------------------------------
void build_system(const femmesh::Mesh &mesh,
                  const femmat::Material &mat,
                  double dt,
                  bool top_free_surface,
                  ElastSystem &out,
                  bool verbose)
{
    if (verbose) printf("[assemble] Ntot=%d  Ntri=%d  (P1 tri, displacement 2nd-order, Newmark)\n",
           Ntot, mesh.n_tris());
    fflush(stdout);
    clock_t tA0 = clock();

    out.top_free_surface = top_free_surface;
    out.dt = dt;
    out.pml_elements.clear();
    const double beta  = out.beta;
    const double gamma = out.gamma;

    // ---- PML 方向性剖面（节点级）----
    out.dampx_ix.assign(Nx, 0.0); out.dampz_iz.assign(Nz, 0.0);
    out.Ex_ix.assign(Nx, 1.0);    out.Ez_iz.assign(Nz, 1.0);
    out.facx_ix.assign(Nx, dt);   out.facz_iz.assign(Nz, dt);
    double dmax = 0.0; int n_pml = 0;
    for (int ix = 0; ix < Nx; ix++) {
        const double d = femcfg::dampx_at(ix * dx);
        out.dampx_ix[ix] = d;
        if (d > 0.0) { out.Ex_ix[ix] = std::exp(-d * dt);
                       out.facx_ix[ix] = (1.0 - out.Ex_ix[ix]) / d; }
        if (d > dmax) dmax = d;
    }
    for (int iz = 0; iz < Nz; iz++) {
        const double d = femcfg::dampz_at(iz * dz, !top_free_surface);
        out.dampz_iz[iz] = d;
        if (d > 0.0) { out.Ez_iz[iz] = std::exp(-d * dt);
                       out.facz_iz[iz] = (1.0 - out.Ez_iz[iz]) / d; }
        if (d > dmax) dmax = d;
    }
    for (int iz = 0; iz < Nz; iz++)
        for (int ix = 0; ix < Nx; ix++)
            if (out.dampx_ix[ix] > 0.0 || out.dampz_iz[iz] > 0.0) n_pml++;
    out.pml_nodes = n_pml;
    out.damp_max  = dmax;

    std::vector<RowMap> rowsA(Ntot);
    std::vector<RowMap> rowsKeff(Ntot);   // K + P + condensed CN correction
    std::vector<RowMap> rowsC(Ntot);      // PML 阻尼
    std::vector<RowMap> rowsKxx(Ntot);    // x 向刚度块（驱动 ψ_xx）
    std::vector<RowMap> rowsKzz(Ntot);    // z 向刚度块（驱动 ψ_zz）

    // ---- 遍历三角形装配 ----
    for (const auto &t : mesh.triangles) {
        const femmat::CellProps &mp = mat.at_cell(t.cell_id);
        const double rho = mp.rho;
        const double lam = mp.lambda;
        const double mu  = mp.mu;
        const double Cc  = lam + 2.0 * mu;               // λ+2μ

        const double A_e = t.A;
        const double dNx[3] = { t.dN_dx[0], t.dN_dx[1], t.dN_dx[2] };
        const double dNz[3] = { t.dN_dz[0], t.dN_dz[1], t.dN_dz[2] };
        const int    gn [3] = { t.nodes[0], t.nodes[1], t.nodes[2] };

        // Piecewise-constant PML coefficients sampled at the triangle centroid.
        // Use this SAME pair in C, P, the condensed stiffness and local memories.
        // This is a spatial approximation to the variable-coefficient PML, not
        // a claim that the finite mesh is perfectly reflection-free.
        const double xc = (mesh.x_node[gn[0]] + mesh.x_node[gn[1]]
                           + mesh.x_node[gn[2]]) / 3.0;
        const double zc = (mesh.z_node[gn[0]] + mesh.z_node[gn[1]]
                           + mesh.z_node[gn[2]]) / 3.0;
        const PmlCoefficients pc = pml_coefficients(
            femcfg::dampx_at(xc), femcfg::dampz_at(zc, !top_free_surface), dt);
        const double d_sum = pc.dx + pc.dz;
        const double d_pro = pc.dx * pc.dz;
        if (pc.dx > 0.0 || pc.dz > 0.0) {
            PmlElement pe;
            pe.area = A_e;
            pe.longitudinal = Cc;
            pe.shear = mu;
            pe.coeff = pc;
            for (int a = 0; a < 3; ++a) {
                pe.nodes[a] = gn[a];
                pe.grad_x[a] = dNx[a];
                pe.grad_z[a] = dNz[a];
            }
            out.pml_elements.push_back(pe);
        }

        // B 矩阵 (3×6)
        double B[3][6] = {{0}};
        for (int a = 0; a < 3; a++) {
            B[0][2*a+0] = dNx[a];
            B[1][2*a+1] = dNz[a];
            B[2][2*a+0] = dNz[a];
            B[2][2*a+1] = dNx[a];
        }
        const double D[3][3] = { { Cc,  lam, 0.0 },
                                 { lam, Cc,  0.0 },
                                 { 0.0, 0.0, mu  } };
        double DB[3][6];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 6; c++) {
                double s = 0.0;
                for (int k = 0; k < 3; k++) s += D[r][k] * B[k][c];
                DB[r][c] = s;
            }
        double Ke[6][6];                                 // 完整单元刚度
        for (int p = 0; p < 6; p++)
            for (int q = 0; q < 6; q++) {
                double s = 0.0;
                for (int r = 0; r < 3; r++) s += B[r][p] * DB[r][q];
                Ke[p][q] = A_e * s;
            }

        // Split BOTH test and trial gradients.  Only pure xx/zz blocks receive
        // ADE corrections; mixed xz/zx terms have stretch factor exactly one.
        double Bx[3][6] = {{0}}, Bz[3][6] = {{0}};
        for (int a = 0; a < 3; a++) {
            // ux 检验(comp0)：εxx 用 ∂x，γxz 用 ∂z
            Bx[0][2*a+0] = dNx[a];      // ∂x w_ux → εxx 行
            Bz[2][2*a+0] = dNz[a];      // ∂z w_ux → γxz 行
            // uz 检验(comp1)：εzz 用 ∂z，γxz 用 ∂x
            Bz[1][2*a+1] = dNz[a];      // ∂z w_uz → εzz 行
            Bx[2][2*a+1] = dNx[a];      // ∂x w_uz → γxz 行
        }
        double Ke_dx[6][6], Ke_dz[6][6];
        for (int p = 0; p < 6; p++)
            for (int q = 0; q < 6; q++) {
                double sx = 0.0, sz = 0.0;
                for (int r = 0; r < 3; ++r)
                    for (int k = 0; k < 3; ++k) {
                        sx += Bx[r][p]*D[r][k]*Bx[k][q];
                        sz += Bz[r][p]*D[r][k]*Bz[k][q];
                    }
                Ke_dx[p][q] = A_e * sx;
                Ke_dz[p][q] = A_e * sz;
            }

        // 混合质量矩阵（抗 P1 频散）：M = (1-α)·consistent + α·lumped
        //   consistent: diag=A_e/6, off=A_e/12   lumped: diag=A_e/3, off=0
        //   α=0 纯 consistent（默认历史行为）；α=1 纯 lumped。
        //   两者 P1 频散误差符号相反，适当 α 抵消主导误差、压制频散尾。
        //   仍对称 SPD（lumped 对角正、consistent SPD）→ A 仍对称 SPD，不影响 CIM。
        const double A12  = A_e / 12.0;
        const double mblend = femcfg::mass_blend;
        const double m_diag_c = A_e / 6.0, m_off_c = A_e / 12.0;   // consistent
        const double m_diag_l = A_e / 3.0;                         // lumped diag
        const double m_diag_blend = (1.0 - mblend) * m_diag_c + mblend * m_diag_l;
        const double m_off_blend  = (1.0 - mblend) * m_off_c;
        (void)A12;

        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                const double m0 = (a == b) ? m_diag_blend : m_off_blend;
                const double me = rho * m0;              // 质量
                const double ce = d_sum * me;            // PML 阻尼 C
                const double pe = d_pro * me;            // PML 弹簧 P

                // 分量对角块（ux-ux, uz-uz）
                for (int comp = 0; comp < 2; comp++) {
                    const int gi = gdof(gn[a], comp);
                    const int gj = gdof(gn[b], comp);
                    const double kij = Ke[2*a+comp][2*b+comp];   // 完整刚度该分量项
                    const double kcorr = pc.bx*Ke_dx[2*a+comp][2*b+comp]
                                       + pc.bz*Ke_dz[2*a+comp][2*b+comp];
                    const double keff = kij + pe + kcorr;
                    rowsKeff[gi][gj] += keff;
                    rowsC   [gi][gj] += ce;
                    rowsA   [gi][gj] += me + gamma * dt * ce + beta * dt * dt * keff;

                    // Keep the pure directional blocks for diagnostics only.
                    if (NABS > 0) {
                        rowsKxx[gi][gj] += Ke_dx[2*a+comp][2*b+comp];
                        rowsKzz[gi][gj] += Ke_dz[2*a+comp][2*b+comp];
                    }
                }
                // 分量交叉项 (ux-uz, uz-ux)：K_eff 里 + 方向分解内力里都要有
                {
                    const int gi_x = gdof(gn[a], 0);
                    const int gj_z = gdof(gn[b], 1);
                    const double kxz = Ke[2*a+0][2*b+1]
                        + pc.bx*Ke_dx[2*a+0][2*b+1] + pc.bz*Ke_dz[2*a+0][2*b+1];
                    rowsKeff[gi_x][gj_z] += kxz;
                    rowsA   [gi_x][gj_z] += beta * dt * dt * kxz;

                    const int gi_z = gdof(gn[a], 1);
                    const int gj_x = gdof(gn[b], 0);
                    const double kzx = Ke[2*a+1][2*b+0]
                        + pc.bx*Ke_dx[2*a+1][2*b+0] + pc.bz*Ke_dz[2*a+1][2*b+0];
                    rowsKeff[gi_z][gj_x] += kzx;
                    rowsA   [gi_z][gj_x] += beta * dt * dt * kzx;

                    if (NABS > 0) {
                        rowsKxx[gi_x][gj_z] += Ke_dx[2*a+0][2*b+1];
                        rowsKzz[gi_x][gj_z] += Ke_dz[2*a+0][2*b+1];
                        rowsKxx[gi_z][gj_x] += Ke_dx[2*a+1][2*b+0];
                        rowsKzz[gi_z][gj_x] += Ke_dz[2*a+1][2*b+0];
                    }
                }
            }
        }
    }

    // ---- 构造 CSR ----
    out.Ntot = Ntot;
    out.A.build_from_rows(Ntot, rowsA);
    out.K_eff.build_from_rows(Ntot, rowsKeff);
    out.C.build_from_rows(Ntot, rowsC);
    out.K_xx.build_from_rows(Ntot, rowsKxx);
    out.K_zz.build_from_rows(Ntot, rowsKzz);
    rowsA.clear(); rowsA.shrink_to_fit();
    rowsKeff.clear(); rowsKeff.shrink_to_fit();
    rowsC.clear(); rowsC.shrink_to_fit();
    rowsKxx.clear(); rowsKxx.shrink_to_fit();
    rowsKzz.clear(); rowsKzz.shrink_to_fit();

    // Assemble mass directly after releasing the large temporary maps.
    // Do not reconstruct M by subtracting stiffness/damping from A: that can
    // lose precision. Keep the existing A/K/C summation order unchanged.
    std::vector<RowMap> rowsM(Ntot);
    for (const auto& t: mesh.triangles) {
        const double rho=mat.at_cell(t.cell_id).rho;
        const double md=(1.0-femcfg::mass_blend)*(t.A/6.0)
                        + femcfg::mass_blend*(t.A/3.0);
        const double mo=(1.0-femcfg::mass_blend)*(t.A/12.0);
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int comp=0;comp<2;++comp)
                rowsM[gdof(t.nodes[a],comp)][gdof(t.nodes[b],comp)]
                    +=rho*(a==b ? md : mo);
    }
    out.M.build_from_rows(Ntot,rowsM);

    if (verbose) printf("[assemble] nnz(A)=%d nnz(Keff)=%d nnz(C)=%d nnz(Kxx)=%d nnz(Kzz)=%d  (%.2f s)\n",
           out.A.nnz(), out.K_eff.nnz(), out.C.nnz(), out.K_xx.nnz(), out.K_zz.nnz(),
           (double)(clock() - tA0) / CLOCKS_PER_SEC);
    if (verbose && NABS > 0)
        printf("[pml] local displacement ADE-PML CN-Newmark  NABS=%d  top=%s  d0_x=%g d0_z=%g  pml_nodes=%d  max(d)=%g\n",
               NABS, top_free_surface ? "free_surface" : "absorbing",
               femcfg::compute_d0_x(), femcfg::compute_d0_z(), n_pml, dmax);
    else if (verbose)
        printf("[pml] NABS=0 -> no PML (degenerates to pure displacement, A unchanged)\n");
}

// Local ADE in each P1 element:
//   r_x' + d_x*r_x = (d_z-d_x)*grad_x(u),
//   r_z' + d_z*r_z = (d_x-d_z)*grad_z(u).
// CN: r^{n+1}=a*r^n+b*(grad(u^n)+grad(u^{n+1})).
// This routine prepares H^n and stores a*r^n+b*grad(u^n).  The current-step
// part is already in K_eff, and pml_commit_state completes it after the solve.
void pml_update_force(const ElastSystem &sys,
                      const std::vector<double> &u_old,
                      std::vector<double> &psi_x,
                      std::vector<double> &psi_z,
                      std::vector<double> &Fpsi_out)
{
    Fpsi_out.assign(Ntot, 0.0);
    const std::size_t count = 2*sys.pml_elements.size();
    if (psi_x.size() != count) psi_x.assign(count, 0.0);
    if (psi_z.size() != count) psi_z.assign(count, 0.0);
    for (std::size_t ie = 0; ie < sys.pml_elements.size(); ++ie) {
        const PmlElement &e = sys.pml_elements[ie];
        for (int comp = 0; comp < 2; ++comp) {
            double gx = 0.0, gz = 0.0;
            for (int a = 0; a < 3; ++a) {
                const double value = u_old[gdof(e.nodes[a], comp)];
                gx += e.grad_x[a]*value;
                gz += e.grad_z[a]*value;
            }
            const std::size_t k = 2*ie+comp;
            psi_x[k] = e.coeff.ax*psi_x[k] + e.coeff.bx*gx;
            psi_z[k] = e.coeff.az*psi_z[k] + e.coeff.bz*gz;
            const double cx = comp == 0 ? e.longitudinal : e.shear;
            const double cz = comp == 0 ? e.shear : e.longitudinal;
            for (int a = 0; a < 3; ++a)
                Fpsi_out[gdof(e.nodes[a], comp)] += e.area*(
                    e.grad_x[a]*cx*psi_x[k] + e.grad_z[a]*cz*psi_z[k]);
        }
    }
}

void pml_commit_state(const ElastSystem &sys,
                      const std::vector<double> &u_new,
                      std::vector<double> &psi_x,
                      std::vector<double> &psi_z)
{
    const std::size_t count = 2*sys.pml_elements.size();
    if (psi_x.size() != count || psi_z.size() != count)
        throw std::logic_error("pml_commit_state requires prepared local memory");
    for (std::size_t ie = 0; ie < sys.pml_elements.size(); ++ie) {
        const PmlElement &e = sys.pml_elements[ie];
        for (int comp = 0; comp < 2; ++comp) {
            double gx = 0.0, gz = 0.0;
            for (int a = 0; a < 3; ++a) {
                const double value = u_new[gdof(e.nodes[a], comp)];
                gx += e.grad_x[a]*value;
                gz += e.grad_z[a]*value;
            }
            psi_x[2*ie+comp] += e.coeff.bx*gx;
            psi_z[2*ie+comp] += e.coeff.bz*gz;
        }
    }
}

// -----------------------------------------------------------------------------
void assemble_source_force(const std::vector<int> &source_dofs,
                           const std::vector<double> &source_coefficients,
                           double source_value,
                           std::vector<double> &F_out)
{
    if ((int)F_out.size() != Ntot) F_out.assign(Ntot, 0.0);
    else std::fill(F_out.begin(), F_out.end(), 0.0);

    if (source_dofs.size() != source_coefficients.size())
        throw std::runtime_error("source DOF/coefficient size mismatch");
    for (size_t k = 0; k < source_dofs.size(); k++) {
        if (source_dofs[k] < 0 || source_dofs[k] >= Ntot)
            throw std::runtime_error("source DOF outside FEM system");
        F_out[source_dofs[k]] += source_value * source_coefficients[k];
    }
}

// -----------------------------------------------------------------------------
void recover_nodal_stress(const femmesh::Mesh &mesh,
                          const femmat::Material &mat,
                          const std::vector<double> &u,
                          std::vector<double> &sxx,
                          std::vector<double> &szz,
                          std::vector<double> &sxz)
{
    sxx.assign(Nnodes, 0.0);
    szz.assign(Nnodes, 0.0);
    sxz.assign(Nnodes, 0.0);
    std::vector<double> wsum(Nnodes, 0.0);

    for (const auto &t : mesh.triangles) {
        const femmat::CellProps &mp = mat.at_cell(t.cell_id);
        const double lam = mp.lambda, mu = mp.mu, Cc = lam + 2.0 * mu;
        const double A_e = t.A;
        const int gn[3] = { t.nodes[0], t.nodes[1], t.nodes[2] };

        double dux_dx = 0, dux_dz = 0, duz_dx = 0, duz_dz = 0;
        for (int a = 0; a < 3; a++) {
            const double ux = u[off_ux + gn[a]];
            const double uz = u[off_uz + gn[a]];
            dux_dx += t.dN_dx[a] * ux;
            dux_dz += t.dN_dz[a] * ux;
            duz_dx += t.dN_dx[a] * uz;
            duz_dz += t.dN_dz[a] * uz;
        }
        const double exx = dux_dx, ezz = duz_dz, gxz = dux_dz + duz_dx;
        const double s_xx = Cc * exx + lam * ezz;
        const double s_zz = lam * exx + Cc * ezz;
        const double s_xz = mu * gxz;

        for (int a = 0; a < 3; a++) {
            const int nd = gn[a];
            sxx[nd] += A_e * s_xx;
            szz[nd] += A_e * s_zz;
            sxz[nd] += A_e * s_xz;
            wsum[nd] += A_e;
        }
    }
    for (int k = 0; k < Nnodes; k++) {
        if (wsum[k] > 0.0) {
            const double inv = 1.0 / wsum[k];
            sxx[k] *= inv; szz[k] *= inv; sxz[k] *= inv;
        }
    }
}

} // namespace femasm
