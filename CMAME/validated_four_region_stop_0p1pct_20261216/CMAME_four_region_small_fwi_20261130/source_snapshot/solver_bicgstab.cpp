/* =============================================================================
 *  solver_bicgstab.cpp
 *  ---------------------------------------------------------------------------
 *  Jacobi 预条件 BiCGSTAB。算法与 Quantum/FDM/ImplicitV2/main.cpp 中的
 *  实现一致，方便 FEM 和 FDM 使用同一族迭代器做端到端对照。
 * ===========================================================================*/
#include "linear_solver.h"

#include <cmath>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>

namespace femla {

namespace {

bool validate_request(const SolveRequest &req, std::string &reason)
{
    if (req.A == nullptr) {
        reason = "invalid_null_A";
        return false;
    }
    if (req.b == nullptr) {
        reason = "invalid_null_b";
        return false;
    }
    if (req.x == nullptr) {
        reason = "invalid_null_x";
        return false;
    }
    if (!std::isfinite(req.tol) || req.tol <= 0.0) {
        reason = "invalid_tolerance";
        return false;
    }
    if (req.max_iter <= 0) {
        reason = "invalid_max_iterations";
        return false;
    }

    const SparseMatrixCSR &A = *req.A;
    const std::vector<double> &b = *req.b;
    const std::vector<double> &x = *req.x;
    if (A.n <= 0) {
        reason = "invalid_matrix_dimension";
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(A.n);
    if (b.size() != n) {
        reason = "invalid_rhs_dimension";
        return false;
    }
    if (x.size() != n) {
        reason = "invalid_solution_dimension";
        return false;
    }
    if (A.rowptr.size() != n + 1U) {
        reason = "invalid_csr_rowptr_size";
        return false;
    }
    if (A.colind.size() != A.values.size()) {
        reason = "invalid_csr_value_index_size";
        return false;
    }
    if (A.diag.size() != n) {
        reason = "invalid_diagonal_size";
        return false;
    }
    if (A.rowptr[0] != 0) {
        reason = "invalid_csr_rowptr_start";
        return false;
    }
    const std::size_t nnz = A.values.size();
    if (nnz > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        reason = "invalid_csr_too_many_entries";
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const int begin = A.rowptr[i];
        const int end = A.rowptr[i + 1U];
        if (begin < 0 || end < begin ||
            static_cast<std::size_t>(end) > nnz) {
            reason = "invalid_csr_rowptr_range";
            return false;
        }
        if (!std::isfinite(A.diag[i]) || A.diag[i] == 0.0) {
            reason = "invalid_diagonal_value";
            return false;
        }
        if (!std::isfinite(b[i])) {
            reason = "invalid_nonfinite_rhs";
            return false;
        }
        if (!std::isfinite(x[i])) {
            reason = "invalid_nonfinite_solution";
            return false;
        }
    }
    if (static_cast<std::size_t>(A.rowptr[n]) != nnz) {
        reason = "invalid_csr_rowptr_end";
        return false;
    }
    for (std::size_t k = 0; k < nnz; ++k) {
        if (A.colind[k] < 0 || A.colind[k] >= A.n) {
            reason = "invalid_csr_column_index";
            return false;
        }
        if (!std::isfinite(A.values[k])) {
            reason = "invalid_nonfinite_matrix_value";
            return false;
        }
    }
    return true;
}

bool actual_relative_residual(const SparseMatrixCSR &A,
                              const std::vector<double> &b,
                              const std::vector<double> &x,
                              double scale,
                              double &relative_residual)
{
    std::vector<double> Ax;
    A.multiply(x, Ax);
    double norm_squared = 0.0;
    for (int i = 0; i < A.n; ++i) {
        const double residual = b[i] - Ax[i];
        norm_squared += residual * residual;
    }
    relative_residual = std::sqrt(norm_squared) / scale;
    return std::isfinite(relative_residual);
}

void finish_with_actual_residual(SolveReport &report,
                                 const SparseMatrixCSR &A,
                                 const std::vector<double> &b,
                                 const std::vector<double> &x,
                                 double scale,
                                 bool success,
                                 const char *reason)
{
    report.success = success;
    report.reason = reason;
    if (!actual_relative_residual(A, b, x, scale, report.final_residual)) {
        report.success = false;
        report.reason = "nonfinite_final_residual";
    }
}

} // namespace

SolveReport BiCGSTABSolver::solve(const SolveRequest &req)
{
    SolveReport rep;
    rep.solver_name = name();

    if (!validate_request(req, rep.reason)) return rep;

    const SparseMatrixCSR &A = *req.A;
    const std::vector<double> &b = *req.b;
    std::vector<double> &x       = *req.x;

    const int n = A.n;
    if (!req.use_initial_guess) std::fill(x.begin(), x.end(), 0.0);

    std::vector<double> r(n), r0(n), p(n, 0.0), v(n, 0.0),
                        s(n), t(n), ph(n), sh(n);

    A.multiply(x, r);
    for (int i = 0; i < n; i++) r[i] = b[i] - r[i];
    r0 = r;

    double bnorm = 0.0;
    for (int i = 0; i < n; i++) bnorm += b[i] * b[i];
    bnorm = std::sqrt(bnorm);
    if (!std::isfinite(bnorm)) {
        rep.reason = "nonfinite_rhs_norm";
        return rep;
    }
    if (bnorm == 0.0) bnorm = 1.0;

    double initial_norm_squared = 0.0;
    for (int i = 0; i < n; ++i) initial_norm_squared += r[i] * r[i];
    rep.initial_residual = std::sqrt(initial_norm_squared) / bnorm;
    if (!std::isfinite(rep.initial_residual)) {
        rep.reason = "nonfinite_initial_residual";
        return rep;
    }
    if (rep.initial_residual <= req.tol) {
        rep.iterations = 0;
        finish_with_actual_residual(rep, A, b, x, bnorm, true,
                                    "initial_residual_converged");
        return rep;
    }

    double rho_prev = 1.0, alpha = 1.0, omega = 1.0;

    for (int iter = 0; iter < req.max_iter; iter++) {
        double rho = 0.0;
        for (int i = 0; i < n; i++) rho += r0[i] * r[i];
        if (std::fabs(rho) < 1e-300) {
            r0 = r;
            rho = 0.0;
            for (int i = 0; i < n; i++) rho += r0[i] * r[i];
            rho_prev = 1.0; alpha = 1.0; omega = 1.0;
            std::fill(p.begin(), p.end(), 0.0);
            std::fill(v.begin(), v.end(), 0.0);
        }
        double beta = (rho / rho_prev) * (alpha / omega);
        for (int i = 0; i < n; i++)
            p[i] = r[i] + beta * (p[i] - omega * v[i]);

        for (int i = 0; i < n; i++) ph[i] = p[i] / A.diag[i];
        A.multiply(ph, v);

        double r0v = 0.0;
        for (int i = 0; i < n; i++) r0v += r0[i] * v[i];
        if (std::fabs(r0v) < 1e-300) {
            rep.iterations = iter + 1;
            finish_with_actual_residual(rep, A, b, x, bnorm, false,
                                        "breakdown_r0v");
            return rep;
        }
        alpha = rho / r0v;

        for (int i = 0; i < n; i++) s[i] = r[i] - alpha * v[i];
        double snorm = 0.0;
        for (int i = 0; i < n; i++) snorm += s[i] * s[i];
        snorm = std::sqrt(snorm);
        if (snorm / bnorm < req.tol) {
            for (int i = 0; i < n; i++) x[i] += alpha * ph[i];
            rep.iterations     = iter + 1;
            finish_with_actual_residual(rep, A, b, x, bnorm, true,
                                        "converged_s_recursive_residual");
            return rep;
        }

        for (int i = 0; i < n; i++) sh[i] = s[i] / A.diag[i];
        A.multiply(sh, t);
        double ts = 0.0, tt = 0.0;
        for (int i = 0; i < n; i++) { ts += t[i] * s[i]; tt += t[i] * t[i]; }
        if (tt < 1e-300) {
            rep.iterations = iter + 1;
            finish_with_actual_residual(rep, A, b, x, bnorm, false,
                                        "breakdown_tt");
            return rep;
        }
        omega = ts / tt;

        for (int i = 0; i < n; i++) x[i] += alpha * ph[i] + omega * sh[i];
        for (int i = 0; i < n; i++) r[i] = s[i] - omega * t[i];

        double rnorm = 0.0;
        for (int i = 0; i < n; i++) rnorm += r[i] * r[i];
        rnorm = std::sqrt(rnorm);
        if (rnorm / bnorm < req.tol) {
            rep.iterations     = iter + 1;
            finish_with_actual_residual(rep, A, b, x, bnorm, true,
                                        "converged_r_recursive_residual");
            return rep;
        }
        if (std::fabs(omega) < 1e-300) {
            rep.iterations     = iter + 1;
            finish_with_actual_residual(rep, A, b, x, bnorm, false,
                                        "breakdown_omega");
            return rep;
        }
        rho_prev = rho;
    }

    rep.iterations     = req.max_iter;
    finish_with_actual_residual(rep, A, b, x, bnorm, false,
                                "maximum_iterations_reached");
    return rep;
}

SolveReport DummyCIMSolver::solve(const SolveRequest &req)
{
    // TODO: 未来在此接入 CIM/QUBO 后端。
    // 现阶段只是把控制流打到 BiCGSTAB，保证程序端到端可运行，
    // 但**求解调用点已经是 ILinearSolver::solve**，替换后无需改动上层。
    SolveReport rep = fallback_.solve(req);
    rep.solver_name = name();
    return rep;
}

std::unique_ptr<ILinearSolver> make_solver(SolverKind kind)
{
    switch (kind) {
        case SolverKind::BiCGSTAB : return std::unique_ptr<ILinearSolver>(new BiCGSTABSolver());
        case SolverKind::DummyCIM : return std::unique_ptr<ILinearSolver>(new DummyCIMSolver());
    }
    return std::unique_ptr<ILinearSolver>(new BiCGSTABSolver());
}

} // namespace femla
