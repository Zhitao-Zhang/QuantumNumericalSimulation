#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <string_view>
#include <unordered_map>
#include "neighbors.h"

#include "forward_api.h"

namespace gpu {
constexpr int n = femcfg::Ntot;

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS failure " + std::to_string(status));
}

// One ownership scope per shot or reverse pass. No allocations in the time loop.
class Storage {
    std::vector<void*> buffers;
public:
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage() { for (auto p : buffers) cudaFree(p); }

    template<class T = double>
    T* allocate(size_t count = n) {
        if (!count) return nullptr;
        T* p;
        check(cudaMalloc(&p, sizeof(T)*count));
        buffers.push_back(p);
        check(cudaMemset(p, 0, sizeof(T)*count));
        return p;
    }

    template<class T>
    T* upload(const std::vector<T>& host) {
        auto p = allocate<T>(host.size());
        if (p) check(cudaMemcpy(p, host.data(), host.size()*sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

template<class F>
__global__ void kernel(int count, F f) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) f(i);
}

template<class F>
void each(int count, F f) {
    if (!count) return;
    kernel<<<(count+255)/256, 256>>>(count, f);
    check(cudaGetLastError());
}

struct Matrix {
    struct Pattern { double weights[18]; };
    const int* index;
    const Pattern* patterns;

    Matrix(Storage& mem, const femla::SparseMatrixCSR& a) {
        if (a.n != n) throw std::invalid_argument("unexpected FEM matrix size");
        std::vector<int> ids(n);
        std::vector<Pattern> unique;
        unique.reserve(n);  // Keep the byte views valid until upload.
        std::unordered_map<std::string_view,int> lookup;
        for (int i=0; i<n; ++i) {
            unique.push_back({});
            auto& row = unique.back();
            for (int k=a.rowptr[i]; k<a.rowptr[i+1]; ++k) {
                const int j = a.colind[k];
                const int slot = p1::slot(i,j) + 9*(j/femcfg::Nnodes);
                row.weights[slot] = a.values[k];
            }
            std::string_view bytes(reinterpret_cast<const char*>(row.weights),sizeof(row.weights));
            auto it = lookup.emplace(bytes, int(unique.size()-1));
            ids[i] = it.first->second;
            if (!it.second) unique.pop_back();
        }
        index = mem.upload(ids);
        patterns = mem.upload(unique);
    }

    __device__ double row(int i, const double* x) const {
        constexpr int nodes = femcfg::Nnodes;
        const auto& weights = patterns[index[i]].weights;
        double sum = 0;
        // Ascending column order, including zero padding at mesh boundaries.
        #pragma unroll
        for (int k=0; k<18; ++k) {
            const int j = i%nodes + (k/9)*nodes + (k%9/3-1)*femcfg::Nx + k%3-1;
            if (unsigned(j) < unsigned(n)) sum += weights[k] * x[j];
        }
        return sum;
    }
};

class Solver {
    cublasHandle_t blas;
    const double *diag;
    double *r, *shadow, *p, *v, *s, *t, *ph, *sh;
    double dot(const double* x, const double* y) {
        double value;
        check(cublasDdot(blas, n, x, 1, y, 1, &value));
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite BiCGSTAB dot product");
        return value;
    }
public:
    Solver(Storage& mem, const femla::SparseMatrixCSR& a)
        : diag(mem.upload(a.diag)), r(mem.allocate()), shadow(mem.allocate()),
          p(mem.allocate()), v(mem.allocate()), s(mem.allocate()), t(mem.allocate()),
          ph(mem.allocate()), sh(mem.allocate()) {
        for (double d : a.diag)
            if (!std::isfinite(d) || !d) throw std::runtime_error("invalid Jacobi diagonal");
        check(cublasCreate(&blas));
    }
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;
    ~Solver() { cublasDestroy(blas); }

    void solve(Matrix A, const double* rhs, double* x, const cmame::ForwardOptions& opts,
               cmame::ShotResult& metrics);
};

inline void Solver::solve(Matrix A, const double* rhs, double* x,
                          const cmame::ForwardOptions& opts, cmame::ShotResult& metrics) {
    // Capture device pointers only. The solver and cuBLAS handle live on the host.
    auto R=r, P=p, V=v, S=s, T=t, PH=ph, SH=sh, R0=shadow;
    auto D=diag;
    double scale = std::sqrt(dot(rhs, rhs));
    if (!scale) scale = 1;
    each(n, [=] __device__ (int i) {
        R0[i] = R[i] = rhs[i] - A.row(i, x);
        P[i] = V[i] = 0;
    });
    double previous=1, alpha=1, omega=1;
    double rr = dot(r, r);
    int iterations = 0;
    bool converged = std::sqrt(rr)/scale <= opts.solver_tol;
    while (!converged && iterations < opts.solver_max_iter) {
        ++iterations;
        double rho = iterations == 1 ? rr : dot(shadow, r);
        if (std::abs(rho) < 1e-300) {
            each(n, [=] __device__ (int i) {
                R0[i] = R[i];
                P[i] = V[i] = 0;
            });
            rho = rr;
            previous = alpha = omega = 1;
        }
        double beta = (rho/previous)*(alpha/omega);
        each(n, [=] __device__ (int i) {
            P[i] = R[i] + beta*(P[i] - omega*V[i]);
            PH[i] = P[i]/D[i];
        });
        each(n, [=] __device__ (int i) { V[i] = A.row(i, PH); });
        double denom = dot(shadow, v);
        if (std::abs(denom) < 1e-300) throw std::runtime_error("breakdown_r0v");
        alpha = rho/denom;
        each(n, [=] __device__ (int i) {
            S[i] = R[i] - alpha*V[i];
            SH[i] = S[i]/D[i];
        });
        if (std::sqrt(dot(s,s))/scale < opts.solver_tol) {
            each(n, [=] __device__ (int i) { x[i] += alpha*PH[i]; });
            converged = true;
            break;
        }
        each(n, [=] __device__ (int i) { T[i] = A.row(i, SH); });
        double tt = dot(t,t);
        if (tt < 1e-300) throw std::runtime_error("breakdown_tt");
        omega = dot(t,s)/tt;
        each(n, [=] __device__ (int i) {
            x[i] += alpha*PH[i] + omega*SH[i];
            R[i] = S[i] - omega*T[i];
        });
        rr = dot(r,r);
        converged = std::sqrt(rr)/scale < opts.solver_tol;
        if (!converged && std::abs(omega) < 1e-300) throw std::runtime_error("breakdown_omega");
        previous = rho;
    }
    if (!converged) throw std::runtime_error("maximum_iterations_reached");
    each(n, [=] __device__ (int i) { R[i] = rhs[i] - A.row(i, x); });
    double residual = std::sqrt(dot(r,r))/scale;
    if (!(residual <= 1.01*opts.solver_tol)) throw std::runtime_error("true residual exceeds tolerance");
    metrics.max_relative_residual = std::max(metrics.max_relative_residual, residual);
    metrics.total_iterations += iterations;
    metrics.max_iterations = std::max(metrics.max_iterations, iterations);
}
}
