#pragma once
#include "bicgstab.cuh"

namespace gpu {
using Element = femasm::PmlElement;
constexpr int nodes = femcfg::Nnodes;
constexpr double dt = femcfg::dt;
constexpr double bd = femcfg::nm_beta*dt*dt, gd = femcfg::nm_gamma*dt;
constexpr double ca = dt*dt*(0.5-femcfg::nm_beta), cv = dt*(1-femcfg::nm_gamma);

struct Boundary {
    const Element* elements;
    const int *offset, *entries;
    int count;

    Boundary(Storage& mem, const std::vector<Element>& host)
        : elements(mem.upload(host)), count(2*host.size()) {
        // Gather in assembly order to avoid nondeterministic atomic sums.
        std::vector<int> rows(nodes+1), indices(3*host.size());
        for (const auto& e : host)
            for (int node : e.nodes) ++rows[node+1];
        for (int i=0; i<nodes; ++i) rows[i+1] += rows[i];
        offset = mem.upload(rows);
        for (int i=0; i<int(indices.size()); ++i)
            indices[rows[host[i/3].nodes[i%3]]++] = i;
        entries = mem.upload(indices);
    }

    __device__ double gather(int i, const double* x, const double* z, bool reverse) const {
        double sum = 0;
        int c=i/nodes;
        for (int j=offset[i%nodes]; j<offset[i%nodes+1]; ++j) {
            int index=entries[j], a=index%3, k=2*(index/3)+c;
            const Element& e=elements[index/3];
            if (reverse)
                sum += e.grad_x[a]*e.coeff.bx*x[k] + e.grad_z[a]*e.coeff.bz*z[k];
            else
                sum += e.area*(e.grad_x[a]*(c ? e.shear : e.longitudinal)*x[k]
                             + e.grad_z[a]*(c ? e.longitudinal : e.shear)*z[k]);
        }
        return sum;
    }
};

struct Wave {
    double *u, *v, *a, *x, *z;

    Wave(Storage& mem, Boundary b)
        : u(mem.allocate()), v(mem.allocate()), a(mem.allocate()),
          x(mem.allocate(b.count)), z(mem.allocate(b.count)) {}
};

enum class Phase { prepare, commit, reverse_force };

inline void update_memory(Boundary b, Wave w, const double* field, Phase phase) {
    each(b.count, [=] __device__ (int k) {
        const Element& e=b.elements[k/2];
        int c=k%2;
        double gx=0, gz=0;
        for (int j=0; j<3; ++j) {
            double value=field[e.nodes[j]+c*nodes];
            gx += e.grad_x[j]*value;
            gz += e.grad_z[j]*value;
        }
        if (phase == Phase::prepare) {
            w.x[k]=e.coeff.ax*w.x[k]+e.coeff.bx*gx;
            w.z[k]=e.coeff.az*w.z[k]+e.coeff.bz*gz;
        } else if (phase == Phase::commit) {
            w.x[k]+=e.coeff.bx*gx;
            w.z[k]+=e.coeff.bz*gz;
        } else {
            w.x[k]-=e.area*(c ? e.shear : e.longitudinal)*gx;
            w.z[k]-=e.area*(c ? e.longitudinal : e.shear)*gz;
        }
    });
}

struct Operators {
    Matrix A, K, C;
    double *rhs, *up, *vp;
    Operators(Storage& mem, const femla::SparseMatrixCSR& a, const femla::SparseMatrixCSR& k,
              const femla::SparseMatrixCSR& c)
        : A(mem,a), K(mem,k), C(mem,c), rhs(mem.allocate()), up(mem.allocate()), vp(mem.allocate()) {}
};

inline void advance(Operators op, Solver& solver, const cmame::ForwardOptions& opts,
                    cmame::ShotResult& metrics, Boundary b, Wave w,
                    const double* force, double load) {
    each(n, [=] __device__ (int i) {
        op.up[i]=w.u[i]+dt*w.v[i]+ca*w.a[i];
        op.vp[i]=w.v[i]+cv*w.a[i];
    });
    update_memory(b,w,w.u,Phase::prepare);
    each(n, [=] __device__ (int i) {
        op.rhs[i]=load*force[i]-op.C.row(i,op.vp)-op.K.row(i,op.up)-b.gather(i,w.x,w.z,false);
    });
    solver.solve(op.A,op.rhs,w.a,opts,metrics);
    each(n, [=] __device__ (int i) {
        w.u[i]=op.up[i]+bd*w.a[i];
        w.v[i]=op.vp[i]+gd*w.a[i];
    });
    update_memory(b,w,w.u,Phase::commit);
}

inline void reverse(Operators op, Solver& solver, const cmame::ForwardOptions& opts,
                    cmame::ShotResult& metrics, Boundary b, Wave w, double* lambda) {
    each(n, [=] __device__ (int i) {
        w.u[i]+=b.gather(i,w.x,w.z,true);
        op.rhs[i]=w.a[i]+bd*w.u[i]+gd*w.v[i];
    });
    solver.solve(op.A,op.rhs,lambda,opts,metrics);
    update_memory(b,w,lambda,Phase::reverse_force);
    each(n, [=] __device__ (int i) {
        double bu=w.u[i]-op.K.row(i,lambda), bv=w.v[i]-op.C.row(i,lambda);
        w.u[i]=b.gather(i,w.x,w.z,true)+bu;
        w.v[i]=dt*bu+bv;
        w.a[i]=ca*bu+cv*bv;
    });
    each(b.count, [=] __device__ (int k) {
        w.x[k]*=b.elements[k/2].coeff.ax;
        w.z[k]*=b.elements[k/2].coeff.az;
    });
}
}
