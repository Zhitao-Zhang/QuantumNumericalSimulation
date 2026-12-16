#pragma once
#include "wave.cuh"
// Reuse the archived internal transpose, validation, and stiffness routines
// in this translation unit without changing the frozen CPU sources.
#include "adjoint_vp.cpp"
#include "tangent_vp.cpp"

namespace gpu {
using namespace cmame;
using Vector = std::vector<double>;
using Triangle = femmesh::Triangle;
constexpr int nt = femcfg::Ntime;

__device__ double div_u(const Triangle& t, const double* u) {
    double sum=0;
    for (int j=0; j<3; ++j)
        sum+=t.dN_dx[j]*u[t.nodes[j]]+t.dN_dz[j]*u[t.nodes[j]+nodes];
    return sum;
}

struct Receivers {
    const PointStencil* points;
    const int* offsets;
    int count;

    void sample(int it, const double* field, double* traces) const {
        auto rec=*this;
        each(count, [=] __device__ (int c) {
            const auto& p=rec.points[c];
            double sum=0;
            for (int j=0; j<p.count; ++j)
                sum+=p.weights[j]*field[rec.offsets[c]+p.nodes[j]];
            traces[it*rec.count+c]=sum;
        });
    }

    void scatter(int it, const double* dual, double* field) const {
        auto rec=*this;
        // Six channels. Serialize overlapping stencils in the CPU order.
        each(1, [=] __device__ (int) {
            for (int c=0; c<rec.count; ++c) {
                const auto& p=rec.points[c];
                for (int j=0; j<p.count; ++j)
                    field[rec.offsets[c]+p.nodes[j]]+=p.weights[j]*dual[it*rec.count+c];
            }
        });
    }
};

inline void download(Vector& host, const double* p) {
    check(cudaMemcpy(host.data(),p,host.size()*sizeof(double),cudaMemcpyDeviceToHost));
    for (double v : host)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite CUDA output");
}

// The four-region driver supplies a single free-surface shot, fixed time grid,
// and either an empty observation (forward/tangent) or an objective dual.
inline AdjointResult simulate(const femmat::ModelInput& model, const std::vector<int>& active,
                             const RunConfig& config, const ForwardOptions& opts,
                             std::vector<Vector> duals, const Vector& observation,
                             const Vector& direction, ShotResult* derivative) {
    validate_acquisition(config,false);
    if (config.shots.size()!=1 || config.top_boundary!=TopBoundary::FreeSurface ||
        opts.expected_nt!=nt || opts.expected_dt!=dt || !(opts.solver_tol>0) ||
        opts.solver_max_iter<1) throw std::invalid_argument("invalid GPU shot contract");
    const auto& shot=config.shots.front();
    const bool backward=!observation.empty();
    femmat::ParameterMap guard(model,active,true);
    femmesh::Mesh mesh(false);
    femasm::ElastSystem sys;
    femasm::build_system(mesh,femmat::Material(model),dt,true,sys,false);
    const auto source=build_source_stencil(mesh,shot.source);
    AdjointResult result;
    auto& pred=result.prediction;
    std::vector<PointStencil> points;
    std::vector<int> offsets;
    for (auto& receiver : shot.receivers) for (auto c : receiver.components) {
        if (c!=Component::Vx && c!=Component::Vz) throw std::invalid_argument("expected velocity");
        points.push_back(locate_point(mesh,receiver.x,receiver.z));
        offsets.push_back(c==Component::Vx ? femcfg::off_ux : femcfg::off_uz);
        pred.channels.push_back({receiver.id,c,receiver.x,receiver.z});
    }
    const int ns=nt*points.size();
    pred.shot_id=shot.source.id;
    pred.samples.resize(ns);
    pred.time.resize(nt);
    pred.source_values.resize(nt);
    for (int it=0; it<nt; ++it) {
        pred.time[it]=it*dt;
        pred.source_values[it]=shot.source.amplitude*source_wavelet(it*dt,shot.source);
    }
    if (derivative) {
        *derivative=pred;
        derivative->source_values.assign(nt,0);
    }
    Vector initial, force;
    femla::BiCGSTABSolver initial_solver;
    pred.initial_state=initialize_zero_state_acceleration(sys,source,pred.source_values[0],
        initial_solver,opts.initial_acceleration,opts.solver_tol,opts.solver_max_iter,shot.source.id,initial);
    femasm::assemble_source_force(source.dofs,source.coefficients,1,force);

    std::vector<Triangle> triangles;
    if (backward) {
        result.primitive_errors=cmame::primitive_checks(sys,mesh,points,offsets);
        std::vector<bool> mask(model.vp.size());
        for (int i : active) mask.at(i)=true;
        for (const auto& t : mesh.triangles) if (mask[t.cell_id]) triangles.push_back(t);
    }
    Storage mem;
    Boundary boundary(mem,sys.pml_elements);
    Receivers receivers{mem.upload(points),mem.upload(offsets),int(points.size())};
    auto cells=mem.upload(triangles);
    size_t width=triangles.size();
    auto tape=mem.allocate(width*nt);
    result.tape_bytes=width*nt*sizeof(double);
    Solver solver(mem,sys.A);
    {
        Storage forward;
        Operators op(forward,sys.A,sys.K_eff,sys.C);
        Wave w(forward,boundary);
        check(cudaMemcpy(w.a,initial.data(),n*sizeof(double),cudaMemcpyHostToDevice));
        auto load=forward.upload(force);
        auto traces=forward.allocate(ns);
        std::unique_ptr<Wave> dw;
        std::unique_ptr<Matrix> dk;
        double *dforce=nullptr, *dtraces=nullptr;
        if (derivative) {
            dw.reset(new Wave(forward,boundary));
            dk.reset(new Matrix(forward,cmame::stiffness_direction(mesh,model,direction,true)));
            dforce=forward.allocate();
            dtraces=forward.allocate(ns);
        }
        for (int it=1; it<nt; ++it) {
            advance(op,solver,opts,pred,boundary,w,load,pred.source_values[it]);
            receivers.sample(it,w.v,traces);
            each(width, [=] __device__ (int j) { tape[it*width+j]=div_u(cells[j],w.u); });
            if (derivative) {
                Matrix dK=*dk;
                each(n, [=] __device__ (int i) { dforce[i]=dK.row(i,w.u); });
                advance(op,solver,opts,*derivative,boundary,*dw,dforce,-1);
                receivers.sample(it,dw->v,dtraces);
            }
        }
        download(pred.samples,traces);
        if (derivative) download(derivative->samples,dtraces);
    }
    if (!backward) return result;

    const long double den=cmame::dot(observation,observation);
    if (!(den>0) || observation.size()!=size_t(ns)) throw std::invalid_argument("invalid observation");
    duals.emplace_back(ns);
    for (int i=0; i<ns; ++i) duals.back()[i]=(pred.samples[i]-observation[i])/den;
    Operators transposed(mem,cmame::transpose(sys.A),cmame::transpose(sys.K_eff),cmame::transpose(sys.C));
    for (const auto& q : duals) {
        if (q.size()!=size_t(ns)) throw std::invalid_argument("invalid dual size");
        Storage pass;
        Wave w(pass,boundary);
        auto dual=pass.upload(q), lambda=pass.allocate(), products=pass.allocate(width);
        ShotResult metrics;
        for (int it=nt-1; it>=1; --it) {
            receivers.scatter(it,dual,w.v);
            reverse(transposed,solver,opts,metrics,boundary,w,lambda);
            each(width, [=] __device__ (int j) {
                products[j]-=div_u(cells[j],lambda)*tape[it*width+j];
            });
        }
        Vector contraction(width), gradient(model.vp.size());
        download(contraction,products);
        for (size_t j=0; j<width; ++j) {
            int i=triangles[j].cell_id;
            gradient[i]+=triangles[j].A*2*model.rho[i]*model.vp[i]*contraction[j];
            if (!std::isfinite(gradient[i])) throw std::runtime_error("nonfinite cell gradient");
        }
        result.cell_gradients.push_back(std::move(gradient));
        result.reverse_metrics.push_back(metrics);
    }
    return result;
}
}
