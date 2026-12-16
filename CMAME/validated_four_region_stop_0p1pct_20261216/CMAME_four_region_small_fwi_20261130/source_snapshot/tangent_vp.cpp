#include "tangent_vp.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cmame {
namespace {
femla::SparseMatrixCSR stiffness_direction(const femmesh::Mesh& mesh,
    const femmat::ModelInput& model, const std::vector<double>& direction, bool free_top)
{
    if (direction.size() != model.vp.size())
        throw std::invalid_argument("Vp direction size differs from model");
    std::vector<int> active;
    for (std::size_t i=0; i<direction.size(); ++i) {
        if (!std::isfinite(direction[i])) throw std::invalid_argument("nonfinite direction");
        if (direction[i]!=0.0) active.push_back(static_cast<int>(i));
    }
    if (!active.empty()) {
        femmat::ParameterMap guard(model, active, free_top);
        (void)guard;
    }
    std::vector<femla::RowMap> rows(femcfg::Ntot);
    for (const auto& t: mesh.triangles) {
        const int cell=t.cell_id;
        const double dl=2.0*model.rho[cell]*model.vp[cell]*direction[cell];
        if (dl==0.0) continue;
        // dD = d(lambda) * [1,1,0]^T [1,1,0]; dK is rank one per triangle.
        for (int a=0; a<3; ++a) for (int ca=0; ca<2; ++ca) {
            const int i=t.nodes[a]+ca*femcfg::Nnodes;
            const double gi=ca==0 ? t.dN_dx[a] : t.dN_dz[a];
            for (int b=0; b<3; ++b) for (int cb=0; cb<2; ++cb) {
                const int j=t.nodes[b]+cb*femcfg::Nnodes;
                const double gj=cb==0 ? t.dN_dx[b] : t.dN_dz[b];
                rows[i][j]+=t.A*dl*gi*gj;
            }
        }
    }
    femla::SparseMatrixCSR dk;
    dk.build_from_rows(femcfg::Ntot, rows);
    return dk;
}

void solve(const femasm::ElastSystem& system, const std::vector<double>& rhs,
           std::vector<double>& a, femla::BiCGSTABSolver& solver,
           const ForwardOptions& options, ShotResult& metrics)
{
    femla::SolveRequest req;
    req.A=&system.A; req.b=&rhs; req.x=&a; req.use_initial_guess=true;
    req.tol=options.solver_tol; req.max_iter=options.solver_max_iter;
    const auto report=solver.solve(req);
    if (!report.success || !std::isfinite(report.final_residual))
        throw std::runtime_error("tangent propagation solve failed: "+report.reason);
    metrics.max_relative_residual=std::max(metrics.max_relative_residual,report.final_residual);
    metrics.total_iterations+=report.iterations;
    metrics.max_iterations=std::max(metrics.max_iterations,report.iterations);
}
}

TangentResult evaluate_vp_tangent(const femmat::ModelInput& model,
    const std::vector<double>& direction, const RunConfig& acquisition,
    const ForwardOptions& options)
{
    model.validate(); validate_acquisition(acquisition, false);
    if (acquisition.shots.size()!=1 || options.write_output || options.save_snapshots)
        throw std::invalid_argument("first tangent API requires one in-memory shot");
    if (!std::isfinite(options.solver_tol) || options.solver_tol<=0 || options.solver_max_iter<1)
        throw std::invalid_argument("invalid solver options");
    femmesh::Mesh mesh(false); femmat::Material material(model);
    femasm::ElastSystem sys;
    const bool free_top=acquisition.top_boundary==TopBoundary::FreeSurface;
    femasm::build_system(mesh, material, femcfg::dt, free_top, sys, false);
    const auto dk=stiffness_direction(mesh,model,direction,free_top);
    const auto& shot=acquisition.shots.front();
    if (std::fabs(source_wavelet(0,shot.source))>1e-4)
        throw std::invalid_argument("non-negligible initial wavelet");
    const auto source=build_source_stencil(mesh,shot.source);
    std::vector<PointStencil> stencils;
    std::vector<int> offsets;
    TangentResult out;
    for (const auto& receiver: shot.receivers) {
        const auto stencil=locate_point(mesh,receiver.x,receiver.z);
        for (const auto component: receiver.components) {
            if (component!=Component::Vx && component!=Component::Vz)
                throw std::invalid_argument("first tangent API supports only vx/vz");
            stencils.push_back(stencil);
            offsets.push_back(component==Component::Vx ? femcfg::off_ux : femcfg::off_uz);
            ChannelInfo info;
            info.receiver_id=receiver.id; info.x=receiver.x; info.z=receiver.z;
            info.component=component;
            out.prediction.channels.push_back(info);
        }
    }
    out.derivative.channels=out.prediction.channels;
    const std::size_t nc=stencils.size();
    for (ShotResult* result: {&out.prediction,&out.derivative}) {
        result->shot_id=shot.source.id;
        result->time.resize(femcfg::Ntime);
        result->source_values.assign(femcfg::Ntime,0);
        result->samples.assign(femcfg::Ntime*nc,0);
    }
    const int n=femcfg::Ntot;
    std::vector<double> u(n,0),v(n,0),a(n,0),up(n),vp(n),force(n),ku(n),cv(n),rhs(n);
    std::vector<double> du(n,0),dv(n,0),da(n,0),dup(n),dvp(n),dku(n),dcv(n),drhs(n),dforce(n);
    std::vector<double> px,pz,h, dpx,dpz,dh;
    femla::BiCGSTABSolver solver;
    const double dt=sys.dt, bd=sys.beta*dt*dt, gd=sys.gamma*dt;
    out.prediction.source_values[0]=shot.source.amplitude*source_wavelet(0,shot.source);
    out.prediction.initial_state=initialize_zero_state_acceleration(
        sys,source,out.prediction.source_values[0],solver,options.initial_acceleration,
        options.solver_tol,options.solver_max_iter,shot.source.id,a);
    // Fixed rho/source, non-PML Vp only: delta M=delta f0=0, hence da0=0.
    for (int it=1; it<femcfg::Ntime; ++it) {
        const double time=it*dt;
        out.prediction.time[it]=out.derivative.time[it]=time;
        const double load=shot.source.amplitude*source_wavelet(time,shot.source);
        out.prediction.source_values[it]=load;
        femasm::assemble_source_force(source.dofs,source.coefficients,load,force);
        for (int i=0;i<n;++i) {
            up[i]=u[i]+dt*v[i]+dt*dt*(0.5-sys.beta)*a[i];
            vp[i]=v[i]+dt*(1-sys.gamma)*a[i];
            dup[i]=du[i]+dt*dv[i]+dt*dt*(0.5-sys.beta)*da[i];
            dvp[i]=dv[i]+dt*(1-sys.gamma)*da[i];
        }
        femasm::pml_update_force(sys,u,px,pz,h);
        femasm::pml_update_force(sys,du,dpx,dpz,dh);
        sys.K_eff.multiply(up,ku); sys.C.multiply(vp,cv);
        for (int i=0;i<n;++i) rhs[i]=force[i]-cv[i]-ku[i]-h[i];
        solve(sys,rhs,a,solver,options,out.prediction);
        for (int i=0;i<n;++i) { u[i]=up[i]+bd*a[i]; v[i]=vp[i]+gd*a[i]; }
        // -dK*u_new includes both -dK*u_pred and -dA*a_new, dA=beta*dt^2*dK.
        dk.multiply(u,dforce);
        sys.K_eff.multiply(dup,dku); sys.C.multiply(dvp,dcv);
        for (int i=0;i<n;++i) drhs[i]=-dcv[i]-dku[i]-dh[i]-dforce[i];
        solve(sys,drhs,da,solver,options,out.derivative);
        for (int i=0;i<n;++i) { du[i]=dup[i]+bd*da[i]; dv[i]=dvp[i]+gd*da[i]; }
        femasm::pml_commit_state(sys,u,px,pz);
        femasm::pml_commit_state(sys,du,dpx,dpz);
        for (std::size_t c=0;c<nc;++c) {
            double sample=0,derivative=0;
            for (int j=0;j<stencils[c].count;++j) {
                const int i=offsets[c]+stencils[c].nodes[j];
                sample+=stencils[c].weights[j]*v[i];
                derivative+=stencils[c].weights[j]*dv[i];
            }
            if (!std::isfinite(sample)||!std::isfinite(derivative))
                throw std::runtime_error("nonfinite tangent samples");
            out.prediction.samples[it*nc+c]=sample;
            out.derivative.samples[it*nc+c]=derivative;
        }
    }
    return out;
}
}
