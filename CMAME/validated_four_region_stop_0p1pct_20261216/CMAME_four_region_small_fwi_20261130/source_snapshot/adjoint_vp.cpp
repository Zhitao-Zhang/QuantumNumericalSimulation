#include "adjoint_vp.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cmame {
namespace {
using Vec = std::vector<double>;

femla::SparseMatrixCSR transpose(const femla::SparseMatrixCSR& a)
{
    femla::SparseMatrixCSR t;
    t.n=a.n; t.rowptr.assign(a.n+1,0); t.diag=a.diag;
    t.colind.resize(a.nnz()); t.values.resize(a.nnz());
    for (int j:a.colind) ++t.rowptr[j+1];
    for (int i=0;i<a.n;++i) t.rowptr[i+1]+=t.rowptr[i];
    auto next=t.rowptr;
    for (int i=0;i<a.n;++i) for (int k=a.rowptr[i];k<a.rowptr[i+1];++k) {
        const int at=next[a.colind[k]]++;
        t.colind[at]=i; t.values[at]=a.values[k];
    }
    return t;
}

long double dot(const Vec& x,const Vec& y)
{
    if (x.size()!=y.size()) throw std::logic_error("dot shape mismatch");
    long double s=0;
    for (std::size_t i=0;i<x.size();++i) s+=static_cast<long double>(x[i])*y[i];
    return s;
}

double error(long double a,long double b)
{
    return static_cast<double>(std::fabs(a-b)/std::max({std::fabs(a),std::fabs(b),1e-300L}));
}

Vec test_vector(std::size_t n,int seed)
{
    Vec x(n);
    for (std::size_t i=0;i<n;++i)
        x[i]=std::sin((i+1)*(0.031+seed*0.007))+0.37*std::cos((i+1)*(0.057+seed*0.011));
    return x;
}

void solve(const femla::SparseMatrixCSR& a,const Vec& rhs,Vec& x,
           femla::BiCGSTABSolver& solver,const ForwardOptions& options,ShotResult& metrics)
{
    femla::SolveRequest req;
    req.A=&a; req.b=&rhs; req.x=&x; req.use_initial_guess=true;
    req.tol=options.solver_tol; req.max_iter=options.solver_max_iter;
    const auto report=solver.solve(req);
    if (!report.success || !std::isfinite(report.final_residual))
        throw std::runtime_error("adjoint pipeline solve failed: "+report.reason);
    metrics.max_relative_residual=std::max(metrics.max_relative_residual,report.final_residual);
    metrics.total_iterations+=report.iterations;
    metrics.max_iterations=std::max(metrics.max_iterations,report.iterations);
}

void reverse_commit(const femasm::ElastSystem& sys,const Vec& bx,const Vec& bz,Vec& bu)
{
    for (std::size_t ie=0;ie<sys.pml_elements.size();++ie) {
        const auto& e=sys.pml_elements[ie];
        for (int c=0;c<2;++c) for (int j=0;j<3;++j)
            bu[e.nodes[j]+c*femcfg::Nnodes]+=e.grad_x[j]*e.coeff.bx*bx[2*ie+c]
                                                 +e.grad_z[j]*e.coeff.bz*bz[2*ie+c];
    }
}

// Accumulate H^T*bh into the PREPARED memories.
void reverse_force(const femasm::ElastSystem& sys,const Vec& bh,Vec& bx,Vec& bz)
{
    for (std::size_t ie=0;ie<sys.pml_elements.size();++ie) {
        const auto& e=sys.pml_elements[ie];
        for (int c=0;c<2;++c) {
            double gx=0,gz=0;
            for (int j=0;j<3;++j) {
                const double value=bh[e.nodes[j]+c*femcfg::Nnodes];
                gx+=e.grad_x[j]*value; gz+=e.grad_z[j]*value;
            }
            bx[2*ie+c]+=e.area*(c==0?e.longitudinal:e.shear)*gx;
            bz[2*ie+c]+=e.area*(c==0?e.shear:e.longitudinal)*gz;
        }
    }
}

void reverse_prepare(const femasm::ElastSystem& sys,Vec& bx,Vec& bz,Vec& bu)
{
    reverse_commit(sys,bx,bz,bu);
    for (std::size_t ie=0;ie<sys.pml_elements.size();++ie) for (int c=0;c<2;++c) {
        bx[2*ie+c]*=sys.pml_elements[ie].coeff.ax;
        bz[2*ie+c]*=sys.pml_elements[ie].coeff.az;
    }
}

double divergence(const femmesh::Triangle& t,const Vec& u)
{
    double s=0;
    for (int j=0;j<3;++j)
        s+=t.dN_dx[j]*u[t.nodes[j]]+t.dN_dz[j]*u[t.nodes[j]+femcfg::Nnodes];
    return s;
}

std::map<std::string,double> primitive_checks(const femasm::ElastSystem& sys,
    const femmesh::Mesh& mesh,const std::vector<PointStencil>& stencils,const std::vector<int>& offsets)
{
    std::map<std::string,double> out;
    const Vec x=test_vector(femcfg::Ntot,1),y=test_vector(femcfg::Ntot,2);
    for (auto item:{std::make_pair("A",&sys.A),std::make_pair("K_eff",&sys.K_eff),std::make_pair("C",&sys.C)}) {
        Vec ax,aty;
        item.second->multiply(x,ax); transpose(*item.second).multiply(y,aty);
        out[std::string(item.first)+"_transpose"]=error(dot(ax,y),dot(x,aty));
    }
    std::vector<femla::RowMap> rows(3);
    rows[0][0]=2; rows[0][1]=7; rows[1][2]=-3; rows[2][0]=0.5; rows[2][2]=4;
    femla::SparseMatrixCSR nonsym; nonsym.build_from_rows(3,rows);
    Vec ax,aty,xx={1,2,-4},yy={-3,0.7,5};
    nonsym.multiply(xx,ax); transpose(nonsym).multiply(yy,aty);
    out["nonsymmetric_CSR_transpose"]=error(dot(ax,yy),dot(xx,aty));

    const std::size_t count=2*sys.pml_elements.size();
    Vec px=test_vector(count,3),pz=test_vector(count,4),qx=test_vector(count,5),qz=test_vector(count,6);
    Vec oldpx=px,oldpz=pz,h,bu(femcfg::Ntot,0),bpx=qx,bpz=qz;
    femasm::pml_update_force(sys,x,px,pz,h);
    reverse_force(sys,y,bpx,bpz); reverse_prepare(sys,bpx,bpz,bu);
    out["PML_prepare_force_transpose"]=error(dot(px,qx)+dot(pz,qz)+dot(h,y),
        dot(x,bu)+dot(oldpx,bpx)+dot(oldpz,bpz));
    px=oldpx; pz=oldpz; bu.assign(femcfg::Ntot,0);
    femasm::pml_commit_state(sys,x,px,pz); reverse_commit(sys,qx,qz,bu);
    out["PML_commit_transpose"]=error(dot(px,qx)+dot(pz,qz),dot(x,bu)+dot(oldpx,qx)+dot(oldpz,qz));

    auto points=stencils;
    auto offs=offsets;
    // Exercise barycentric scatter away from nodes and on the free surface too.
    const double xmax=(femcfg::Nx-1)*femcfg::dx,zmax=(femcfg::Nz-1)*femcfg::dz;
    points.push_back(locate_point(mesh,std::min(120.37,0.413*xmax),
                                  std::min(80.41,0.437*zmax))); offs.push_back(femcfg::off_uz);
    points.push_back(locate_point(mesh,std::min(200.37,0.571*xmax),0)); offs.push_back(femcfg::off_ux);
    const Vec q=test_vector(points.size(),7);
    Vec sampled(points.size(),0),scatter(femcfg::Ntot,0);
    for (std::size_t c=0;c<points.size();++c) for (int j=0;j<points[c].count;++j) {
        const int i=offs[c]+points[c].nodes[j];
        sampled[c]+=points[c].weights[j]*x[i];
        scatter[i]+=points[c].weights[j]*q[c];
    }
    out["receiver_interpolation_transpose"]=error(dot(sampled,q),dot(x,scatter));
    return out;
}
}

AdjointResult evaluate_vp_adjoint(const femmat::ModelInput& model,
    const std::vector<int>& active_cells,const RunConfig& acquisition,
    const std::vector<std::vector<double>>& data_duals,const Vec& observation,
    const ForwardOptions& options)
{
    model.validate(); validate_acquisition(acquisition,false);
    if (acquisition.shots.size()!=1 || options.write_output || options.save_snapshots)
        throw std::invalid_argument("adjoint requires one in-memory shot");
    if (!std::isfinite(options.solver_tol) || options.solver_tol<=0 || options.solver_max_iter<1 ||
        (options.expected_nt && options.expected_nt!=femcfg::Ntime) ||
        (options.expected_dt && options.expected_dt!=femcfg::dt))
        throw std::invalid_argument("invalid adjoint time/solver contract");
    const bool free_top=acquisition.top_boundary==TopBoundary::FreeSurface;
    femmat::ParameterMap guard(model,active_cells,free_top);
    (void)guard;
    std::vector<bool> active(model.vp.size(),false);
    for (int i:active_cells) {
        if (active[i]) throw std::invalid_argument("duplicate active cell");
        active[i]=true;
    }
    femmesh::Mesh mesh(false); femmat::Material material(model);
    femasm::ElastSystem sys;
    femasm::build_system(mesh,material,femcfg::dt,free_top,sys,false);
    const auto at=transpose(sys.A),kt=transpose(sys.K_eff),ct=transpose(sys.C);
    const auto& shot=acquisition.shots.front();
    if (std::fabs(source_wavelet(0,shot.source))>1e-4)
        throw std::invalid_argument("non-negligible initial wavelet");
    const auto source=build_source_stencil(mesh,shot.source);
    std::vector<PointStencil> stencils;
    std::vector<int> offsets;
    AdjointResult out;
    for (const auto& r:shot.receivers) for (auto c:r.components) {
        if (c!=Component::Vx && c!=Component::Vz)
            throw std::invalid_argument("adjoint supports only vx/vz");
        stencils.push_back(locate_point(mesh,r.x,r.z));
        offsets.push_back(c==Component::Vx?femcfg::off_ux:femcfg::off_uz);
        ChannelInfo info; info.receiver_id=r.id; info.x=r.x; info.z=r.z; info.component=c;
        out.prediction.channels.push_back(info);
    }
    const std::size_t nc=stencils.size(),ns=femcfg::Ntime*nc;
    auto duals=data_duals;
    for (const auto& q:duals) {
        if (q.size()!=ns) throw std::invalid_argument("data dual shape mismatch");
        for (double x:q) if (!std::isfinite(x)) throw std::invalid_argument("nonfinite data dual");
    }
    if (!observation.empty()) {
        if (observation.size()!=ns) throw std::invalid_argument("observation shape mismatch");
        for (double x:observation) if (!std::isfinite(x)) throw std::invalid_argument("nonfinite observation");
        if (!(dot(observation,observation)>0)) throw std::invalid_argument("zero observation norm");
    }
    if (duals.empty() && observation.empty()) throw std::invalid_argument("no data dual");
    out.primitive_errors=primitive_checks(sys,mesh,stencils,offsets);
    std::vector<const femmesh::Triangle*> triangles;
    for (const auto& t:mesh.triangles) if (active[t.cell_id]) triangles.push_back(&t);
    if (triangles.size()>std::numeric_limits<std::size_t>::max()/femcfg::Ntime/sizeof(double))
        throw std::runtime_error("adjoint tape too large");
    // Only div(u_new) on active triangles is needed for the Vp contraction.
    Vec tape(triangles.size()*femcfg::Ntime,0);
    out.tape_bytes=tape.size()*sizeof(double);
    auto& prediction=out.prediction;
    prediction.shot_id=shot.source.id; prediction.time.resize(femcfg::Ntime);
    prediction.source_values.resize(femcfg::Ntime); prediction.samples.assign(ns,0);
    prediction.source_values[0]=shot.source.amplitude*source_wavelet(0,shot.source);
    const int n=femcfg::Ntot;
    Vec u(n,0),v(n,0),a(n,0),up(n),vp(n),force(n),ku(n),cv(n),rhs(n),px,pz,h;
    femla::BiCGSTABSolver solver;
    const double dt=sys.dt,bd=sys.beta*dt*dt,gd=sys.gamma*dt;
    const double ca=dt*dt*(0.5-sys.beta),cvp=dt*(1-sys.gamma);
    prediction.initial_state=initialize_zero_state_acceleration(
        sys,source,prediction.source_values[0],solver,options.initial_acceleration,
        options.solver_tol,options.solver_max_iter,shot.source.id,a);
    // a0 has zero derivative for this fixed-rho/source Vp contract.
    for (int it=1;it<femcfg::Ntime;++it) {
        const double time=it*dt;
        prediction.time[it]=time;
        const double load=shot.source.amplitude*source_wavelet(time,shot.source);
        prediction.source_values[it]=load;
        femasm::assemble_source_force(source.dofs,source.coefficients,load,force);
        for (int i=0;i<n;++i) { up[i]=u[i]+dt*v[i]+ca*a[i]; vp[i]=v[i]+cvp*a[i]; }
        femasm::pml_update_force(sys,u,px,pz,h);
        sys.K_eff.multiply(up,ku); sys.C.multiply(vp,cv);
        for (int i=0;i<n;++i) rhs[i]=force[i]-cv[i]-ku[i]-h[i];
        solve(sys.A,rhs,a,solver,options,prediction);
        for (int i=0;i<n;++i) { u[i]=up[i]+bd*a[i]; v[i]=vp[i]+gd*a[i]; }
        femasm::pml_commit_state(sys,u,px,pz);
        for (std::size_t j=0;j<triangles.size();++j)
            tape[it*triangles.size()+j]=divergence(*triangles[j],u);
        for (std::size_t c=0;c<nc;++c) for (int j=0;j<stencils[c].count;++j)
            prediction.samples[it*nc+c]+=stencils[c].weights[j]*v[offsets[c]+stencils[c].nodes[j]];
    }
    for (double value:prediction.samples)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite adjoint prediction");
    if (!observation.empty()) {
        const long double den=dot(observation,observation);
        Vec q(ns);
        for (std::size_t i=0;i<ns;++i) q[i]=static_cast<double>((prediction.samples[i]-observation[i])/den);
        duals.push_back(std::move(q));
    }
    for (const auto& q:duals) {
        Vec bu(n,0),bv(n,0),ba(n,0),bup(n),bvp(n),bl(n,0),buold(n),minus(n);
        Vec bpx(2*sys.pml_elements.size(),0),bpz(bpx.size(),0);
        std::vector<long double> gradient(model.vp.size(),0);
        ShotResult metrics;
        for (int it=femcfg::Ntime-1;it>=1;--it) {
            for (std::size_t c=0;c<nc;++c) for (int j=0;j<stencils[c].count;++j)
                bv[offsets[c]+stencils[c].nodes[j]]+=stencils[c].weights[j]*q[it*nc+c];
            reverse_commit(sys,bpx,bpz,bu);
            for (int i=0;i<n;++i) {
                bup[i]=bu[i]; bvp[i]=bv[i]; rhs[i]=ba[i]+bd*bu[i]+gd*bv[i];
            }
            solve(at,rhs,bl,solver,options,metrics);
            // -lambda^T dK*u_new includes the parameter dependence of A too.
            for (std::size_t j=0;j<triangles.size();++j) {
                const auto& t=*triangles[j];
                gradient[t.cell_id]-=static_cast<long double>(t.A)*2*model.rho[t.cell_id]*model.vp[t.cell_id]
                    *divergence(t,bl)*tape[it*triangles.size()+j];
            }
            kt.multiply(bl,ku); ct.multiply(bl,cv);
            for (int i=0;i<n;++i) { bup[i]-=ku[i]; bvp[i]-=cv[i]; minus[i]=-bl[i]; }
            reverse_force(sys,minus,bpx,bpz);
            buold.assign(n,0); reverse_prepare(sys,bpx,bpz,buold);
            for (int i=0;i<n;++i) {
                buold[i]+=bup[i]; bv[i]=dt*bup[i]+bvp[i]; ba[i]=ca*bup[i]+cvp*bvp[i];
            }
            bu.swap(buold);
        }
        Vec g(model.vp.size());
        for (std::size_t i=0;i<g.size();++i) {
            g[i]=static_cast<double>(gradient[i]);
            if (!std::isfinite(g[i])) throw std::runtime_error("nonfinite adjoint gradient");
        }
        out.cell_gradients.push_back(std::move(g)); out.reverse_metrics.push_back(metrics);
    }
    return out;
}
}
