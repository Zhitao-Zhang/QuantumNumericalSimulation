#include "forward_api.h"
#include "fingerprint.h"
#include "seismogram_io.h"
#include <chrono>
#include <cmath>
#include <stdexcept>

#ifndef CMAME_BUILD_ID
#define CMAME_BUILD_ID "untracked_manual_build"
#endif

namespace cmame {
BuildInfo build_info()
{
    BuildInfo b;
    b.nx=femcfg::Nx; b.nz=femcfg::Nz; b.nt=femcfg::Ntime; b.nabs=femcfg::NABS;
    b.dx=femcfg::dx; b.dz=femcfg::dz; b.dt=femcfg::dt;
    b.end_time=(b.nt-1)*b.dt; b.beta=femcfg::nm_beta; b.gamma=femcfg::nm_gamma;
    b.mass_blend=femcfg::mass_blend; b.pml_vref=femcfg::V0_abs; b.pml_rc=femcfg::RC_abs;
    b.build_id=CMAME_BUILD_ID; b.compiler=__VERSION__;
#ifdef NO_UNION_JACK
    b.diagonal_pattern="same_diagonal";
#else
    b.diagonal_pattern="union_jack";
#endif
    return b;
}

std::string model_fingerprint(const femmat::ModelInput& model)
{
    model.validate();
    auto s=canonical_stream();
    s << "model_v1_cell_xfast_zdown_SI " << model.layout.nx << ' ' << model.layout.nz
      << ' ' << model.layout.dx << ' ' << model.layout.dz << ' '
      << model.layout.origin_x << ' ' << model.layout.origin_z << '\n';
    for (std::size_t i=0;i<model.vp.size();++i)
        s << model.vp[i] << ' ' << model.vs[i] << ' ' << model.rho[i] << '\n';
    return fingerprint(s.str());
}

std::string acquisition_fingerprint(const RunConfig& config)
{
    auto s=canonical_stream();
    s << "acquisition_v1 " << to_string(config.top_boundary) << '\n';
    for (const auto& shot:config.shots) {
        const auto& a=shot.source;
        s << a.id << ' ' << to_string(a.type) << ' ' << a.x << ' ' << a.z << ' '
          << a.amplitude << ' ' << a.f0 << ' ' << (a.t0<0.0?1.2/a.f0:a.t0)
          << ' ' << a.smooth_radius << ' ' << a.smooth_sigma << '\n';
        if (a.startup != SourceStartup::Legacy)
            s << "source_startup " << to_string(a.startup) << ' ' << a.startup_duration_s << '\n';
        for (const auto& r:shot.receivers) {
            s << r.id << ' ' << r.x << ' ' << r.z;
            for (auto c:r.components) s << ' ' << to_string(c);
            s << '\n';
        }
    }
    return fingerprint(s.str());
}

namespace {
void matrix_signature(std::ostream& s,const femla::SparseMatrixCSR& a)
{
    s << a.n << ' ' << a.nnz() << '\n';
    for (int x:a.rowptr) s << x << ' ';
    for (int x:a.colind) s << x << ' ';
    for (double x:a.values) {
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite assembled matrix");
        s << x << ' ';
    }
    s << '\n';
}
std::string system_signature(const femasm::ElastSystem& a)
{
    auto s=canonical_stream();
    matrix_signature(s,a.A); matrix_signature(s,a.M);
    matrix_signature(s,a.K_eff); matrix_signature(s,a.C);
    matrix_signature(s,a.K_xx); matrix_signature(s,a.K_zz);
    // Include the local PML material coefficients, not only the main matrix.
    for (const auto& p:a.pml_elements)
        s << p.longitudinal << ' ' << p.shear << ' ' << p.coeff.ax << ' '
          << p.coeff.az << ' ' << p.coeff.bx << ' ' << p.coeff.bz << '\n';
    for (int row=0;row<a.A.n;++row) {
        bool found=false;
        for (int k=a.A.rowptr[row];k<a.A.rowptr[row+1];++k)
            if (a.A.colind[k]==row) {
                if (a.A.values[k]==0.0 || a.A.values[k]!=a.A.diag[row])
                    throw std::runtime_error("invalid Jacobi diagonal");
                found=true;
            }
        if (!found) throw std::runtime_error("missing Jacobi diagonal");
    }
    return fingerprint(s.str());
}
}

ForwardResult evaluate(const femmat::ModelInput& model,const RunConfig& config,
                       const ForwardOptions& options)
{
    const auto started=std::chrono::steady_clock::now();
    model.validate();
    validate_acquisition(config,options.allow_pml_receivers);
    (void)to_string(options.initial_acceleration);
    if (!std::isfinite(options.solver_tol) || options.solver_tol<=0.0 ||
        options.solver_max_iter<1 || options.snapshot_stride<1 ||
        !std::isfinite(options.expected_dt) || options.expected_dt<0.0 || options.expected_nt<0)
        throw std::invalid_argument("invalid ForwardOptions");
    if ((options.expected_nt && options.expected_nt!=femcfg::Ntime) ||
        (options.expected_dt && options.expected_dt!=femcfg::dt))
        throw std::invalid_argument("requested time grid differs from compiled BuildInfo");
    if (options.save_snapshots && !options.write_output)
        throw std::invalid_argument("save_snapshots requires explicit write_output");
    ForwardResult result;
    result.build=build_info(); result.options=options; result.acquisition=config;
    result.model_fingerprint=model_fingerprint(model);
    result.acquisition_fingerprint=acquisition_fingerprint(config);
    auto tag=canonical_stream();
    tag << result.model_fingerprint << ' ' << result.acquisition_fingerprint << ' '
        << result.build.build_id << ' ' << options.solver_tol << ' ' << options.solver_max_iter
        << ' ' << to_string(options.initial_acceleration);
    result.evaluation_fingerprint=fingerprint(tag.str());
    // Reserve exclusively after preflight. No files are written by default.
    if (options.write_output) reserve_output_directory(options.output_dir);
    try {
        const auto assembling=std::chrono::steady_clock::now();
        femmesh::Mesh mesh(options.verbose);
        femmat::Material material(model);
        femasm::ElastSystem system;
        femasm::build_system(mesh,material,femcfg::dt,
                            config.top_boundary==TopBoundary::FreeSurface,system,options.verbose);
        result.system_fingerprint=system_signature(system);
        result.assembly_seconds=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-assembling).count();
        femla::BiCGSTABSolver solver;
        ShotOptions shot_options;
        shot_options.initial_acceleration=options.initial_acceleration;
        shot_options.solver_tol=options.solver_tol;
        shot_options.solver_max_iter=options.solver_max_iter;
        shot_options.verbose=options.verbose;
        shot_options.save_snapshots=options.save_snapshots;
        shot_options.snapshot_stride=options.snapshot_stride;
        shot_options.output_dir=options.output_dir;
        result.shots=run_acquisition(mesh,material,system,config,solver,shot_options);
        result.total_seconds=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-started).count();
        if (options.write_output) write_forward_result(result,options.output_dir);
        return result;
    } catch (ForwardError& e) {
        e.model_fingerprint=result.model_fingerprint;
        e.build_id=result.build.build_id;
        if (options.write_output) write_failure_marker(options.output_dir,e.what(),
                                                       result.model_fingerprint,result.build.build_id,&e);
        throw;
    } catch (const std::exception& e) {
        if (options.write_output) write_failure_marker(options.output_dir,e.what(),
                                                       result.model_fingerprint,result.build.build_id);
        throw;
    }
}
}
