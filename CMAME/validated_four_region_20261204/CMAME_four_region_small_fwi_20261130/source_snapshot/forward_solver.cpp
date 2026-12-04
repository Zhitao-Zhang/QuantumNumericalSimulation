#include "forward_solver.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>

#include "config.h"
#include "field_io.h"
#include "seismogram_io.h"

namespace cmame {

namespace {

struct RuntimeChannel {
    ChannelInfo info;
    PointStencil stencil;
};

bool valid_id(const std::string &id)
{
    if (id.empty()) return false;
    for (char value : id)
        if (!(std::isalnum(static_cast<unsigned char>(value))
              || value == '_' || value == '-')) return false;
    return true;
}

bool requires_stress(Component component)
{
    return component == Component::Sxx || component == Component::Szz
        || component == Component::Sxz || component == Component::Pressure;
}

double sample_channel(const RuntimeChannel &channel,
                      const std::vector<double> &u,
                      const std::vector<double> &v,
                      const std::vector<double> &sxx,
                      const std::vector<double> &szz,
                      const std::vector<double> &sxz)
{
    const Component component = channel.info.component;
    if (component == Component::Ux || component == Component::Uz
        || component == Component::Vx || component == Component::Vz) {
        const std::vector<double> &field =
            (component == Component::Ux || component == Component::Uz) ? u : v;
        const int offset =
            (component == Component::Ux || component == Component::Vx)
            ? femcfg::off_ux : femcfg::off_uz;
        double value = 0.0;
        for (int a = 0; a < channel.stencil.count; ++a)
            value += channel.stencil.weights[a]
                   * field[static_cast<std::size_t>(offset + channel.stencil.nodes[a])];
        return value;
    }
    if (component == Component::Sxx)
        return interpolate_nodal(channel.stencil, sxx);
    if (component == Component::Szz)
        return interpolate_nodal(channel.stencil, szz);
    if (component == Component::Sxz)
        return interpolate_nodal(channel.stencil, sxz);
    // Compression-positive convention for the in-plane mean normal stress.
    return -0.5 * (interpolate_nodal(channel.stencil, sxx)
                 + interpolate_nodal(channel.stencil, szz));
}

} // namespace

ShotResult run_shot(const femmesh::Mesh &mesh,
                    const femmat::Material &material,
                    const femasm::ElastSystem &system,
                    const ShotConfig &shot,
                    femla::ILinearSolver &solver,
                    const ShotOptions &options)
{
    const auto started = std::chrono::steady_clock::now();
    const bool save_snapshots = options.save_snapshots;
    const int snapshot_stride = options.snapshot_stride;
    const std::string &shot_output_dir = options.output_dir;
    if (snapshot_stride < 1 || options.solver_max_iter < 1 ||
        !std::isfinite(options.solver_tol) || options.solver_tol <= 0.0)
        throw std::invalid_argument("invalid shot execution options");
    if (system.dt != femcfg::dt || system.Ntot != femcfg::Ntot)
        throw std::invalid_argument("system does not match compiled time/grid contract");
    if (!valid_id(shot.source.id)) throw std::runtime_error("unsafe shot id: " + shot.source.id);
    const SourceStencil source_stencil = build_source_stencil(mesh, shot.source);

    std::vector<RuntimeChannel> runtime_channels;
    bool need_stress = save_snapshots;
    for (const ReceiverConfig &receiver : shot.receivers) {
        if (!valid_id(receiver.id)) throw std::runtime_error("unsafe receiver id: " + receiver.id);
        const PointStencil stencil = locate_point(mesh, receiver.x, receiver.z);
        for (Component component : receiver.components) {
            RuntimeChannel channel;
            channel.info.receiver_id = receiver.id;
            channel.info.component = component;
            channel.info.x = receiver.x;
            channel.info.z = receiver.z;
            channel.stencil = stencil;
            runtime_channels.push_back(channel);
            need_stress = need_stress || requires_stress(component);
        }
    }

    ShotResult result;
    result.shot_id = shot.source.id;
    result.time.resize(femcfg::Ntime);
    result.source_values.resize(femcfg::Ntime);
    for (const RuntimeChannel &channel : runtime_channels)
        result.channels.push_back(channel.info);
    result.samples.assign(static_cast<std::size_t>(femcfg::Ntime)
                          * runtime_channels.size(), 0.0);

    std::vector<double> u(femcfg::Ntot, 0.0), v(femcfg::Ntot, 0.0);
    std::vector<double> a(femcfg::Ntot, 0.0);
    std::vector<double> u_pred(femcfg::Ntot, 0.0), v_pred(femcfg::Ntot, 0.0);
    std::vector<double> force(femcfg::Ntot, 0.0), Ku(femcfg::Ntot, 0.0);
    std::vector<double> Cv(femcfg::Ntot, 0.0), rhs(femcfg::Ntot, 0.0);
    std::vector<double> acceleration(femcfg::Ntot, 0.0);
    std::vector<double> psi_x, psi_z; // four local gradient memories per PML element
    std::vector<double> pml_force(femcfg::Ntot, 0.0);
    std::vector<double> sxx, szz, sxz;
    std::vector<double> vx(femcfg::Nnodes), vz(femcfg::Nnodes);

    const double beta_dt2 = system.beta * system.dt * system.dt;
    const double gamma_dt = system.gamma * system.dt;
    const int log_stride = std::max(1, femcfg::Ntime / 20);

    if (options.verbose) std::printf("[shot %s] source=%s x=%g z=%g receivers=%zu channels=%zu\n",
                shot.source.id.c_str(), to_string(shot.source.type),
                shot.source.x, shot.source.z, shot.receivers.size(),
                runtime_channels.size());

    // Store zero displacement/velocity at t=0. Acceleration is selected below.
    // A Newmark step from
    // state n to n+1 must use and be labelled by the load at t_{n+1}; the old
    // implementation solved one step with F(t_n) and then labelled u_{n+1}
    // as t_n, shifting every trace by one sample.
    const double initial_wavelet = source_wavelet(0.0, shot.source);
    if (std::fabs(initial_wavelet) > 1.0e-4)
        throw std::runtime_error(
            "Ricker wavelet is not negligible at t=0 for shot " + shot.source.id
            + "; increase t0 (recommended: t0<0 selects 1.2/f0)");
    result.time[0] = 0.0;
    result.source_values[0] = shot.source.amplitude * initial_wavelet;
    result.initial_state = initialize_zero_state_acceleration(
        system, source_stencil, result.source_values[0], solver,
        options.initial_acceleration, options.solver_tol, options.solver_max_iter,
        shot.source.id, a);
    if (need_stress) {
        sxx.assign(femcfg::Nnodes, 0.0);
        szz.assign(femcfg::Nnodes, 0.0);
        sxz.assign(femcfg::Nnodes, 0.0);
    }
    for (std::size_t channel = 0; channel < runtime_channels.size(); ++channel)
        result.samples[channel] =
            sample_channel(runtime_channels[channel], u, v, sxx, szz, sxz);
    if (save_snapshots) {
        std::fill(vx.begin(), vx.end(), 0.0);
        std::fill(vz.begin(), vz.end(), 0.0);
        femio::write_snapshot_fields(shot_output_dir, 0, femcfg::Nx, femcfg::Nz,
                                     vx, vz, sxx, szz, sxz);
    }
    if (options.verbose) std::printf("[shot %s] it=0 t=0 initial_state source_ratio=%.3e\n",
                shot.source.id.c_str(), initial_wavelet);

    for (int it = 1; it < femcfg::Ntime; ++it) {
        const double time = it * system.dt;
        const double wavelet = source_wavelet(time, shot.source);
        const double source_value = shot.source.amplitude * wavelet;
        result.time[static_cast<std::size_t>(it)] = time;
        result.source_values[static_cast<std::size_t>(it)] = source_value;
        femasm::assemble_source_force(source_stencil.dofs,
                                     source_stencil.coefficients,
                                     source_value, force);

        const double upred_a = system.dt * system.dt * (0.5 - system.beta);
        const double vpred_a = system.dt * (1.0 - system.gamma);
        for (int i = 0; i < femcfg::Ntot; ++i) {
            u_pred[i] = u[i] + system.dt * v[i] + upred_a * a[i];
            v_pred[i] = v[i] + vpred_a * a[i];
        }

        femasm::pml_update_force(system, u, psi_x, psi_z, pml_force);
        system.K_eff.multiply(u_pred, Ku);
        system.C.multiply(v_pred, Cv);
        for (int i = 0; i < femcfg::Ntot; ++i)
            rhs[i] = force[i] - Cv[i] - Ku[i] - pml_force[i];

        std::copy(a.begin(), a.end(), acceleration.begin());
        femla::SolveRequest request;
        request.A = &system.A;
        request.b = &rhs;
        request.x = &acceleration;
        request.use_initial_guess = true;
        request.max_iter = options.solver_max_iter;
        request.tol = options.solver_tol;
        const femla::SolveReport report = solver.solve(request);
        if (!report.success || !std::isfinite(report.final_residual))
            throw ForwardError("linear solve failed in shot " + shot.source.id
                               + " at step " + std::to_string(it)
                               + ": " + report.reason,
                               report.reason, shot.source.id, it, report.iterations,
                               report.final_residual);
        result.total_iterations += report.iterations;
        result.max_iterations = std::max(result.max_iterations, report.iterations);
        result.max_relative_residual = std::max(result.max_relative_residual,
                                                report.final_residual);

        for (int i = 0; i < femcfg::Ntot; ++i) {
            u[i] = u_pred[i] + beta_dt2 * acceleration[i];
            v[i] = v_pred[i] + gamma_dt * acceleration[i];
            a[i] = acceleration[i];
        }
        femasm::pml_commit_state(system, u, psi_x, psi_z);

        if (need_stress)
            femasm::recover_nodal_stress(mesh, material, u, sxx, szz, sxz);
        const std::size_t row = static_cast<std::size_t>(it) * runtime_channels.size();
        for (std::size_t channel = 0; channel < runtime_channels.size(); ++channel) {
            result.samples[row + channel] =
                sample_channel(runtime_channels[channel], u, v, sxx, szz, sxz);
            if (!std::isfinite(result.samples[row + channel]))
                throw ForwardError("nonfinite receiver sample", "nonfinite_sample",
                                   shot.source.id, it, report.iterations,
                                   report.final_residual);
        }

        if (save_snapshots && it % snapshot_stride == 0) {
            for (int node = 0; node < femcfg::Nnodes; ++node) {
                vx[node] = v[femcfg::off_ux + node];
                vz[node] = v[femcfg::off_uz + node];
            }
            femio::write_snapshot_fields(shot_output_dir, it, femcfg::Nx, femcfg::Nz,
                                         vx, vz, sxx, szz, sxz);
        }
        if (options.verbose && it % log_stride == 0)
            std::printf("[shot %s] it=%d t=%g iterations=%d residual=%.3e\n",
                        shot.source.id.c_str(), it, time,
                        report.iterations, report.final_residual);
    }
    result.propagation_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    return result;
}

ShotResult run_shot(const femmesh::Mesh &mesh, const femmat::Material &material,
                    const femasm::ElastSystem &system, const ShotConfig &shot,
                    femla::ILinearSolver &solver, bool save_snapshots,
                    int snapshot_stride, const std::string &shot_output_dir)
{
    ShotOptions options;
    options.save_snapshots = save_snapshots;
    options.snapshot_stride = snapshot_stride;
    options.output_dir = shot_output_dir;
    options.verbose = true;
    return run_shot(mesh, material, system, shot, solver, options);
}

std::vector<ShotResult> run_acquisition(const femmesh::Mesh &mesh,
                     const femmat::Material &material,
                     const femasm::ElastSystem &system,
                     const RunConfig &config,
                     femla::ILinearSolver &solver,
                     const ShotOptions &options)
{
    std::vector<ShotResult> results;
    results.reserve(config.shots.size());
    for (const ShotConfig &shot : config.shots) {
        ShotOptions shot_options = options;
        if (options.save_snapshots) {
            shot_options.output_dir = options.output_dir + "/" + shot.source.id;
            ensure_directory(shot_options.output_dir);
        }
        results.push_back(run_shot(mesh, material, system, shot, solver, shot_options));
    }
    return results;
}

} // namespace cmame
