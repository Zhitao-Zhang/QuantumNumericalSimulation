#include "initial_state.h"
#include "forward_solver.h"
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace cmame {
const char* to_string(InitialAccelerationMode mode)
{
    switch (mode) {
    case InitialAccelerationMode::LegacyZero: return "legacy_zero";
    case InitialAccelerationMode::MassEquilibrium: return "mass_equilibrium";
    }
    throw std::invalid_argument("invalid initial acceleration mode");
}

InitialAccelerationMode parse_initial_acceleration_mode(const std::string& value)
{
    if (value=="legacy_zero") return InitialAccelerationMode::LegacyZero;
    if (value=="mass_equilibrium") return InitialAccelerationMode::MassEquilibrium;
    throw std::invalid_argument("expected legacy_zero or mass_equilibrium");
}

namespace {
double norm(const std::vector<double>& values)
{
    long double sum=0;
    for (double x: values) sum+=static_cast<long double>(x)*x;
    return static_cast<double>(std::sqrt(sum));
}
}

InitialStateDiagnostics initialize_zero_state_acceleration(
    const femasm::ElastSystem& system, const SourceStencil& source,
    double source_value, femla::ILinearSolver& solver,
    InitialAccelerationMode mode, double tolerance, int max_iterations,
    const std::string& shot_id, std::vector<double>& acceleration)
{
    const auto started=std::chrono::steady_clock::now();
    (void)to_string(mode); // Reject invalid enum values in all modes.
    if (!std::isfinite(tolerance) || tolerance<=0 || max_iterations<1 ||
        !std::isfinite(source_value) || system.Ntot!=femcfg::Ntot ||
        system.M.n!=system.Ntot || source.dofs.size()!=source.coefficients.size())
        throw std::invalid_argument("invalid initial state contract");
    for (std::size_t i=0;i<source.dofs.size();++i)
        if (source.dofs[i]<0 || source.dofs[i]>=system.Ntot ||
            !std::isfinite(source.coefficients[i]))
            throw std::invalid_argument("invalid initial source stencil");
    acceleration.assign(system.Ntot,0.0);
    std::vector<double> force(system.Ntot,0.0), residual;
    femasm::assemble_source_force(source.dofs,source.coefficients,source_value,force);
    InitialStateDiagnostics out;
    out.mode=mode; out.force_norm=norm(force);
    if (!std::isfinite(out.force_norm))
        throw ForwardError("nonfinite initial force", "initial_nonfinite_force",
                           shot_id,0,0,out.force_norm);
    femla::SolveReport report;
    if (mode==InitialAccelerationMode::MassEquilibrium && out.force_norm>0) {
        femla::SolveRequest request;
        request.A=&system.M; request.b=&force; request.x=&acceleration;
        request.use_initial_guess=false;
        request.tol=tolerance; request.max_iter=max_iterations;
        report=solver.solve(request);
        out.solve_performed=true; out.iterations=report.iterations;
    }
    // Recompute M*a0-f0 independently of the backend's reported residual.
    system.M.multiply(acceleration,residual);
    for (int i=0;i<system.Ntot;++i) residual[i]-=force[i];
    out.acceleration_norm=norm(acceleration);
    out.true_relative_residual=out.force_norm>0 ? norm(residual)/out.force_norm : norm(residual);
    out.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    if (!std::isfinite(out.acceleration_norm) || !std::isfinite(out.true_relative_residual))
        throw ForwardError("nonfinite initial acceleration/residual", "initial_nonfinite_state",
                           shot_id,0,out.iterations,out.true_relative_residual);
    if (mode==InitialAccelerationMode::MassEquilibrium &&
        ((out.solve_performed && (!report.success || !std::isfinite(report.final_residual))) ||
         out.true_relative_residual>tolerance*(1.0+1e-8)))
        throw ForwardError("initial mass equilibrium solve failed: "+report.reason,
                           "initial_mass_equilibrium_failed",shot_id,0,
                           out.iterations,out.true_relative_residual);
    // legacy_zero's relative initial residual is 1 for nonzero f0. It is
    // evidence of the old initialization, not a propagation solver residual.
    return out;
}
}
