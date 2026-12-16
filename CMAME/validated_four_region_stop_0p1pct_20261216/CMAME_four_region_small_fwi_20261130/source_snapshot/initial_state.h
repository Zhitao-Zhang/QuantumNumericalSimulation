#ifndef CMAME_INITIAL_STATE_H
#define CMAME_INITIAL_STATE_H

#include "acquisition.h"
#include "assembler.h"
#include "linear_solver.h"
#include <string>
#include <vector>

namespace cmame {
enum class InitialAccelerationMode { LegacyZero, MassEquilibrium };
const char* to_string(InitialAccelerationMode mode);
InitialAccelerationMode parse_initial_acceleration_mode(const std::string& value);

struct InitialStateDiagnostics {
    InitialAccelerationMode mode = InitialAccelerationMode::LegacyZero;
    bool solve_performed = false;
    int iterations = 0;
    double force_norm = 0.0;
    double acceleration_norm = 0.0;
    double true_relative_residual = 0.0;
    double seconds = 0.0;
};

// u0=v0=all ADE memories=0. For fixed rho and fixed source, a0 is independent
// of non-PML Vp, so its Vp tangent is zero and adds no Vp adjoint contraction.
// rho/source derivatives are NOT implemented by this helper or the Vp APIs.
InitialStateDiagnostics initialize_zero_state_acceleration(
    const femasm::ElastSystem& system, const SourceStencil& source,
    double source_value, femla::ILinearSolver& solver,
    InitialAccelerationMode mode, double tolerance, int max_iterations,
    const std::string& shot_id, std::vector<double>& acceleration);
}
#endif
