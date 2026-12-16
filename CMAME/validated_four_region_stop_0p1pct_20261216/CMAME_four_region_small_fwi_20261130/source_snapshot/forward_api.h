#ifndef CMAME_FORWARD_API_H
#define CMAME_FORWARD_API_H
#include "forward_solver.h"
namespace cmame {
struct BuildInfo {
    int nx, nz, nt, nabs;
    double dx, dz, dt, end_time, beta, gamma, mass_blend, pml_vref, pml_rc;
    std::string build_id, compiler, diagonal_pattern;
};
BuildInfo build_info();

struct ForwardOptions {
    InitialAccelerationMode initial_acceleration = InitialAccelerationMode::LegacyZero;
    double solver_tol = femcfg::bicg_tol;
    int solver_max_iter = femcfg::bicg_max_it;
    bool verbose = false;
    bool allow_pml_receivers = false; // Diagnostic receivers only; sources remain physical.
    bool write_output = false;
    bool save_snapshots = false;
    int snapshot_stride = 50;
    std::string output_dir; // Fresh directory required; never silently overwrite.
    int expected_nt = 0;    // 0 means caller accepts the reported compiled value.
    double expected_dt = 0.0;
};

struct ForwardResult {
    BuildInfo build;
    std::string model_fingerprint, acquisition_fingerprint, system_fingerprint;
    std::string evaluation_fingerprint;
    RunConfig acquisition;
    ForwardOptions options;
    std::vector<ShotResult> shots;
    double assembly_seconds = 0.0;
    double total_seconds = 0.0;
};

// A complete ModelInput is mandatory. Fresh immutable matrices per call; no cache.
// Failures throw (ForwardError for time-step solver failures); no partial result.
ForwardResult evaluate(const femmat::ModelInput& model, const RunConfig& acquisition,
                       const ForwardOptions& options = ForwardOptions());
std::string model_fingerprint(const femmat::ModelInput& model);
std::string acquisition_fingerprint(const RunConfig& acquisition);
}
#endif
