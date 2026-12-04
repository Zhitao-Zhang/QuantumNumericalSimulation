#ifndef CMAME_FORWARD_SOLVER_H
#define CMAME_FORWARD_SOLVER_H

#include <string>
#include <stdexcept>
#include <vector>

#include "acquisition.h"
#include "assembler.h"
#include "linear_solver.h"
#include "material.h"
#include "mesh.h"
#include "initial_state.h"

namespace cmame {

struct ChannelInfo {
    std::string receiver_id;
    Component component = Component::Vz;
    double x = 0.0;
    double z = 0.0;
};

struct ShotResult {
    std::string shot_id;
    std::vector<double> time;
    std::vector<double> source_values;
    std::vector<ChannelInfo> channels;
    // row-major [time_index][channel_index]
    std::vector<double> samples;
    long long total_iterations = 0;
    int max_iterations = 0;
    double max_relative_residual = 0.0;
    double propagation_seconds = 0.0;
    InitialStateDiagnostics initial_state;
};

struct ShotOptions {
    InitialAccelerationMode initial_acceleration = InitialAccelerationMode::LegacyZero;
    bool save_snapshots = false;
    int snapshot_stride = 50;
    std::string output_dir;
    double solver_tol = femcfg::bicg_tol;
    int solver_max_iter = femcfg::bicg_max_it;
    bool verbose = false;
};

class ForwardError : public std::runtime_error {
public:
    ForwardError(const std::string& message, const std::string& reason,
                 const std::string& shot, int step, int iterations, double residual)
        : std::runtime_error(message), code(reason), shot_id(shot), time_step(step),
          iterations(iterations), relative_residual(residual) {}
    std::string code, shot_id, model_fingerprint, build_id;
    int time_step, iterations;
    double relative_residual;
};

ShotResult run_shot(const femmesh::Mesh &mesh,
                    const femmat::Material &material,
                    const femasm::ElastSystem &system,
                    const ShotConfig &shot,
                    femla::ILinearSolver &solver,
                    const ShotOptions &options);

ShotResult run_shot(const femmesh::Mesh &mesh,
                    const femmat::Material &material,
                    const femasm::ElastSystem &system,
                    const ShotConfig &shot,
                    femla::ILinearSolver &solver,
                    bool save_snapshots,
                    int snapshot_stride,
                    const std::string &shot_output_dir);

// Pure computation: returns ragged per-shot channels. No implicit file output.
std::vector<ShotResult> run_acquisition(const femmesh::Mesh &mesh,
                     const femmat::Material &material,
                     const femasm::ElastSystem &system,
                     const RunConfig &config,
                     femla::ILinearSolver &solver,
                     const ShotOptions &options = ShotOptions());

} // namespace cmame

#endif
