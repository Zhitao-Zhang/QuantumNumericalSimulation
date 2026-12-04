#ifndef CMAME_ADJOINT_VP_H
#define CMAME_ADJOINT_VP_H
#include "forward_api.h"
#include <map>

namespace cmame {
struct AdjointResult {
    ShotResult prediction;
    // Euclidean gradient per absolute cell Vp (m/s), zero outside active_cells.
    // Explicit data duals first; normalized residual dual last when obs is given.
    std::vector<std::vector<double>> cell_gradients;
    std::vector<ShotResult> reverse_metrics;
    std::map<std::string, double> primitive_errors;
    std::size_t tape_bytes = 0;
};

// One shot, vx/vz, fixed source, Vs/rho and PML material/profile.
// Active cells must be non-PML. Reverse the actual discrete Newmark/ADE-PML map.
AdjointResult evaluate_vp_adjoint(const femmat::ModelInput& model,
    const std::vector<int>& active_cells, const RunConfig& acquisition,
    const std::vector<std::vector<double>>& data_duals,
    const std::vector<double>& observation, const ForwardOptions& options);
}
#endif
