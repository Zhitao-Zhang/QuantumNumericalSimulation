#ifndef CMAME_TANGENT_VP_H
#define CMAME_TANGENT_VP_H
#include "forward_api.h"
namespace cmame {
struct TangentResult {
    ShotResult prediction;
    ShotResult derivative;
};
// Direction is absolute delta Vp in m/s per unit directional parameter.
// Only fixed Vs/rho, fixed PML coefficients, and non-PML Vp directions.
TangentResult evaluate_vp_tangent(const femmat::ModelInput& model,
                                 const std::vector<double>& direction,
                                 const RunConfig& acquisition,
                                 const ForwardOptions& options);
}
#endif
