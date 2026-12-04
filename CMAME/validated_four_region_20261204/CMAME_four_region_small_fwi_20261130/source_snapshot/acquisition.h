#ifndef CMAME_ACQUISITION_H
#define CMAME_ACQUISITION_H

#include <string>
#include <vector>

#include "config.h"
#include "mesh.h"

namespace cmame {

enum class TopBoundary { Absorbing, FreeSurface };
enum class SourceType { ForceX, ForceZ, IsotropicMoment };
enum class SourceStartup { Legacy, C2 };
enum class Component { Ux, Uz, Vx, Vz, Sxx, Szz, Sxz, Pressure };

struct SourceConfig {
    std::string id;
    SourceType type = SourceType::ForceZ;
    double x = 0.0;
    double z = 0.0;
    double amplitude = 1.0;
    double f0 = 30.0;
    SourceStartup startup = SourceStartup::Legacy;
    double startup_duration_s = 0.0; // fixed seconds, independent of h/dt
    double t0 = -1.0;          // negative -> 1.2/f0
    int smooth_radius = 0;     // grid nodes; mainly for moment sources
    double smooth_sigma = 1.0;
};

struct ReceiverConfig {
    std::string id;
    double x = 0.0;
    double z = 0.0;
    std::vector<Component> components;
};

struct ShotConfig {
    SourceConfig source;
    std::vector<ReceiverConfig> receivers;
};

struct RunConfig {
    TopBoundary top_boundary = TopBoundary::FreeSurface;
    std::string output_dir = "output";
    std::string model_file;    // optional: NcellX*NcellZ rows of "vp vs rho"
    bool save_snapshots = false;
    int snapshot_stride = 50;
    bool allow_pml_receivers = false;
    double solver_tol = femcfg::bicg_tol;
    int solver_max_iter = femcfg::bicg_max_it;
    bool verbose = false;
    std::vector<ShotConfig> shots;
};

struct PointStencil {
    int nodes[3] = {-1, -1, -1};
    double weights[3] = {0.0, 0.0, 0.0};
    int count = 0;
    int triangle_index = -1;
};

struct SourceStencil {
    std::vector<int> dofs;
    std::vector<double> coefficients;
};

RunConfig load_run_config(const std::string &path);
void validate_acquisition(const RunConfig &config,
                          bool allow_pml_receivers = false);
const char *to_string(TopBoundary value);
const char *to_string(SourceType value);
const char *to_string(Component value);

const char *to_string(SourceStartup value);
double ricker(double time, double f0, double t0);
double source_wavelet(double time, const SourceConfig &source);
PointStencil locate_point(const femmesh::Mesh &mesh, double x, double z);
SourceStencil build_source_stencil(const femmesh::Mesh &mesh,
                                   const SourceConfig &source);
double interpolate_nodal(const PointStencil &stencil,
                         const std::vector<double> &field);

} // namespace cmame

#endif
