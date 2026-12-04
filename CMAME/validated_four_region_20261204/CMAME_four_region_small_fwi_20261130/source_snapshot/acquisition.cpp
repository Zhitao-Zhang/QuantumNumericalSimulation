#include "acquisition.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include "config.h"

namespace cmame {

namespace {

std::string trim(const std::string &value)
{
    const std::string ws = " \t\r\n";
    const std::string::size_type first = value.find_first_not_of(ws);
    if (first == std::string::npos) return "";
    return value.substr(first, value.find_last_not_of(ws) - first + 1);
}

std::vector<std::string> split_components(const std::string &value)
{
    if (value.empty() || value.front() == ',' || value.back() == ',')
        throw std::runtime_error("empty receiver component");
    std::vector<std::string> result;
    std::stringstream input(value);
    std::string token;
    while (std::getline(input, token, ',')) {
        token = trim(token);
        if (token.empty()) throw std::runtime_error("empty receiver component");
        result.push_back(token);
    }
    return result;
}

bool parse_true_false(const std::string &value, int line_number,
                      const std::string &key)
{
    if (value == "true") return true;
    if (value == "false") return false;
    throw std::runtime_error("line " + std::to_string(line_number) + ": " + key
                             + " must be true or false");
}

bool parse_snapshot_bool(const std::string &value, int line_number)
{
    if (value == "1" || value == "true") return true;
    if (value == "0" || value == "false") return false;
    throw std::runtime_error("line " + std::to_string(line_number)
                             + ": save_snapshots must be 0, 1, true or false");
}

void reject_extra_tokens(std::istringstream &words, int line_number)
{
    std::string extra;
    if (words >> extra)
        throw std::runtime_error("line " + std::to_string(line_number)
                                 + ": unexpected trailing token: " + extra);
}

SourceType parse_source_type(const std::string &value)
{
    if (value == "force_x") return SourceType::ForceX;
    if (value == "force_z") return SourceType::ForceZ;
    if (value == "moment_iso") return SourceType::IsotropicMoment;
    throw std::runtime_error("unknown source type: " + value);
}

Component parse_component(const std::string &value)
{
    if (value == "ux") return Component::Ux;
    if (value == "uz") return Component::Uz;
    if (value == "vx") return Component::Vx;
    if (value == "vz") return Component::Vz;
    if (value == "sxx") return Component::Sxx;
    if (value == "szz") return Component::Szz;
    if (value == "sxz") return Component::Sxz;
    if (value == "pressure") return Component::Pressure;
    throw std::runtime_error("unknown receiver component: " + value);
}

int find_shot(const RunConfig &config, const std::string &id)
{
    for (std::size_t i = 0; i < config.shots.size(); ++i)
        if (config.shots[i].source.id == id) return static_cast<int>(i);
    return -1;
}

bool valid_id(const std::string &id)
{
    if (id.empty()) return false;
    for (char value : id) {
        const unsigned char ch = static_cast<unsigned char>(value);
        if (!(std::isalnum(ch) || value == '_' || value == '-')) return false;
    }
    return true;
}

bool valid_top_boundary(TopBoundary value)
{
    switch (value) {
        case TopBoundary::Absorbing:
        case TopBoundary::FreeSurface:
            return true;
    }
    return false;
}

bool valid_source_type(SourceType value)
{
    switch (value) {
        case SourceType::ForceX:
        case SourceType::ForceZ:
        case SourceType::IsotropicMoment:
            return true;
    }
    return false;
}

bool valid_component(Component value)
{
    switch (value) {
        case Component::Ux:
        case Component::Uz:
        case Component::Vx:
        case Component::Vz:
        case Component::Sxx:
        case Component::Szz:
        case Component::Sxz:
        case Component::Pressure:
            return true;
    }
    return false;
}

struct CoordinateBounds {
    double xmin;
    double xmax;
    double zmin;
    double zmax;
};

CoordinateBounds computational_bounds()
{
    CoordinateBounds bounds;
    bounds.xmin = 0.0;
    bounds.xmax = (femcfg::Nx - 1) * femcfg::dx;
    bounds.zmin = 0.0;
    bounds.zmax = (femcfg::Nz - 1) * femcfg::dz;
    return bounds;
}

CoordinateBounds physical_bounds(TopBoundary top_boundary)
{
    if (femcfg::NABS < 0)
        throw std::runtime_error("NABS must be non-negative");
    if (!(std::isfinite(femcfg::dx) && std::isfinite(femcfg::dz)
          && femcfg::dx > 0.0 && femcfg::dz > 0.0))
        throw std::runtime_error("FEM grid spacing must be finite and positive");

    const CoordinateBounds domain = computational_bounds();
    CoordinateBounds bounds;
    bounds.xmin = femcfg::NABS * femcfg::dx;
    bounds.xmax = domain.xmax - femcfg::NABS * femcfg::dx;
    bounds.zmin = top_boundary == TopBoundary::Absorbing
                ? femcfg::NABS * femcfg::dz : 0.0;
    bounds.zmax = domain.zmax - femcfg::NABS * femcfg::dz;
    if (!(bounds.xmin < bounds.xmax && bounds.zmin < bounds.zmax))
        throw std::runtime_error("PML leaves no non-empty physical acquisition region");
    return bounds;
}

bool inside(const CoordinateBounds &bounds, double x, double z)
{
    const double scale = std::max(1.0, std::max(bounds.xmax, bounds.zmax));
    const double tol = 1.0e-12 * scale;
    return x >= bounds.xmin - tol && x <= bounds.xmax + tol
        && z >= bounds.zmin - tol && z <= bounds.zmax + tol;
}

void require_finite(double value, const std::string &name)
{
    if (!std::isfinite(value))
        throw std::runtime_error(name + " must be finite");
}

bool barycentric(const femmesh::Mesh &mesh, const femmesh::Triangle &tri,
                 double x, double z, double weights[3])
{
    const int n0 = tri.nodes[0];
    weights[0] = 1.0 + tri.dN_dx[0] * (x - mesh.x_node[n0])
                      + tri.dN_dz[0] * (z - mesh.z_node[n0]);
    weights[1] = 1.0 + tri.dN_dx[1] * (x - mesh.x_node[tri.nodes[1]])
                      + tri.dN_dz[1] * (z - mesh.z_node[tri.nodes[1]]);
    weights[2] = 1.0 + tri.dN_dx[2] * (x - mesh.x_node[tri.nodes[2]])
                      + tri.dN_dz[2] * (z - mesh.z_node[tri.nodes[2]]);
    const double tol = 1.0e-10;
    return weights[0] >= -tol && weights[1] >= -tol && weights[2] >= -tol
        && weights[0] <= 1.0 + tol && weights[1] <= 1.0 + tol
        && weights[2] <= 1.0 + tol;
}

} // namespace

RunConfig load_run_config(const std::string &path)
{
    std::ifstream input(path.c_str());
    if (!input) throw std::runtime_error("cannot open acquisition file: " + path);

    RunConfig config;
    std::string line;
    int line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const std::string::size_type comment = line.find('#');
        if (comment != std::string::npos) line.erase(comment);
        line = trim(line);
        if (line.empty()) continue;

        std::istringstream words(line);
        std::string key;
        words >> key;
        if (key == "top_boundary") {
            std::string value;
            if (!(words >> value))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing top_boundary value");
            if (value == "free_surface") config.top_boundary = TopBoundary::FreeSurface;
            else if (value == "absorbing") config.top_boundary = TopBoundary::Absorbing;
            else throw std::runtime_error("line " + std::to_string(line_number)
                                          + ": top_boundary must be free_surface or absorbing");
        } else if (key == "output_dir") {
            std::string value;
            if (!(words >> value))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing output_dir value");
            config.output_dir = value;
        } else if (key == "model_file") {
            std::string value;
            if (!(words >> value))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing model_file value");
            config.model_file = value == "none" ? "" : value;
        } else if (key == "save_snapshots") {
            std::string value;
            if (!(words >> value))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing save_snapshots value");
            config.save_snapshots = parse_snapshot_bool(value, line_number);
        } else if (key == "snapshot_stride") {
            if (!(words >> config.snapshot_stride))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing or invalid snapshot_stride");
        } else if (key == "allow_pml_receivers") {
            std::string value;
            if (!(words >> value))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing allow_pml_receivers value");
            config.allow_pml_receivers =
                parse_true_false(value, line_number, key);
        } else if (key == "solver_tol") {
            if (!(words >> config.solver_tol))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing or invalid solver_tol");
        } else if (key == "solver_max_iter") {
            if (!(words >> config.solver_max_iter))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing or invalid solver_max_iter");
        } else if (key == "verbose") {
            std::string value;
            if (!(words >> value))
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": missing verbose value");
            config.verbose = parse_true_false(value, line_number, key);
        } else if (key == "shot") {
            ShotConfig shot;
            std::string type;
            words >> shot.source.id >> type >> shot.source.x >> shot.source.z
                  >> shot.source.amplitude >> shot.source.f0 >> shot.source.t0
                  >> shot.source.smooth_radius >> shot.source.smooth_sigma;
            if (!words || shot.source.id.empty())
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": malformed shot record");
            if (find_shot(config, shot.source.id) >= 0)
                throw std::runtime_error("duplicate shot id: " + shot.source.id);
            shot.source.type = parse_source_type(type);
            config.shots.push_back(shot);
        } else if (key == "source_startup") {
            std::string shot_id, mode;
            double duration;
            if (!(words >> shot_id >> mode >> duration))
                throw std::runtime_error("malformed source_startup record");
            const int index = find_shot(config, shot_id);
            if (index < 0) throw std::runtime_error("source_startup references unknown shot");
            auto &source = config.shots[static_cast<std::size_t>(index)].source;
            if (mode == "legacy") source.startup = SourceStartup::Legacy;
            else if (mode == "c2") source.startup = SourceStartup::C2;
            else throw std::runtime_error("source_startup must be legacy or c2");
            source.startup_duration_s = duration;
        } else if (key == "receiver") {
            std::string shot_id, components;
            ReceiverConfig receiver;
            words >> shot_id >> receiver.id >> receiver.x >> receiver.z >> components;
            if (!words || receiver.id.empty())
                throw std::runtime_error("line " + std::to_string(line_number)
                                         + ": malformed receiver record");
            const int index = find_shot(config, shot_id);
            if (index < 0)
                throw std::runtime_error("receiver references unknown shot: " + shot_id);
            for (const std::string &name : split_components(components))
                receiver.components.push_back(parse_component(name));
            if (receiver.components.empty())
                throw std::runtime_error("receiver has no components: " + receiver.id);
            config.shots[static_cast<std::size_t>(index)].receivers.push_back(receiver);
        } else {
            throw std::runtime_error("line " + std::to_string(line_number)
                                     + ": unknown directive: " + key);
        }
        reject_extra_tokens(words, line_number);
    }

    validate_acquisition(config, config.allow_pml_receivers);
    return config;
}

void validate_acquisition(const RunConfig &config, bool allow_pml_receivers)
{
    if (!valid_top_boundary(config.top_boundary))
        throw std::runtime_error("invalid top boundary enum");
    if (config.output_dir.empty()) throw std::runtime_error("output_dir is empty");
    if (config.snapshot_stride <= 0)
        throw std::runtime_error("snapshot_stride must be positive");
    require_finite(config.solver_tol, "solver_tol");
    if (!(config.solver_tol > 0.0))
        throw std::runtime_error("solver_tol must be positive");
    if (config.solver_max_iter <= 0)
        throw std::runtime_error("solver_max_iter must be positive");
    if (config.shots.empty()) throw std::runtime_error("no shots defined");

    const CoordinateBounds domain = computational_bounds();
    const CoordinateBounds physical = physical_bounds(config.top_boundary);
    std::set<std::string> shot_ids;

    for (const ShotConfig &shot : config.shots) {
        const SourceConfig &source = shot.source;
        if (!valid_id(source.id))
            throw std::runtime_error("unsafe shot id: " + source.id);
        if (!shot_ids.insert(source.id).second)
            throw std::runtime_error("duplicate shot id: " + source.id);
        if (!valid_source_type(source.type))
            throw std::runtime_error("invalid source type enum for shot " + source.id);

        require_finite(source.x, "source x");
        require_finite(source.z, "source z");
        require_finite(source.amplitude, "source amplitude");
        require_finite(source.f0, "source f0");
        require_finite(source.t0, "source t0");
        require_finite(source.smooth_sigma, "source smooth_sigma");
        require_finite(source.startup_duration_s, "source startup duration");
        if ((source.startup != SourceStartup::Legacy && source.startup != SourceStartup::C2)
            || (source.startup == SourceStartup::Legacy && source.startup_duration_s != 0)
            || (source.startup == SourceStartup::C2 &&
                (!(source.startup_duration_s > 0) || source.startup_duration_s >
                    (source.t0 < 0 ? 1.2 / source.f0 : source.t0))))
            throw std::runtime_error("invalid source startup configuration: " + source.id);
        if (!(source.f0 > 0.0))
            throw std::runtime_error("source f0 must be positive: " + source.id);
        if (source.smooth_radius < 0 || !(source.smooth_sigma > 0.0))
            throw std::runtime_error("invalid source smoothing parameters: " + source.id);
        if ((source.type == SourceType::ForceX || source.type == SourceType::ForceZ)
            && source.smooth_radius != 0)
            throw std::runtime_error(
                "force-source smoothing is not implemented; use smooth_radius=0 "
                "or implement a fixed-physical-width boundary/body load");
        if (!inside(domain, source.x, source.z))
            throw std::runtime_error("source outside FEM domain: " + source.id);
        if (!inside(physical, source.x, source.z))
            throw std::runtime_error("source lies in PML: " + source.id);

        if (source.type == SourceType::IsotropicMoment && source.smooth_radius > 0) {
            const double rx = source.smooth_radius * femcfg::dx;
            const double rz = source.smooth_radius * femcfg::dz;
            if (!inside(physical, source.x - rx, source.z - rz)
                || !inside(physical, source.x + rx, source.z + rz))
                throw std::runtime_error("moment-source support enters PML: " + source.id);
        }

        if (shot.receivers.empty())
            throw std::runtime_error("shot has no receivers: " + source.id);
        std::set<std::string> receiver_ids;
        for (const ReceiverConfig &receiver : shot.receivers) {
            if (!valid_id(receiver.id))
                throw std::runtime_error("unsafe receiver id: " + receiver.id);
            if (!receiver_ids.insert(receiver.id).second)
                throw std::runtime_error("duplicate receiver id in shot " + source.id
                                         + ": " + receiver.id);
            require_finite(receiver.x, "receiver x");
            require_finite(receiver.z, "receiver z");
            if (!inside(domain, receiver.x, receiver.z))
                throw std::runtime_error("receiver outside FEM domain: " + receiver.id);
            if (!allow_pml_receivers && !inside(physical, receiver.x, receiver.z))
                throw std::runtime_error("receiver lies in PML: " + receiver.id);
            if (receiver.components.empty())
                throw std::runtime_error("receiver has no components: " + receiver.id);

            std::set<Component> components;
            for (Component component : receiver.components) {
                if (!valid_component(component))
                    throw std::runtime_error("invalid receiver component enum: "
                                             + receiver.id);
                if (!components.insert(component).second)
                    throw std::runtime_error("duplicate receiver component: "
                                             + receiver.id);
            }
        }
    }
}

const char *to_string(TopBoundary value)
{
    if (value == TopBoundary::FreeSurface) return "free_surface";
    if (value == TopBoundary::Absorbing) return "absorbing";
    return "unknown";
}

const char *to_string(SourceType value)
{
    if (value == SourceType::ForceX) return "force_x";
    if (value == SourceType::ForceZ) return "force_z";
    if (value == SourceType::IsotropicMoment) return "moment_iso";
    return "unknown";
}

const char *to_string(Component value)
{
    switch (value) {
        case Component::Ux: return "ux";
        case Component::Uz: return "uz";
        case Component::Vx: return "vx";
        case Component::Vz: return "vz";
        case Component::Sxx: return "sxx";
        case Component::Szz: return "szz";
        case Component::Sxz: return "sxz";
        case Component::Pressure: return "pressure";
    }
    return "unknown";
}

double ricker(double time, double f0, double t0)
{
    if (t0 < 0.0) t0 = 1.2 / f0;
    const double a = femcfg::PI * f0 * (time - t0);
    return (1.0 - 2.0 * a * a) * std::exp(-a * a);
}

const char *to_string(SourceStartup value)
{
    switch (value) {
        case SourceStartup::Legacy: return "legacy";
        case SourceStartup::C2: return "c2";
    }
    return "unknown";
}

double source_wavelet(double time, const SourceConfig &source)
{
    if (source.startup == SourceStartup::Legacy)
        return ricker(time, source.f0, source.t0);
    if (source.startup != SourceStartup::C2 || !(source.startup_duration_s > 0))
        throw std::invalid_argument("invalid source startup");
    if (time <= 0) return 0;
    if (time >= source.startup_duration_s)
        return ricker(time, source.f0, source.t0);
    const double q = time / source.startup_duration_s;
    // Quintic smoothstep: g=g'=g''=0 at zero; g=1, g'=g''=0 at duration.
    const double gain = q*q*q*(10.0 + q*(-15.0 + 6.0*q));
    return gain * ricker(time, source.f0, source.t0);
}

PointStencil locate_point(const femmesh::Mesh &mesh, double x, double z)
{
    if (!std::isfinite(x) || !std::isfinite(z))
        throw std::runtime_error("point coordinates must be finite");
    const double xmax = (femcfg::Nx - 1) * femcfg::dx;
    const double zmax = (femcfg::Nz - 1) * femcfg::dz;
    const double tol = 1.0e-9 * std::max(xmax, zmax);
    if (x < -tol || x > xmax + tol || z < -tol || z > zmax + tol)
        throw std::runtime_error("point outside FEM domain");
    x = std::max(0.0, std::min(x, xmax));
    z = std::max(0.0, std::min(z, zmax));

    const int icx = std::min(static_cast<int>(std::floor(x / femcfg::dx)),
                             femcfg::NcellX - 1);
    const int icz = std::min(static_cast<int>(std::floor(z / femcfg::dz)),
                             femcfg::NcellZ - 1);
    const int cell = icx + icz * femcfg::NcellX;
    for (int local = 0; local < 2; ++local) {
        const int tri_index = 2 * cell + local;
        const femmesh::Triangle &tri = mesh.triangles[static_cast<std::size_t>(tri_index)];
        double weights[3];
        if (!barycentric(mesh, tri, x, z, weights)) continue;
        PointStencil result;
        result.count = 3;
        result.triangle_index = tri_index;
        for (int a = 0; a < 3; ++a) {
            result.nodes[a] = tri.nodes[a];
            result.weights[a] = std::fabs(weights[a]) < 1.0e-14 ? 0.0 : weights[a];
        }
        return result;
    }
    throw std::runtime_error("failed to locate point in P1 mesh");
}

SourceStencil build_source_stencil(const femmesh::Mesh &mesh,
                                   const SourceConfig &source)
{
    std::map<int, double> assembled;
    const PointStencil point = locate_point(mesh, source.x, source.z);

    if (source.type == SourceType::ForceX || source.type == SourceType::ForceZ) {
        const int offset = source.type == SourceType::ForceX
                         ? femcfg::off_ux : femcfg::off_uz;
        for (int a = 0; a < point.count; ++a)
            assembled[offset + point.nodes[a]] += point.weights[a];
    } else if (source.smooth_radius == 0) {
        const femmesh::Triangle &tri =
            mesh.triangles[static_cast<std::size_t>(point.triangle_index)];
        for (int a = 0; a < 3; ++a) {
            assembled[femcfg::off_ux + tri.nodes[a]] += tri.dN_dx[a];
            assembled[femcfg::off_uz + tri.nodes[a]] += tri.dN_dz[a];
        }
    } else {
        // Gaussian superposition of nearby point-moment sources.  Each support
        // point uses the gradient of the one P1 element containing that point;
        // summing all elements adjacent to a node would cancel an interior
        // moment source on a regular mesh.
        struct WeightedPoint { double x; double z; double weight; };
        std::vector<WeightedPoint> virtual_sources;
        double sum = 0.0;
        for (int dj = -source.smooth_radius; dj <= source.smooth_radius; ++dj) {
            for (int di = -source.smooth_radius; di <= source.smooth_radius; ++di) {
                const double support_x = source.x + di * femcfg::dx;
                const double support_z = source.z + dj * femcfg::dz;
                if (support_x < 0.0 || support_x > (femcfg::Nx - 1) * femcfg::dx
                    || support_z < 0.0 || support_z > (femcfg::Nz - 1) * femcfg::dz)
                    continue;
                const double weight = std::exp(-(di * di + dj * dj)
                    / (2.0 * source.smooth_sigma * source.smooth_sigma));
                virtual_sources.push_back({support_x, support_z, weight});
                sum += weight;
            }
        }
        for (const WeightedPoint &virtual_source : virtual_sources) {
            const double weight = virtual_source.weight / sum;
            const PointStencil support = locate_point(mesh, virtual_source.x, virtual_source.z);
            const femmesh::Triangle &tri =
                mesh.triangles[static_cast<std::size_t>(support.triangle_index)];
            for (int a = 0; a < 3; ++a) {
                assembled[femcfg::off_ux + tri.nodes[a]] += weight * tri.dN_dx[a];
                assembled[femcfg::off_uz + tri.nodes[a]] += weight * tri.dN_dz[a];
            }
        }
    }

    SourceStencil result;
    for (const std::pair<const int, double> &entry : assembled) {
        if (std::fabs(entry.second) <= 1.0e-18) continue;
        result.dofs.push_back(entry.first);
        result.coefficients.push_back(entry.second);
    }
    if (result.dofs.empty()) throw std::runtime_error("source stencil is empty");
    return result;
}

double interpolate_nodal(const PointStencil &stencil,
                         const std::vector<double> &field)
{
    double value = 0.0;
    for (int a = 0; a < stencil.count; ++a)
        value += stencil.weights[a] * field[static_cast<std::size_t>(stencil.nodes[a])];
    return value;
}

} // namespace cmame
