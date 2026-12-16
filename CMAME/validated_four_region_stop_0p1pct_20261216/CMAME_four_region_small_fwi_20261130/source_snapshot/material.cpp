/* =============================================================================
 *  material.cpp
 * ===========================================================================*/
#include "material.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <utility>

namespace femmat {

using femcfg::NcellX;
using femcfg::NcellZ;
using femcfg::Ncells;
using femcfg::Vp1;  using femcfg::Vs1;  using femcfg::rho1;
using femcfg::Vp2;  using femcfg::Vs2;  using femcfg::rho2;
using femcfg::borehole_iz_lo;
using femcfg::borehole_iz_hi;
using femcfg::NBH_val;

namespace {

const double kMinVpVsRatio = std::sqrt(4.0 / 3.0);

std::string trim(const std::string &value)
{
    const std::string whitespace = " \t\r\n";
    const std::string::size_type first = value.find_first_not_of(whitespace);
    if (first == std::string::npos) return "";
    return value.substr(first, value.find_last_not_of(whitespace) - first + 1);
}

void validate_material_values(double vp, double vs, double rho,
                              const std::string &where)
{
    if (!std::isfinite(vp) || !std::isfinite(vs) || !std::isfinite(rho))
        throw std::runtime_error(where + ": vp, vs and rho must be finite");
    if (!(rho > 0.0) || !(vs > 0.0) || !(vp > 0.0))
        throw std::runtime_error(where + ": solid model requires rho>0, vs>0 and vp>0");
    if (!(vp / vs > kMinVpVsRatio))
        throw std::runtime_error(where
            + ": isotropic solid requires vp^2 > (4/3) vs^2");
}

CellProps make_props(double rho, double vp, double vs, const std::string &where)
{
    validate_material_values(vp, vs, rho, where);

    const double vs2 = vs * vs;
    const double vp2 = vp * vp;
    // Preserve the baseline multiplication order for waveform regression.
    const double mu = rho * vs * vs;
    const double rho_vp2 = rho * vp * vp;
    const double twice_mu = 2.0 * mu;
    // Keep this as the baseline expression (including compiler FP contraction).
    const double lambda = rho * vp * vp - 2.0 * mu;
    const double bulk = lambda + (2.0 / 3.0) * mu;
    const double longitudinal = lambda + twice_mu;
    if (!std::isfinite(vs2) || !std::isfinite(vp2)
        || !std::isfinite(mu) || !std::isfinite(rho_vp2)
        || !std::isfinite(twice_mu) || !std::isfinite(lambda)
        || !std::isfinite(bulk) || !std::isfinite(longitudinal)
        || !(mu > 0.0) || !(bulk > 0.0) || !(longitudinal > 0.0))
        throw std::runtime_error(where
            + ": vp/vs/rho to lambda/mu conversion overflowed or underflowed");

    CellProps p;
    p.rho    = rho;
    p.mu     = mu;
    p.lambda = lambda;
    return p;
}

void require_compiled_layout(const ModelLayout &layout)
{
    if (layout.nx != femcfg::Nx || layout.nz != femcfg::Nz)
        throw std::runtime_error("model layout node dimensions do not match compiled FEM grid");
    if (layout.dx != femcfg::dx || layout.dz != femcfg::dz)
        throw std::runtime_error("model layout spacing does not match compiled FEM grid");
    if (layout.origin_x != 0.0 || layout.origin_z != 0.0)
        throw std::runtime_error("compiled FEM grid currently requires model origin (0,0)");
}

} // namespace

void ModelLayout::validate() const
{
    if (nx < 2 || nz < 2)
        throw std::runtime_error("model layout requires at least 2x2 nodes");
    if (!std::isfinite(dx) || !std::isfinite(dz) || !(dx > 0.0) || !(dz > 0.0))
        throw std::runtime_error("model layout dx and dz must be finite and positive");
    if (!std::isfinite(origin_x) || !std::isfinite(origin_z))
        throw std::runtime_error("model layout origin must be finite");
    if (axis_order != "x_fast_z_down")
        throw std::runtime_error("model layout axis_order must be x_fast_z_down");
}

std::size_t ModelLayout::cell_count() const
{
    validate();
    return static_cast<std::size_t>(ncell_x())
         * static_cast<std::size_t>(ncell_z());
}

void ModelInput::validate() const
{
    layout.validate();
    require_compiled_layout(layout);
    const std::size_t expected = layout.cell_count();
    if (vp.size() != expected || vs.size() != expected || rho.size() != expected)
        throw std::runtime_error("model arrays must each contain exactly "
            + std::to_string(expected) + " x-fast, z-down cell values");
    for (std::size_t cell = 0; cell < expected; ++cell) {
        const std::string where = "model cell " + std::to_string(cell);
        (void)make_props(rho[cell], vp[cell], vs[cell], where);
    }
}

ModelInput ModelInput::from_file(const std::string &path)
{
    std::ifstream input(path.c_str());
    if (!input) throw std::runtime_error("cannot open model file: " + path);

    ModelInput model;
    const std::size_t expected = model.layout.cell_count();
    std::string line;
    int line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const std::string::size_type comment = line.find('#');
        if (comment != std::string::npos) line.erase(comment);
        if (trim(line).empty()) continue;
        std::replace(line.begin(), line.end(), ',', ' ');

        std::istringstream values(line);
        double vp_value = 0.0, vs_value = 0.0, rho_value = 0.0;
        if (!(values >> vp_value >> vs_value >> rho_value))
            throw std::runtime_error("malformed model row " + std::to_string(line_number)
                + ": expected exactly vp vs rho");
        std::string extra;
        if (values >> extra)
            throw std::runtime_error("extra value in model row " + std::to_string(line_number));
        const std::string where = "invalid model row " + std::to_string(line_number);
        (void)make_props(rho_value, vp_value, vs_value, where);
        if (model.vp.size() >= expected)
            throw std::runtime_error("too many model rows at line "
                + std::to_string(line_number) + "; expected " + std::to_string(expected));
        model.vp.push_back(vp_value);
        model.vs.push_back(vs_value);
        model.rho.push_back(rho_value);
    }
    if (input.bad()) throw std::runtime_error("I/O error while reading model file: " + path);
    if (model.vp.size() != expected)
        throw std::runtime_error("model file must contain exactly "
            + std::to_string(expected) + " rows of vp vs rho; found "
            + std::to_string(model.vp.size()));
    model.validate();
    return model;
}

ModelInput ModelInput::default_model()
{
    ModelInput model;
    const std::size_t count = model.layout.cell_count();
    model.vp.assign(count, Vp1);
    model.vs.assign(count, Vs1);
    model.rho.assign(count, rho1);
    for (int icz = 0; icz < NcellZ; ++icz) {
        for (int icx = 0; icx < NcellX; ++icx) {
            const bool in_layer = (NBH_val > 0)
                               && (icz >= borehole_iz_lo)
                               && (icz < borehole_iz_hi);
            if (!in_layer) continue;
            const std::size_t cell = static_cast<std::size_t>(icx + icz * NcellX);
            model.vp[cell] = Vp2;
            model.vs[cell] = Vs2;
            model.rho[cell] = rho2;
        }
    }
    model.validate();
    return model;
}

Material::Material()
    : Material(ModelInput::default_model())
{
    default_model_ = true;
    n_layer_cells_ = 0;
    for (int icz = 0; icz < NcellZ; icz++) {
        for (int icx = 0; icx < NcellX; icx++) {
            const bool in_layer = (NBH_val > 0)
                                && (icz >= borehole_iz_lo)
                                && (icz <  borehole_iz_hi);
            if (in_layer) n_layer_cells_++;
        }
    }
}

Material::Material(const std::string &model_file)
    : Material(ModelInput::from_file(model_file))
{
    loaded_from_file_ = true;
    model_file_ = model_file;
}

Material::Material(const ModelInput &model)
{
    model.validate();
    const std::size_t count = model.layout.cell_count();
    cells_.reserve(count);
    for (std::size_t cell = 0; cell < count; ++cell)
        cells_.push_back(make_props(model.rho[cell], model.vp[cell], model.vs[cell],
            "model cell " + std::to_string(cell)));
}

void Material::print_summary() const
{
    if (!default_model_) {
        double rho_min = cells_[0].rho, rho_max = cells_[0].rho;
        double vp_min = 1.0e300, vp_max = 0.0;
        double vs_min = 1.0e300, vs_max = 0.0;
        for (const CellProps &cell : cells_) {
            const double vs = std::sqrt(cell.mu / cell.rho);
            const double vp = std::sqrt((cell.lambda + 2.0 * cell.mu) / cell.rho);
            rho_min = std::min(rho_min, cell.rho);
            rho_max = std::max(rho_max, cell.rho);
            vp_min = std::min(vp_min, vp); vp_max = std::max(vp_max, vp);
            vs_min = std::min(vs_min, vs); vs_max = std::max(vs_max, vs);
        }
        printf("[material] Runtime model: %s\n",
               loaded_from_file_ ? model_file_.c_str() : "<memory>");
        printf("[material] Vp=[%g,%g] Vs=[%g,%g] rho=[%g,%g]\n",
               vp_min, vp_max, vs_min, vs_max, rho_min, rho_max);
        return;
    }
    printf("[material] Background : Vp=%g Vs=%g rho=%g  (mu=%.3e, lambda=%.3e)\n",
           Vp1, Vs1, rho1,
           rho1 * Vs1 * Vs1,
           rho1 * Vp1 * Vp1 - 2.0 * rho1 * Vs1 * Vs1);
    if (NBH_val > 0) {
        printf("[material] High-V layer: Vp=%g Vs=%g rho=%g  (mu=%.3e, lambda=%.3e)\n",
               Vp2, Vs2, rho2,
               rho2 * Vs2 * Vs2,
               rho2 * Vp2 * Vp2 - 2.0 * rho2 * Vs2 * Vs2);
        printf("[material] Layer occupies iz∈[%d, %d)  (%d / %d cells, %.2f%%)\n",
               borehole_iz_lo, borehole_iz_hi,
               n_layer_cells_, Ncells,
               100.0 * n_layer_cells_ / (double)Ncells);
    } else {
        printf("[material] NBH=0  -> homogeneous medium\n");
    }
}

ParameterMap::ParameterMap(ModelInput fixed_model, std::vector<int> active_cells,
                           bool free_surface)
    : fixed_model_(std::move(fixed_model)),
      active_cells_(std::move(active_cells)),
      free_surface_(free_surface)
{
    fixed_model_.validate();
    validate_pml_geometry();
    if (active_cells_.empty())
        throw std::runtime_error("parameter map requires at least one active cell");

    std::vector<bool> seen(fixed_model_.layout.cell_count(), false);
    for (int cell : active_cells_) {
        if (cell < 0 || static_cast<std::size_t>(cell) >= seen.size())
            throw std::runtime_error("active cell index out of range: " + std::to_string(cell));
        if (seen[static_cast<std::size_t>(cell)])
            throw std::runtime_error("duplicate active cell index: " + std::to_string(cell));
        if (is_pml_cell(cell))
            throw std::runtime_error("active cell lies in fixed PML region: "
                + std::to_string(cell));
        seen[static_cast<std::size_t>(cell)] = true;
    }
}

void ParameterMap::validate_pml_geometry() const
{
    const int ncell_x = fixed_model_.layout.ncell_x();
    const int ncell_z = fixed_model_.layout.ncell_z();
    const int nabs = femcfg::NABS;
    if (nabs < 0) throw std::runtime_error("PML thickness must be nonnegative");
    if (nabs == 0) return;
    if (2 * nabs >= ncell_x)
        throw std::runtime_error("side PMLs leave no physical x cells");
    if (free_surface_) {
        if (nabs >= ncell_z)
            throw std::runtime_error("bottom PML leaves no physical z cells");
    } else if (2 * nabs >= ncell_z) {
        throw std::runtime_error("top/bottom PMLs leave no physical z cells");
    }
}

bool ParameterMap::is_pml_cell(int cell_id) const
{
    const int nabs = femcfg::NABS;
    if (nabs == 0) return false;
    const int ncell_x = fixed_model_.layout.ncell_x();
    const int ncell_z = fixed_model_.layout.ncell_z();
    const int icz = cell_id / ncell_x;
    const int icx = cell_id - icz * ncell_x;
    const bool side = icx < nabs || icx >= ncell_x - nabs;
    const bool bottom = icz >= ncell_z - nabs;
    const bool top = !free_surface_ && icz < nabs;
    return side || bottom || top;
}

ModelInput ParameterMap::apply_vp(const std::vector<double> &values) const
{
    if (values.size() != active_cells_.size())
        throw std::runtime_error("active Vp vector has size " + std::to_string(values.size())
            + "; expected " + std::to_string(active_cells_.size()));
    ModelInput updated = fixed_model_;
    for (std::size_t i = 0; i < values.size(); ++i)
        updated.vp[static_cast<std::size_t>(active_cells_[i])] = values[i];
    updated.validate();
    return updated;
}

std::vector<double> ParameterMap::restrict_vp(
    const std::vector<double> &full_gradient) const
{
    const std::size_t expected = fixed_model_.layout.cell_count();
    if (full_gradient.size() != expected)
        throw std::runtime_error("full Vp gradient has size "
            + std::to_string(full_gradient.size()) + "; expected "
            + std::to_string(expected));
    std::vector<double> active_gradient;
    active_gradient.reserve(active_cells_.size());
    for (int cell : active_cells_)
        active_gradient.push_back(full_gradient[static_cast<std::size_t>(cell)]);
    return active_gradient;
}

} // namespace femmat
