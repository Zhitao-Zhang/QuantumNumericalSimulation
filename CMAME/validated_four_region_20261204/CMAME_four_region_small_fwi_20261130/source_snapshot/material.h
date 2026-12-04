/* =============================================================================
 *  material.h
 *  ---------------------------------------------------------------------------
 *  逐 cell 的物性 (ρ, λ, μ)。
 *
 *  与 FDM 一致（Quantum/FDM/ImplicitV2/main.cpp 里的 build_medium）：
 *      cell (icx, icz) 若 iz∈[100, 120) 则取固体 2（高速夹层），否则固体 1。
 *  两个三角形共享同一 cell 的物性。
 *
 *  README §7.2 的建议是“P1 空间上 5 场都用连续 P1”，这与逐 cell 的常物性
 *  完全兼容：每个单元内 (λ+2μ), λ, μ, ρ 都取常数，形函数积分闭式给出。
 *
 *  模型输入统一为 x-fast, z-down 的逐 cell Vp/Vs/rho 数组。
 *  文件输入只是 ModelInput 的 I/O 包装；反演迭代直接使用内存数组。
 * ===========================================================================*/
#ifndef FEM_MATERIAL_H
#define FEM_MATERIAL_H

#include <cstddef>
#include <stdexcept>
#include <vector>
#include <string>

#include "config.h"

namespace femmat {

struct ModelLayout {
    int nx = femcfg::Nx;  // number of nodes in x
    int nz = femcfg::Nz;  // number of nodes in z
    double dx = femcfg::dx;
    double dz = femcfg::dz;
    double origin_x = 0.0;
    double origin_z = 0.0;
    std::string axis_order = "x_fast_z_down";

    void validate() const;
    int ncell_x() const { return nx - 1; }
    int ncell_z() const { return nz - 1; }
    std::size_t cell_count() const;
};

struct ModelInput {
    ModelLayout layout;
    std::vector<double> vp;
    std::vector<double> vs;
    std::vector<double> rho;

    void validate() const;
    static ModelInput from_file(const std::string &path);
    static ModelInput default_model();
};

struct CellProps {
    double rho;
    double lambda;
    double mu;
    double lambda_plus_2mu() const { return lambda + 2.0 * mu; }
};

class Material {
public:
    Material();
    explicit Material(const std::string &model_file);
    explicit Material(const ModelInput &model);

    // 按 cell_id 查
    const CellProps& at_cell(int cell_id) const {
        return cells_.at(static_cast<std::size_t>(cell_id));
    }

    // 按 (icx, icz) 查
    const CellProps& at(int icx, int icz) const {
        if (icx < 0 || icx >= femcfg::NcellX || icz < 0 || icz >= femcfg::NcellZ)
            throw std::out_of_range("material cell coordinates out of range");
        return cells_.at(static_cast<std::size_t>(icx + icz * femcfg::NcellX));
    }

    // 供调试输出：统计每种介质的 cell 数
    int  n_layer_cells() const { return n_layer_cells_; }
    int  n_background() const  { return femcfg::Ncells - n_layer_cells_; }

    void print_summary() const;
    bool loaded_from_file() const { return loaded_from_file_; }
    const std::string& model_file() const { return model_file_; }

private:
    std::vector<CellProps> cells_;
    int n_layer_cells_ = 0;
    bool loaded_from_file_ = false;
    bool default_model_ = false;
    std::string model_file_;
};

// Selects the inversion Vp variables from a full, fixed computational model.
// PML cells are never active: their Vp/Vs/rho remain those of fixed_model.
class ParameterMap {
public:
    ParameterMap(ModelInput fixed_model, std::vector<int> active_cells,
                 bool free_surface);

    ModelInput apply_vp(const std::vector<double> &values) const;
    std::vector<double> restrict_vp(const std::vector<double> &full_gradient) const;

    const std::vector<int>& active_cells() const { return active_cells_; }
    const ModelInput& fixed_model() const { return fixed_model_; }
    bool free_surface() const { return free_surface_; }

private:
    ModelInput fixed_model_;
    std::vector<int> active_cells_;
    bool free_surface_ = true;

    bool is_pml_cell(int cell_id) const;
    void validate_pml_geometry() const;
};

} // namespace femmat

#endif // FEM_MATERIAL_H
