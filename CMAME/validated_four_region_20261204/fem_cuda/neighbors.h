#pragma once
#include "config.h"
#include <stdexcept>

namespace p1 {
inline int slot(int i, int j) {
    constexpr int nx = femcfg::Nx, nodes = femcfg::Nnodes;
    const int dx = j%nx - i%nx;
    const int dz = (j%nodes)/nx - (i%nodes)/nx;
    if (j < 0 || j >= femcfg::Ntot || dz < -1 || dz > 1 || dx < -1 || dx > 1)
        throw std::invalid_argument("outside P1 assembly stencil");
    return 4 + 3*dz + dx;
}
}
