#pragma once

#include "assembler.h"
#include "neighbors.h"

namespace femasm {

// A structured P1 node has at most nine neighbors per displacement component.
// Record the touched slots, including explicit zeros, in CSR column order.
template<int Blocks>
class StencilRows {
    static constexpr int nx = femcfg::Nx;
    static constexpr int nodes = femcfg::Nnodes;


    struct Row {
        unsigned mask = 0;
        double values[9*Blocks] = {};
    };
    std::vector<Row> rows;

    struct Ref {
        Row& row;
        int i;
        double& operator[](int j) const {
            if (Blocks == 1 && i/nodes != j/nodes)
                throw std::logic_error("unexpected cross-component coupling");
            const int k = (Blocks == 1 ? 0 : 9*(j/nodes)) + p1::slot(i,j);
            row.mask |= 1u << k;
            return row.values[k];
        }
    };

public:
    StencilRows() : rows(femcfg::Ntot) {}
    Ref operator[](int i) { return {rows[i], i}; }

    void finish(femla::SparseMatrixCSR& a) {
        a.n = femcfg::Ntot;
        a.rowptr.assign(a.n+1, 0);
        for (int i=0; i<a.n; ++i)
            a.rowptr[i+1] = a.rowptr[i] + __builtin_popcount(rows[i].mask);
        a.colind.resize(a.rowptr.back());
        a.values.resize(a.rowptr.back());
        a.diag.assign(a.n, 1.0);
        for (int i=0; i<a.n; ++i) {
            int pos = a.rowptr[i];
            const auto& row = rows[i];
            for (unsigned bits=row.mask; bits; bits &= bits-1) {
                const int k = __builtin_ctz(bits);
                const int base = Blocks == 1 ? i : i%nodes + (k/9)*nodes;
                const int j = base + (k%9/3-1)*nx + k%3-1;
                a.colind[pos] = j;
                a.values[pos++] = row.values[k];
                if (i == j && row.values[k] != 0) a.diag[i] = row.values[k];
            }
        }
        std::vector<Row>().swap(rows);
    }
};
}
