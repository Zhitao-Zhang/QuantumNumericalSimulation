/* =============================================================================
 *  field_io.cpp
 * ===========================================================================*/
#include "field_io.h"

#include <cstdio>
#include <cstddef>
#include <stdexcept>

namespace femio {

void wfile2d(const char* fn, const float* data, int nrows, int ncols)
{
    FILE* fp = std::fopen(fn, "wt");
    if (!fp) throw std::runtime_error(std::string("cannot open snapshot: ")+fn);
    for (int i = 0; i < nrows; i++) {
        for (int j = 0; j < ncols; j++)
            std::fprintf(fp, "%e ", data[(size_t)i * (size_t)ncols + (size_t)j]);
        std::fprintf(fp, "\n");
    }
    const bool failed=std::ferror(fp)!=0;
    const int closed=std::fclose(fp);
    if (failed || closed!=0) throw std::runtime_error(std::string("snapshot write failed: ")+fn);
}

void wfile2d_d(const char* fn, const std::vector<double> &v, int nrows, int ncols)
{
    std::vector<float> tmp((size_t)nrows * (size_t)ncols);
    for (size_t k = 0; k < tmp.size(); k++) tmp[k] = (float)v[k];
    wfile2d(fn, tmp.data(), nrows, ncols);
}

void write_snapshot_fields(const std::string &directory,
                           int it, int Nx, int Nz,
                           const std::vector<double> &vx,
                           const std::vector<double> &vz,
                           const std::vector<double> &sxx,
                           const std::vector<double> &szz,
                           const std::vector<double> &sxz)
{
    char basename[128];
    const size_t Nnodes = (size_t)Nx * (size_t)Nz;
    std::vector<float> tmp(Nnodes);
    auto dump = [&](const std::vector<double> &fld, const char *tag){
        for (size_t k = 0; k < Nnodes; k++) tmp[k] = (float)fld[k];
        std::snprintf(basename, sizeof(basename), "snap_%s_it%04d.dat", tag, it);
        const std::string fn = directory.empty()
                             ? std::string(basename)
                             : directory + "/" + basename;
        wfile2d(fn.c_str(), tmp.data(), Nz, Nx);
    };
    dump(vx,  "vx" );
    dump(vz,  "vz" );
    dump(sxx, "txx");
    dump(szz, "tzz");
    dump(sxz, "txz");
}

void write_snapshot_fields(int it, int Nx, int Nz,
                           const std::vector<double> &vx,
                           const std::vector<double> &vz,
                           const std::vector<double> &sxx,
                           const std::vector<double> &szz,
                           const std::vector<double> &sxz)
{
    write_snapshot_fields("", it, Nx, Nz, vx, vz, sxx, szz, sxz);
}

} // namespace femio
