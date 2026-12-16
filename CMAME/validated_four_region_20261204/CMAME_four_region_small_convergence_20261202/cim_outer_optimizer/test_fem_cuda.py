"""Compare the four-region CUDA driver with the archived CPU discretization."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SMALL = ROOT / "CMAME_four_region_small_fwi_20261130"
FLAGS = ("-DNX=37 -DNZ=23 -DNT=2601 -DDX_VAL=10.0 -DDZ_VAL=10.0 "
         "-DDT_VAL=0.0001 -DNABSDEF=6 -DNBH=0 -DMASS_BLEND=0.5")
THETA = "0.01,-0.02,0.03,0.04"
DIRECTION = "1,-2,3,-4"


def test_wave_assembly(tmp_path):
    src = SMALL / "source_snapshot"
    cuda = ROOT / "fem_cuda"
    subprocess.run(["make", "-s", "-j6", "-C", src, "BUILD_DIR=" + str(tmp_path),
                    "CPPFLAGS=" + FLAGS, "CXXFLAGS=-O3 -std=c++14", "all"], check=True)
    lib = tmp_path / "libcmame_forward.a"
    probe = tmp_path / "probe.cpp"
    probe.write_text("""
#include "assembler.h"
#include <cstdio>

template<class T> void dump(const std::vector<T>& data) {
    auto size = data.size();
    std::fwrite(&size, sizeof(size), 1, stdout);
    std::fwrite(data.data(), sizeof(T), size, stdout);
}

int main() {
    auto model = femmat::ModelInput::default_model();
    for (size_t i=0; i<model.vp.size(); ++i) model.vp[i] += i%37;
    femmesh::Mesh mesh(false);
    for (bool free_top : {true, false}) {
        femasm::ElastSystem sys;
        femasm::build_system(mesh, femmat::Material(model), femcfg::dt, free_top, sys, false);
        for (auto p : {&sys.A, &sys.K_eff, &sys.C, &sys.M, &sys.K_xx, &sys.K_zz}) {
            dump(p->rowptr);
            dump(p->colind);
            dump(p->values);
            dump(p->diag);
        }
    }
}
""")

    def run_probe(*objects):
        exe = tmp_path / "probe"
        subprocess.run(["g++", "-O3", "-std=c++14", *FLAGS.split(), "-I", src, probe,
                        *objects, lib, "-o", exe], check=True)
        return subprocess.check_output([exe])

    reference = run_probe()
    obj = tmp_path / "wave_assembly.o"
    subprocess.run(["bash", cuda / "assemble.sh", src, obj, FLAGS], check=True)
    assert run_probe(obj) == reference


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
def test_matrix_rows(tmp_path):
    src = SMALL / "source_snapshot"
    cuda = ROOT / "fem_cuda"
    probe = tmp_path / "rows.cu"
    probe.write_text("""
#include "bicgstab.cuh"
#include <iostream>
int main() {
    using namespace gpu;
    using namespace femcfg;
    std::vector<femla::RowMap> rows(n);
    std::vector<double> input(n), expected, actual(n);
    for (int i = 0; i < n; ++i) {
        input[i] = std::sin(0.12*i);
        if (i%29 == 0) continue;
        for (int dz=-1; dz<=1; ++dz) for (int dx=-1; dx<=1; ++dx) {
            int x=i%Nx+dx, z=i%Nnodes/Nx+dz;
            if (x<0 || x>=Nx || z<0 || z>=Nz) continue;
            for (int comp=0; comp<2; ++comp)
                rows[i][x+z*Nx+comp*Nnodes] = 0.1*(dx+dz*5+comp+i%3);
        }
    }
    femla::SparseMatrixCSR a;
    a.build_from_rows(n,rows);
    a.multiply(input,expected);
    Storage mem;
    Matrix mat(mem,a);
    auto x=mem.upload(input), y=mem.allocate();
    each(n, [=] __device__ (int i) { y[i]=mat.row(i,x); });
    check(cudaMemcpy(actual.data(),y,n*sizeof(double),cudaMemcpyDeviceToHost));
    if (actual != expected) return 1;
    a.colind[0] = Nx*5;
    try {
        Matrix invalid(mem,a);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 2;
}
""")
    exe = tmp_path / "rows"
    subprocess.run(["nvcc", "-std=c++17", "-arch=native", "--extended-lambda",
                    "--fmad=false", "-O3", *FLAGS.split(), "-I", cuda, "-I", src,
                    probe, src / "sparse_matrix.cpp", "-lcublas", "-o", exe], check=True)
    subprocess.run([exe], check=True)


def run_case(work, binary, mode, label):
    dest = work / label
    subprocess.run([work / binary, work / "obs/seismograms.csv", dest,
                    mode, THETA, DIRECTION], check=True)
    metrics = json.loads((dest / "metrics.json").read_text())
    for value in (metrics["initial_residual"], metrics["forward_residual"],
                  metrics["tangent_residual"], *metrics.get("adjoint_residuals", [])):
        assert 0 <= value <= 1.01e-11, metrics
    if binary == "cuda":
        assert metrics["fem_backend"] == "cuda"
    traces = np.loadtxt(dest / "prediction/seismograms.csv", delimiter=",", skiprows=1)
    assert traces.shape == (2601, 8) and np.isfinite(traces).all()
    return metrics, traces


def compare(actual, expected, tolerance=1e-8):
    error = np.linalg.norm(np.subtract(actual, expected)) / np.linalg.norm(expected)
    print("relative error", error, flush=True)
    assert error < tolerance


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
def test_fem_cuda():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = SMALL / "source_snapshot"
        make = ["make", "-s", "-C", src, "BUILD_DIR=" + tmp, "CPPFLAGS=" + FLAGS,
                "CXXFLAGS=-O3 -std=c++14"]
        subprocess.run(make + ["-j6", "all"], check=True)
        lib = work / "libcmame_forward.a"
        compile_cpu = ["g++", "-O3", "-std=c++14", *FLAGS.split(), "-I", src]
        subprocess.run(compile_cpu + [src / "experiments/adjoint_driver.cpp", lib,
                                     "-o", work / "cpu"], check=True)
        # Generate observations independently of CUDA with the frozen source.
        subprocess.run(compile_cpu + ["-x", "c++", "-", "-x", "none", lib,
                                     "-o", work / "observe"], text=True, check=True, input="""
#define main archived_main
#include "experiments/fwi_theta_driver.cpp"
#undef main
#include "seismogram_io.h"
int main() {
    cmame::ForwardOptions opts;
    opts.solver_tol=1e-11;
    auto result=cmame::evaluate(model_for_theta(0.05),acquisition(),opts);
    cmame::ensure_directory("obs");
    cmame::write_shot_csv(result.shots.front(),"obs");
}
""")
        subprocess.run([work / "observe"], cwd=work, check=True)
        reference, cpu = run_case(work, "cpu", "adjoint", "reference")
        tangent, _ = run_case(work, "cpu", "tangent", "direction")
        subprocess.run(["bash", ROOT / "fem_cuda/build.sh", src, lib, work / "cuda", FLAGS],
                       check=True)
        gpu, traces = run_case(work, "cuda", "adjoint", "reverse")
        np.testing.assert_array_equal(traces[:, :2], cpu[:, :2])
        for channel in range(2, 8):
            compare(traces[:, channel], cpu[:, channel])
        compare(gpu["J"], reference["J"])
        compare(gpu["region_gradients"], reference["region_gradients"])
        for column in range(4, 7):
            def gradient(label):
                return np.loadtxt(work / label / "cell_gradients.csv", delimiter=",",
                                  skiprows=1, usecols=column)
            compare(gradient("reverse"), gradient("reference"))
        compare(np.dot(gpu["region_gradients"][-1], np.fromstring(DIRECTION, sep=",")),
                tangent["tangent_objective_derivative"], 1e-7)
        gpu_tangent, _ = run_case(work, "cuda", "tangent", "gpu_direction")
        compare(gpu_tangent["tangent_objective_derivative"], tangent["tangent_objective_derivative"])
        def derivative(label):
            return np.loadtxt(work / label / "tangent/seismograms.csv", delimiter=",", skiprows=1)[:, 2:]
        compare(derivative("gpu_direction"), derivative("direction"))
        forward, repeated = run_case(work, "cuda", "forward", "forward")
        assert forward["J"] == gpu["J"]
        np.testing.assert_array_equal(repeated, traces)
        objective, _ = run_case(work, "cuda", "objective", "objective")
        np.testing.assert_array_equal(objective["region_gradients"], gpu["region_gradients"][-1:])
        assert max(objective["primitive_errors"].values()) < 1e-10


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
def test_frozen_grid(tmp_path):
    dest = tmp_path / "run"
    subprocess.run([sys.executable, ROOT / "run_gpu_fwi.py", dest, "--check-only"], check=True)
    meta = json.loads((dest / "gpu_environment.json").read_text())
    assert meta["fem_backend"] == "cuda"
    assert meta["fem_check"]["max_channel_relative_error"] < 1e-8
    for directory in (SMALL.name, Path(__file__).resolve().parents[1].name):
        driver = dest / directory / "c2_small_driver"
        assert hashlib.sha256(driver.read_bytes()).hexdigest() == meta["binary_sha256"]
    actual = dest / "initial"
    reference = SMALL / "output/recovery_360x220_v1/initial"
    gpu = json.loads((actual / "metrics.json").read_text())
    cpu = json.loads((reference / "metrics.json").read_text())
    assert gpu["fem_backend"] == "cuda"
    for field in ("nx", "nz", "nt", "region_cell_counts", "tape_bytes"):
        assert gpu[field] == cpu[field]
    assert max(gpu["forward_residual"], *gpu["adjoint_residuals"]) <= 1.01e-11
    compare(gpu["J"], cpu["J"])
    compare(gpu["region_gradients"], cpu["region_gradients"])
    def samples(path):
        return np.loadtxt(path / "prediction/seismograms.csv", delimiter=",", skiprows=1)
    a, b = samples(actual), samples(reference)
    np.testing.assert_allclose(a[:, :2], b[:, :2], rtol=1e-12, atol=1e-12)
    for c in range(2, 8):
        compare(a[:, c], b[:, c])


def test_invalid_fem_results():
    sys.path.insert(0, str(ROOT))
    try:
        from run_gpu_fwi import _compare_initial
    finally:
        sys.path.pop(0)
    reference = SMALL / "output/recovery_360x220_v1/initial"
    with tempfile.TemporaryDirectory() as tmp:
        actual = Path(tmp) / "initial"
        shutil.copytree(reference, actual)
        metrics = actual / "metrics.json"
        original = json.loads(metrics.read_text())
        original["fem_backend"] = "cuda"
        for field, value in [("fem_backend", "cpu"), ("forward_residual", 1e-7),
                             ("adjoint_residuals", [float("nan")]), ("J", 0),
                             ("region_gradients", [[0]*4])]:
            metrics.write_text(json.dumps({**original, field: value}))
            with np.testing.assert_raises(ValueError):
                _compare_initial(actual, reference)
        metrics.write_text(json.dumps(original))
        path = actual / "prediction/seismograms.csv"
        traces = np.loadtxt(path, delimiter=",", skiprows=1)
        traces[-1, -1] += 1
        np.savetxt(path, traces, delimiter=",", header=path.read_text().splitlines()[0], comments="")
        with np.testing.assert_raises(ValueError):
            _compare_initial(actual, reference)


if __name__ == "__main__":
    test_invalid_fem_results()
    with tempfile.TemporaryDirectory() as tmp:
        test_wave_assembly(Path(tmp))
        test_matrix_rows(Path(tmp))
    test_fem_cuda()
    with tempfile.TemporaryDirectory() as tmp:
        test_frozen_grid(Path(tmp))
    print("CUDA FEM checks passed")
