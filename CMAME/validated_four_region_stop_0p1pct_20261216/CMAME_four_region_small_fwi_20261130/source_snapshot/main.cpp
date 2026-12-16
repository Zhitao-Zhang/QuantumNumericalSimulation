// Stage-1 CLI adapter. Reusable forward operator: evaluate() in forward_api.h.
#include "forward_api.h"
#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include "acquisition.h"
#include "assembler.h"
#include "config.h"
#include "forward_solver.h"
#include "linear_solver.h"
#include "material.h"
#include "mesh.h"

int main(int argc, char **argv)
{
    try {
        if (argc>1 && std::string(argv[1])=="--build-info") {
            const auto b=cmame::build_info();
            std::printf("build_id=%s\nnx=%d nz=%d nt=%d dx=%.17g dz=%.17g dt=%.17g nabs=%d\n",
                        b.build_id.c_str(),b.nx,b.nz,b.nt,b.dx,b.dz,b.dt,b.nabs);
            return 0;
        }
        if (argc!=2 && argc!=4) throw std::invalid_argument("expected acquisition.cfg [--initial-acceleration legacy_zero|mass_equilibrium] (or --build-info)");
        const auto config=cmame::load_run_config(argv[1]);
        // CLI compatibility only: evaluate() itself always needs an explicit model.
        const auto model=config.model_file.empty()?femmat::ModelInput::default_model():
                                                  femmat::ModelInput::from_file(config.model_file);
        cmame::ForwardOptions options;
        if (argc==4) {
            if (std::string(argv[2])!="--initial-acceleration")
                throw std::invalid_argument("expected --initial-acceleration");
            options.initial_acceleration=cmame::parse_initial_acceleration_mode(argv[3]);
        }
        options.write_output=true;
        options.output_dir=config.output_dir;
        options.save_snapshots=config.save_snapshots;
        options.snapshot_stride=config.snapshot_stride;
        options.solver_tol=config.solver_tol;
        options.solver_max_iter=config.solver_max_iter;
        options.allow_pml_receivers=config.allow_pml_receivers;
        options.verbose=config.verbose;
        const auto result=cmame::evaluate(model,config,options);
        std::printf("complete: %s\nmodel=%s shots=%zu elapsed=%.6g s\n",
                    options.output_dir.c_str(),result.model_fingerprint.c_str(),
                    result.shots.size(),result.total_seconds);
        return 0;
    } catch (const cmame::ForwardError& e) {
        std::fprintf(stderr,"FORWARD_ERROR code=%s model=%s shot=%s step=%d iterations=%d residual=%.17g: %s\n",
                     e.code.c_str(),e.model_fingerprint.c_str(),e.shot_id.c_str(),e.time_step,
                     e.iterations,e.relative_residual,e.what());
        return 2;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        std::fprintf(stderr, "usage: %s [acquisition.cfg]\n", argv[0]);
        return 1;
    }
}
