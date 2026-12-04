"""Audit the measured four-region objective and run bounded BFGS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research"))
from optimizer_helpers_v1 import bfgs, fd, stopping, wave

EPS = 9.765625e-6
DIRECTION = np.array([1., -1., 1., -1.])
ZERO = np.zeros(4)


def save(path, record):
    with path.open("x") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path, help="completed forward output directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, required=True, help="completed two-update run")
    parser.add_argument("--updates", type=int, default=20)
    args = parser.parse_args()
    origin = args.observation.resolve()
    out = args.output.resolve()
    out.mkdir()
    replay = args.replay.resolve()
    settings = json.loads((ROOT / "research/protocol.json").read_text())["settings"]
    metadata = json.loads((origin / "manifest.json").read_text())
    build_id = (ROOT / "build_info.txt").read_text().splitlines()[0].split("=", 1)[1]
    spec = json.loads((ROOT / "CASE_SPEC.json").read_text())
    shot, = metadata["shots"]
    obs = origin / shot["file"]
    check(metadata["status"] == "complete", "incomplete observation")
    check((metadata["build"]["nx"], metadata["build"]["nz"], shot["nsamples"], shot["nchannels"])
          == (1081, 661, 2601, 6), "observation shape differs from new grid")
    check(metadata["build"]["dt_s"] == 0.0001 and metadata["build"]["nabs"] == 180,
          "observation time or PML mismatch")
    source = shot["source"]
    check([source["x_m"], source["z_m"]] == spec["source_m"] and source["f0_hz"] == 50
          and source["startup"] == "c2" and source["startup_duration_s"] == 0.02,
          "source contract mismatch")
    check([(c["x_m"], c["z_m"], c["component"]) for c in shot["channels"]]
          == [(x, z, c) for x, z in spec["receivers_m"] for c in ("vx", "vz")],
          "receiver contract mismatch")
    check(shot["initial_state"]["force_norm"] == shot["initial_state"]["acceleration_norm"] == 0,
          "initial acceleration mode must be equivalent for this C2 case")
    check(shot["diagnostics"]["max_true_relative_residual"] <= settings["residual_limit"],
          "observation residual above limit")
    # Reuse needs a recorded SHA for the actual binary and the observation.
    observed = wave(obs)
    energy = observed @ observed
    check(np.isfinite(energy) and energy > 0, "invalid observation energy")
    save(out / "protocol_used.json", dict(observation_sha256=hashlib.sha256(obs.read_bytes()).hexdigest(),
                                         build_id=build_id, updates=args.updates, settings=settings))
    max_residual = shot["diagnostics"]["max_true_relative_residual"]

    old_protocol = json.loads((replay / "protocol_used.json").read_text())
    check(old_protocol == dict(observation_sha256=hashlib.sha256(obs.read_bytes()).hexdigest(),
                               build_id=build_id, updates=2, settings=settings), "replay protocol differs")
    cached = {"initial", "fd_plus", "fd_minus", "gradient_01", "update_01_trial_00", "update_02_trial_00"}

    def call(name, mode, theta):
        nonlocal max_residual
        folder = (replay if name in cached else out) / name
        if name not in cached:
            values = ",".join(format(v, ".17g") for v in theta)
            cmd = [str(ROOT / "c2_small_driver"), str(obs), str(folder), mode, values, "0,0,0,0"]
            start = time.monotonic()
            print(f"START {name} {mode}", flush=True)
            with (out / f"{name}.log").open("x") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            print(f"DONE {name} {time.monotonic()-start:.1f} s", flush=True)
        result = json.loads((folder / "metrics.json").read_text())
        check(result["status"] == "complete" and result["build_id"] == build_id
              and result["mode"] == mode and np.allclose(result["theta"], theta, rtol=0, atol=1e-15),
              f"{name}: unexpected build, configuration or parameters")
        check(result["region_cell_counts"] == [10800]*4, f"{name}: wrong region areas")
        check(result["acquisition_fingerprint"] == metadata["acquisition_fingerprint"],
              f"{name}: acquisition differs from observation")
        residual = max(result["initial_residual"], result["forward_residual"],
                       *result.get("adjoint_residuals", []))
        check(np.isfinite(residual) and residual <= settings["residual_limit"],
              f"{name}: linear residual {residual:.3g}")
        max_residual = max(max_residual, residual)
        error = wave(folder / "prediction/seismograms.csv") - observed
        objective = error @ error / (2 * energy)
        check(np.isclose(objective, result["J"], rtol=1e-11, atol=1e-20), f"{name}: objective mismatch")
        return result

    cases = [("initial", "objective", ZERO), ("fd_plus", "forward", EPS * DIRECTION),
             ("fd_minus", "forward", -EPS * DIRECTION)]
    initial, plus, minus = [call(*case) for case in cases]
    gradient = np.asarray(initial["region_gradients"][-1])
    derivative = fd(plus, minus, gradient, DIRECTION, EPS, settings)
    save(out / "initial_derivative_check.json", derivative)
    check(derivative["passed"], "initial finite-difference check failed")
    print(f"FD relative discrepancy {derivative['relative_error']:.3g}", flush=True)
    check(np.linalg.norm(gradient, np.inf) > 0, "initial model already stationary")
    # Use the parent's BFGS update with a scalar initial inverse Hessian.
    h0 = np.eye(4)*settings["step_inf_cap"]/np.linalg.norm(gradient, np.inf)
    inverse = h0.copy()
    theta = ZERO.copy()
    current = initial
    accepted = []
    points = [initial]
    reason = "update_budget"
    for step in range(1, args.updates+1):
        status = stopping(points, settings)
        if status["converged"]:
            reason = "predeclared_convergence"
            break
        direction = -inverse @ gradient
        direction *= min(1., settings["step_inf_cap"]/np.linalg.norm(direction, np.inf))
        slope = float(gradient @ direction)
        check(slope < 0, "invalid descent slope")
        for backtrack in range(settings["max_backtracks"]+1):
            alpha = settings["backtrack_factor"]**backtrack
            candidate = theta + alpha*direction
            if np.max(np.abs(candidate)) > 0.1:
                continue
            bound = current["J"] + settings["Armijo_c"]*alpha*slope
            label = f"update_{step:02d}_trial_{backtrack:02d}"
            trial = call(label, "forward", candidate)
            if trial["J"] < current["J"] and trial["J"] <= bound:
                record = dict(theta=candidate.tolist(), objective=trial["J"], armijo_bound=bound,
                              alpha=alpha, label=label)
                accepted.append(record)
                save(out / f"accepted_{step:02d}.json", record)
                if step <= 2:
                    old_record = json.loads((replay / f"accepted_{step:02d}.json").read_text())
                    check(record["label"] == old_record["label"] and
                          np.allclose(candidate, old_record["theta"], rtol=0, atol=1e-15),
                          "historical step replay differs")
                if step <= args.updates:
                    next_point = call(f"gradient_{step:02d}", "objective", candidate)
                    check(np.isclose(next_point["J"], trial["J"], rtol=1e-8, atol=1e-16),
                          "forward and adjoint prediction objectives disagree")
                    next_gradient = np.asarray(next_point["region_gradients"][-1])
                    inverse, _ = bfgs(inverse, candidate-theta, next_gradient-gradient, h0)
                    gradient = next_gradient
                    points.append(next_point)
                    status = stopping(points, settings)
                    save(out / f"stopping_{step:02d}.json", status)
                    if status["converged"]:
                        reason = "predeclared_convergence"
                current = trial
                theta = candidate
                break
        else:
            raise RuntimeError("no feasible Armijo step within budget")
    # The truth is loaded only for scoring the selected model.
    truth = json.loads((ROOT / "scoring_only/truth.json").read_text())["vp_true_m_s"]
    vp = 3000 * (1+theta)
    error = vp-truth
    scored = dict(status="complete", termination=reason, accepted=accepted,
                  convergence=stopping(points, settings),
                  regional_accuracy_pass=bool(np.all(abs(error)<=settings["scoring_vp_error_tolerance_m_s"])),
                  J_initial=initial["J"], J_final=current["J"],
                  vp_final_m_s=vp.tolist(), errors_m_s=error.tolist(),
                  max_abs_error_m_s=float(np.max(np.abs(error))),
                  max_true_relative_residual=max_residual, gradient_check=derivative)
    save(out / "summary.json", scored)
    print(json.dumps(scored, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
