"""Run a resumable multi-update CIM outer-optimizer recovery experiment."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


from cim_fwi_step import OLD as SOURCE_ROOT, RESEARCH_ROOT as CASE_ROOT
from CMAME_four_region_small_convergence_20261202.research.optimizer_helpers_v1 import stopping

ROOT = Path(__file__).resolve().parent
OBSERVATION = SOURCE_ROOT / "output/small_true_v2/S/seismograms.csv"
TRUTH_FILE = CASE_ROOT / "CMAME_four_region_small_convergence_20261202/scoring_only/truth.json"
STEP_SCRIPT = ROOT / "cim_fwi_step.py"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def waveform(path):
    if path.suffix == ".txt":
        return np.loadtxt(path, dtype=np.float64).ravel()
    return np.loadtxt(path, delimiter=",", skiprows=1)[:, 2:].ravel()


def audit_step(step_dir, observation, observed_energy, summary):
    baseline_csv = step_dir / "baseline/prediction/seismograms.csv"
    baseline_text = step_dir / "baseline/prediction_waveform_reference.txt"
    if not baseline_csv.exists() and not baseline_text.exists():
        archive = step_dir.parent
        source = {"first_cim_step_v4": archive / "first_cim_step_v2/baseline",
                  "second_cim_step": archive / "first_cim_step_v4/trial_forward"}
        baseline_csv = source[step_dir.name] / "prediction/seismograms.csv"
    baseline_wave = waveform(baseline_csv if baseline_csv.exists() else baseline_text)
    trial_wave = waveform(step_dir / "trial_forward/prediction/seismograms.csv")
    baseline_metrics_path = step_dir / "baseline/metrics.json"
    baseline_metrics = (json.loads(baseline_metrics_path.read_text())
                        if baseline_metrics_path.exists() else {})
    trial_metrics = json.loads((step_dir / "trial_forward/metrics.json").read_text())
    baseline_objective = float((baseline_wave - observation) @ (baseline_wave - observation)
                               / (2.0 * observed_energy))
    candidate_objective = float((trial_wave - observation) @ (trial_wave - observation)
                                / (2.0 * observed_energy))
    gradient_values = summary["gradient"] if "gradient" in summary else summary["finite_difference_gradient"]
    gradient = np.asarray(gradient_values, dtype=np.float64)
    delta = np.asarray(summary["delta_theta"], dtype=np.float64)
    theta_start = np.asarray(summary["theta_start"], dtype=np.float64)
    theta_candidate = np.asarray(summary["theta_candidate"], dtype=np.float64)
    armijo_bound = baseline_objective + 1e-4 * float(gradient @ delta)
    maximum_residual = max(
        float(trial_metrics["initial_residual"]),
        float(trial_metrics["forward_residual"]),
        *(float(value) for value in trial_metrics.get("adjoint_residuals", [])),
    )
    observation_sha = hashlib.sha256(OBSERVATION.read_bytes()).hexdigest()
    audit = {
        "baseline_objective_recomputed": baseline_objective,
        "candidate_objective_recomputed": candidate_objective,
        "summary_baseline_objective_matches": bool(np.isclose(
            baseline_objective, summary["J_start"], rtol=1e-10, atol=1e-15)),
        "summary_candidate_objective_matches": bool(np.isclose(
            candidate_objective, summary["J_candidate_exact"], rtol=1e-10, atol=1e-15)),
        "armijo_bound_recomputed": armijo_bound,
        "armijo_passed": bool(candidate_objective <= armijo_bound),
        "strict_objective_decrease": bool(candidate_objective < baseline_objective),
        "descent_direction": bool(float(gradient @ delta) < 0.0),
        "parameter_bounds_passed": bool(np.max(np.abs(theta_candidate)) <= 0.1 + 1e-15),
        "update_bounds_passed": bool(np.max(np.abs(delta)) <= 0.025 + 1e-15),
        "theta_transition_matches": bool(np.allclose(
            theta_start + delta, theta_candidate, rtol=0.0, atol=1e-14)),
        "maximum_linear_residual": maximum_residual,
        "linear_residual_passed": bool(maximum_residual <= 1.01e-11),
        "observation_sha256": observation_sha,
        "observation_matches_step": observation_sha == summary["observation_sha256"],
        "baseline_metrics_status": baseline_metrics.get("status"),
        "trial_metrics_status": trial_metrics.get("status"),
    }
    audit["trial_identity_passed"] = bool(
        trial_metrics["status"] == "complete" and trial_metrics["mode"] == "forward" and
        np.allclose(trial_metrics["theta"], theta_candidate, rtol=0, atol=1e-14) and
        np.isclose(trial_metrics["J"], candidate_objective, rtol=1e-10, atol=1e-18))
    audit["passed"] = all(value for key, value in audit.items()
                           if key.endswith("_passed") or key in {
                               "summary_baseline_objective_matches",
                               "summary_candidate_objective_matches",
                               "strict_objective_decrease", "descent_direction",
                               "theta_transition_matches", "observation_matches_step"})
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-updates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--reuse-step", action="append", type=Path, default=[],
                        help="Replay a completed CIM step, in trajectory order.")
    args = parser.parse_args()
    if not 1 <= args.max_updates <= 20 or len(args.reuse_step) > args.max_updates:
        parser.error("choose 1 to 20 updates and at most that many prior steps")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    observed = waveform(OBSERVATION)
    observed_energy = float(observed @ observed)
    observation_sha = hashlib.sha256(OBSERVATION.read_bytes()).hexdigest()
    reference = json.loads((TRUTH_FILE.parents[1] / "output/protocol_used.json").read_text())
    if reference["observation_sha256"] != observation_sha:
        raise ValueError("observation differs from the reference protocol")
    theta = np.zeros(4)
    objective = None
    records = []
    status = "update_budget_exhausted"

    cfg = reference["settings"]
    convergence = None
    for number in range(1, args.max_updates + 1):
        reused = number <= len(args.reuse_step)
        if reused:
            step = args.reuse_step[number - 1].resolve()
        else:
            step = output / f"update_{number:02d}"
            command = [sys.executable, str(STEP_SCRIPT), str(step),
                       "--theta=" + ",".join(format(value, ".17g") for value in theta),
                       "--seed", str(args.seed + number - 1), "--refine"]
            with (output / f"update_{number:02d}.log").open("x") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                status = "step_execution_failed"
                break
        summary = json.loads((step / "summary.json").read_text())
        audit = audit_step(step, observed, observed_energy, summary)
        write_json(output / f"audit_{number:02d}.json", audit)
        if not np.allclose(theta, summary["theta_start"], rtol=0, atol=1e-14):
            raise ValueError(f"discontinuous model at step {number}")
        start = audit["baseline_objective_recomputed"]
        if objective is not None and not np.isclose(objective, start, rtol=1e-10, atol=1e-15):
            raise ValueError(f"discontinuous waveform objective at step {number}")
        objective = start
        accepted = bool(summary["accepted"] and audit["passed"])
        if accepted:
            theta = np.asarray(summary["theta_candidate"])
            objective = audit["candidate_objective_recomputed"]
        records.append(dict(update=number, source=str(step), reused=reused, accepted=accepted,
                            objective_start=start, objective=objective, theta=theta.tolist()))
        write_json(output / "progress.json", dict(status="running", updates=records))
        # Only a small accepted step with a small waveform change can satisfy
        # the reference stopping rule. Obtain the actual terminal adjoint then.
        if (accepted and number >= cfg["minimum_updates"]
                and max(abs(np.asarray(summary["delta_theta"]))) <= cfg["last_step_inf_tolerance"]
                and abs(objective - start) <= cfg["relative_objective_change_tolerance"] *
                    max(start, cfg["objective_change_floor"])):
            from cim_fwi_step import run_call
            terminal = run_call(SOURCE_ROOT / "c2_small_driver", OBSERVATION,
                                output / f"terminal_gradient_{number:02d}", "objective",
                                theta, np.zeros(4))
            history = [{"theta": summary["theta_start"], "J": start}] * number + [terminal]
            convergence = stopping(history, cfg)
            write_json(output / f"stopping_{number:02d}.json", convergence)
            if convergence["converged"]:
                status = "predeclared_convergence"
                break
        if not accepted:
            status = "candidate_rejected" if not summary["accepted"] else "audit_failed"
            break

    # Synthetic truth is available only for scoring the model after iteration stops.
    truth = json.loads(TRUTH_FILE.read_text())
    errors = (theta - truth["theta_true"]) * truth["background_vp_m_s"]
    result = dict(status=status, updates=records, theta_final=theta.tolist(),
                  optimizer="CIM/AHC CPU simulation", observation_sha256=observation_sha,
                  initial_objective=records[0]["objective_start"] if records else None,
                  final_objective=objective, accepted_updates=sum(row["accepted"] for row in records),
                  signed_errors_m_s=errors.tolist(), maximum_error_m_s=float(max(abs(errors))),
                  per_region_7_5_m_s_gate_passed=bool(np.all(abs(errors) <= 7.5)),
                  reference_convergence_verified=status == "predeclared_convergence",
                  stopping_checks=convergence)
    write_json(output / "summary.json", result)
    write_json(output / "progress.json", dict(status=status, summary="summary.json"))
    print(json.dumps(result, indent=2))
    if status in ("step_execution_failed", "audit_failed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
