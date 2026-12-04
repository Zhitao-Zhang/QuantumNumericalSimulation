"""Recompute accepted waveform misfits, convergence criteria and the four speed errors."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
old = root.parent / "CMAME_four_region_small_fwi_20261130/output"
out = root / "output"
prior = old / "recovery_360x220_v1"

def read(path):
    return json.loads(path.read_text())

def load_wave(path):
    return np.loadtxt(path, delimiter=",", skiprows=1)

manifest = read(old / "small_true_v2/manifest.json")
obs = load_wave(old / "small_true_v2" / manifest["shots"][0]["file"])
settings = read(out / "protocol_used.json")["settings"]
summary = read(out / "summary.json")
history = []
def cost(folder):
    data = load_wave(folder / "prediction/seismograms.csv")
    assert data.shape == obs.shape and np.array_equal(data[:, :2], obs[:, :2])
    return np.sum((data[:, 2:] - obs[:, 2:])**2)/(2*np.sum(obs[:, 2:]**2))
prev_j = cost(prior / "initial")
prev_model = np.zeros(4)
g0 = read(prior / "initial/metrics.json")["region_gradients"][-1]
g = np.array(g0)
for k, accepted in enumerate(summary["accepted"], 1):
    record = read(out / f"accepted_{k:02}.json")
    assert record == accepted
    folder = prior if k <= 2 else out
    model = np.array(record["theta"])
    delta = model - prev_model
    j = cost(folder / record["label"])
    assert np.isclose(record["objective"], j, rtol=1e-10, atol=1e-25)
    assert np.all(np.abs(model) <= 0.1) and np.max(np.abs(delta)) <= settings["step_inf_cap"]+1e-15
    assert g @ delta < 0 and j < prev_j and j <= prev_j + settings["Armijo_c"]*(g @ delta)
    gradient_dir = (prior if k == 1 else out) / f"gradient_{k:02}"
    g = np.array(read(gradient_dir / "metrics.json")["region_gradients"][-1])
    history.append(dict(update=k, J=float(j), gradient_inf=float(max(abs(g))),
                        step_inf=float(max(abs(delta))),
                        relative_change=float(abs(j-prev_j)/max(prev_j,settings["objective_change_floor"]))))
    prev_j, prev_model = j, model
last = history[-1]
converged = (last["update"] >= settings["minimum_updates"] and
             last["gradient_inf"] <= settings["gradient_inf_tolerance"] and
             last["step_inf"] <= settings["last_step_inf_tolerance"] and
             last["relative_change"] <= settings["relative_objective_change_tolerance"])
truth = read(root / "scoring_only/truth.json")["vp_true_m_s"]
speeds = 3000 * (1+prev_model)
errors = speeds-truth
passed = bool(np.max(np.abs(errors))<=settings["scoring_vp_error_tolerance_m_s"])
assert np.allclose(errors,summary["errors_m_s"],rtol=0,atol=1e-10)
assert converged == summary["convergence"]["converged"] and passed == summary["regional_accuracy_pass"]
report = dict(history=history, vp_m_s=speeds.tolist(), errors_m_s=errors.tolist(),
              converged=converged, all_regions_within_tolerance=passed)
with (out/"audit.json").open("x") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report))
