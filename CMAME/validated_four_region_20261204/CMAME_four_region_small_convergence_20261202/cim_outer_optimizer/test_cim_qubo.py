"""Focused tests for the binary CIM/QUBO FWI update encoding."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cim_fwi_step import binary_increment_qubo, binary_qubo_to_ising, choose_binary_cim_update
from cimsim.ising import ising_energy


def test_qubo_to_ising_preserves_all_binary_energies():
    rng = np.random.default_rng(9)
    raw = rng.normal(size=(7, 7))
    q = (raw + raw.T) / 2.0
    coupling, field, scale = binary_qubo_to_ising(q)
    offset = 0.25 * (np.ones(7) @ q @ np.ones(7) + np.trace(q)) / scale
    for bits in itertools.product((0, 1), repeat=7):
        x = np.asarray(bits, dtype=float)
        spins = 2 * x - 1
        assert np.isclose(x @ q @ x / scale, ising_energy(coupling, spins, field) + offset)


def test_binary_qubo_matches_waveform_quadratic():
    rng = np.random.default_rng(23)
    residual = rng.normal(size=10)
    sensitivity = rng.normal(size=(10, 4))
    observed_energy = 25.0
    q, offset, design = binary_increment_qubo(residual, sensitivity, observed_energy)
    bits = np.array([1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0], dtype=float)
    delta = offset + design @ bits
    waveform_change = (
        np.linalg.norm(residual + sensitivity @ delta) ** 2
        - np.linalg.norm(residual + sensitivity @ offset) ** 2
    ) / (2 * observed_energy)
    assert np.isclose(bits @ q @ bits, waveform_change, atol=1e-12)


def test_cim_binary_encoding_obeys_step_bound():
    residual = np.array([-2.0, -1.0, 0.5, 1.5])
    sensitivity = np.array([
        [1.0, 0.0, 0.2, 0.0],
        [0.0, 1.0, 0.0, 0.2],
        [0.2, 0.0, 1.0, 0.0],
        [0.0, 0.2, 0.0, 1.0],
    ])
    q, offset, design = binary_increment_qubo(residual, sensitivity, 10.0)
    delta, metadata = choose_binary_cim_update(q, offset, design, seed=17,
                                               timesteps=100, batch_size=8)
    assert delta.shape == (4,)
    assert np.max(np.abs(delta)) <= 0.025 + 1e-12
    assert np.asarray(metadata['bits']).shape == (4, 3)


def test_cim_simulator_runs_deterministically():
    residual = np.array([-2.0, -1.0, 0.5, 1.5])
    sensitivity = np.eye(4)
    q, offset, design = binary_increment_qubo(residual, sensitivity, 10.0)
    first, _ = choose_binary_cim_update(q, offset, design, seed=44,
                                        timesteps=100, batch_size=8)
    second, _ = choose_binary_cim_update(q, offset, design, seed=44,
                                         timesteps=100, batch_size=8)
    assert np.array_equal(first, second)


if __name__ == '__main__':
    tests = [test_qubo_to_ising_preserves_all_binary_energies,
             test_binary_qubo_matches_waveform_quadratic,
             test_cim_binary_encoding_obeys_step_bound,
             test_cim_simulator_runs_deterministically]
    for test in tests:
        test()
    print(f'{len(tests)} CIM/QUBO tests passed')
