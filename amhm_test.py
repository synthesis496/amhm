import numpy as np
import pytest
from amhm_product import AMHMProduction

def test_mirror():
    p = AMHMProduction(d=8, C=0.0)
    S = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=complex)
    assert np.allclose(p.mirror(S), -S[::-1])
    assert np.allclose(p.mirror(p.mirror(S)), S)
    print("[PASS] mirror")

def test_fold():
    p = AMHMProduction(d=16, C=0.0)
    S = np.random.rand(16)
    assert np.allclose(p.fold(S), -p.fold(S)[::-1])
    print("[PASS] fold")

def test_conserve():
    p = AMHMProduction(d=32, C=0.0)
    S = np.random.rand(32)
    assert np.isclose(p.conserve(S), 0)
    print("[PASS] conserve")

def test_fib_sequence():
    p = AMHMProduction(d=12)
    expected = np.array([0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89])
    assert np.allclose(p._fib, expected)
    print("[PASS] fib_sequence")

def test_golden_ratio():
    p = AMHMProduction(d=30)
    err = p.golden_ratio_convergence(25)
    assert err[-1] < 1e-6
    print("[PASS] golden_ratio")

def test_fermison_norm():
    p = AMHMProduction(d=16)
    for n in [0, 3, 7, 15]:
        assert np.isclose(np.linalg.norm(p.fermison(n)), 1.0)
    print("[PASS] fermison_norm")

def test_fermison_orthogonal():
    p = AMHMProduction(d=8)
    assert np.isclose(np.vdot(p.fermison(2), p.fermison(5)), 0.0)
    print("[PASS] fermison_orthogonal")

def test_fermison_batch():
    p = AMHMProduction(d=16)
    S = p.fermison_batch([1, 3, 5, 7])
    assert S.shape == (4, 16)
    assert np.allclose(np.linalg.norm(S, axis=1), 1.0)
    print("[PASS] fermison_batch")

def test_limit_cycle():
    p = AMHMProduction(d=8, a=-0.1, beta=1.0)
    z = p.limit_cycle(1.0 + 1.0j, n_steps=500)
    assert np.isfinite(z) and np.abs(z) < 5.0
    print("[PASS] limit_cycle")

def test_limit_cycle_batch():
    p = AMHMProduction(d=8, a=-0.1, beta=1.0)
    z0 = np.array([1+1j, 2+2j, 0.5+0.5j])
    z = p.limit_cycle_batch(z0, n_steps=300)
    assert z.shape == (3,)
    assert np.all(np.isfinite(z))
    print("[PASS] limit_cycle_batch")

def test_evolve_fast_trace():
    p = AMHMProduction(d=8, gamma=0.01)
    s = p.fermison(0)
    rho0 = p.state_to_density(s)
    rho = p.evolve_fast(rho0, n_steps=500, dt=0.001)
    assert np.isclose(np.trace(rho).real, 1.0, atol=1e-6)
    print("[PASS] evolve_fast_trace")

def test_evolve_accurate():
    p = AMHMProduction(d=8, gamma=0.01)
    s = p.fermison(0)
    rho0 = p.state_to_density(s)
    rhos = p.evolve_accurate(rho0, t_end=0.5, n_points=20)
    assert rhos.shape == (20, 8, 8)
    traces = np.trace(rhos, axis1=1, axis2=2).real
    assert np.allclose(traces, 1.0, atol=1e-4)
    print("[PASS] evolve_accurate")

def test_evolve_batch():
    p = AMHMProduction(d=8, gamma=0.01)
    S = p.fermison_batch([0, 2, 4])
    rhos = p.evolve_batch(S, n_steps=200, dt=0.001)
    assert rhos.shape == (3, 8, 8)
    traces = np.einsum('bii->b', rhos).real
    assert np.allclose(traces, 1.0, atol=1e-5)
    print("[PASS] evolve_batch")

def test_evolve_multi_gamma():
    p = AMHMProduction(d=8)
    rho0 = p.state_to_density(p.fermison(0))
    res = p.evolve_multi_gamma([0.01, 0.05, 0.1], rho0, n_steps=200, dt=0.001)
    assert res.shape == (3, 8, 8)
    print("[PASS] evolve_multi_gamma")

def test_purity_pure_state():
    p = AMHMProduction(d=8)
    rho = p.state_to_density(p.fermison(3))
    assert np.isclose(p.purity(rho), 1.0)
    print("[PASS] purity_pure")

def test_purity_batch():
    p = AMHMProduction(d=8)
    S = p.fermison_batch([0, 1, 2, 3])
    rhos = p.state_batch_to_density(S)
    pur = p.purity_batch(rhos)
    assert np.allclose(pur, 1.0)
    print("[PASS] purity_batch")

def test_entropy_pure():
    p = AMHMProduction(d=8)
    rho = p.state_to_density(p.fermison(2))
    assert np.isclose(p.entropy(rho), 0.0, atol=1e-10)
    print("[PASS] entropy_pure")

def test_fermion_number():
    p = AMHMProduction(d=8)
    rho = p.state_to_density(p.fermison(3))
    fn = p.fermion_number(rho)
    assert np.isclose(abs(fn), 1.0)
    print("[PASS] fermion_number")

def test_fermion_number_batch():
    p = AMHMProduction(d=8)
    S = p.fermison_batch([0, 1, 2, 3])
    rhos = p.state_batch_to_density(S)
    fns = p.fermion_number_batch(rhos)
    assert fns.shape == (4,)
    print("[PASS] fermion_number_batch")

def test_commutator():
    p = AMHMProduction(d=8)
    n = p.commutator_norm()
    assert np.isfinite(n)
    print("[PASS] commutator_norm")

def test_spectral_gap():
    p = AMHMProduction(d=8, gamma=0.1)
    gap = p.spectral_gap()
    assert np.isfinite(gap)
    print("[PASS] spectral_gap")

def test_spectral_abscissa():
    p = AMHMProduction(d=8, gamma=0.5, a=-0.1)
    sa = p.spectral_abscissa()
    assert np.isfinite(sa)
    print("[PASS] spectral_abscissa")

def test_diagnostics():
    p = AMHMProduction(d=8, gamma=0.01)
    rho = p.state_to_density(p.fermison(0))
    d = p.diagnostics(rho)
    keys = {'purity', 'entropy', 'fermion_number', 'stabilizer',
            'trace', 'trace_error', 'hermiticity_error', 'min_eigenvalue'}
    assert keys.issubset(d.keys())
    print("[PASS] diagnostics")

def test_diagnostics_batch():
    p = AMHMProduction(d=8, gamma=0.01)
    S = p.fermison_batch([0, 1, 2])
    rhos = p.evolve_batch(S, n_steps=100, dt=0.001)
    d = p.diagnostics_batch(rhos)
    assert d['purity'].shape == (3,)
    print("[PASS] diagnostics_batch")

def test_save_load(tmp_path):
    p = AMHMProduction(d=8, gamma=0.05)
    path = tmp_path / "model.json"
    p.save(path)
    p2 = AMHMProduction.load(path)
    assert p2._d == 8 and p2._gamma == 0.05
    print("[PASS] save_load")

def test_clone():
    p = AMHMProduction(d=8, gamma=0.1)
    p2 = p.clone(d=16, gamma=0.2)
    assert p2._d == 16 and p2._gamma == 0.2
    assert p._d == 8
    print("[PASS] clone")

def test_fib_clock():
    p = AMHMProduction(d=20, tau_0=1.0)
    t_peak = p._fib_clock[5]
    val_peak = p.fib_clock(t_peak)
    val_off = p.fib_clock(t_peak + 0.5)
    assert val_peak[5] > val_off[5]
    print("[PASS] fib_clock")

def test_expected_energy():
    p = AMHMProduction(d=8)
    rho = p.state_to_density(p.fermison(2))
    e = p.expected_energy(rho)
    assert np.isfinite(e)
    print("[PASS] expected_energy")

def test_trace_distance_self():
    p = AMHMProduction(d=8)
    rho = p.state_to_density(p.fermison(1))
    assert np.isclose(p.trace_distance(rho, rho), 0.0, atol=1e-10)
    print("[PASS] trace_distance_self")

def test_stabilizer():
    p = AMHMProduction(d=8, C=0.0)
    rho = p.state_to_density(p.fermison(0))
    s = p.stabilizer(rho)
    assert np.isfinite(s)
    print("[PASS] stabilizer")

def test_heff_eigenvalues():
    p = AMHMProduction(d=8, gamma=0.1)
    eig = p.heff_eigenvalues()
    assert eig.shape == (8,)
    print("[PASS] heff_eigenvalues")

@pytest.mark.parametrize("kwargs", [
    {"d": 4}, {"d": 5.5}, {"gamma": -1}, {"gamma": float("nan")},
    {"hbar": 0}, {"tau_0": 0}, {"C": float("inf")},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        AMHMProduction(**kwargs)


def test_reconfigure_failure_preserves_instance():
    p = AMHMProduction(d=8)
    with pytest.raises(ValueError):
        p.reconfigure(hbar=0)
    assert p._d == 8 and p._hbar == 1


def test_evolution_dissipation_scales_linearly_with_gamma():
    p = AMHMProduction(d=5, gamma=0.2)
    state = p.fermison(2)
    rho = p.state_to_density(state)
    step = p.evolve_fast(rho, n_steps=1, dt=0.01)
    assert np.isclose(step[2, 2], 1 - 0.2 * 0.01)
    assert np.allclose(step, p.evolve_batch([state], n_steps=1, dt=0.01)[0])
    assert np.allclose(step, p.evolve_multi_gamma([0.2], rho, n_steps=1, dt=0.01)[0])
    assert np.isclose(p._Heff[2, 2], -0.1j)


def test_accurate_evolution_matches_small_euler_steps():
    p = AMHMProduction(d=5, gamma=0.3)
    rho = p.state_to_density(p.fermison(2))
    accurate = p.evolve_accurate(rho, t_end=0.01, n_points=2)[-1]
    fast = p.evolve_fast(rho, n_steps=100, dt=0.0001)
    assert np.allclose(accurate, fast, atol=1e-5)
    assert np.allclose(p.evolve_accurate(rho, t_end=0, n_points=3), [rho] * 3)


def test_accurate_solver_failure_is_reported(monkeypatch):
    from types import SimpleNamespace
    import amhm_product

    p = AMHMProduction(d=5)
    rho = p.state_to_density(p.fermison(0))
    monkeypatch.setattr(amhm_product, "solve_ivp", lambda *args, **kwargs:
                        SimpleNamespace(success=False, message="solver failed"))
    with pytest.raises(RuntimeError, match="solver failed"):
        p.evolve_accurate(rho)


def test_invalid_evolution_inputs():
    p = AMHMProduction(d=5)
    rho = p.state_to_density(p.fermison(0))
    with pytest.raises(ValueError):
        p.evolve_fast(np.zeros((5, 5)))
    with pytest.raises(ValueError):
        p.evolve_batch([np.zeros(5)])
    with pytest.raises(ValueError):
        p.evolve_multi_gamma([-1], rho)
    with pytest.raises(ValueError):
        p.evolve_fast(rho, n_steps=-1)
    with pytest.raises(ValueError):
        p.evolve_accurate(rho, t_end=-1)
    assert p.evolve_multi_gamma([], rho).shape == (0, 5, 5)


def test_fibonacci_boundaries_and_exact_large_values():
    p = AMHMProduction(d=100)
    assert p.fibonacci_series(94)[-1] == 12200160415121876738
    assert np.all(np.isfinite(p.fibonacci_ratio(100)))
    assert len(p.fibonacci_ratio(2)) == 0
    with pytest.raises(ValueError):
        p.fibonacci_series(101)


def test_reject_legacy_pickle_and_invalid_configuration(tmp_path):
    import pickle

    path = tmp_path / "legacy.pkl"
    path.write_bytes(pickle.dumps({"config": {"d": 8}}, protocol=0))
    with pytest.raises(ValueError):
        AMHMProduction.load(path)
    path.write_text('{"config":{"d":8}}', encoding="utf-8")
    with pytest.raises(ValueError):
        AMHMProduction.load(path)


def test_entropy_batch_matches_scalar_for_pure_states():
    p = AMHMProduction(d=5)
    rhos = p.state_batch_to_density(p.fermison_batch([0, 1]))
    assert np.allclose(p.entropy_batch(rhos), [p.entropy(rho) for rho in rhos], atol=1e-15)

