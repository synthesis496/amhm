import numpy as np
from amhm_product import AMHMProduction

def test_mirror():
    p = AMHMProduction(d=8, C=0.0)
    S = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=complex)
    assert np.allclose(S + p.mirror(S), 0)
    print("[PASS] mirror")

def test_fold():
    p = AMHMProduction(d=16, C=0.0)
    S = np.random.rand(16)
    assert np.allclose(p.fold(S), 0)
    print("[PASS] fold")

def test_conserve():
    p = AMHMProduction(d=32, C=0.0)
    S = np.random.rand(32)
    assert np.isclose(p.conserve(S), 0)
    print("[PASS] conserve")

def test_fib_sequence():
    p = AMHMProduction(d=12)
    expected = np.array([1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144])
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

def test_save_load(tmp_path=None):
    p = AMHMProduction(d=8, gamma=0.05)
    path = "/tmp/amhm_test.pkl"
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
    assert val_peak > val_off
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

if __name__ == "__main__":
    test_mirror()
    test_fold()
    test_conserve()
    test_fib_sequence()
    test_golden_ratio()
    test_fermison_norm()
    test_fermison_orthogonal()
    test_fermison_batch()
    test_limit_cycle()
    test_limit_cycle_batch()
    test_evolve_fast_trace()
    test_evolve_accurate()
    test_evolve_batch()
    test_evolve_multi_gamma()
    test_purity_pure_state()
    test_purity_batch()
    test_entropy_pure()
    test_fermion_number()
    test_fermion_number_batch()
    test_commutator()
    test_spectral_gap()
    test_spectral_abscissa()
    test_diagnostics()
    test_diagnostics_batch()
    test_save_load()
    test_clone()
    test_fib_clock()
    test_expected_energy()
    test_trace_distance_self()
    test_stabilizer()
    test_heff_eigenvalues()
    print("\n[ALL 31 TESTS PASSED]")

