import numpy as np
import time
from amhm_product import AMHMProduction

def run():
    p = AMHMProduction(d=32, gamma=0.05, C=0.0, a=-0.1, beta=1.0)
    S = np.random.rand(32)
    S_batch = p.fermison_batch([0, 2, 4, 6, 8, 10, 12, 14])

    t0 = time.time()
    rho_evolved = p.evolve_batch(S_batch, n_steps=2000, dt=0.0005)
    t_elapsed = time.time() - t0

    eig = p.heff_eigenvalues()
    report = {
        "conservation_integral": float(p.conserve(S)),
        "phi_convergence_error": float(p.golden_ratio_convergence(25)[-1]),
        "limit_cycle_bounded": bool(np.all(np.abs(p.limit_cycle_batch(np.array([1+1j, 2-2j]), 500)) < 5.0)),
        "evolve_elapsed_s": round(t_elapsed, 4),
        "mean_purity": float(np.mean(p.purity_batch(rho_evolved))),
        "spectral_gap": float(p.spectral_gap()),
        "spectral_abscissa": float(p.spectral_abscissa()),
        "commutator_norm": float(p.commutator_norm()),
        "trace_error_max": float(np.max(np.abs(np.einsum('bii->b', rho_evolved).real - 1.0))),
        "hermiticity_error_max": float(np.max([p.hermiticity_error(r) for r in rho_evolved])),
    }
    return report

if __name__ == "__main__":
    print(run())

